"""Step 4: Train dim48_full SSL encoder to full convergence (30 epochs on all 600,551 outside-UAV patches),
evaluate BOTH 2D_80m_blocks and EW_5strips (Boxcar & PSF5 targets, always scored vs true Boxcar y_mass),
run direct 37-plot residual comparison against Step 2 (120k, 35ep) and Step 3 (600k, 12ep),
and render updated full-scene HDNRNet reed-masked maps.

Run on server110:
  CUDA_VISIBLE_DEVICES=0 python -u -s experiments/reed_inversion/step4_ssl30_and_plots37.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, "experiments/reed_inversion")
from step2_build_clean_and_ml import add_physical_indices  # noqa: E402
from step2_dl_clean_and_ssl import (  # noqa: E402
    eval_metrics_np, make_buffer_masks, normalize_patches, pretrain_ssl, run_cv_acc_model,
)
from step3_lightweight_fullmap import UAV_BOX, build_full_pool, make_map_fn, stats  # noqa: E402

OUT = Path("tmp/reed_inversion_exp")


def main() -> None:
    t0 = time.time()
    d = np.load(OUT / "luwei_10m_clean.npz")
    rows, cols = d["rows"], d["cols"]
    folds2d, foldsew = d["folds_2d80"], d["folds_ew5"]
    y_mass, y_psf5, y_cond, f_cov, chm95 = d["y_mass"], d["y_psf5"], d["y_cond"], d["f_cov"], d["chm_p95"]
    ch_lo, ch_hi, mean, std = d["ssl_ch_lo"], d["ssl_ch_hi"], d["ssl_mean"], d["ssl_std"]
    pn = normalize_patches(d["patches5"], ch_lo, ch_hi, mean, std)
    y_field, plot_idx, plot_uav = d["y_field"], d["plot_clean_idx"], d["plot_uav_ymass"]

    cube21 = add_physical_indices(sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32))
    lbl = sio.loadmat("data/yrd2509new/label.mat")["label"].astype(np.int32)
    pool = build_full_pool(cube21, ch_lo, ch_hi, mean, std)

    splits2d = make_buffer_masks(rows, cols, folds2d, 3)
    splitsew = make_buffer_masks(rows, cols, foldsew, 3)

    # 1. Pretrain dim48 on full 600,551 pool for 30 epochs (vs 12 ep in Step 3)
    sd30 = pretrain_ssl(pool, dim=48, epochs=30, batch_size=1024, seed=2026)
    torch.save(sd30, OUT / "step4_encoder_dim48_full30.pt")
    del pool
    torch.cuda.empty_cache()

    map_fn = make_map_fn(cube21, ch_lo, ch_hi, mean, std)
    res: dict = {"config": {"dim": 48, "pool": "full_600551", "ssl_epochs": 30}}
    outs = {}

    for tag, y_tr, splits in [
        ("2D_boxcar", y_mass, splits2d),
        ("2D_psf5", y_psf5, splits2d),
        ("EW_boxcar", y_mass, splitsew),
        ("EW_psf5", y_psf5, splitsew),
    ]:
        use_map = tag.startswith("2D")
        r = run_cv_acc_model(
            f"dim48_full30_{tag}", "direct", sd30, pn, y_tr, f_cov, y_cond, chm95, splits,
            dim=48, epochs=160, lr_head=3e-3, lr_enc=4e-4, freeze_warmup=15, wd=1.5e-2,
            map_fn=map_fn if use_map else None,
        )
        m_true = eval_metrics_np(y_mass, r["oof"])
        res[tag] = {
            "vs_boxcar": m_true,
            "seed_mean_r2_vs_own_target": r["metrics"]["seed_mean_r2"],
            "seed_std_r2_vs_own_target": r["metrics"]["seed_std_r2"],
            "params": r["metrics"]["params"],
        }
        outs[tag] = r
        print(
            f"[{tag:9s}] vs Boxcar: R2={m_true['r2']:+.4f} RMSE={m_true['rmse']:.2f} "
            f"MAE={m_true['mae']:.2f} bias={m_true['bias']:+.1f} r={m_true['r']:+.4f} "
            f"(own seed {r['metrics']['seed_mean_r2']:+.4f}±{r['metrics']['seed_std_r2']:.4f})",
            flush=True,
        )

    # 2. Also quickly diagnose 37 ground plot cells comparing Step2 (120k,35ep), Step3 (600k,12ep), Step4 (600k,30ep)
    print("\n=== 37 Ground Plot Residual Anatomy (2D_80m_blocks OOF, vs UAV 10m y_mass) ===", flush=True)
    p37_diag = {}
    uniq_plot_idx = np.unique(plot_idx)
    pure_plot_mask = f_cov[plot_idx] >= 0.70
    print(f"  Unique 10m plot cells: {len(uniq_plot_idx)}/37 | f_cov>=0.70 plots: {int(pure_plot_mask.sum())}/37", flush=True)
    s2_oof = np.load(OUT / "step2_dl_clean_oof.npz")["2D_80m_blocks__SSL_FT_ACC_Direct"]
    s3_oof = np.load(OUT / "step3_fullmap.npz")["uav_oof"]
    s4_oof = outs["2D_boxcar"]["oof"]
    s4p_oof = outs["2D_psf5"]["oof"]

    # Check if plot_uav matches y_mass[plot_idx] exactly
    diff_ref = float(np.abs(plot_uav - y_mass[plot_idx]).max())
    print(f"  max |plot_uav - y_mass[plot_idx]| = {diff_ref:.6f}", flush=True)

    for nm, oof_arr in [
        ("Step2_120k_35ep", s2_oof),
        ("Step3_600k_12ep", s3_oof),
        ("Step4_600k_30ep_boxcar", s4_oof),
        ("Step4_600k_30ep_psf5", s4p_oof),
    ]:
        p37 = oof_arr[plot_idx]
        m37 = eval_metrics_np(plot_uav, p37)
        m_uniq = eval_metrics_np(y_mass[uniq_plot_idx], oof_arr[uniq_plot_idx])
        m_pure = eval_metrics_np(plot_uav[pure_plot_mask], p37[pure_plot_mask])
        m37_fld = {"r": float(np.corrcoef(y_field, p37)[0, 1]), "bias": float(np.mean(p37 - y_field))}
        abs_e = np.abs(p37 - plot_uav)
        keep = abs_e < np.sort(abs_e)[-3]
        m34 = eval_metrics_np(plot_uav[keep], p37[keep])
        p37_diag[nm] = {
            "all37_vs_uav10m": m37,
            "unique_cells_vs_uav10m": m_uniq,
            "fcov_ge_070_vs_uav10m": m_pure,
            "all37_vs_field": m37_fld,
            "drop3_worst_vs_uav10m": m34,
        }
        print(
            f"  {nm:24s} | all37 R2={m37['r2']:+.3f} RMSE={m37['rmse']:5.1f} r={m37['r']:+.3f} | "
            f"uniq({len(uniq_plot_idx)}) R2={m_uniq['r2']:+.3f} | f>=0.7 R2={m_pure['r2']:+.3f} | "
            f"drop3 R2={m34['r2']:+.3f}",
            flush=True,
        )

    # Print per-plot worst jumps from Step2 -> Step3 -> Step4
    delta_sq = (s3_oof[plot_idx] - plot_uav) ** 2 - (s2_oof[plot_idx] - plot_uav) ** 2
    worst = np.argsort(-delta_sq)[:8]
    print("\n  Top 8 plot cells where Step3 error grew most vs Step2:")
    jump_rows = []
    for k in worst:
        ci = int(plot_idx[k])
        row = {
            "plot_k": int(k), "r": int(rows[ci]), "c": int(cols[ci]),
            "fold2d": int(folds2d[ci]), "f_cov": float(f_cov[ci]),
            "true": float(plot_uav[k]),
            "s2": float(s2_oof[ci]), "s3": float(s3_oof[ci]), "s4": float(s4_oof[ci]),
            "s4_psf5": float(s4p_oof[ci]),
        }
        jump_rows.append(row)
        print(
            f"    k={k:2d} ({row['r']},{row['c']}) f2d={row['fold2d']} f={row['f_cov']:.2f} "
            f"true={row['true']:5.1f} | s2={row['s2']:5.1f} s3={row['s3']:5.1f} s4={row['s4']:5.1f} s4p={row['s4_psf5']:5.1f}"
        )
    res["plots37_comparison"] = p37_diag
    res["plots37_worst_jumps_s2_to_s3"] = jump_rows

    # 3. Also evaluate Step 3's saved encoder on 37 plots? We already compared Step3 OOF directly above.
    # Choose better 2D target for final full map
    main_tag = "2D_psf5" if res["2D_psf5"]["vs_boxcar"]["r2"] >= res["2D_boxcar"]["vs_boxcar"]["r2"] else "2D_boxcar"
    res["main_map_tag"] = main_tag
    oof_main = outs[main_tag]["oof"]

    reg = {}
    for nm, mk in [
        ("low<350", y_mass < 350),
        ("mid350-550", (y_mass >= 350) & (y_mass < 550)),
        ("high550-650", (y_mass >= 550) & (y_mass < 650)),
        ("peak>=650", y_mass >= 650),
    ]:
        reg[nm] = {**eval_metrics_np(y_mass[mk], oof_main[mk]), "n": int(mk.sum())}
    res["regimes"] = reg

    # 4. Also check 37-plot metrics under EW_5strips
    res["plots37_EW_boxcar"] = eval_metrics_np(plot_uav, outs["EW_boxcar"]["oof"][plot_idx])
    res["plots37_EW_psf5"] = eval_metrics_np(plot_uav, outs["EW_psf5"]["oof"][plot_idx])

    amap = outs[main_tag]["map_mean"].copy()
    astd = outs[main_tag]["map_std"].copy()
    amap[rows, cols] = oof_main
    H, W = amap.shape
    rg, cg = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    outside = ~((rg >= UAV_BOX[0]) & (rg <= UAV_BOX[1]) & (cg >= UAV_BOX[2]) & (cg <= UAV_BOX[3]))
    res["map_stats_by_label_outside_uav"] = {
        int(k): stats(amap[(lbl == k) & outside]) for k in range(0, 10) if ((lbl == k) & outside).sum() > 0
    }
    res["map_std_reed_median"] = float(np.median(astd[(lbl == 6) & outside]))

    np.savez_compressed(
        OUT / "step4_fullmap.npz",
        agb=amap, model_std=astd, label=lbl.astype(np.uint8),
        agb_boxcar=outs["2D_boxcar"]["map_mean"], agb_psf5=outs["2D_psf5"]["map_mean"],
        uav_rows=rows, uav_cols=cols, uav_oof=oof_main, uav_oof_boxcar=outs["2D_boxcar"]["oof"],
        uav_oof_psf5=outs["2D_psf5"]["oof"], uav_oof_ew_boxcar=outs["EW_boxcar"]["oof"],
        uav_oof_ew_psf5=outs["EW_psf5"]["oof"], uav_true=y_mass,
    )
    with open(OUT / "step4_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nDONE in {time.time() - t0:.0f}s -> {OUT / 'step4_results.json'}", flush=True)


if __name__ == "__main__":
    main()
