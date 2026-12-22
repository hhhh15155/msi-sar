"""Step 3: lightweight encoder + full-scene unlabeled SSL pool, 2D_80m_blocks only for variant
selection, then final EW check, PSF5 target check, full-image AGB map (+ model-spread uncertainty).

Run on server110:
  CUDA_VISIBLE_DEVICES=0 python -u -s experiments/reed_inversion/step3_lightweight_fullmap.py
Outputs -> tmp/reed_inversion_exp/step3_*.{json,npz,log}
Reed mask note: HDNRNet full-scene inference is NOT run (off by default); the map is predicted for
every pixel and only label==6 (labeled reed) pixels are valid reed statistics.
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
from step2_build_clean_and_ml import add_physical_indices, extract_patches_fast  # noqa: E402
from step2_dl_clean_and_ssl import (  # noqa: E402
    DEVICE, SEEDS, eval_metrics_np, make_buffer_masks, normalize_patches, pretrain_ssl,
    run_cv_acc_model,
)

OUT = Path("tmp/reed_inversion_exp")
UAV_BOX = (494 - 5, 530 + 5, 484 - 5, 540 + 5)  # r0, r1, c0, c1 inclusive (with 50 m margin)


def build_full_pool(cube21, ch_lo, ch_hi, mean, std):
    H, W, _ = cube21.shape
    rg, cg = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    excl = (rg >= UAV_BOX[0]) & (rg <= UAV_BOX[1]) & (cg >= UAV_BOX[2]) & (cg <= UAV_BOX[3])
    inb = (rg >= 2) & (rg < H - 2) & (cg >= 2) & (cg < W - 2)
    pr, pc = np.where((~excl) & inb & (cube21[..., 14] > 0.08) & (cube21[..., 17] < 0.25))
    out = np.empty((len(pr), 21, 5, 5), dtype=np.float16)
    for s in range(0, len(pr), 100_000):
        p = extract_patches_fast(cube21, pr[s:s + 100_000], pc[s:s + 100_000], 5)
        out[s:s + 100_000] = normalize_patches(p, ch_lo, ch_hi, mean, std).astype(np.float16)
    print(f"Full unlabeled pool (outside UAV+50m): {len(pr):,} patches")
    return out


def make_map_fn(cube21, ch_lo, ch_hi, mean, std):
    H, W, _ = cube21.shape
    cn = (np.clip(cube21, ch_lo, ch_hi) - mean) / std
    cn = np.pad(cn, ((2, 2), (2, 2), (0, 0)), mode="reflect").astype(np.float32)
    ct = torch.from_numpy(cn).permute(2, 0, 1).contiguous().to(DEVICE)  # [21, H+4, W+4]
    rr, cc = np.divmod(np.arange(H * W), W)
    rr_t = torch.from_numpy(rr).to(DEVICE)
    cc_t = torch.from_numpy(cc).to(DEVICE)
    d = torch.arange(5, device=DEVICE)

    @torch.no_grad()
    def fn(model, y_mean, y_std, mode):
        out = np.empty(H * W, dtype=np.float32)
        for s in range(0, H * W, 16384):
            r = rr_t[s:s + 16384]
            c = cc_t[s:s + 16384]
            ri = r[:, None, None] + d[None, :, None]
            ci = c[:, None, None] + d[None, None, :]
            x = ct[:, ri, ci].permute(1, 0, 2, 3)  # [N, 21, 5, 5]
            o = model(x)["y"]
            if mode == "direct":
                o = o * y_std + y_mean
            out[s:s + 16384] = o.cpu().numpy()
        return out.reshape(H, W)

    return fn


def stats(a):
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p05": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()),
            "pct_neg": float((a < 0).mean() * 100)}


def main():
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
    res = {"variants_2d": {}}
    encs = {}
    # ---- Stage 1: variant selection on 2D_80m_blocks only ----
    for name, dim, ep in [("dim48_full", 48, 12), ("dim32_full", 32, 12), ("dim24_full", 24, 12)]:
        ts = time.time()
        sd = pretrain_ssl(pool, dim=dim, epochs=ep, batch_size=1024, seed=2026)
        r = run_cv_acc_model(name, "direct", sd, pn, y_mass, f_cov, y_cond, chm95, splits2d, dim=dim,
                             epochs=160, lr_head=3e-3, lr_enc=4e-4, freeze_warmup=15, wd=1.5e-2)
        m = r["metrics"]
        res["variants_2d"][name] = m
        encs[name] = (dim, sd)
        print(f"[{name}] 2D: ens R2={m['r2']:+.4f} (seed {m['seed_mean_r2']:+.4f}±{m['seed_std_r2']:.4f}) "
              f"RMSE={m['rmse']:.2f} r={m['r']:+.4f} params={m['params']} ({time.time()-ts:.0f}s)", flush=True)
    best = max(res["variants_2d"], key=lambda k: res["variants_2d"][k]["r2"])
    dim, sd = encs[best]
    res["chosen"] = best
    torch.save(sd, OUT / f"step3_encoder_{best}.pt")
    print(f"\n=== Chosen variant: {best} ===", flush=True)

    map_fn = make_map_fn(cube21, ch_lo, ch_hi, mean, std)
    outs = {}
    for tag, y_tr, splits in [("2D_boxcar", y_mass, splits2d), ("2D_psf5", y_psf5, splits2d),
                              ("EW_boxcar", y_mass, splitsew), ("EW_psf5", y_psf5, splitsew)]:
        use_map = tag.startswith("2D")
        r = run_cv_acc_model(tag, "direct", sd, pn, y_tr, f_cov, y_cond, chm95, splits, dim=dim, epochs=160,
                             lr_head=3e-3, lr_enc=4e-4, freeze_warmup=15, wd=1.5e-2,
                             map_fn=map_fn if use_map else None)
        m_true = eval_metrics_np(y_mass, r["oof"])  # always scored against true Boxcar 10 m AGB
        res[tag] = {"vs_boxcar": m_true, "seed_mean_r2_vs_own_target": r["metrics"]["seed_mean_r2"],
                    "seed_std_r2_vs_own_target": r["metrics"]["seed_std_r2"], "params": r["metrics"]["params"]}
        outs[tag] = r
        print(f"[{tag}] vs Boxcar: R2={m_true['r2']:+.4f} RMSE={m_true['rmse']:.2f} MAE={m_true['mae']:.2f} "
              f"bias={m_true['bias']:+.1f} r={m_true['r']:+.4f}", flush=True)

    # ---- regimes / plots / map statistics for the better 2D target ----
    main_tag = "2D_psf5" if res["2D_psf5"]["vs_boxcar"]["r2"] >= res["2D_boxcar"]["vs_boxcar"]["r2"] else "2D_boxcar"
    res["main_map_tag"] = main_tag
    oof = outs[main_tag]["oof"]
    reg = {}
    for nm, mk in [("low<350", y_mass < 350), ("mid350-550", (y_mass >= 350) & (y_mass < 550)),
                   ("high550-650", (y_mass >= 550) & (y_mass < 650)), ("peak>=650", y_mass >= 650)]:
        reg[nm] = {**eval_metrics_np(y_mass[mk], oof[mk]), "n": int(mk.sum())}
    res["regimes"] = reg
    p37 = oof[plot_idx]
    res["plots37_vs_uav10m"] = eval_metrics_np(plot_uav, p37)
    res["plots37_vs_field"] = {"r": float(np.corrcoef(y_field, p37)[0, 1]), "bias": float(np.mean(p37 - y_field))}

    amap = outs[main_tag]["map_mean"].copy()
    astd = outs[main_tag]["map_std"].copy()
    amap[rows, cols] = oof  # honest OOF values on UAV-supported cells
    H, W = amap.shape
    rg, cg = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    outside = ~((rg >= UAV_BOX[0]) & (rg <= UAV_BOX[1]) & (cg >= UAV_BOX[2]) & (cg <= UAV_BOX[3]))
    res["map_stats_by_label_outside_uav"] = {int(k): stats(amap[(lbl == k) & outside]) for k in range(0, 10)
                                             if ((lbl == k) & outside).sum() > 0}
    res["map_std_reed_median"] = float(np.median(astd[(lbl == 6) & outside]))
    np.savez_compressed(OUT / "step3_fullmap.npz", agb=amap, model_std=astd, label=lbl.astype(np.uint8),
                        agb_boxcar=outs["2D_boxcar"]["map_mean"], agb_psf5=outs["2D_psf5"]["map_mean"],
                        uav_rows=rows, uav_cols=cols, uav_oof=oof, uav_true=y_mass)
    with open(OUT / "step3_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ["chosen", "main_map_tag", "regimes", "plots37_vs_uav10m",
                                           "plots37_vs_field", "map_stats_by_label_outside_uav",
                                           "map_std_reed_median"]}, indent=1, ensure_ascii=False))
    print(f"\nDONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
