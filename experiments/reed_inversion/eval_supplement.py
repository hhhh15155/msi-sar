"""Compute exact 5-seed OOF predictions for:
  1. Standard 2D-CNN baseline (CNN2D_5x5, center-anchored readout)
  2. CASSL (w/o SSL) ablation (exact same architecture/hyperparams, random init)
on both Spatial Block CV (80 m, 30 m buffer) and Cross-Strip CV (5 E-W strips, 30 m buffer).

Saves: tmp/reed_inversion_exp/dl_supplement_oof.npz and dl_supplement_results.json
Run on server110:
  CUDA_VISIBLE_DEVICES=0 /home/fangyan/.conda/envs/gjc/bin/python -u -s experiments/reed_inversion/eval_supplement.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import make_buffer_masks  # noqa: E402
from train_cassl import (  # noqa: E402
    CNN2D_5x5,
    DEVICE,
    OUT_DIR,
    SEEDS,
    d4_augment_gpu,
    eval_metrics_np,
    normalize_patches,
    run_cv_cassl,
    set_seed,
)


def run_cv_cnn2d(patches_norm: np.ndarray, y_mass: np.ndarray, splits, epochs: int = 160, lr: float = 3e-3, wd: float = 1.5e-2) -> dict:
    x_all = torch.from_numpy(patches_norm).to(DEVICE)
    y_all = torch.from_numpy(y_mass.astype(np.float32)).to(DEVICE)
    y_mean, y_std = float(y_mass.mean()), float(y_mass.std())

    seed_oofs, n_params = [], 0
    for seed in SEEDS:
        oof = np.zeros(len(y_mass), dtype=np.float64)
        for fi, (tr, te) in enumerate(splits):
            set_seed(seed + fi * 97)
            model = CNN2D_5x5(in_ch=21).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

            tr_idx = torch.from_numpy(np.where(tr)[0]).to(DEVICE)
            te_idx = torch.from_numpy(np.where(te)[0]).to(DEVICE)
            x_tr, y_tr_z = x_all[tr_idx], (y_all[tr_idx] - y_mean) / y_std
            n_tr, ema_y, ema_cnt = len(x_tr), torch.zeros(len(te_idx), device=DEVICE), 0

            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n_tr, device=DEVICE)
                for s in range(0, n_tr, 256):
                    bi = perm[s : s + 256]
                    xb = d4_augment_gpu(x_tr[bi])
                    if torch.rand(1).item() < 0.7:
                        xb = xb + 0.03 * torch.randn_like(xb)
                    loss = F.smooth_l1_loss(model(xb), y_tr_z[bi], beta=0.5)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep >= epochs - 20:
                    model.eval()
                    with torch.no_grad():
                        ema_y += model(x_all[te_idx]) * y_std + y_mean
                        ema_cnt += 1
            oof[te] = (ema_y / ema_cnt).cpu().numpy()
        seed_oofs.append(oof)

    arr = np.stack(seed_oofs, axis=0)
    ms = [eval_metrics_np(y_mass, p) for p in arr]
    ens_oof = arr.mean(axis=0)
    met = eval_metrics_np(y_mass, ens_oof)
    met.update({
        "seed_mean_r2": float(np.mean([m["r2"] for m in ms])),
        "seed_std_r2": float(np.std([m["r2"] for m in ms])),
        "seed_mean_rmse": float(np.mean([m["rmse"] for m in ms])),
        "seed_std_rmse": float(np.std([m["rmse"] for m in ms])),
        "params": int(n_params),
    })
    return {"metrics": met, "oof": ens_oof}


def main() -> None:
    t0 = time.time()
    d = np.load(OUT_DIR / "luwei_10m_clean.npz")
    rows, cols = d["rows"], d["cols"]
    folds2d, foldsew = d["folds_2d80"], d["folds_ew5"]
    y_mass = d["y_mass"]
    pn = normalize_patches(d["patches5"], d["ssl_ch_lo"], d["ssl_ch_hi"], d["ssl_mean"], d["ssl_std"])

    results = {}
    oofs = {}
    for split_name, fl in [("Spatial_Block_CV", folds2d), ("Cross_Strip_CV", foldsew)]:
        splits = make_buffer_masks(rows, cols, fl, buffer_px=3)
        r_cnn = run_cv_cnn2d(pn, y_mass, splits)
        r_scr = run_cv_cassl(pn, y_mass, splits, pretrained_sd=None, dim=48)
        results[split_name] = {
            "2D-CNN": r_cnn["metrics"],
            "CASSL (w/o SSL)": r_scr["metrics"],
        }
        oofs[f"{split_name}__2D-CNN"] = r_cnn["oof"]
        oofs[f"{split_name}__CASSL_wo_SSL"] = r_scr["oof"]
        print(
            f"[{split_name}] 2D-CNN R2={r_cnn['metrics']['r2']:+.4f} (RMSE {r_cnn['metrics']['rmse']:.2f}, params={r_cnn['metrics']['params']}) | "
            f"CASSL(w/o SSL) R2={r_scr['metrics']['r2']:+.4f} (RMSE {r_scr['metrics']['rmse']:.2f}, params={r_scr['metrics']['params']})",
            flush=True,
        )

    np.savez_compressed(OUT_DIR / "dl_supplement_oof.npz", **oofs)
    with open(OUT_DIR / "dl_supplement_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Done in {time.time()-t0:.1f}s -> {OUT_DIR / 'dl_supplement_results.json'}")


if __name__ == "__main__":
    main()
