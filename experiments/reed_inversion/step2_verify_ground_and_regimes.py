"""Step 2C: Regime error anatomy (especially high-biomass >=650 g/m2 saturation),
37 real ground-plot verification, and outside-UAV 11,159 reed pixel OOD sanity check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("tmp/reed_inversion_exp")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    bias = float(np.mean(diff))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "bias": bias, "r": r}


def main() -> None:
    d = np.load(OUT_DIR / "luwei_10m_clean.npz")
    y_mass = d["y_mass"]
    f_cov = d["f_cov"]
    y_field = d["y_field"]
    plot_uav_ymass = d["plot_uav_ymass"]
    plot_clean_idx = d["plot_clean_idx"]

    ml_oof = np.load(OUT_DIR / "step2_ml_clean_oof.npz")
    dl_oof = np.load(OUT_DIR / "step2_dl_clean_oof.npz")
    dl_plots = np.load(OUT_DIR / "step2_dl_plot_preds.npz")
    with open(OUT_DIR / "step2_dl_clean.json", "r", encoding="utf-8") as f:
        dl_res = json.load(f)

    # Compare best ML vs Scratch DL vs SSL DL across biomass regimes on 2D_80m_blocks
    compare_2d = {
        "ExtraTrees_3x3": ml_oof["2D_80m_blocks__ExtraTrees_3x3"],
        "GBR": ml_oof["2D_80m_blocks__GBR"],
        "CNN2D_5x5_GAP": dl_oof["2D_80m_blocks__CNN2D_5x5_GAP"],
        "Scratch_ACC_Direct": dl_oof["2D_80m_blocks__Scratch_ACC_Direct"],
        "Scratch_ACC_Decoupled": dl_oof["2D_80m_blocks__Scratch_ACC_Decoupled"],
        "SSL_Frozen_LP": dl_oof["2D_80m_blocks__SSL_Frozen_LinearProbe"],
        "SSL_FT_ACC_Direct": dl_oof["2D_80m_blocks__SSL_FT_ACC_Direct"],
        "SSL_FT_ACC_Decoupled": dl_oof["2D_80m_blocks__SSL_FT_ACC_Decoupled"],
        "SSL_FT_ACC_Allom": dl_oof["2D_80m_blocks__SSL_FT_ACC_Decoupled_Allom"],
        "SSL_FT_PSF5": dl_oof["2D_80m_blocks__SSL_FT_ACC_Direct_PSF5"],
    }

    regimes = [
        ("Low (<350)", y_mass < 350),
        ("Mid (350-550)", (y_mass >= 350) & (y_mass < 550)),
        ("High (550-650)", (y_mass >= 550) & (y_mass < 650)),
        ("Peak (>=650)", y_mass >= 650),
    ]

    print("=== 1. Biomass Regime Breakdown (2D_80m_blocks OOF, Clean N=1,017) ===")
    header = f"{'Model':24s} | {'ALL R2 / RMSE':15s} | " + " | ".join(f"{rname:14s}" for rname, _ in regimes)
    print(header)
    print("-" * len(header))
    for mname, pred in compare_2d.items():
        ma = metrics(y_mass, pred)
        parts = [f"{ma['r2']:+.3f} / {ma['rmse']:5.1f}"]
        for _, mask in regimes:
            mr = metrics(y_mass[mask], pred[mask])
            parts.append(f"{mr['rmse']:5.1f} ({mr['bias']:+5.0f})")
        print(f"{mname:24s} | " + " | ".join(f"{p:14s}" for p in parts))

    print("\n=== 2. 37 Real Ground Plots Verification (OOF predictions on the 37 plot cells, ZERO Leakage!) ===")
    # NOTE: Using OOF predictions on plot_clean_idx ensures the plot's own 80m spatial block was HELD OUT from training!
    print(f"  Ground field_agb: mean={y_field.mean():.1f}, std={y_field.std():.1f} | UAV 10m y_mass at plots: mean={plot_uav_ymass.mean():.1f}, r(field, uav10m)={np.corrcoef(y_field, plot_uav_ymass)[0,1]:+.4f}")
    for mname, pred in compare_2d.items():
        p37 = pred[plot_clean_idx]
        m_uav = metrics(plot_uav_ymass, p37)
        m_fld = metrics(y_field, p37)
        print(
            f"  {mname:24s} | vs UAV10m@37: R2={m_uav['r2']:+.3f}, RMSE={m_uav['rmse']:5.1f}, r={m_uav['r']:+.3f} | "
            f"vs Field0.25m2@37: r={m_fld['r']:+.3f}, RMSE={m_fld['rmse']:5.1f}, Bias={m_fld['bias']:+6.1f}"
        )

    print("\n=== 3. Outside-UAV Full YRD2509NEW Labeled Reed (N=11,159) OOD Extrapolation Sanity Check ===")
    for mname, st in dl_res.get("ood_summary_2d80", {}).items():
        print(
            f"  {mname:26s}: min={st['min']:6.1f}, p05={st['p05']:5.1f}, med={st['median']:5.1f}, "
            f"p95={st['p95']:5.1f}, max={st['max']:6.1f} | <0: {st['pct_negative']:4.1f}% | >1500: {st['pct_over_1500']:4.1f}%"
        )


if __name__ == "__main__":
    main()
