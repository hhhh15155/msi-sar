"""Export final UTM 50N (EPSG:32650) 10 m GeoTIFFs (reed AGB + model spread uncertainty)
masked by finished HDNRNet full-scene class 6 (reed), plus clean publication-preview PNGs.

Run: python -s experiments/reed_inversion/export_maps.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

OUT_DIR = Path("tmp/reed_inversion_exp")

# Exact EPSG:32650 (WGS 84 / UTM zone 50N) GeoTIFF tags matching uav_agb_reference_10m.tif
GEO_EXTRATAGS = [
    (33550, "d", 3, (10.0, 10.0, 0.0), False),
    (33922, "d", 6, (0.0, 0.0, 0.0, 686650.0, 4184790.0, 0.0), False),
    (34735, "H", 32, (1, 1, 0, 7, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 22, 0, 2049, 34737, 7, 22, 2054, 0, 1, 9102, 3072, 0, 1, 32650, 3076, 0, 1, 9001), False),
    (34737, "s", 0, "WGS 84 / UTM zone 50N|WGS 84|", False),
    (42113, "s", 0, "-9999", False),
]


def save_geotiff(path: Path, arr2d: np.ndarray, nodata: float = -9999.0) -> None:
    out = np.where(np.isfinite(arr2d), arr2d, nodata).astype(np.float32)
    tifffile.imwrite(path, out, extratags=GEO_EXTRATAGS)


def main() -> None:
    npz_path = OUT_DIR / "cmca_fullmap.npz"
    if not npz_path.exists():
        npz_path = OUT_DIR / "step3_fullmap.npz"
    m = np.load(npz_path)
    agb, sd, lbl = m["agb"], m["model_std"], m["label"].astype(int)
    rows, cols, oof, true = m["uav_rows"], m["uav_cols"], m["uav_oof"], m["uav_true"]
    cls = tifffile.imread(OUT_DIR / "hdnrnet_full.tif").astype(int)
    reed = cls == 6

    amap = np.where(reed, agb, np.nan)
    smap = np.where(reed, sd, np.nan)
    save_geotiff(OUT_DIR / "reed_agb_10m_cmca.tif", amap)
    save_geotiff(OUT_DIR / "reed_agb_std_10m_cmca.tif", smap)

    v = amap[np.isfinite(amap)]
    lab6 = lbl == 6
    stats = {
        "reed_pixels": int(reed.sum()),
        "reed_area_km2": float(reed.sum() * 100.0 / 1e6),
        "mean_g_m2": float(v.mean()),
        "median_g_m2": float(np.median(v)),
        "p05_g_m2": float(np.percentile(v, 5)),
        "p95_g_m2": float(np.percentile(v, 95)),
        "min_g_m2": float(v.min()),
        "max_g_m2": float(v.max()),
        "pct_negative": float((v < 0).mean() * 100.0),
        "total_agb_kt": float(np.nansum(np.clip(amap, 0, None)) * 100.0 / 1e9),
        "uncertainty_std_median_g_m2": float(np.nanmedian(smap)),
        "labeled_reed_hdnrnet_recall_pct": float((reed & lab6).sum() / lab6.sum() * 100.0),
        "labeled_reed_agb_median_g_m2": float(np.median(agb[lab6])),
    }
    with open(OUT_DIR / "cmca_reed_map_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # 1. Full-scene 3-panel map (clean top padding, no clipped titles)
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.8))
    cm = ax[0].imshow(amap, cmap="YlGn", vmin=200, vmax=750)
    ax[0].set_title("Reed AGB (g/m2), HDNRNet Reed Mask", pad=10)
    plt.colorbar(cm, ax=ax[0], fraction=0.046, pad=0.03)
    cm = ax[1].imshow(smap, cmap="magma", vmin=0, vmax=60)
    ax[1].set_title("Model Spread Uncertainty (std, g/m2)", pad=10)
    plt.colorbar(cm, ax=ax[1], fraction=0.046, pad=0.03)
    ax[2].imshow(cls, cmap="tab10", interpolation="nearest")
    ax[2].set_title("HDNRNet Full-Scene Classes (6 = Reed)", pad=10)
    for a in ax:
        a.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03, wspace=0.14)
    plt.savefig(OUT_DIR / "fig_fullmap_reed_agb.png", dpi=150)
    plt.close()

    # 2. UAV 10 m zoom
    r0, r1, c0, c1 = 470, 555, 460, 565
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    t_im = np.full(agb.shape, np.nan); t_im[rows, cols] = true
    o_im = np.full(agb.shape, np.nan); o_im[rows, cols] = oof
    for a, im, ttl in zip(ax, [t_im, o_im, o_im - t_im], ["UAV 10 m Truth", "CMCA-Net OOF Prediction", "Error (Pred - Truth)"]):
        kw = dict(cmap="YlGn", vmin=200, vmax=750) if "Error" not in ttl else dict(cmap="RdBu_r", vmin=-200, vmax=200)
        c = a.imshow(im[r0:r1, c0:c1], **kw)
        a.set_title(ttl, pad=10); a.axis("off"); plt.colorbar(c, ax=a, fraction=0.046, pad=0.03)
    fig.subplots_adjust(left=0.02, right=0.97, top=0.89, bottom=0.03, wspace=0.14)
    plt.savefig(OUT_DIR / "fig_uav_zoom.png", dpi=150)
    plt.close()

    # 3. 2D 80 m block CV scatter
    diff = oof - true
    rmse = float(np.sqrt(np.mean(diff * diff)))
    r2 = 1.0 - float(np.sum(diff * diff)) / float(np.sum((true - true.mean()) ** 2))
    fig, a = plt.subplots(figsize=(5.5, 5.5))
    a.scatter(true, oof, s=6, alpha=0.4)
    a.plot([0, 800], [0, 800], "k--")
    a.set_xlabel("UAV 10 m AGB (g/m2)"); a.set_ylabel("Predicted AGB (g/m2)")
    a.set_title(f"CMCA-Net (PG-MAE) | 2D 80 m Block CV  R2={r2:.3f}, RMSE={rmse:.1f}")
    plt.tight_layout(); plt.savefig(OUT_DIR / "fig_scatter_2d.png", dpi=150)
    plt.close()
    print(f"Exported GeoTIFFs & PNGs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
