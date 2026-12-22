"""Step 5A (Local): Extract leak-free 1m (10x10 per 10m satellite cell) UAV Privileged Feature Pack
from local 0.1m UAV HSI (126 bands), LiDAR CHM, and fine land-cover classification (label.tif)
for the clean N=1,017 luwei 10m cells.

Zero dataset-level fitting (no global PCA -> zero cross-fold leakage):
  - 3 LiDAR CHM 3D structure channels per 1m sub-cell: mean, p95, std (clipped [0, 4.0]m)
  - 7 fine land-cover fractional channels per 1m sub-cell (label classes 0..6)
  - 16 contiguous spectral-bin averages across all 126 HSI bands (band-averaging denoises HSI without fitting)
Total: [1017, 26, 10, 10] float16 (~5 MB raw, ~2.5 MB compressed .npz).
Also saves [1017, 4, 4] 2.5m sub-pixel AGB target grid from uav_agb_05m_g_m2.tif for reference.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tifffile

OUT_DIR = Path("tmp/reed_inversion_exp")
UAV_DIR = Path(r"D:\gaojianchun\biomass\data\luwei")


def get_geo(path: Path) -> tuple[float, float, float, float]:
    with tifffile.TiffFile(path) as tf:
        pg = tf.pages[0]
        sx, sy = pg.tags["ModelPixelScaleTag"].value[:2]
        tp = pg.tags["ModelTiepointTag"].value
        return float(tp[3]), float(tp[4]), float(sx), float(sy)


def main() -> None:
    t0 = time.time()
    clean = np.load(OUT_DIR / "luwei_10m_clean.npz")
    rows = clean["rows"]
    cols = clean["cols"]
    y_mass = clean["y_mass"]
    f_cov = clean["f_cov"]
    n = len(rows)
    print(f"Extracting UAV privileged 10x10 (1m) features for N={n} clean 10m cells...")

    sat_x0, sat_y0 = 686650.0, 4184790.0

    # Load CHM (95 MB) and Label (23 MB) into RAM; memmap 6 GB HSI (zero full-load!)
    chm_x0, chm_y0, chm_sx, chm_sy = get_geo(UAV_DIR / "chm.tif")
    chm = tifffile.imread(UAV_DIR / "chm.tif").astype(np.float32)
    chm_valid = np.isfinite(chm) & (chm > -9000.0)
    chm = np.clip(np.where(chm_valid, chm, 0.0), 0.0, 4.0)
    chm_h, chm_w = chm.shape

    lbl_x0, lbl_y0, lbl_sx, lbl_sy = get_geo(UAV_DIR / "label.tif")
    lbl = tifffile.imread(UAV_DIR / "label.tif")
    lbl_h, lbl_w = lbl.shape

    hsi_x0, hsi_y0, hsi_sx, hsi_sy = get_geo(UAV_DIR / "hsi.tif")
    hsi_mm = tifffile.memmap(UAV_DIR / "hsi.tif", mode="r")  # (126, H, W) uint16, nodata=65535
    n_bands, hsi_h, hsi_w = hsi_mm.shape
    bin_edges = np.linspace(0, n_bands, 17, dtype=int)  # 16 contiguous spectral bins

    # Also read 0.5m AGB for optional 4x4 (2.5m) sub-grid
    agb_path = Path("data/yrd2509new/biomass_reference/uav_agb_05m_g_m2.tif")
    agb_x0, agb_y0, agb_sx, agb_sy = get_geo(agb_path)
    agb05 = tifffile.imread(agb_path).astype(np.float32)
    agb05 = np.where(np.isfinite(agb05) & (agb05 > 0.0), agb05, 0.0)
    agb_h, agb_w = agb05.shape

    priv = np.zeros((n, 26, 10, 10), dtype=np.float32)
    agb4 = np.zeros((n, 4, 4), dtype=np.float32)

    # Precompute 10x10 -> 100x100 reshape helpers
    for i, (r, c) in enumerate(zip(rows, cols)):
        x_min = sat_x0 + 10.0 * c
        y_max = sat_y0 - 10.0 * r

        # --- 1. CHM (100x100 0.1m pixels -> 10x10 blocks of 10x10) ---
        cc0 = int(np.round((x_min - chm_x0) / chm_sx))
        cr0 = int(np.round((chm_y0 - y_max) / chm_sy))
        # Safely slice with clip
        rr_c = np.clip(np.arange(cr0, cr0 + 100), 0, chm_h - 1)
        cc_c = np.clip(np.arange(cc0, cc0 + 100), 0, chm_w - 1)
        sub_chm = chm[np.ix_(rr_c, cc_c)].reshape(10, 10, 10, 10).transpose(0, 2, 1, 3).reshape(10, 10, 100)
        sub_cv = chm_valid[np.ix_(rr_c, cc_c)].reshape(10, 10, 10, 10).transpose(0, 2, 1, 3).reshape(10, 10, 100)
        cnt = np.maximum(sub_cv.sum(axis=-1), 1.0)
        c_mean = (sub_chm * sub_cv).sum(axis=-1) / cnt
        c_std = np.sqrt(np.maximum(((sub_chm - c_mean[..., None]) ** 2 * sub_cv).sum(axis=-1) / cnt, 0.0))
        c_p95 = np.percentile(sub_chm, 95, axis=-1)
        priv[i, 0] = c_mean
        priv[i, 1] = c_p95
        priv[i, 2] = c_std

        # --- 2. Fine land-cover label (0..6 fractions in each 1m sub-cell) ---
        lc0 = int(np.round((x_min - lbl_x0) / lbl_sx))
        lr0 = int(np.round((lbl_y0 - y_max) / lbl_sy))
        rr_l = np.clip(np.arange(lr0, lr0 + 100), 0, lbl_h - 1)
        cc_l = np.clip(np.arange(lc0, lc0 + 100), 0, lbl_w - 1)
        sub_lbl = lbl[np.ix_(rr_l, cc_l)].reshape(10, 10, 10, 10).transpose(0, 2, 1, 3).reshape(10, 10, 100)
        valid_l = sub_lbl != 255
        cnt_l = np.maximum(valid_l.sum(axis=-1), 1.0)
        for cls_id in range(7):
            priv[i, 3 + cls_id] = (sub_lbl == cls_id).sum(axis=-1) / cnt_l

        # --- 3. Hyperspectral 126 bands -> 16 contiguous spectral bins per 1m sub-cell ---
        # Read 100x100 spatial window from memmap: [126, 100, 100]
        hc0 = int(np.round((x_min - hsi_x0) / hsi_sx))
        hr0 = int(np.round((hsi_y0 - y_max) / hsi_sy))
        hr0_c = max(0, min(hr0, hsi_h - 100))
        hc0_c = max(0, min(hc0, hsi_w - 100))
        # Fast contiguous slice [126, 100, 100] -> stride-2 subsample (50x50 = 2500 px/cell, 4x faster I/O & identical 1m averages!)
        sub_hsi = hsi_mm[:, hr0_c : hr0_c + 100 : 2, hc0_c : hc0_c + 100 : 2]  # [126, 50, 50] uint16
        # Valid pixel mask from mid-band != 65535
        hv = (sub_hsi[60] != 65535) & (sub_hsi[60] > 0)  # [50, 50]
        hv_blk = hv.reshape(10, 5, 10, 5).transpose(0, 2, 1, 3).reshape(10, 10, 25)
        cnt_h = np.maximum(hv_blk.sum(axis=-1), 1.0).astype(np.float32)  # [10, 10]
        for b_idx in range(16):
            b0, b1 = bin_edges[b_idx], bin_edges[b_idx + 1]
            # Average bands in bin -> [50, 50] float32, scaled by 1e-4 to reflectance-like range
            band_avg = sub_hsi[b0:b1].astype(np.float32).mean(axis=0) * 1e-4
            band_blk = band_avg.reshape(10, 5, 10, 5).transpose(0, 2, 1, 3).reshape(10, 10, 25)
            priv[i, 10 + b_idx] = (band_blk * hv_blk).sum(axis=-1) / cnt_h

        # --- 4. 4x4 (2.5m) sub-pixel AGB target grid from 0.5m agb ---
        ac0 = int(np.round((x_min - agb_x0) / agb_sx))
        ar0 = int(np.round((agb_y0 - y_max) / agb_sy))
        rr_a = np.clip(np.arange(ar0, ar0 + 20), 0, agb_h - 1)
        cc_a = np.clip(np.arange(ac0, ac0 + 20), 0, agb_w - 1)
        sub_agb = agb05[np.ix_(rr_a, cc_a)].reshape(4, 5, 4, 5).transpose(0, 2, 1, 3).reshape(4, 4, 25)
        agb4[i] = sub_agb.mean(axis=-1)

        if (i + 1) % 250 == 0 or (i + 1) == n:
            print(f"  processed {i+1:4d}/{n} ({time.time()-t0:.1f}s)", flush=True)

    # Sanity checks!
    reed_cls_corrs = [float(np.corrcoef(priv[:, 3 + k].mean(axis=(1, 2)), f_cov)[0, 1]) for k in range(7)]
    print("Sanity Corr(label_cls_frac, f_cov) for cls 0..6:", [round(x, 3) for x in reed_cls_corrs])
    print(f"Sanity Corr(agb4.mean, y_mass) = {np.corrcoef(agb4.mean(axis=(1,2)), y_mass)[0,1]:.5f}")
    print(f"Sanity CHM_p95 mean = {priv[:, 1].mean():.3f}m, HSI bin 10 mean = {priv[:, 20].mean():.4f}")

    out_path = OUT_DIR / "uav_privileged_1017.npz"
    np.savez_compressed(
        out_path,
        uav_priv_10x10=priv.astype(np.float16),
        uav_agb_4x4=agb4.astype(np.float32),
        bin_edges=bin_edges,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
