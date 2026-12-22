"""Prepare clean 10 m luwei cross-scale dataset (`obs_frac >= 0.98`, N=1,017) with
strict Spatial Block CV splits (`2D_80m_blocks` primary + `EW_5strips` cross-region stress test,
30 m Chebyshev buffer).

Read-only with respect to data/, models/, baselines/, configs/, runs/.
Outputs -> tmp/reed_inversion_exp/luwei_10m_clean.npz
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import tifffile

OUT_DIR = Path("tmp/reed_inversion_exp")
OUT_DIR.mkdir(parents=True, exist_ok=True)
UAV_BOX_MARGIN = (494 - 5, 530 + 5, 484 - 5, 540 + 5)  # UAV footprint + 50 m exclusion margin


def add_physical_indices(arr_hwc: np.ndarray) -> np.ndarray:
    """Append 7 core optical/SAR physical indices to the 14-ch YRD2509NEW cube -> 21 channels.

    Raw 14-ch order:
      0..9 : Sentinel-2 B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
      10..13: Sentinel-1 VH_lin, VV_lin, VV-VH, VV/VH
    Appended 7 indices (14..20):
      14:NDVI, 15:NDRE, 16:NDMI, 17:MNDWI, 18:VH_dB, 19:VH_dB-VV_dB, 20:RVI_SAR
    """
    eps = 1e-8
    b3, b4, b5 = arr_hwc[..., 1], arr_hwc[..., 2], arr_hwc[..., 3]
    b8, b8a, b11 = arr_hwc[..., 6], arr_hwc[..., 7], arr_hwc[..., 8]
    vh = np.clip(arr_hwc[..., 10], eps, None)
    vv = np.clip(arr_hwc[..., 11], eps, None)

    ndvi = (b8 - b4) / (b8 + b4 + eps)
    ndre = (b8 - b5) / (b8 + b5 + eps)
    ndmi = (b8a - b11) / (b8a + b11 + eps)
    mndwi = (b3 - b11) / (b3 + b11 + eps)
    vh_db = 10.0 * np.log10(vh)
    vv_db = 10.0 * np.log10(vv)
    vh_vv_db = vh_db - vv_db
    rvi_sar = 4.0 * vh / (vv + vh + eps)

    extra = np.stack([ndvi, ndre, ndmi, mndwi, vh_db, vh_vv_db, rvi_sar], axis=-1)
    return np.concatenate([arr_hwc, extra], axis=-1).astype(np.float32)


def extract_patches_fast(cube_hwc: np.ndarray, rows: np.ndarray, cols: np.ndarray, patch_size: int = 5) -> np.ndarray:
    """Vectorized extraction of [N, C, P, P] patches centered at (rows, cols)."""
    pad = patch_size // 2
    padded = np.pad(cube_hwc, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    dr = np.arange(patch_size)[None, :, None]
    dc = np.arange(patch_size)[None, None, :]
    sub = padded[rows[:, None, None] + dr, cols[:, None, None] + dc, :]
    return np.transpose(sub, (0, 3, 1, 2)).astype(np.float32)


def make_ew5_folds(cols: np.ndarray, n_folds: int = 5) -> np.ndarray:
    edges = np.quantile(cols, np.linspace(0.0, 1.0, n_folds + 1))
    folds = np.zeros(len(cols), dtype=np.int32)
    for k in range(n_folds):
        lo, hi = edges[k], edges[k + 1]
        m = (cols >= lo) & (cols < hi) if k < n_folds - 1 else (cols >= lo) & (cols <= hi)
        folds[m] = k
    return folds


def make_2d_block_folds(rows: np.ndarray, cols: np.ndarray, block_px: int = 8, n_folds: int = 5) -> np.ndarray:
    """Assign 2D (80 m x 80 m) spatial blocks to 5 balanced deterministic folds."""
    br = (rows - rows.min()) // block_px
    bc = (cols - cols.min()) // block_px
    b_ids = br * 100 + bc
    uniq, counts = np.unique(b_ids, return_counts=True)
    order = np.argsort(-counts, kind="mergesort")
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    block_to_fold = {}
    for idx in order:
        bid = int(uniq[idx])
        k = int(np.argmin(fold_sizes))
        block_to_fold[bid] = k
        fold_sizes[k] += int(counts[idx])
    return np.array([block_to_fold[int(b)] for b in b_ids], dtype=np.int32)


def make_buffer_masks(rows: np.ndarray, cols: np.ndarray, folds: np.ndarray, buffer_px: int = 3):
    """5-fold Spatial Block CV masks with explicit Chebyshev buffer (default 30 m = 3 px)."""
    splits = []
    for k in range(5):
        te = folds == k
        te_r, te_c = rows[te], cols[te]
        dist_r = np.abs(rows[:, None] - te_r[None, :])
        dist_c = np.abs(cols[:, None] - te_c[None, :])
        near = (np.maximum(dist_r, dist_c) <= buffer_px).any(axis=1)
        tr = (~te) & (~near)
        splits.append((tr, te))
    return splits


def compute_obs_frac(rows: np.ndarray, cols: np.ndarray, chm_path: str) -> np.ndarray:
    """Compute UAV swath observation completeness per 10 m satellite cell from 0.1 m chm.tif."""
    sat_x0, sat_y0 = 686650.0, 4184790.0
    with tifffile.TiffFile(chm_path) as tf:
        pg = tf.pages[0]
        chm_sx, chm_sy = pg.tags["ModelPixelScaleTag"].value[:2]
        tp = pg.tags["ModelTiepointTag"].value
        chm_x0, chm_y0 = tp[3], tp[4]
        chm = pg.asarray().astype(np.float32)

    chm_h, chm_w = chm.shape
    chm_valid = np.isfinite(chm) & (chm > -9000.0)
    obs_frac = np.zeros(len(rows), dtype=np.float32)
    for i, (r, c) in enumerate(zip(rows, cols)):
        x_min, x_max = sat_x0 + 10.0 * c, sat_x0 + 10.0 * (c + 1)
        y_max, y_min = sat_y0 - 10.0 * r, sat_y0 - 10.0 * (r + 1)
        c0 = max(0, int(np.floor((x_min - chm_x0) / chm_sx)))
        c1 = min(chm_w, int(np.ceil((x_max - chm_x0) / chm_sx)))
        r0 = max(0, int(np.floor((chm_y0 - y_max) / chm_sy)))
        r1 = min(chm_h, int(np.ceil((chm_y0 - y_min) / chm_sy)))
        if c1 > c0 and r1 > r0:
            obs_frac[i] = float(chm_valid[r0:r1, c0:c1].sum()) / 10000.0
    return obs_frac


def main() -> None:
    t0 = time.time()
    raw_cube = sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32)
    cube21 = add_physical_indices(raw_cube)
    ref = tifffile.imread("data/yrd2509new/biomass_reference/uav_agb_reference_10m.tif")
    b1, b2 = ref[..., 0].astype(np.float32), ref[..., 1].astype(np.float32)

    all_mask = (b1 > 0) & (b2 > 0)
    rows_all, cols_all = np.where(all_mask)
    y_mass_all = b1[all_mask] * b2[all_mask]

    obs_all = compute_obs_frac(rows_all, cols_all, r"D:\gaojianchun\biomass\data\luwei\chm.tif")
    sel = obs_all >= 0.98
    rows, cols = rows_all[sel], cols_all[sel]
    y_mass = y_mass_all[sel].astype(np.float32)
    f_cov = b2[all_mask][sel].astype(np.float32)
    y_cond = b1[all_mask][sel].astype(np.float32)

    folds_2d80 = make_2d_block_folds(rows, cols, block_px=8, n_folds=5)
    folds_ew5 = make_ew5_folds(cols, n_folds=5)
    patches5 = extract_patches_fast(cube21, rows, cols, patch_size=5)
    x_center = patches5[:, :, 2, 2]

    # Leak-free channel scaling computed strictly on outside-UAV marsh/veg pixels (zero labels!)
    H, W, _ = cube21.shape
    rg, cg = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    excl = (rg >= UAV_BOX_MARGIN[0]) & (rg <= UAV_BOX_MARGIN[1]) & (cg >= UAV_BOX_MARGIN[2]) & (cg <= UAV_BOX_MARGIN[3])
    inb = (rg >= 2) & (rg < H - 2) & (cg >= 2) & (cg < W - 2)
    veg_mask = (~excl) & inb & (cube21[..., 14] > 0.08) & (cube21[..., 17] < 0.25)
    veg_flat = cube21[veg_mask]
    ch_lo = np.percentile(veg_flat, 0.1, axis=0).astype(np.float32)
    ch_hi = np.percentile(veg_flat, 99.9, axis=0).astype(np.float32)
    veg_clip = np.clip(veg_flat, ch_lo[None, :], ch_hi[None, :])
    ssl_mean = veg_clip.mean(axis=0).astype(np.float32)
    ssl_std = np.maximum(veg_clip.std(axis=0), 1e-6).astype(np.float32)

    np.savez_compressed(
        OUT_DIR / "luwei_10m_clean.npz",
        rows=rows, cols=cols, obs_frac=obs_all[sel],
        folds_2d80=folds_2d80, folds_ew5=folds_ew5,
        patches5=patches5, x_center=x_center,
        y_mass=y_mass, y_cond=y_cond, f_cov=f_cov,
        ssl_ch_lo=ch_lo, ssl_ch_hi=ch_hi, ssl_mean=ssl_mean, ssl_std=ssl_std,
    )
    print(f"Saved clean dataset N={len(rows)} (from {len(rows_all)}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
