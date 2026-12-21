"""Step 2A: Build clean UAV-complete 10m luwei dataset (obs_frac >= 0.98, N=1,017),
compute CHM quantiles & Sentinel-2 PSF-weighted AGB, extract leak-free unlabeled
YRD2509NEW pretraining patches (strictly outside UAV footprint + 50m margin),
and benchmark ML baselines under BOTH EW_5strips and 2D_80m_blocks Spatial Block CV
(30m buffer).

All outputs go strictly under tmp/reed_inversion_exp/.
Read-only with respect to data/, models/, baselines/, configs/, runs/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

OUT_DIR = Path("tmp/reed_inversion_exp")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def add_physical_indices(arr_hwc: np.ndarray) -> np.ndarray:
    """Append 7 standard optical/SAR physical indices to 14-ch YRD2509NEW cube -> 21 channels."""
    eps = 1e-8
    b3 = arr_hwc[..., 1]
    b4 = arr_hwc[..., 2]
    b5 = arr_hwc[..., 3]
    b8 = arr_hwc[..., 6]
    b8a = arr_hwc[..., 7]
    b11 = arr_hwc[..., 8]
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
    rr = rows[:, None, None] + dr
    cc = cols[:, None, None] + dc
    # Result [N, P, P, C] -> [N, C, P, P]
    sub = padded[rr, cc, :]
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
    """Assign 2D (80m x 80m) spatial blocks to 5 folds in a balanced deterministic checkerboard-like greedy order."""
    br = (rows - rows.min()) // block_px
    bc = (cols - cols.min()) // block_px
    b_ids = br * 100 + bc
    uniq, counts = np.unique(b_ids, return_counts=True)
    # Sort blocks by spatial order first? Greedy largest-first guarantees balanced fold sizes while keeping blocks intact.
    order = np.argsort(-counts, kind="mergesort")
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    block_to_fold = {}
    for idx in order:
        bid = int(uniq[idx])
        k = int(np.argmin(fold_sizes))
        block_to_fold[bid] = k
        fold_sizes[k] += int(counts[idx])
    return np.array([block_to_fold[int(b)] for b in b_ids], dtype=np.int32)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "bias": bias, "r": r}


def run_spatial_cv(
    X: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    folds: np.ndarray,
    model_fn,
    buffer_px: int = 3,
    y_eval_target: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """5-fold Spatial Block CV with explicit Chebyshev buffer (default 30m = 3 px)."""
    n = len(y)
    oof = np.full(n, np.nan, dtype=np.float64)
    for k in range(5):
        te = folds == k
        te_r, te_c = rows[te], cols[te]
        dist_r = np.abs(rows[:, None] - te_r[None, :])
        dist_c = np.abs(cols[:, None] - te_c[None, :])
        near_test = (np.maximum(dist_r, dist_c) <= buffer_px).any(axis=1)
        tr = (~te) & (~near_test)
        model = model_fn()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
    target = y if y_eval_target is None else y_eval_target
    return oof, eval_metrics(target, oof)


def compute_uav_cell_stats(rows: np.ndarray, cols: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-10m-cell UAV observation fraction, CHM quantiles, and Gaussian PSF AGB."""
    print("Reading chm.tif (0.1m) and uav_agb_05m_g_m2.tif (0.5m)...")
    # Satellite 10m grid: origin (686650.0, 4184790.0), scale (10.0, -10.0)
    sat_x0, sat_y0 = 686650.0, 4184790.0

    with tifffile.TiffFile("D:/gaojianchun/biomass/data/luwei/chm.tif") as tf:
        p = tf.pages[0]
        chm_sx, chm_sy = p.tags["ModelPixelScaleTag"].value[:2]
        tp = p.tags["ModelTiepointTag"].value
        chm_x0, chm_y0 = tp[3], tp[4]
        chm = p.asarray().astype(np.float32)

    chm_h, chm_w = chm.shape
    chm_valid = np.isfinite(chm) & (chm > -9000.0)
    # Clip extreme LiDAR outliers (>4.0m) for physical reed canopy height statistics
    n_outliers = int((chm_valid & (chm > 4.0)).sum())
    print(f"  chm.tif valid={int(chm_valid.sum()):,}, height > 4.0m outliers={n_outliers:,}")
    chm_clean = np.clip(chm, 0.0, 4.0)

    n = len(rows)
    obs_frac = np.zeros(n, dtype=np.float32)
    chm_mean = np.zeros(n, dtype=np.float32)
    chm_p90 = np.zeros(n, dtype=np.float32)
    chm_p95 = np.zeros(n, dtype=np.float32)
    chm_p98 = np.zeros(n, dtype=np.float32)

    for i, (r, c) in enumerate(zip(rows, cols)):
        x_min = sat_x0 + 10.0 * c
        x_max = x_min + 10.0
        y_max = sat_y0 - 10.0 * r
        y_min = y_max - 10.0

        c0 = max(0, int(np.floor((x_min - chm_x0) / chm_sx)))
        c1 = min(chm_w, int(np.ceil((x_max - chm_x0) / chm_sx)))
        r0 = max(0, int(np.floor((chm_y0 - y_max) / chm_sy)))
        r1 = min(chm_h, int(np.ceil((chm_y0 - y_min) / chm_sy)))

        if c1 <= c0 or r1 <= r0:
            continue
        vm = chm_valid[r0:r1, c0:c1]
        # Exact expected 0.1m pixels in 10m x 10m cell = 10000
        obs_frac[i] = float(vm.sum()) / 10000.0
        if vm.any():
            vals = chm_clean[r0:r1, c0:c1][vm]
            chm_mean[i] = float(vals.mean())
            q90, q95, q98 = np.percentile(vals, [90, 95, 98])
            chm_p90[i], chm_p95[i], chm_p98[i] = float(q90), float(q95), float(q98)

    # Now compute 0.5m Boxcar & Sentinel-2 PSF-weighted AGB (sigma=5.0m & sigma=6.0m over ±10m window)
    with tifffile.TiffFile("data/yrd2509new/biomass_reference/uav_agb_05m_g_m2.tif") as tf:
        p = tf.pages[0]
        a_sx, a_sy = p.tags["ModelPixelScaleTag"].value[:2]
        tp = p.tags["ModelTiepointTag"].value
        a_x0, a_y0 = tp[3], tp[4]
        agb05 = p.asarray().astype(np.float32)

    ah, aw = agb05.shape
    # Map 0.1m chm_valid down onto 0.5m agb05 grid to know which 0.5m pixels were observed by UAV!
    # Pixel centers of agb05:
    ax = a_x0 + (np.arange(aw) + 0.5) * a_sx
    ay = a_y0 - (np.arange(ah) + 0.5) * a_sy
    chm_c_idx = np.clip(np.floor((ax - chm_x0) / chm_sx).astype(np.int32), 0, chm_w - 1)
    chm_r_idx = np.clip(np.floor((chm_y0 - ay) / chm_sy).astype(np.int32), 0, chm_h - 1)
    obs05 = chm_valid[np.ix_(chm_r_idx, chm_c_idx)]
    # Any pixel with valid agb05 (>0) is definitely observed reed; observed non-reed pixels have AGB = 0.0
    reed05 = np.isfinite(agb05) & (agb05 > 0.0)
    obs05 = obs05 | reed05
    agb05_full = np.where(reed05, agb05, 0.0).astype(np.float32)

    y_box05 = np.zeros(n, dtype=np.float32)
    y_psf5 = np.zeros(n, dtype=np.float32)
    y_psf6 = np.zeros(n, dtype=np.float32)
    psf5_obs_frac = np.zeros(n, dtype=np.float32)

    for i, (r, c) in enumerate(zip(rows, cols)):
        xc = sat_x0 + 10.0 * (c + 0.5)
        yc = sat_y0 - 10.0 * (r + 0.5)

        # Boxcar 10m (±5m)
        bc0 = max(0, int(np.searchsorted(ax, xc - 5.0)))
        bc1 = min(aw, int(np.searchsorted(ax, xc + 5.0)))
        br0 = max(0, int(np.searchsorted(-ay, -(yc + 5.0))))
        br1 = min(ah, int(np.searchsorted(-ay, -(yc - 5.0))))
        if bc1 > bc0 and br1 > br0:
            sub_obs = obs05[br0:br1, bc0:bc1]
            if sub_obs.any():
                y_box05[i] = float(agb05_full[br0:br1, bc0:bc1][sub_obs].mean())

        # Gaussian PSF over ±10m window (truncated at 2*sigma = 10m so 30m CV buffer has ZERO PSF overlap!)
        pc0 = max(0, int(np.searchsorted(ax, xc - 10.0)))
        pc1 = min(aw, int(np.searchsorted(ax, xc + 10.0)))
        pr0 = max(0, int(np.searchsorted(-ay, -(yc + 10.0))))
        pr1 = min(ah, int(np.searchsorted(-ay, -(yc - 10.0))))
        if pc1 > pc0 and pr1 > pr0:
            dx = ax[pc0:pc1][None, :] - xc
            dy = ay[pr0:pr1][:, None] - yc
            d2 = dx * dx + dy * dy
            w5 = np.exp(-0.5 * d2 / (5.0 * 5.0))
            w6 = np.exp(-0.5 * d2 / (6.0 * 6.0))
            sub_obs = obs05[pr0:pr1, pc0:pc1].astype(np.float32)
            sub_agb = agb05_full[pr0:pr1, pc0:pc1]

            w5_tot = float(w5.sum())
            w5_obs = float((w5 * sub_obs).sum())
            psf5_obs_frac[i] = w5_obs / max(w5_tot, 1e-8)
            if w5_obs > 1e-6:
                y_psf5[i] = float((w5 * sub_obs * sub_agb).sum()) / w5_obs
            w6_obs = float((w6 * sub_obs).sum())
            if w6_obs > 1e-6:
                y_psf6[i] = float((w6 * sub_obs * sub_agb).sum()) / w6_obs

    return {
        "obs_frac": obs_frac,
        "chm_mean": chm_mean,
        "chm_p90": chm_p90,
        "chm_p95": chm_p95,
        "chm_p98": chm_p98,
        "y_box05": y_box05,
        "y_psf5": y_psf5,
        "y_psf6": y_psf6,
        "psf5_obs_frac": psf5_obs_frac,
    }


def main() -> None:
    t0 = time.time()
    print("=== Step 2A: Building Clean Dataset + Unlabeled YRD Pool + ML Baselines ===")
    raw_cube = sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32)
    cube21 = add_physical_indices(raw_cube)
    lbl = sio.loadmat("data/yrd2509new/label.mat")["label"].astype(np.int32)
    ref = tifffile.imread("data/yrd2509new/biomass_reference/uav_agb_reference_10m.tif")
    b1, b2 = ref[..., 0].astype(np.float32), ref[..., 1].astype(np.float32)

    all_mask = (b1 > 0) & (b2 > 0)
    rows_all, cols_all = np.where(all_mask)
    y_cond_all = b1[all_mask]
    f_cov_all = b2[all_mask]
    y_mass_all = y_cond_all * f_cov_all

    uav_stats = compute_uav_cell_stats(rows_all, cols_all)
    obs_all = uav_stats["obs_frac"]
    clean_sel = obs_all >= 0.98
    print(f"Total UAV cells: {len(rows_all)} -> Clean (obs>=0.98): {int(clean_sel.sum())} (removed {int((~clean_sel).sum())} swath-truncated cells)")

    rows = rows_all[clean_sel]
    cols = cols_all[clean_sel]
    y_cond = y_cond_all[clean_sel]
    f_cov = f_cov_all[clean_sel]
    y_mass = y_mass_all[clean_sel]
    obs_frac = obs_all[clean_sel]
    chm_mean = uav_stats["chm_mean"][clean_sel]
    chm_p90 = uav_stats["chm_p90"][clean_sel]
    chm_p95 = uav_stats["chm_p95"][clean_sel]
    chm_p98 = uav_stats["chm_p98"][clean_sel]
    y_box05 = uav_stats["y_box05"][clean_sel]
    y_psf5 = uav_stats["y_psf5"][clean_sel]
    y_psf6 = uav_stats["y_psf6"][clean_sel]
    psf5_obs_frac = uav_stats["psf5_obs_frac"][clean_sel]

    print(f"Verification Corr(y_mass, y_box05) = {np.corrcoef(y_mass, y_box05)[0,1]:.5f}, MAE = {np.abs(y_mass - y_box05).mean():.2f} g/m2")
    print(f"Clean y_mass: mean={y_mass.mean():.1f}, std={y_mass.std():.1f}, min={y_mass.min():.1f}, max={y_mass.max():.1f}")
    print(f"Clean chm_p95: mean={chm_p95.mean():.3f}m, std={chm_p95.std():.3f}m; Corr(log(f*chm_p95+1e-3), log(y_mass))={np.corrcoef(np.log(f_cov*chm_p95 + 1e-3), np.log(y_mass + 1.0))[0,1]:.4f}")

    # Two strict spatial CV partitions on the clean 1,017 cells
    folds_ew5 = make_ew5_folds(cols, n_folds=5)
    folds_2d80 = make_2d_block_folds(rows, cols, block_px=8, n_folds=5)
    for tag, fl in [("EW_5strips", folds_ew5), ("2D_80m_blocks", folds_2d80)]:
        counts = [int((fl == k).sum()) for k in range(5)]
        means = [round(float(y_mass[fl == k].mean()), 1) for k in range(5)]
        print(f"  Split {tag:14s}: fold sizes={counts}, y_mass means={means}")

    patches5 = extract_patches_fast(cube21, rows, cols, patch_size=5)
    x_center = patches5[:, :, 2, 2]
    x_3x3_mean = patches5[:, :, 1:4, 1:4].mean(axis=(2, 3))
    x_3x3_std = patches5[:, :, 1:4, 1:4].std(axis=(2, 3))

    # Ground plots (37 plots)
    plots_df = pd.read_csv("data/yrd2509new/biomass_reference/ground_plots_20250925.csv")
    pr_uav = plots_df["uav_label_sat_row"].to_numpy(dtype=np.int32)
    pc_uav = plots_df["uav_label_sat_col"].to_numpy(dtype=np.int32)
    y_field = plots_df["field_agb_g_m2"].to_numpy(dtype=np.float32)
    plot_is_east = plots_df["station_id"].str.contains("东").to_numpy()
    plot_patches5 = extract_patches_fast(cube21, pr_uav, pc_uav, patch_size=5)
    plot_x_center = plot_patches5[:, :, 2, 2]
    plot_uav_ycond = b1[pr_uav, pc_uav]
    plot_uav_fcov = b2[pr_uav, pc_uav]
    plot_uav_ymass = plot_uav_ycond * plot_uav_fcov
    # Map each plot to its clean cell index (-1 if not in clean set)
    cell_lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
    plot_clean_idx = np.array([cell_lookup.get((int(r), int(c)), -1) for r, c in zip(pr_uav, pc_uav)], dtype=np.int32)
    print(f"Ground plots mapped into clean N=1,017 set: {(plot_clean_idx >= 0).sum()}/37")

    # ---------------- Leak-Free Unlabeled YRD Pretraining Pool ----------------
    # STRICTLY EXCLUDE entire UAV bounding box + 50m (5px) margin so SSL NEVER sees any UAV pixel!
    H, W, _ = cube21.shape
    r_grid, c_grid = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    uav_excl = (
        (r_grid >= int(rows_all.min()) - 5)
        & (r_grid <= int(rows_all.max()) + 5)
        & (c_grid >= int(cols_all.min()) - 5)
        & (c_grid <= int(cols_all.max()) + 5)
    )
    # Exclude 2px image border to avoid reflection padding artifacts in SSL
    in_bounds = (r_grid >= 2) & (r_grid < H - 2) & (c_grid >= 2) & (c_grid < W - 2)
    ndvi_map = cube21[..., 14]
    mndwi_map = cube21[..., 17]
    # Broad coastal marsh / wetland vegetation + sparse boundary manifold (zero labels used!)
    veg_mask = (~uav_excl) & in_bounds & (ndvi_map > 0.08) & (mndwi_map < 0.25)
    veg_r, veg_c = np.where(veg_mask)
    print(f"Leak-free unlabeled YRD marsh/veg pixels (outside UAV+50m box): {len(veg_r):,}")

    rng = np.random.default_rng(2026)
    n_ssl = min(120_000, len(veg_r))
    sel_ssl = rng.choice(len(veg_r), size=n_ssl, replace=False)
    ssl_r, ssl_c = veg_r[sel_ssl], veg_c[sel_ssl]
    ssl_patches5 = extract_patches_fast(cube21, ssl_r, ssl_c, patch_size=5)  # [120000, 21, 5, 5]

    # Compute leak-free global channel normalization statistics strictly on the outside-UAV unlabeled pool!
    # Clip extreme 0.1%-99.9% per channel first so rare SAR spikes don't skew std
    ssl_flat = ssl_patches5[:, :, 2, 2]  # [n_ssl, 21]
    ch_lo = np.percentile(ssl_flat, 0.1, axis=0).astype(np.float32)
    ch_hi = np.percentile(ssl_flat, 99.9, axis=0).astype(np.float32)
    ssl_clipped = np.clip(ssl_flat, ch_lo[None, :], ch_hi[None, :])
    ssl_mean = ssl_clipped.mean(axis=0).astype(np.float32)
    ssl_std = np.maximum(ssl_clipped.std(axis=0), 1e-6).astype(np.float32)

    # Also extract 11,566 labeled YRD2509NEW reed pixels (label == 6, outside UAV box) for OOD sanity check!
    reed_ood_mask = (lbl == 6) & (~uav_excl) & in_bounds
    ood_r, ood_c = np.where(reed_ood_mask)
    ood_patches5 = extract_patches_fast(cube21, ood_r, ood_c, patch_size=5)
    print(f"Extracted {n_ssl:,} SSL patches (float16) and {len(ood_r):,} outside-UAV labeled reed OOD patches.")

    np.save(OUT_DIR / "unlabeled_yrd_patches5_fp16.npy", ssl_patches5.astype(np.float16))
    np.savez_compressed(
        OUT_DIR / "luwei_10m_clean.npz",
        rows=rows,
        cols=cols,
        obs_frac=obs_frac,
        folds_ew5=folds_ew5,
        folds_2d80=folds_2d80,
        patches5=patches5,
        x_center=x_center,
        y_cond=y_cond,
        f_cov=f_cov,
        y_mass=y_mass,
        chm_mean=chm_mean,
        chm_p90=chm_p90,
        chm_p95=chm_p95,
        chm_p98=chm_p98,
        y_box05=y_box05,
        y_psf5=y_psf5,
        y_psf6=y_psf6,
        psf5_obs_frac=psf5_obs_frac,
        plot_rows=pr_uav,
        plot_cols=pc_uav,
        y_field=y_field,
        plot_is_east=plot_is_east,
        plot_patches5=plot_patches5,
        plot_x_center=plot_x_center,
        plot_uav_ymass=plot_uav_ymass,
        plot_uav_ycond=plot_uav_ycond,
        plot_uav_fcov=plot_uav_fcov,
        plot_clean_idx=plot_clean_idx,
        ssl_ch_lo=ch_lo,
        ssl_ch_hi=ch_hi,
        ssl_mean=ssl_mean,
        ssl_std=ssl_std,
        ood_reed_patches5=ood_patches5.astype(np.float16),
    )
    print(f"Saved clean benchmark pack to {OUT_DIR / 'luwei_10m_clean.npz'}")

    # ---------------- Clean ML Baselines on BOTH Spatial Splits ----------------
    models = {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "SVR": lambda: make_pipeline(StandardScaler(), SVR(C=100.0, gamma="scale", epsilon=5.0)),
        "GPR": lambda: make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(noise_level=1.0),
                normalize_y=True,
                random_state=42,
            ),
        ),
        "RF": lambda: make_pipeline(
            RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
        ),
        "ExtraTrees": lambda: make_pipeline(
            ExtraTreesRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
        ),
        "GBR": lambda: make_pipeline(
            GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
        ),
    }

    x_3x3_feat = np.concatenate([x_center, x_3x3_mean, x_3x3_std], axis=1)
    msi_idx = list(range(0, 10)) + [14, 15, 16, 17]
    sar_idx = [10, 11, 12, 13, 18, 19, 20]

    results: dict[str, dict] = {"EW_5strips": {}, "2D_80m_blocks": {}, "psf_comparison": {}, "modality_2d80": {}}
    oof_save: dict[str, np.ndarray] = {}

    for split_name, fl in [("EW_5strips", folds_ew5), ("2D_80m_blocks", folds_2d80)]:
        print(f"\n=== Clean N=1,017 ML Baselines | {split_name} (30m buffer) ===")
        for name, fn in models.items():
            oof, m = run_spatial_cv(x_center, y_mass, rows, cols, fl, fn, buffer_px=3)
            results[split_name][name] = m
            oof_save[f"{split_name}__{name}"] = oof
            print(f"  {name:14s}: R2={m['r2']:+.4f}  RMSE={m['rmse']:6.2f}  MAE={m['mae']:6.2f}  Bias={m['bias']:+6.2f}  r={m['r']:+.4f}")
        for name in ["ExtraTrees", "GBR", "RF"]:
            oof, m = run_spatial_cv(x_3x3_feat, y_mass, rows, cols, fl, models[name], buffer_px=3)
            results[split_name][f"{name}_3x3"] = m
            oof_save[f"{split_name}__{name}_3x3"] = oof
            print(f"  {name + '_3x3':14s}: R2={m['r2']:+.4f}  RMSE={m['rmse']:6.2f}  MAE={m['mae']:6.2f}  Bias={m['bias']:+6.2f}  r={m['r']:+.4f}")

    # Modality check on clean 2D_80m_blocks (MSI-only vs SAR-only vs MSI+SAR)
    print("\n=== Clean Modality Check (2D_80m_blocks, 30m buffer) ===")
    for feat_name, Xf in [
        ("MSI_only_14", x_center[:, msi_idx]),
        ("SAR_only_7", x_center[:, sar_idx]),
        ("MSI_SAR_21", x_center),
    ]:
        for name in ["ExtraTrees", "GBR", "Ridge"]:
            _, m = run_spatial_cv(Xf, y_mass, rows, cols, folds_2d80, models[name], buffer_px=3)
            results["modality_2d80"][f"{name}__{feat_name}"] = m
            print(f"  {name:10s} | {feat_name:12s}: R2={m['r2']:+.4f}  RMSE={m['rmse']:6.2f}  r={m['r']:+.4f}")

    # Fair PSF vs Boxcar Upscaling Check (evaluated on BOTH y_mass boxcar and y_psf5, restricted to cells with psf5_obs_frac >= 0.90)
    psf_ok = psf5_obs_frac >= 0.90
    print(f"\n=== PSF (sigma=5m) vs Boxcar Upscaling Check (psf_obs>=0.90: N={int(psf_ok.sum())}) ===")
    print(f"  Corr(NDVI, y_mass_boxcar) = {np.corrcoef(x_center[psf_ok, 14], y_mass[psf_ok])[0,1]:.4f}")
    print(f"  Corr(NDVI, y_psf5)        = {np.corrcoef(x_center[psf_ok, 14], y_psf5[psf_ok])[0,1]:.4f}")
    print(f"  Corr(NDVI, y_psf6)        = {np.corrcoef(x_center[psf_ok, 14], y_psf6[psf_ok])[0,1]:.4f}")
    for split_name, fl in [("EW_5strips", folds_ew5), ("2D_80m_blocks", folds_2d80)]:
        for mname in ["ExtraTrees", "GBR", "Ridge"]:
            # 1) Train on Boxcar, eval on Boxcar
            oof_bb, m_bb = run_spatial_cv(x_center[psf_ok], y_mass[psf_ok], rows[psf_ok], cols[psf_ok], fl[psf_ok], models[mname], buffer_px=3)
            # 2) Train on PSF5, eval on Boxcar (true 10m cell biomass!)
            oof_pb, m_pb = run_spatial_cv(x_center[psf_ok], y_psf5[psf_ok], rows[psf_ok], cols[psf_ok], fl[psf_ok], models[mname], buffer_px=3, y_eval_target=y_mass[psf_ok])
            # 3) Train on PSF5, eval on PSF5 (PSF-matched target)
            m_pp = eval_metrics(y_psf5[psf_ok], oof_pb)
            results["psf_comparison"][f"{split_name}__{mname}"] = {
                "train_box_eval_box": m_bb,
                "train_psf5_eval_box": m_pb,
                "train_psf5_eval_psf5": m_pp,
            }
            print(
                f"  {split_name:13s} | {mname:10s} | Box->Box R2={m_bb['r2']:+.4f} (RMSE {m_bb['rmse']:5.1f}) | "
                f"PSF5->Box R2={m_pb['r2']:+.4f} (RMSE {m_pb['rmse']:5.1f}) | PSF5->PSF5 R2={m_pp['r2']:+.4f} (RMSE {m_pp['rmse']:5.1f})"
            )

    # Random CV leakage check on clean N=1,017
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_rand = np.zeros_like(y_mass, dtype=np.float64)
    for tr, te in kf.split(x_center):
        m_et = models["ExtraTrees"]()
        m_et.fit(x_center[tr], y_mass[tr])
        oof_rand[te] = m_et.predict(x_center[te])
    results["ExtraTrees_RandomCV_LEAKY"] = eval_metrics(y_mass, oof_rand)
    print(f"\n  ExtraTrees (Random 5-fold CV, LEAKY): R2={results['ExtraTrees_RandomCV_LEAKY']['r2']:+.4f}, RMSE={results['ExtraTrees_RandomCV_LEAKY']['rmse']:.2f}")

    np.savez_compressed(OUT_DIR / "step2_ml_clean_oof.npz", **oof_save)
    with open(OUT_DIR / "step2_ml_clean.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDone in {time.time() - t0:.1f}s -> {OUT_DIR / 'step2_ml_clean.json'}")


if __name__ == "__main__":
    main()
