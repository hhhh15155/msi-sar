"""Step 6: Literature-Standard Traditional ML & 1D-CNN Fair Baseline Suite on Clean N=1,017.

Evaluates BOTH 2D_80m_blocks and EW_5strips (30 m buffer, exact same folds & true Boxcar y_mass) across:
  Feature Set A (`Base21`):
    14 raw channels + 7 core physical indices (same 21 channels used by our DL model)
  Feature Set B (`LitEng_Full`):
    Literature-standard feature engineering (following Zheng 2026 / Gao 2026 / Tola 2026):
      - 14 raw bands (S2 10 bands + S1 4 bands)
      - 18 standard optical/water/SAR indices (NDVI, EVI, SAVI, OSAVI, MSAVI, GNDVI,
        NDRE1, NDRE2, NDRE3, CIre, RVI_opt, DVI, NDMI, MNDWI, NDWI, VH_dB, VV_dB, VH-VV_dB, RVI_SAR)
      - 24 GLCM 3x3 texture metrics (8 standard Haralick features: ASM, Contrast, Dissimilarity,
        Homogeneity, Correlation, Mean, Variance, Entropy — computed on 3 key layers:
        Optical NDVI, Optical NIR B8, and SAR VH_dB, averaged over 4 angles 0/45/90/135 deg)
      Total: 56 literature-standard tabular features!
  Feature Set C (`LitEng_FS`, strict leak-free fold-internal feature selection):
    Inside EACH training fold `tr` ONLY:
      1) Collinearity pruning (|r| > 0.95 -> keep the one higher-correlated with y_mass on `tr`)
      2) RandomForest importance top-K (K=20) fitted strictly on `tr`!

Models evaluated:
  - PLSR (with inner-CV n_components selection strictly on `tr`!)
  - Ridge, SVR, GPR, RF, ExtraTrees, GBR, HistGBR (plus XGBoost / LightGBM if installed)
  - 1D-CNN (Tola 2026 style, 5 seeds [202201..202205] on GPU)

Run on server110:
  CUDA_VISIBLE_DEVICES=0 /home/fangyan/.conda/envs/gjc/bin/python -u -s experiments/reed_inversion/step6_literature_ml_suite.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except Exception:
    HAS_LGB = False

sys.path.insert(0, "experiments/reed_inversion")
from step2_dl_clean_and_ssl import DEVICE, SEEDS, make_buffer_masks, set_seed  # noqa: E402

OUT = Path("tmp/reed_inversion_exp")


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "bias": bias, "r": r}


def compute_glcm_3x3(img2d: np.ndarray, rows: np.ndarray, cols: np.ndarray, levels: int = 16) -> np.ndarray:
    """Compute 8 standard Haralick GLCM features over 3x3 windows averaged across 0/45/90/135 deg.

    Quantization percentiles are taken across the full 1024x1024 scene (unsupervised, zero label leakage).
    Returns [N, 8]: ASM, Contrast, Dissimilarity, Homogeneity, Correlation, Mean, Variance, Entropy.
    """
    lo, hi = np.percentile(img2d, [1.0, 99.0])
    q = np.clip((img2d - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    q = np.minimum((q * levels).astype(np.int32), levels - 1)
    q_pad = np.pad(q, ((1, 1), (1, 1)), mode="reflect")

    ii, jj = np.meshgrid(np.arange(levels, dtype=np.float64), np.arange(levels, dtype=np.float64), indexing="ij")
    diff_abs = np.abs(ii - jj)
    diff_sq = (ii - jj) ** 2
    inv_diff = 1.0 / (1.0 + diff_sq)

    # 4 neighbor offsets (symmetric pairs) inside a 3x3 patch
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    out = np.zeros((len(rows), 8), dtype=np.float32)

    for idx, (r, c) in enumerate(zip(rows, cols)):
        win = q_pad[r : r + 3, c : c + 3]  # 3x3 integers in [0, levels-1]
        P = np.zeros((levels, levels), dtype=np.float64)
        for dr, dc in offsets:
            r0 = max(0, -dr)
            r1 = min(3, 3 - dr)
            c0 = max(0, -dc)
            c1 = min(3, 3 - dc)
            a = win[r0:r1, c0:c1].ravel()
            b = win[r0 + dr : r1 + dr, c0 + dc : c1 + dc].ravel()
            for u, v in zip(a, b):
                P[u, v] += 1.0
                P[v, u] += 1.0
        s = P.sum()
        if s > 0:
            P /= s
        asm = float(np.sum(P * P))
        contrast = float(np.sum(P * diff_sq))
        dissim = float(np.sum(P * diff_abs))
        homog = float(np.sum(P * inv_diff))
        mu_i = float(np.sum(ii * P))
        var_i = float(np.sum(((ii - mu_i) ** 2) * P))
        if var_i > 1e-12:
            corr = float(np.sum(((ii - mu_i) * (jj - mu_i) * P)) / var_i)
        else:
            corr = 1.0
        ent = float(-np.sum(P[P > 0] * np.log(P[P > 0] + 1e-12)))
        out[idx] = [asm, contrast, dissim, homog, corr, mu_i, var_i, ent]
    return out


def build_literature_features(raw_cube: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build 56 literature-standard tabular predictors (bands + 18 indices + 24 GLCM 3x3 textures)."""
    eps = 1e-8
    x = raw_cube[rows, cols, :].astype(np.float32)  # [N, 14]
    b2, b3, b4, b5, b6, b7, b8, b8a, b11, b12 = [x[:, k] for k in range(10)]
    vh = np.clip(x[:, 10], eps, None)
    vv = np.clip(x[:, 11], eps, None)

    ndvi = (b8 - b4) / (b8 + b4 + eps)
    evi = 2.5 * (b8 - b4) / (b8 + 6.0 * b4 - 7.5 * b2 + 1.0 + eps)
    savi = 1.5 * (b8 - b4) / (b8 + b4 + 0.5 + eps)
    osavi = 1.16 * (b8 - b4) / (b8 + b4 + 0.16 + eps)
    msavi = 0.5 * (2.0 * b8 + 1.0 - np.sqrt(np.maximum((2.0 * b8 + 1.0) ** 2 - 8.0 * (b8 - b4), 0.0)))
    gndvi = (b8 - b3) / (b8 + b3 + eps)
    ndre1 = (b8 - b5) / (b8 + b5 + eps)
    ndre2 = (b8 - b6) / (b8 + b6 + eps)
    ndre3 = (b8 - b7) / (b8 + b7 + eps)
    cire = (b7 / (b5 + eps)) - 1.0
    rvi_opt = b8 / (b4 + eps)
    dvi = b8 - b4
    ndmi = (b8a - b11) / (b8a + b11 + eps)
    mndwi = (b3 - b11) / (b3 + b11 + eps)
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    vh_db = 10.0 * np.log10(vh)
    vv_db = 10.0 * np.log10(vv)
    vh_vv_db = vh_db - vv_db
    rvi_sar = 4.0 * vh / (vv + vh + eps)

    idx_arr = np.stack(
        [ndvi, evi, savi, osavi, msavi, gndvi, ndre1, ndre2, ndre3, cire, rvi_opt, dvi,
         ndmi, mndwi, ndwi, vh_db, vv_db, vh_vv_db, rvi_sar],
        axis=1,
    ).astype(np.float32)  # 19 indices

    # 3x3 GLCM textures on NDVI, NIR (B8), and SAR VH_dB
    b4_map = raw_cube[..., 2].astype(np.float32)
    b8_map = raw_cube[..., 6].astype(np.float32)
    ndvi_map = (b8_map - b4_map) / (b8_map + b4_map + eps)
    vh_db_map = 10.0 * np.log10(np.clip(raw_cube[..., 10].astype(np.float32), eps, None))

    g_ndvi = compute_glcm_3x3(ndvi_map, rows, cols, levels=16)
    g_nir = compute_glcm_3x3(b8_map, rows, cols, levels=16)
    g_vh = compute_glcm_3x3(vh_db_map, rows, cols, levels=16)

    X_lit = np.concatenate([x, idx_arr, g_ndvi, g_nir, g_vh], axis=1)  # 14 + 19 + 24 = 57 features
    names = (
        ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "VH", "VV", "VV-VH", "VV/VH"]
        + ["NDVI", "EVI", "SAVI", "OSAVI", "MSAVI", "GNDVI", "NDRE1", "NDRE2", "NDRE3", "CIre",
           "RVI_opt", "DVI", "NDMI", "MNDWI", "NDWI", "VH_dB", "VV_dB", "VH-VV_dB", "RVI_SAR"]
        + [f"GLCM_NDVI_{k}" for k in ["ASM", "CON", "DIS", "HOM", "COR", "MEA", "VAR", "ENT"]]
        + [f"GLCM_NIR_{k}" for k in ["ASM", "CON", "DIS", "HOM", "COR", "MEA", "VAR", "ENT"]]
        + [f"GLCM_VH_{k}" for k in ["ASM", "CON", "DIS", "HOM", "COR", "MEA", "VAR", "ENT"]]
    )
    return X_lit, names


def select_features_on_train(X_tr: np.ndarray, y_tr: np.ndarray, top_k: int = 20) -> np.ndarray:
    """Leak-free literature feature selection strictly on `tr`:
      1) Remove collinear pairs |r| > 0.95 (keep feature with stronger |corr(x, y_tr)|)
      2) Rank remaining by RF importance on `tr` and pick top_k.
    """
    n_f = X_tr.shape[1]
    ry = np.array([abs(np.corrcoef(X_tr[:, j], y_tr)[0, 1]) if np.std(X_tr[:, j]) > 1e-10 else 0.0 for j in range(n_f)])
    C = np.abs(np.corrcoef(X_tr, rowvar=False))
    C = np.nan_to_num(C, nan=0.0)
    keep = np.ones(n_f, dtype=bool)
    order = np.argsort(-ry)
    for i in order:
        if not keep[i]:
            continue
        for j in range(n_f):
            if j != i and keep[j] and C[i, j] > 0.95:
                keep[j] = False
    cand = np.where(keep)[0]
    if len(cand) <= top_k:
        return cand
    rf = RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(X_tr[:, cand], y_tr)
    top_idx = np.argsort(-rf.feature_importances_)[:top_k]
    return np.sort(cand[top_idx])


class PLSRAutoCV:
    """PLSR with leak-free inner 5-fold CV to choose n_components strictly on `tr`."""

    def __init__(self, max_comp: int = 12):
        self.max_comp = max_comp
        self.scaler = StandardScaler()
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = self.scaler.fit_transform(X)
        max_c = min(self.max_comp, Xs.shape[1], max(2, Xs.shape[0] // 20))
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        best_c, best_mse = 2, 1e18
        for nc in range(2, max_c + 1):
            errs = []
            for itr, iva in kf.split(Xs):
                m = PLSRegression(n_components=nc)
                m.fit(Xs[itr], y[itr])
                p = m.predict(Xs[iva]).ravel()
                errs.append(mean_squared_error(y[iva], p))
            if float(np.mean(errs)) < best_mse:
                best_mse = float(np.mean(errs))
                best_c = nc
        self.model = PLSRegression(n_components=best_c)
        self.model.fit(Xs, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X)).ravel()


class CNN1D_Tabular(nn.Module):
    """Literature 1D-CNN (Tola 2026 style) operating on 1D feature vector."""

    def __init__(self, n_feat: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.20),
            nn.Linear(48 * 4, 48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x.unsqueeze(1))).squeeze(-1)


def run_1dcnn_cv(X: np.ndarray, y: np.ndarray, splits, use_fs: bool = False) -> dict[str, float]:
    y_mean, y_std = float(y.mean()), float(y.std())
    seed_oofs = []
    for seed in SEEDS:
        oof = np.zeros(len(y), dtype=np.float64)
        for fi, (tr, te) in enumerate(splits):
            set_seed(seed + fi * 97)
            sel = select_features_on_train(X[tr], y[tr], top_k=20) if use_fs else np.arange(X.shape[1])
            sc = StandardScaler()
            Xtr = torch.from_numpy(sc.fit_transform(X[tr][:, sel]).astype(np.float32)).to(DEVICE)
            Xte = torch.from_numpy(sc.transform(X[te][:, sel]).astype(np.float32)).to(DEVICE)
            ytr_z = torch.from_numpy(((y[tr] - y_mean) / y_std).astype(np.float32)).to(DEVICE)

            model = CNN1D_Tabular(Xtr.shape[1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=5e-5)

            ema = torch.zeros(len(Xte), device=DEVICE)
            cnt = 0
            n_tr = len(Xtr)
            for ep in range(150):
                model.train()
                perm = torch.randperm(n_tr, device=DEVICE)
                for s in range(0, n_tr, 256):
                    bi = perm[s : s + 256]
                    xb = Xtr[bi]
                    if torch.rand(1).item() < 0.7:
                        xb = xb + 0.03 * torch.randn_like(xb)
                    loss = F.smooth_l1_loss(model(xb), ytr_z[bi], beta=0.5)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sched.step()
                if ep >= 130:
                    model.eval()
                    with torch.no_grad():
                        ema += model(Xte) * y_std + y_mean
                        cnt += 1
            oof[te] = (ema / cnt).cpu().numpy()
        seed_oofs.append(oof)
    arr = np.stack(seed_oofs, axis=0)
    ms = [eval_metrics(y, p) for p in arr]
    ens = eval_metrics(y, arr.mean(axis=0))
    ens["seed_mean_r2"] = float(np.mean([m["r2"] for m in ms]))
    ens["seed_std_r2"] = float(np.std([m["r2"] for m in ms]))
    return ens


def run_ml_cv(X: np.ndarray, y: np.ndarray, splits, model_fn, use_fs: bool = False) -> dict[str, float]:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in splits:
        sel = select_features_on_train(X[tr], y[tr], top_k=20) if use_fs else np.arange(X.shape[1])
        m = model_fn()
        m.fit(X[tr][:, sel], y[tr])
        oof[te] = m.predict(X[te][:, sel])
    return eval_metrics(y, oof)


def main() -> None:
    t0 = time.time()
    print(f"=== Step 6: Literature-Standard ML + 1D-CNN Suite (XGB={HAS_XGB}, LGB={HAS_LGB}, device={DEVICE}) ===", flush=True)
    d = np.load(OUT / "luwei_10m_clean.npz")
    rows, cols = d["rows"], d["cols"]
    folds2d, foldsew = d["folds_2d80"], d["folds_ew5"]
    y_mass = d["y_mass"]
    X_base21 = d["x_center"]  # [1017, 21]

    raw_cube = sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32)
    X_lit57, feat_names = build_literature_features(raw_cube, rows, cols)
    print(f"Built literature feature matrix: Base21={X_base21.shape}, LitEng57={X_lit57.shape}", flush=True)

    ml_models = {
        "PLSR": lambda: PLSRAutoCV(max_comp=12),
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "SVR": lambda: make_pipeline(StandardScaler(), SVR(C=100.0, gamma="scale", epsilon=5.0)),
        "RF": lambda: RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "GBR": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
        "HistGBR": lambda: HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.05, l2_regularization=1.0, random_state=42),
    }
    if HAS_XGB:
        ml_models["XGBoost"] = lambda: XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=42, n_jobs=4, verbosity=0,
        )
    if HAS_LGB:
        ml_models["LightGBM"] = lambda: LGBMRegressor(
            n_estimators=250, max_depth=4, num_leaves=15, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, random_state=42, n_jobs=4, verbose=-1,
        )

    results: dict = {"has_xgb": HAS_XGB, "has_lgb": HAS_LGB, "n_lit_features": len(feat_names)}

    for split_name, fl in [("2D_80m_blocks", folds2d), ("EW_5strips", foldsew)]:
        splits = make_buffer_masks(rows, cols, fl, buffer_px=3)
        results[split_name] = {}
        print(f"\n================ {split_name} (Clean N=1017, 30m buffer) ================", flush=True)
        for ftag, Xmat, use_fs in [
            ("Base21", X_base21, False),
            ("LitEng57_All", X_lit57, False),
            ("LitEng57_FS20", X_lit57, True),
        ]:
            results[split_name][ftag] = {}
            print(f"  --- Feature Set: {ftag} ---", flush=True)
            for mname, mfn in ml_models.items():
                m = run_ml_cv(Xmat, y_mass, splits, mfn, use_fs=use_fs)
                results[split_name][ftag][mname] = m
                print(f"    {mname:12s}: R2={m['r2']:+.4f}  RMSE={m['rmse']:6.2f}  MAE={m['mae']:5.2f}  r={m['r']:+.4f}", flush=True)
            m_cnn = run_1dcnn_cv(Xmat, y_mass, splits, use_fs=use_fs)
            results[split_name][ftag]["CNN1D"] = m_cnn
            print(
                f"    {'CNN1D':12s}: ens R2={m_cnn['r2']:+.4f} (seed {m_cnn['seed_mean_r2']:+.4f}±{m_cnn['seed_std_r2']:.4f})  "
                f"RMSE={m_cnn['rmse']:6.2f}  MAE={m_cnn['mae']:5.2f}  r={m_cnn['r']:+.4f}",
                flush=True,
            )

    with open(OUT / "step6_literature_ml.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {OUT / 'step6_literature_ml.json'}", flush=True)


if __name__ == "__main__":
    main()
