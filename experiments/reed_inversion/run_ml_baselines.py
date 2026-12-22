"""Aligned Traditional ML Baselines matching `D:/gaojianchun/biomass` (PLSR, SVR, RF, GPR)
on clean N=1,017 10 m luwei cells under strict 30 m-buffered Spatial Block CV
(`2D_80m_blocks` primary + `EW_5strips` cross-region check).

Reports R2, RMSE, MAE, nRMSE (= RMSE / mean(y)), Bias, r — matching the biomass paper table format.
Run: python -s experiments/reed_inversion/run_ml_baselines.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import make_buffer_masks  # noqa: E402

OUT_DIR = Path("tmp/reed_inversion_exp")


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nrmse = float(rmse / np.mean(y_true))
    bias = float(np.mean(y_pred - y_true))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "nrmse": nrmse, "bias": bias, "r": r}


class PLSRAutoCV:
    """PLSR selecting n_components via inner 5-fold CV strictly on `tr`."""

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
                errs.append(mean_squared_error(y[iva], m.predict(Xs[iva]).ravel()))
            if float(np.mean(errs)) < best_mse:
                best_mse = float(np.mean(errs))
                best_c = nc
        self.model = PLSRegression(n_components=best_c)
        self.model.fit(Xs, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X)).ravel()


def main() -> None:
    d = np.load(OUT_DIR / "luwei_10m_clean.npz")
    rows, cols = d["rows"], d["cols"]
    folds2d, foldsew = d["folds_2d80"], d["folds_ew5"]
    X = d["x_center"]  # [1017, 21]
    y = d["y_mass"]

    # Exact 4 ML baselines aligned with D:/gaojianchun/biomass (Table 4.4: PLSR, SVR, RF, GPR)
    models = {
        "PLSR": lambda: PLSRAutoCV(max_comp=12),
        "SVR": lambda: make_pipeline(StandardScaler(), SVR(C=100.0, gamma="scale", epsilon=5.0)),
        "RF": lambda: RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "GPR": lambda: make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(noise_level=1.0),
                normalize_y=True,
                random_state=42,
            ),
        ),
    }

    results = {}
    oofs = {}
    for split_name, fl in [("2D_80m_blocks", folds2d), ("EW_5strips", foldsew)]:
        splits = make_buffer_masks(rows, cols, fl, buffer_px=3)
        results[split_name] = {}
        print(f"\n=== Biomass-Aligned ML Baselines | {split_name} (Clean N={len(y)}, 30 m buffer) ===")
        for name, fn in models.items():
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, te in splits:
                m = fn()
                m.fit(X[tr], y[tr])
                oof[te] = m.predict(X[te])
            met = eval_metrics(y, oof)
            results[split_name][name] = met
            oofs[f"{split_name}__{name}"] = oof
            print(
                f"  {name:6s}: R2={met['r2']:+.4f}  RMSE={met['rmse']:6.2f}  MAE={met['mae']:5.2f}  "
                f"nRMSE={met['nrmse']:.3f}  Bias={met['bias']:+5.2f}  r={met['r']:+.4f}"
            )

    np.savez_compressed(OUT_DIR / "ml_aligned_oof.npz", **oofs)
    with open(OUT_DIR / "ml_aligned_baselines.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {OUT_DIR / 'ml_aligned_baselines.json'}")


if __name__ == "__main__":
    main()
