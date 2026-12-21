# Reed (`luwei`) Cross-Scale AGB Inversion Experiments (`exp/reed-inversion`)

Experimental workspace branch for **UAV (0.1–0.5 m) → Sentinel-2 MSI + Sentinel-1 SAR (10 m)** coastal reed aboveground biomass inversion on `yrd2509new`.

- **Classification isolation**: `main` branch (`models/`, `baselines/`, `configs/`, `scripts/`, `tests/`) is untouched and frozen.
- **Data inputs (gitignored)**:
  - `data/yrd2509new/data.mat`, `label.mat`
  - `data/yrd2509new/biomass_reference/`
  - `tmp/reed_inversion_exp/luwei_10m_clean.npz` (clean `obs_frac >= 0.98`, N=1,017 + splits + CHM quantiles + PSF targets + 37 ground plots)
  - `tmp/reed_inversion_exp/unlabeled_yrd_patches5_fp16.npy` (120,000 leak-free outside-UAV YRD 5×5 patches)

## Execution Order

```bash
# 1. Optional (if rebuilding clean pack from local chm.tif):
python -s experiments/reed_inversion/step2_build_clean_and_ml.py

# 2. Leak-free YRD-wide Cross-Modal SSL pretraining + Clean DL ablation benchmark:
python -u -s experiments/reed_inversion/step2_dl_clean_and_ssl.py

# 3. Biomass regime error anatomy + 37 ground plot & OOD verification:
python -s experiments/reed_inversion/step2_verify_ground_and_regimes.py
```
