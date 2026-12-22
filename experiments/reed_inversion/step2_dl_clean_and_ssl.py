"""Step 2B: Fast GPU-vectorized PyTorch benchmark on clean N=1,017 luwei dataset:
  1. Clean from-scratch DL baselines (MLP_center, CNN2D_GAP, CNN2D_Center, MS_CBAM_Center, ACC_DualNet, ACC_DualNet_Decoupled)
  2. Leak-free YRD-wide Physics-Grouped Cross-Modal & Spatial MAE pretraining (120k unlabeled patches strictly outside UAV+50m box)
  3. Clean fine-tuning ablations on BOTH EW_5strips and 2D_80m_blocks (30m buffer, 5 seeds [202201..202205]):
     - SSL_LinearProbe (frozen SSL encoder + Ridge on tr)
     - SSL_FT_Direct
     - SSL_FT_Decoupled_fxr
     - SSL_FT_Decoupled_Allom (ecological CHM_p95 training-only allometric constraint)
  4. Zero-shot transfer check to 37 ground plots + OOD sanity check on 11k outside-UAV labeled reed pixels.

Run with: D:\\CondaData\\envs\\gjc\\python.exe -s tmp/reed_inversion_exp/step2_dl_clean_and_ssl.py
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path("tmp/reed_inversion_exp")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MSI_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17]  # 14 ch
SAR_IDX = [10, 11, 12, 13, 18, 19, 20]  # 7 ch

# Physical channel groups for leak-free Cross-Modal Masked Autoencoding (indices into 21-ch cube)
# Grouping indices with their parent bands prevents trivial formula reconstruction shortcuts!
PHYS_GROUPS = [
    [0, 1, 2, 17],         # G0: Visible (B2, B3, B4, MNDWI)
    [3, 4, 5, 15],         # G1: Red-Edge (B5, B6, B7, NDRE)
    [6, 7, 14],            # G2: NIR / Core Veg (B8, B8A, NDVI)
    [8, 9, 16],            # G3: SWIR / Moisture-Height (B11, B12, NDMI)
    [10, 11, 12, 13, 18, 19, 20],  # G4: SAR Backscatter (all 7 SAR ch)
]

SEEDS = [202201, 202202, 202203, 202204, 202205]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_metrics_np(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    bias = float(np.mean(diff))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "bias": bias, "r": r}


def d4_augment_gpu(x: torch.Tensor) -> torch.Tensor:
    """Fast batch-level D4 dihedral symmetry (rot90 + hflip + vflip) on GPU."""
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=(2, 3))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(3,))
    return x


def make_buffer_masks(rows: np.ndarray, cols: np.ndarray, folds: np.ndarray, buffer_px: int = 3):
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


# ==============================================================================
# 1. Baseline & Proposed PyTorch Architectures
# ==============================================================================

class MLP_Center(nn.Module):
    def __init__(self, in_ch: int = 21, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, :, 2, 2]).squeeze(-1)


class CNN2D_5x5(nn.Module):
    def __init__(self, in_ch: int = 21, pool_mode: str = "gap"):
        super().__init__()
        self.pool_mode = pool_mode
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Dropout2d(0.15),
        )
        self.head = nn.Sequential(nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.conv(x)
        h = f.mean(dim=(2, 3)) if self.pool_mode == "gap" else f[:, :, 2, 2]
        return self.head(h).squeeze(-1)


class MS_CBAM_Center(nn.Module):
    def __init__(self, in_ch: int = 21):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, 16, 1), nn.BatchNorm2d(16), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU())
        self.b5 = nn.Sequential(nn.Conv2d(in_ch, 16, 5, padding=2), nn.BatchNorm2d(16), nn.GELU())
        self.ca = nn.Sequential(nn.Linear(48, 12), nn.GELU(), nn.Linear(12, 48), nn.Sigmoid())
        self.sa = nn.Sequential(nn.Conv2d(2, 1, 3, padding=1), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.cat([self.b1(x), self.b3(x), self.b5(x)], dim=1)
        ca_w = self.ca(f.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        f = f * ca_w
        sa_in = torch.cat([f.mean(dim=1, keepdim=True), f.amax(dim=1, keepdim=True)], dim=1)
        f = f * self.sa(sa_in)
        return self.head(f[:, :, 2, 2]).squeeze(-1)


class ACCDualEncoder(nn.Module):
    """Asymmetric Center-Context Dual-Branch Encoder (MSI 14ch + SAR 7ch, 5x5 patch).

    Physical inductive biases:
      1. Lossless center-pixel MSI stream (preserves 10m purity at sharp reed-mud boundaries).
      2. Relative spatial contrast stream for MSI (center vs 3x3/5x5 neighborhood context, gated residual).
      3. Multi-scale speckle-denoising SAR stream (3x3/5x5 smoothing + center residual).
      4. Gated cross-modal interaction: SAR modulates MSI features where optical reflectance saturates.
    """

    def __init__(self, dim: int = 48):
        super().__init__()
        self.dim = dim
        # MSI center stream (14 -> dim)
        self.msi_center = nn.Sequential(
            nn.Linear(14, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        # MSI spatial context stream operating on relative contrast (patch - center) + patch
        self.msi_ctx = nn.Sequential(
            nn.Conv2d(28, dim, kernel_size=3, padding=0),  # 5x5 -> 3x3
            nn.GroupNorm(4, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),  # 3x3 -> 1x1
            nn.GroupNorm(4, dim),
            nn.GELU(),
        )
        self.msi_ctx_scale = nn.Parameter(torch.tensor(0.25))

        # SAR multi-scale speckle-aware stream (center + 3x3 mean + 5x5 mean + learned 5x5 conv)
        self.sar_stats = nn.Sequential(
            nn.Linear(21, dim),  # [center(7), mean3(7), mean5(7)]
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.sar_conv = nn.Sequential(
            nn.Conv2d(7, dim // 2, kernel_size=3, padding=0),  # 5x5 -> 3x3
            nn.GroupNorm(4, dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, padding=0),  # 3x3 -> 1x1
            nn.GroupNorm(4, dim),
            nn.GELU(),
        )
        self.sar_conv_scale = nn.Parameter(torch.tensor(0.25))

        # Cross-modal gated fusion (MSI anchored, SAR + multiplicative interaction gated)
        self.gate_proj = nn.Linear(dim * 2, dim)
        self.cross_proj = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_msi = x[:, MSI_IDX, :, :]  # [B, 14, 5, 5]
        x_sar = x[:, SAR_IDX, :, :]  # [B, 7, 5, 5]

        msi_c = x_msi[:, :, 2, 2]  # [B, 14]
        msi_rel = x_msi - msi_c[:, :, None, None]  # relative spatial contrast
        msi_in = torch.cat([x_msi, msi_rel], dim=1)  # [B, 28, 5, 5]
        z_msi = self.msi_center(msi_c) + self.msi_ctx_scale * self.msi_ctx(msi_in).flatten(1)

        sar_c = x_sar[:, :, 2, 2]
        sar_m3 = x_sar[:, :, 1:4, 1:4].mean(dim=(2, 3))
        sar_m5 = x_sar.mean(dim=(2, 3))
        sar_vec = torch.cat([sar_c, sar_m3, sar_m5], dim=1)  # [B, 21]
        z_sar = self.sar_stats(sar_vec) + self.sar_conv_scale * self.sar_conv(x_sar).flatten(1)

        g = torch.sigmoid(self.gate_proj(torch.cat([z_msi, z_sar], dim=1)))
        z_inter = self.cross_proj(torch.cat([z_msi, z_sar, z_msi * z_sar], dim=1))
        z_fused = self.out_norm(z_msi + g * z_inter)
        return z_fused, z_msi, z_sar


class PGCMMAEPretrainer(nn.Module):
    """Physics-Grouped Cross-Modal & Spatial Masked Autoencoder."""

    def __init__(self, dim: int = 48):
        super().__init__()
        self.encoder = ACCDualEncoder(dim=dim)
        # Learnable mask token per channel so masked entries are clearly distinguished from z-score 0
        self.mask_token = nn.Parameter(torch.zeros(1, 21, 1, 1))
        # Decoder predicts: (1) center 21 channels, (2) 3x3 mean 21 channels (despeckled SAR + local optical)
        self.decoder = nn.Sequential(
            nn.Linear(dim * 3, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, 42),
        )

    def forward(self, x_masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_f, z_m, z_s = self.encoder(x_masked)
        out = self.decoder(torch.cat([z_f, z_m, z_s], dim=1))
        return out[:, :21], out[:, 21:]


class ACCDualRegressor(nn.Module):
    """Fine-tuning model supporting 3 cleanly separated heads:
      - mode='direct': direct y_mass prediction
      - mode='decoupled': y_hat = f_hat * rho_hat (cover x conditional density)
      - mode='decoupled_allom': decoupled + training-only CHM_p95 head & ecological allometric constraint
    """

    def __init__(self, encoder: ACCDualEncoder, mode: str = "direct", dropout: float = 0.20):
        super().__init__()
        self.encoder = encoder
        self.mode = mode
        d = encoder.dim
        self.drop = nn.Dropout(dropout)

        if mode == "direct":
            self.head = nn.Sequential(
                nn.Linear(d * 2, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d, 1),
            )
        else:
            # Cover f in (0, 1): driven primarily by optical + fused representation
            self.head_f = nn.Sequential(
                nn.Linear(d * 2, d // 2),
                nn.LayerNorm(d // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d // 2, 1),
            )
            # Conditional density rho (g/m2): driven by fused + SAR structure representation
            self.head_rho = nn.Sequential(
                nn.Linear(d * 2, d // 2),
                nn.LayerNorm(d // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d // 2, 1),
            )
            if mode == "decoupled_allom":
                # Training-only canopy upper-height proxy CHM_p95 (meters), positive via softplus
                self.head_h95 = nn.Sequential(
                    nn.Linear(d * 2, d // 2),
                    nn.LayerNorm(d // 2),
                    nn.GELU(),
                    nn.Linear(d // 2, 1),
                )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z_f, z_m, z_s = self.encoder(x)
        z_f = self.drop(z_f)
        if self.mode == "direct":
            y_hat = self.head(torch.cat([z_f, z_m], dim=1)).squeeze(-1)
            return {"y": y_hat}
        f_hat = torch.sigmoid(self.head_f(torch.cat([z_f, z_m], dim=1)).squeeze(-1))
        # Center rho around 590 g/m2 smoothly with softplus (non-negative, no hard wall saturation)
        rho_hat = F.softplus(590.0 + self.head_rho(torch.cat([z_f, z_s], dim=1)).squeeze(-1) * 120.0)
        y_hat = f_hat * rho_hat
        out = {"y": y_hat, "f": f_hat, "rho": rho_hat}
        if self.mode == "decoupled_allom":
            h95_hat = F.softplus(0.60 + self.head_h95(torch.cat([z_f, z_s], dim=1)).squeeze(-1) * 0.35)
            out["h95"] = h95_hat
        return out


# ==============================================================================
# 2. Leak-Free Self-Supervised Pretraining on 120k Unlabeled YRD Patches
# ==============================================================================

def normalize_patches(patches: np.ndarray, ch_lo: np.ndarray, ch_hi: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = np.clip(patches.astype(np.float32), ch_lo[None, :, None, None], ch_hi[None, :, None, None])
    return (x - mean[None, :, None, None]) / std[None, :, None, None]


def pretrain_ssl(
    ssl_patches_norm: np.ndarray,
    dim: int = 48,
    epochs: int = 35,
    batch_size: int = 1024,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Train Physics-Grouped Cross-Modal & Spatial MAE strictly on outside-UAV YRD patches."""
    set_seed(seed)
    t0 = time.time()
    n_ssl = len(ssl_patches_norm)
    model = PGCMMAEPretrainer(dim=dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    steps_per_epoch = max(1, n_ssl // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=1e-5)

    # Keep SSL pool in pinned CPU float16 or directly on GPU? 120k*21*25*2 bytes = 126 MB -> FITS DIRECTLY ON RTX 3060!
    x_all = torch.from_numpy(ssl_patches_norm.astype(np.float16)).to(DEVICE)
    print(f"\n[SSL Pretraining] Pool={n_ssl:,} patches on {DEVICE} ({x_all.nelement()*2/1e6:.1f} MB fp16), dim={dim}, epochs={epochs}")

    # Pre-build group mask table on GPU: 5 physical groups -> mask 2 distinct groups (10 pairs) + cross-modal SAR-only mask
    group_masks = []
    for g in PHYS_GROUPS:
        m = torch.zeros(21, device=DEVICE, dtype=torch.bool)
        m[g] = True
        group_masks.append(m)
    sar_mask_vec = group_masks[4]  # all 7 SAR channels
    msi_group_masks = group_masks[:4]

    for ep in range(epochs):
        perm = torch.randperm(n_ssl, device=DEVICE)
        ep_loss = 0.0
        n_steps = 0
        model.train()
        for start in range(0, n_ssl - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_all[idx].float()
            xb = d4_augment_gpu(xb)

            # Targets: center 21 ch + 3x3 mean 21 ch (crucial for despeckled SAR structure!)
            tgt_c = xb[:, :, 2, 2]
            tgt_m3 = xb[:, :, 1:4, 1:4].mean(dim=(2, 3))

            B = xb.shape[0]
            # Build structured mask [B, 21, 5, 5] and loss mask [B, 21]
            mask_spatial = torch.zeros((B, 21, 5, 5), device=DEVICE, dtype=torch.bool)
            loss_ch_mask = torch.zeros((B, 21), device=DEVICE, dtype=torch.bool)

            # Split batch into 3 regimes:
            # 0..35%: Optical -> SAR cross-modal (mask ALL 7 SAR ch across entire 5x5 patch)
            # 35..70%: Physics-grouped spectral+SAR masking (mask 2 of 5 physical groups across 5x5)
            # 70..100%: Spatial center inpainting (mask ALL 21 channels at center pixel [2,2])
            b1 = int(0.35 * B)
            b2 = int(0.70 * B)

            # Regime 1: Optical -> SAR
            mask_spatial[:b1, SAR_IDX, :, :] = True
            loss_ch_mask[:b1, SAR_IDX] = True

            # Regime 2: Randomly mask 2 physical groups per sample (vectorized via random pair choice)
            n2 = b2 - b1
            g_choice1 = torch.randint(0, 4, (n2,), device=DEVICE)
            g_choice2 = (g_choice1 + torch.randint(1, 5, (n2,), device=DEVICE)) % 5
            gm_stack = torch.stack(group_masks, dim=0)  # [5, 21]
            m2 = gm_stack[g_choice1] | gm_stack[g_choice2]  # [n2, 21]
            mask_spatial[b1:b2] = m2[:, :, None, None].expand(-1, -1, 5, 5)
            loss_ch_mask[b1:b2] = m2

            # Regime 3: Spatial center pixel inpainting
            mask_spatial[b2:, :, 2, 2] = True
            loss_ch_mask[b2:, :] = True

            x_in = torch.where(mask_spatial, model.mask_token.expand_as(xb), xb)
            pred_c, pred_m3 = model(x_in)

            # Weighted Huber loss on masked channels (emphasize despeckled 3x3 mean for SAR!)
            w = loss_ch_mask.float()
            loss_c = (F.smooth_l1_loss(pred_c, tgt_c, reduction="none") * w).sum() / (w.sum() + 1e-6)
            loss_m3 = (F.smooth_l1_loss(pred_m3, tgt_m3, reduction="none") * w).sum() / (w.sum() + 1e-6)
            loss = 0.55 * loss_c + 0.45 * loss_m3

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_steps += 1

        if (ep + 1) in (1, 10, 20, epochs):
            print(f"  SSL Epoch {ep+1:2d}/{epochs} | masked Huber loss = {ep_loss/n_steps:.4f} | elapsed {time.time()-t0:.1f}s")

    del x_all
    torch.cuda.empty_cache()
    return copy.deepcopy(model.encoder.state_dict())


# ==============================================================================
# 3. Fast Vectorized Spatial-CV Trainer (5 folds x 5 seeds on GPU!)
# ==============================================================================

def ridge_closed_form(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 30.0) -> np.ndarray:
    """Fast exact Ridge regression in pure NumPy (no sklearn needed in gjc env)."""
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Z_tr = (X_tr - mu_x) / sd_x
    Z_te = (X_te - mu_x) / sd_x
    mu_y = y_tr.mean()
    yc = y_tr - mu_y
    d = Z_tr.shape[1]
    w = np.linalg.solve(Z_tr.T @ Z_tr + alpha * np.eye(d), Z_tr.T @ yc)
    return (Z_te @ w + mu_y).astype(np.float64)


@torch.no_grad()
def extract_ssl_embeddings(encoder_sd: dict, patches_norm: np.ndarray, dim: int = 48) -> np.ndarray:
    enc = ACCDualEncoder(dim=dim).to(DEVICE)
    enc.load_state_dict(encoder_sd)
    enc.eval()
    xt = torch.from_numpy(patches_norm).to(DEVICE)
    z_f, z_m, z_s = enc(xt)
    return torch.cat([z_f, z_m, z_s], dim=1).cpu().numpy()


def run_cv_baseline_model(
    name: str,
    model_fn,
    patches_norm: np.ndarray,
    y_mass: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    epochs: int = 160,
    lr: float = 2e-3,
    wd: float = 1e-2,
    seeds: list[int] = SEEDS,
    plot_patches_norm: np.ndarray | None = None,
    ood_patches_norm: np.ndarray | None = None,
) -> dict:
    """Fast GPU full/large-batch trainer for single-output baseline models."""
    x_all = torch.from_numpy(patches_norm).to(DEVICE)
    y_all = torch.from_numpy(y_mass.astype(np.float32)).to(DEVICE)
    x_plots = torch.from_numpy(plot_patches_norm).to(DEVICE) if plot_patches_norm is not None else None
    x_ood = torch.from_numpy(ood_patches_norm).to(DEVICE) if ood_patches_norm is not None else None

    y_mean = float(y_mass.mean())
    y_std = float(y_mass.std())

    seed_oofs = []
    plot_preds_all = []
    ood_preds_all = []
    n_params = 0

    for seed in seeds:
        oof = np.zeros(len(y_mass), dtype=np.float64)
        for fold_i, (tr, te) in enumerate(splits):
            set_seed(seed + fold_i * 97)
            model = model_fn().to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

            tr_idx = torch.from_numpy(np.where(tr)[0]).to(DEVICE)
            te_idx = torch.from_numpy(np.where(te)[0]).to(DEVICE)
            x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
            y_tr_z = (y_tr - y_mean) / y_std
            n_tr = x_tr.shape[0]
            bs = 256

            # EMA of last 20 epochs for rock-solid variance reduction (zero test peeking!)
            ema_preds_sum = torch.zeros(len(te_idx), device=DEVICE)
            ema_cnt = 0

            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n_tr, device=DEVICE)
                for s in range(0, n_tr, bs):
                    bi = perm[s : s + bs]
                    xb = d4_augment_gpu(x_tr[bi])
                    if torch.rand(1).item() < 0.7:
                        xb = xb + 0.03 * torch.randn_like(xb)
                    pred_z = model(xb)
                    loss = F.smooth_l1_loss(pred_z, y_tr_z[bi], beta=0.5)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep >= epochs - 20:
                    model.eval()
                    with torch.no_grad():
                        ema_preds_sum += model(x_all[te_idx]) * y_std + y_mean
                        ema_cnt += 1

            oof[te] = (ema_preds_sum / ema_cnt).cpu().numpy()
            if x_plots is not None and seed == seeds[0]:
                model.eval()
                with torch.no_grad():
                    plot_preds_all.append((model(x_plots) * y_std + y_mean).cpu().numpy())
            if x_ood is not None and seed == seeds[0]:
                model.eval()
                with torch.no_grad():
                    # batch OOD to stay light on VRAM
                    chunks = []
                    for s in range(0, len(x_ood), 2048):
                        chunks.append((model(x_ood[s : s + 2048]) * y_std + y_mean).cpu().numpy())
                    ood_preds_all.append(np.concatenate(chunks))
        seed_oofs.append(oof)

    seed_oofs_arr = np.stack(seed_oofs, axis=0)
    seed_metrics = [eval_metrics_np(y_mass, p) for p in seed_oofs_arr]
    ens_oof = seed_oofs_arr.mean(axis=0)
    ens_m = eval_metrics_np(y_mass, ens_oof)
    ens_m["seed_mean_r2"] = float(np.mean([m["r2"] for m in seed_metrics]))
    ens_m["seed_std_r2"] = float(np.std([m["r2"] for m in seed_metrics]))
    ens_m["seed_mean_rmse"] = float(np.mean([m["rmse"] for m in seed_metrics]))
    ens_m["seed_std_rmse"] = float(np.std([m["rmse"] for m in seed_metrics]))
    ens_m["params"] = int(n_params)
    res = {"metrics": ens_m, "oof": ens_oof}
    if plot_preds_all:
        res["plot_pred"] = np.mean(plot_preds_all, axis=0)
    if ood_preds_all:
        res["ood_pred"] = np.mean(ood_preds_all, axis=0)
    return res


def run_cv_acc_model(
    name: str,
    mode: str,
    pretrained_sd: dict | None,
    patches_norm: np.ndarray,
    y_mass: np.ndarray,
    f_cov: np.ndarray,
    y_cond: np.ndarray,
    chm_p95: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    dim: int = 48,
    epochs: int = 160,
    lr_head: float = 3e-3,
    lr_enc: float = 4e-4,
    freeze_warmup: int = 15,
    wd: float = 1.5e-2,
    seeds: list[int] = SEEDS,
    plot_patches_norm: np.ndarray | None = None,
    ood_patches_norm: np.ndarray | None = None,
    map_fn=None,
) -> dict:
    """Train ACCDualRegressor (from scratch OR SSL fine-tuning) with direct / decoupled / ecological allometric heads."""
    x_all = torch.from_numpy(patches_norm).to(DEVICE)
    y_all = torch.from_numpy(y_mass.astype(np.float32)).to(DEVICE)
    f_all = torch.from_numpy(f_cov.astype(np.float32)).to(DEVICE)
    rho_all = torch.from_numpy(y_cond.astype(np.float32)).to(DEVICE)
    h95_all = torch.from_numpy(chm_p95.astype(np.float32)).to(DEVICE)
    x_plots = torch.from_numpy(plot_patches_norm).to(DEVICE) if plot_patches_norm is not None else None
    x_ood = torch.from_numpy(ood_patches_norm).to(DEVICE) if ood_patches_norm is not None else None

    y_mean = float(y_mass.mean())
    y_std = float(y_mass.std())

    seed_oofs = []
    seed_f_oofs = []
    seed_rho_oofs = []
    plot_preds_all = []
    ood_preds_all = []
    n_params = 0
    map_sum = None
    map_sq = None
    map_cnt = 0

    for seed in seeds:
        oof = np.zeros(len(y_mass), dtype=np.float64)
        oof_f = np.zeros(len(y_mass), dtype=np.float64)
        oof_rho = np.zeros(len(y_mass), dtype=np.float64)

        for fold_i, (tr, te) in enumerate(splits):
            set_seed(seed + fold_i * 97)
            enc = ACCDualEncoder(dim=dim)
            if pretrained_sd is not None:
                enc.load_state_dict(copy.deepcopy(pretrained_sd))
            model = ACCDualRegressor(enc, mode=mode, dropout=0.20).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())

            # Fit fold-specific ecological allometry strictly on training fold:
            # log(y_mass + 10) = a + b * log(f_cov * chm_p95 + 0.01)
            lx_tr = np.log(f_cov[tr] * chm_p95[tr] + 0.01)
            ly_tr = np.log(y_mass[tr] + 10.0)
            b_allom, a_allom = np.polyfit(lx_tr, ly_tr, 1)
            a_allom_t = torch.tensor(float(a_allom), device=DEVICE)
            b_allom_t = torch.tensor(float(b_allom), device=DEVICE)

            enc_params = list(model.encoder.parameters())
            head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
            actual_lr_enc = lr_enc if pretrained_sd is not None else lr_head
            opt = torch.optim.AdamW(
                [
                    {"params": enc_params, "lr": actual_lr_enc, "weight_decay": wd},
                    {"params": head_params, "lr": lr_head, "weight_decay": wd},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_head * 0.01)

            tr_idx = torch.from_numpy(np.where(tr)[0]).to(DEVICE)
            te_idx = torch.from_numpy(np.where(te)[0]).to(DEVICE)
            x_tr = x_all[tr_idx]
            y_tr = y_all[tr_idx]
            f_tr = f_all[tr_idx]
            rho_tr = rho_all[tr_idx]
            h95_tr = h95_all[tr_idx]
            n_tr = x_tr.shape[0]
            bs = 256

            ema_y = torch.zeros(len(te_idx), device=DEVICE)
            ema_f = torch.zeros(len(te_idx), device=DEVICE)
            ema_rho = torch.zeros(len(te_idx), device=DEVICE)
            ema_cnt = 0

            for ep in range(epochs):
                # Freeze encoder during warmup when fine-tuning SSL weights so head aligns before touching SSL features
                if pretrained_sd is not None:
                    req = ep >= freeze_warmup
                    for p in enc_params:
                        p.requires_grad_(req)

                model.train()
                perm = torch.randperm(n_tr, device=DEVICE)
                for s in range(0, n_tr, bs):
                    bi = perm[s : s + bs]
                    xb = d4_augment_gpu(x_tr[bi])
                    if torch.rand(1).item() < 0.7:
                        xb = xb + 0.03 * torch.randn_like(xb)
                    out = model(xb)
                    if mode == "direct":
                        pred_y = out["y"] * y_std + y_mean
                        loss = F.smooth_l1_loss((pred_y - y_tr[bi]) / y_std, torch.zeros_like(pred_y), beta=0.5)
                    else:
                        pred_y = out["y"]
                        pred_f = out["f"]
                        pred_rho = out["rho"]
                        l_y = F.smooth_l1_loss((pred_y - y_tr[bi]) / y_std, torch.zeros_like(pred_y), beta=0.5)
                        l_f = F.smooth_l1_loss(pred_f, f_tr[bi], beta=0.1)
                        # Weight conditional density supervision by cover fraction f_tr
                        w_rho = f_tr[bi].clamp(min=0.05)
                        l_rho = (F.smooth_l1_loss((pred_rho - rho_tr[bi]) / 80.0, torch.zeros_like(pred_rho), beta=0.5, reduction="none") * w_rho).mean()
                        loss = l_y + 0.6 * l_f + 0.35 * l_rho
                        if mode == "decoupled_allom":
                            pred_h = out["h95"]
                            l_h = F.smooth_l1_loss((pred_h - h95_tr[bi]) / 0.20, torch.zeros_like(pred_h), beta=0.5)
                            # Soft ecological allometric consistency: log(y_hat + 10) ~ a + b * log(f_hat * h95_hat + 0.01)
                            ly_hat = torch.log(pred_y.clamp(min=1.0) + 10.0)
                            ly_allom = a_allom_t + b_allom_t * torch.log((pred_f * pred_h).clamp(min=1e-3) + 0.01)
                            l_allom = F.smooth_l1_loss(ly_hat, ly_allom, beta=0.2)
                            loss = loss + 0.25 * l_h + 0.15 * l_allom

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= epochs - 20:
                    model.eval()
                    with torch.no_grad():
                        te_out = model(x_all[te_idx])
                        if mode == "direct":
                            ema_y += te_out["y"] * y_std + y_mean
                        else:
                            ema_y += te_out["y"]
                            ema_f += te_out["f"]
                            ema_rho += te_out["rho"]
                        ema_cnt += 1

            oof[te] = (ema_y / ema_cnt).cpu().numpy()
            if map_fn is not None:
                model.eval()
                mp = map_fn(model, y_mean, y_std, mode).astype(np.float64)
                map_sum = mp if map_sum is None else map_sum + mp
                map_sq = mp * mp if map_sq is None else map_sq + mp * mp
                map_cnt += 1
            if mode != "direct":
                oof_f[te] = (ema_f / ema_cnt).cpu().numpy()
                oof_rho[te] = (ema_rho / ema_cnt).cpu().numpy()

            if x_plots is not None and seed == seeds[0]:
                model.eval()
                with torch.no_grad():
                    po = model(x_plots)
                    py = (po["y"] * y_std + y_mean) if mode == "direct" else po["y"]
                    plot_preds_all.append(py.cpu().numpy())
            if x_ood is not None and seed == seeds[0]:
                model.eval()
                with torch.no_grad():
                    chunks = []
                    for s in range(0, len(x_ood), 2048):
                        oo = model(x_ood[s : s + 2048])
                        oy = (oo["y"] * y_std + y_mean) if mode == "direct" else oo["y"]
                        chunks.append(oy.cpu().numpy())
                    ood_preds_all.append(np.concatenate(chunks))

        seed_oofs.append(oof)
        if mode != "direct":
            seed_f_oofs.append(oof_f)
            seed_rho_oofs.append(oof_rho)

    seed_oofs_arr = np.stack(seed_oofs, axis=0)
    seed_metrics = [eval_metrics_np(y_mass, p) for p in seed_oofs_arr]
    ens_oof = seed_oofs_arr.mean(axis=0)
    ens_m = eval_metrics_np(y_mass, ens_oof)
    ens_m["seed_mean_r2"] = float(np.mean([m["r2"] for m in seed_metrics]))
    ens_m["seed_std_r2"] = float(np.std([m["r2"] for m in seed_metrics]))
    ens_m["seed_mean_rmse"] = float(np.mean([m["rmse"] for m in seed_metrics]))
    ens_m["seed_std_rmse"] = float(np.std([m["rmse"] for m in seed_metrics]))
    ens_m["params"] = int(n_params)
    res = {"metrics": ens_m, "oof": ens_oof}
    if map_sum is not None:
        mean_map = map_sum / map_cnt
        res["map_mean"] = mean_map.astype(np.float32)
        res["map_std"] = np.sqrt(np.maximum(map_sq / map_cnt - mean_map ** 2, 0.0)).astype(np.float32)
    if seed_f_oofs:
        res["oof_f"] = np.mean(seed_f_oofs, axis=0)
        res["oof_rho"] = np.mean(seed_rho_oofs, axis=0)
    if plot_preds_all:
        res["plot_pred"] = np.mean(plot_preds_all, axis=0)
    if ood_preds_all:
        res["ood_pred"] = np.mean(ood_preds_all, axis=0)
    return res


def main() -> None:
    t0 = time.time()
    print(f"=== Step 2B: Clean DL + Leak-Free YRD SSL Pretraining on {DEVICE} ===")
    data = np.load(OUT_DIR / "luwei_10m_clean.npz")
    rows = data["rows"]
    cols = data["cols"]
    folds_ew5 = data["folds_ew5"]
    folds_2d80 = data["folds_2d80"]
    patches5 = data["patches5"]
    y_mass = data["y_mass"]
    y_psf5 = data["y_psf5"]
    y_cond = data["y_cond"]
    f_cov = data["f_cov"]
    chm_p95 = data["chm_p95"]
    plot_patches5 = data["plot_patches5"]
    ood_patches5 = data["ood_reed_patches5"]
    ch_lo = data["ssl_ch_lo"]
    ch_hi = data["ssl_ch_hi"]
    ssl_mean = data["ssl_mean"]
    ssl_std = data["ssl_std"]

    # Leak-free normalization computed strictly from outside-UAV unlabeled pool!
    patches_norm = normalize_patches(patches5, ch_lo, ch_hi, ssl_mean, ssl_std)
    plot_norm = normalize_patches(plot_patches5, ch_lo, ch_hi, ssl_mean, ssl_std)
    ood_norm = normalize_patches(ood_patches5, ch_lo, ch_hi, ssl_mean, ssl_std)

    ssl_raw = np.load(OUT_DIR / "unlabeled_yrd_patches5_fp16.npy")
    ssl_norm = normalize_patches(ssl_raw, ch_lo, ch_hi, ssl_mean, ssl_std)
    del ssl_raw

    # -------- Stage 1: Leak-Free YRD-Wide SSL Pretraining --------
    ssl_enc_sd = pretrain_ssl(ssl_norm, dim=48, epochs=35, batch_size=1024, seed=2026)
    torch.save(ssl_enc_sd, OUT_DIR / "ssl_acc_dual_encoder.pt")
    del ssl_norm

    # Extract frozen SSL embeddings for pure linear-probe test
    ssl_emb = extract_ssl_embeddings(ssl_enc_sd, patches_norm, dim=48)
    print(f"Extracted SSL frozen embeddings: shape={ssl_emb.shape}")

    all_results: dict[str, dict] = {"EW_5strips": {}, "2D_80m_blocks": {}, "ood_summary_2d80": {}}
    oof_save: dict[str, np.ndarray] = {}
    plot_save: dict[str, np.ndarray] = {}

    for split_name, fl in [("EW_5strips", folds_ew5), ("2D_80m_blocks", folds_2d80)]:
        ts = time.time()
        splits = make_buffer_masks(rows, cols, fl, buffer_px=3)
        print(f"\n================ {split_name} (Clean N={len(y_mass)}, 30m buffer, 5 seeds) ================")

        # 0. SSL Frozen Linear Probe (no fine-tuning at all!)
        oof_lp = np.zeros(len(y_mass), dtype=np.float64)
        for tr, te in splits:
            oof_lp[te] = ridge_closed_form(ssl_emb[tr], y_mass[tr], ssl_emb[te], alpha=60.0)
        m_lp = eval_metrics_np(y_mass, oof_lp)
        all_results[split_name]["SSL_Frozen_LinearProbe"] = m_lp
        oof_save[f"{split_name}__SSL_Frozen_LinearProbe"] = oof_lp
        print(f"  {'SSL_Frozen_LinearProbe':26s}: R2={m_lp['r2']:+.4f}  RMSE={m_lp['rmse']:6.2f}  MAE={m_lp['mae']:6.2f}  r={m_lp['r']:+.4f}")

        # 1. Clean From-Scratch Standard DL Baselines
        baselines = [
            ("MLP_center", lambda: MLP_Center(21, 64), 2e-3),
            ("CNN2D_5x5_GAP", lambda: CNN2D_5x5(21, "gap"), 2e-3),
            ("CNN2D_5x5_Center", lambda: CNN2D_5x5(21, "center"), 2e-3),
            ("MS_CBAM_Center", lambda: MS_CBAM_Center(21), 2e-3),
        ]
        for bname, bfn, blr in baselines:
            res = run_cv_baseline_model(
                bname, bfn, patches_norm, y_mass, splits,
                epochs=150, lr=blr, wd=1.5e-2, seeds=SEEDS,
                plot_patches_norm=plot_norm if split_name == "2D_80m_blocks" else None,
                ood_patches_norm=ood_norm if split_name == "2D_80m_blocks" else None,
            )
            m = res["metrics"]
            all_results[split_name][bname] = m
            oof_save[f"{split_name}__{bname}"] = res["oof"]
            if "plot_pred" in res:
                plot_save[bname] = res["plot_pred"]
            if "ood_pred" in res:
                op = res["ood_pred"]
                all_results["ood_summary_2d80"][bname] = {
                    "min": float(op.min()), "p05": float(np.percentile(op, 5)),
                    "median": float(np.median(op)), "p95": float(np.percentile(op, 95)),
                    "max": float(op.max()), "pct_negative": float((op < 0).mean() * 100),
                    "pct_over_1500": float((op > 1500).mean() * 100),
                }
            print(
                f"  {bname:26s}: ens R2={m['r2']:+.4f} (seed {m['seed_mean_r2']:+.4f}±{m['seed_std_r2']:.4f})  "
                f"RMSE={m['rmse']:6.2f}  Bias={m['bias']:+5.1f}  r={m['r']:+.4f}"
            )

        # 2. Proposed ACC-DualNet: From-Scratch vs SSL Fine-Tuning Ablation Ladder
        acc_configs = [
            ("Scratch_ACC_Direct", "direct", None, 2.5e-3, 2.5e-3, 0),
            ("Scratch_ACC_Decoupled", "decoupled", None, 2.5e-3, 2.5e-3, 0),
            ("SSL_FT_ACC_Direct", "direct", ssl_enc_sd, 3.0e-3, 4.0e-4, 15),
            ("SSL_FT_ACC_Decoupled", "decoupled", ssl_enc_sd, 3.0e-3, 4.0e-4, 15),
            ("SSL_FT_ACC_Decoupled_Allom", "decoupled_allom", ssl_enc_sd, 3.0e-3, 4.0e-4, 15),
        ]
        for aname, mode, sd, lrh, lre, fwu in acc_configs:
            res = run_cv_acc_model(
                aname, mode, sd, patches_norm, y_mass, f_cov, y_cond, chm_p95, splits,
                dim=48, epochs=160, lr_head=lrh, lr_enc=lre, freeze_warmup=fwu, wd=1.5e-2, seeds=SEEDS,
                plot_patches_norm=plot_norm if split_name == "2D_80m_blocks" else None,
                ood_patches_norm=ood_norm if split_name == "2D_80m_blocks" else None,
            )
            m = res["metrics"]
            all_results[split_name][aname] = m
            oof_save[f"{split_name}__{aname}"] = res["oof"]
            if "oof_f" in res:
                oof_save[f"{split_name}__{aname}__f"] = res["oof_f"]
                oof_save[f"{split_name}__{aname}__rho"] = res["oof_rho"]
            if "plot_pred" in res:
                plot_save[aname] = res["plot_pred"]
            if "ood_pred" in res:
                op = res["ood_pred"]
                all_results["ood_summary_2d80"][aname] = {
                    "min": float(op.min()), "p05": float(np.percentile(op, 5)),
                    "median": float(np.median(op)), "p95": float(np.percentile(op, 95)),
                    "max": float(op.max()), "pct_negative": float((op < 0).mean() * 100),
                    "pct_over_1500": float((op > 1500).mean() * 100),
                }
            print(
                f"  {aname:26s}: ens R2={m['r2']:+.4f} (seed {m['seed_mean_r2']:+.4f}±{m['seed_std_r2']:.4f})  "
                f"RMSE={m['rmse']:6.2f}  Bias={m['bias']:+5.1f}  r={m['r']:+.4f}"
            )
        # 3. Check PSF-matched upscaling (train on y_psf5, evaluate fairly on TRUE y_mass Boxcar AND y_psf5!)
        res_psf = run_cv_acc_model(
            "SSL_FT_ACC_Direct_PSF5", "direct", ssl_enc_sd, patches_norm, y_psf5, f_cov, y_cond, chm_p95, splits,
            dim=48, epochs=160, lr_head=3.0e-3, lr_enc=4.0e-4, freeze_warmup=15, wd=1.5e-2, seeds=SEEDS,
            plot_patches_norm=plot_norm if split_name == "2D_80m_blocks" else None,
            ood_patches_norm=ood_norm if split_name == "2D_80m_blocks" else None,
        )
        m_psf_on_box = eval_metrics_np(y_mass, res_psf["oof"])
        m_psf_on_psf = res_psf["metrics"]
        all_results[split_name]["SSL_FT_ACC_Direct_PSF5_on_Boxcar"] = m_psf_on_box
        all_results[split_name]["SSL_FT_ACC_Direct_PSF5_on_PSF5"] = m_psf_on_psf
        oof_save[f"{split_name}__SSL_FT_ACC_Direct_PSF5"] = res_psf["oof"]
        if "plot_pred" in res_psf:
            plot_save["SSL_FT_ACC_Direct_PSF5"] = res_psf["plot_pred"]
        print(
            f"  {'SSL_FT_PSF5->Boxcar':26s}: R2={m_psf_on_box['r2']:+.4f}  RMSE={m_psf_on_box['rmse']:6.2f}  r={m_psf_on_box['r']:+.4f} | "
            f"(on PSF5: R2={m_psf_on_psf['r2']:+.4f}, RMSE={m_psf_on_psf['rmse']:5.1f})"
        )
        print(f"  [{split_name} finished in {time.time()-ts:.1f}s]")

    np.savez_compressed(OUT_DIR / "step2_dl_clean_oof.npz", **oof_save)
    np.savez_compressed(OUT_DIR / "step2_dl_plot_preds.npz", **plot_save)
    with open(OUT_DIR / "step2_dl_clean.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll Step 2B experiments done in {time.time()-t0:.1f}s -> {OUT_DIR / 'step2_dl_clean.json'}")


if __name__ == "__main__":
    main()
