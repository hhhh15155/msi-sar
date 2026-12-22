"""Final Clean Inversion Pipeline: CMCA-Net + Full-Scene Cross-Modal Masked Self-Supervised
Pretraining (PG-MAE) on YRD2509NEW (600,551 outside-UAV patches, 12 epochs), plus clean DL
baselines (MLP_center, CNN2D_5x5_GAP, CNN2D_5x5_Center, MS_CBAM_Center, CMCA_Scratch).

Zero unused heads/branches (no decoupled f*rho, no CHM_p95 allometry, no PSF5, no LUPI teacher).
Evaluates strict 30 m-buffered Spatial Block CV (`2D_80m_blocks` primary + `EW_5strips` stress test)
over 5 fixed seeds [202201..202205] and generates the full 1024x1024 10 m AGB + spread maps.

Run on server110:
  CUDA_VISIBLE_DEVICES=0 /home/fangyan/.conda/envs/gjc/bin/python -u -s experiments/reed_inversion/train_cmca_ssl.py
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import UAV_BOX_MARGIN, add_physical_indices, extract_patches_fast, make_buffer_masks  # noqa: E402

OUT_DIR = Path("tmp/reed_inversion_exp")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MSI_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17]  # 14 ch
SAR_IDX = [10, 11, 12, 13, 18, 19, 20]  # 7 ch
PHYS_GROUPS = [
    [0, 1, 2, 17],
    [3, 4, 5, 15],
    [6, 7, 14],
    [8, 9, 16],
    [10, 11, 12, 13, 18, 19, 20],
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
    nrmse = float(rmse / np.mean(y_true))
    bias = float(np.mean(diff))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "nrmse": nrmse, "bias": bias, "r": r}


def d4_augment_gpu(x: torch.Tensor) -> torch.Tensor:
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=(2, 3))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(3,))
    return x


def normalize_patches(patches: np.ndarray, ch_lo: np.ndarray, ch_hi: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = np.clip(patches.astype(np.float32), ch_lo[None, :, None, None], ch_hi[None, :, None, None])
    return (x - mean[None, :, None, None]) / std[None, :, None, None]


# ==============================================================================
# Models: Clean DL Baselines + Proposed CMCA-Net
# ==============================================================================

class MLP_Center(nn.Module):
    def __init__(self, in_ch: int = 21, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, :, 2, 2]).squeeze(-1)


class CNN2D_5x5(nn.Module):
    def __init__(self, in_ch: int = 21, pool_mode: str = "gap"):
        super().__init__()
        self.pool_mode = pool_mode
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(), nn.Dropout2d(0.15),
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
        f = f * self.ca(f.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        f = f * self.sa(torch.cat([f.mean(dim=1, keepdim=True), f.amax(dim=1, keepdim=True)], dim=1))
        return self.head(f[:, :, 2, 2]).squeeze(-1)


class CMCAEncoder(nn.Module):
    """Cross-Modal Center-Anchored Dual-Branch Encoder (MSI 14ch + SAR 7ch, 5x5 patch)."""

    def __init__(self, dim: int = 48):
        super().__init__()
        self.dim = dim
        self.msi_center = nn.Sequential(
            nn.Linear(14, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
        )
        self.msi_ctx = nn.Sequential(
            nn.Conv2d(28, dim, 3, padding=0), nn.GroupNorm(4, dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=0), nn.GroupNorm(4, dim), nn.GELU(),
        )
        self.msi_ctx_scale = nn.Parameter(torch.tensor(0.25))

        self.sar_stats = nn.Sequential(
            nn.Linear(21, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
        )
        self.sar_conv = nn.Sequential(
            nn.Conv2d(7, dim // 2, 3, padding=0), nn.GroupNorm(4, dim // 2), nn.GELU(),
            nn.Conv2d(dim // 2, dim, 3, padding=0), nn.GroupNorm(4, dim), nn.GELU(),
        )
        self.sar_conv_scale = nn.Parameter(torch.tensor(0.25))

        self.gate_proj = nn.Linear(dim * 2, dim)
        self.cross_proj = nn.Sequential(nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU())
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_msi, x_sar = x[:, MSI_IDX], x[:, SAR_IDX]
        msi_c = x_msi[:, :, 2, 2]
        msi_in = torch.cat([x_msi, x_msi - msi_c[:, :, None, None]], dim=1)
        z_msi = self.msi_center(msi_c) + self.msi_ctx_scale * self.msi_ctx(msi_in).flatten(1)

        sar_vec = torch.cat([x_sar[:, :, 2, 2], x_sar[:, :, 1:4, 1:4].mean((2, 3)), x_sar.mean((2, 3))], dim=1)
        z_sar = self.sar_stats(sar_vec) + self.sar_conv_scale * self.sar_conv(x_sar).flatten(1)

        g = torch.sigmoid(self.gate_proj(torch.cat([z_msi, z_sar], dim=1)))
        z_inter = self.cross_proj(torch.cat([z_msi, z_sar, z_msi * z_sar], dim=1))
        z_fused = self.out_norm(z_msi + g * z_inter)
        return z_fused, z_msi, z_sar


class PGMAEPretrainer(nn.Module):
    """Physics-Grouped Cross-Modal & Spatial Masked Autoencoder."""

    def __init__(self, dim: int = 48):
        super().__init__()
        self.encoder = CMCAEncoder(dim=dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 21, 1, 1))
        self.decoder = nn.Sequential(
            nn.Linear(dim * 3, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(), nn.Linear(dim * 2, 42)
        )

    def forward(self, x_masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_f, z_m, z_s = self.encoder(x_masked)
        out = self.decoder(torch.cat([z_f, z_m, z_s], dim=1))
        return out[:, :21], out[:, 21:]


class CMCANet(nn.Module):
    """CMCA-Net regressor for 10 m reed AGB inversion."""

    def __init__(self, encoder: CMCAEncoder, dropout: float = 0.20):
        super().__init__()
        self.encoder = encoder
        d = encoder.dim
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_f, z_m, _ = self.encoder(x)
        return self.head(torch.cat([self.drop(z_f), z_m], dim=1)).squeeze(-1)


# ==============================================================================
# Stage 1: Full-Scene Leak-Free Self-Supervised Pretraining (600,551 patches)
# ==============================================================================

def build_full_unlabeled_pool(cube21, ch_lo, ch_hi, mean, std) -> np.ndarray:
    H, W, _ = cube21.shape
    rg, cg = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    excl = (
        (rg >= UAV_BOX_MARGIN[0]) & (rg <= UAV_BOX_MARGIN[1])
        & (cg >= UAV_BOX_MARGIN[2]) & (cg <= UAV_BOX_MARGIN[3])
    )
    inb = (rg >= 2) & (rg < H - 2) & (cg >= 2) & (cg < W - 2)
    pr, pc = np.where((~excl) & inb & (cube21[..., 14] > 0.08) & (cube21[..., 17] < 0.25))
    out = np.empty((len(pr), 21, 5, 5), dtype=np.float16)
    for s in range(0, len(pr), 100_000):
        p = extract_patches_fast(cube21, pr[s : s + 100_000], pc[s : s + 100_000], 5)
        out[s : s + 100_000] = normalize_patches(p, ch_lo, ch_hi, mean, std).astype(np.float16)
    print(f"Leak-free unlabeled pool (outside UAV+50m): {len(pr):,} patches", flush=True)
    return out


def pretrain_pg_mae(pool_fp16: np.ndarray, dim: int = 48, epochs: int = 12, batch_size: int = 1024, seed: int = 2026) -> dict:
    set_seed(seed)
    t0 = time.time()
    n_ssl = len(pool_fp16)
    model = PGMAEPretrainer(dim=dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    steps_per_ep = max(1, n_ssl // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-5)

    x_all = torch.from_numpy(pool_fp16).to(DEVICE)
    gm_stack = torch.zeros((5, 21), device=DEVICE, dtype=torch.bool)
    for gi, g in enumerate(PHYS_GROUPS):
        gm_stack[gi, g] = True

    for ep in range(epochs):
        perm = torch.randperm(n_ssl, device=DEVICE)
        ep_loss, n_steps = 0.0, 0
        model.train()
        for start in range(0, n_ssl - batch_size + 1, batch_size):
            xb = d4_augment_gpu(x_all[perm[start : start + batch_size]].float())
            tgt_c = xb[:, :, 2, 2]
            tgt_m3 = xb[:, :, 1:4, 1:4].mean(dim=(2, 3))

            B = xb.shape[0]
            mask_sp = torch.zeros((B, 21, 5, 5), device=DEVICE, dtype=torch.bool)
            loss_ch = torch.zeros((B, 21), device=DEVICE, dtype=torch.bool)
            b1, b2 = int(0.35 * B), int(0.70 * B)

            mask_sp[:b1, SAR_IDX, :, :] = True
            loss_ch[:b1, SAR_IDX] = True

            g1 = torch.randint(0, 4, (b2 - b1,), device=DEVICE)
            g2 = (g1 + torch.randint(1, 5, (b2 - b1,), device=DEVICE)) % 5
            m2 = gm_stack[g1] | gm_stack[g2]
            mask_sp[b1:b2] = m2[:, :, None, None].expand(-1, -1, 5, 5)
            loss_ch[b1:b2] = m2

            mask_sp[b2:, :, 2, 2] = True
            loss_ch[b2:, :] = True

            pred_c, pred_m3 = model(torch.where(mask_sp, model.mask_token.expand_as(xb), xb))
            w = loss_ch.float()
            loss = (
                0.55 * (F.smooth_l1_loss(pred_c, tgt_c, reduction="none") * w).sum() / (w.sum() + 1e-6)
                + 0.45 * (F.smooth_l1_loss(pred_m3, tgt_m3, reduction="none") * w).sum() / (w.sum() + 1e-6)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_steps += 1
        if (ep + 1) in (1, 6, epochs):
            print(f"  PG-MAE Epoch {ep+1:2d}/{epochs} | loss={ep_loss/n_steps:.4f} | {time.time()-t0:.1f}s", flush=True)

    del x_all
    torch.cuda.empty_cache()
    return copy.deepcopy(model.encoder.state_dict())


# ==============================================================================
# Stage 2: Fine-Tuning & Full-Scene Inference
# ==============================================================================

def make_map_fn(cube21, ch_lo, ch_hi, mean, std):
    H, W, _ = cube21.shape
    cn = np.pad((np.clip(cube21, ch_lo, ch_hi) - mean) / std, ((2, 2), (2, 2), (0, 0)), mode="reflect").astype(np.float32)
    ct = torch.from_numpy(cn).permute(2, 0, 1).contiguous().to(DEVICE)
    rr, cc = np.divmod(np.arange(H * W), W)
    rr_t, cc_t, d = torch.from_numpy(rr).to(DEVICE), torch.from_numpy(cc).to(DEVICE), torch.arange(5, device=DEVICE)

    @torch.no_grad()
    def fn(model, y_mean: float, y_std: float) -> np.ndarray:
        out = np.empty(H * W, dtype=np.float32)
        for s in range(0, H * W, 16384):
            ri = rr_t[s : s + 16384, None, None] + d[None, :, None]
            ci = cc_t[s : s + 16384, None, None] + d[None, None, :]
            out[s : s + 16384] = (model(ct[:, ri, ci].permute(1, 0, 2, 3)) * y_std + y_mean).cpu().numpy()
        return out.reshape(H, W)

    return fn


def run_cv_cmca(
    patches_norm: np.ndarray,
    y_mass: np.ndarray,
    splits,
    pretrained_sd: dict | None,
    dim: int = 48,
    epochs: int = 160,
    lr_head: float = 3e-3,
    lr_enc: float = 4e-4,
    freeze_warmup: int = 15,
    wd: float = 1.5e-2,
    map_fn=None,
) -> dict:
    x_all = torch.from_numpy(patches_norm).to(DEVICE)
    y_all = torch.from_numpy(y_mass.astype(np.float32)).to(DEVICE)
    y_mean, y_std = float(y_mass.mean()), float(y_mass.std())

    seed_oofs, map_sum, map_sq, map_cnt, n_params = [], None, None, 0, 0
    for seed in SEEDS:
        oof = np.zeros(len(y_mass), dtype=np.float64)
        for fi, (tr, te) in enumerate(splits):
            set_seed(seed + fi * 97)
            enc = CMCAEncoder(dim=dim)
            if pretrained_sd is not None:
                enc.load_state_dict(copy.deepcopy(pretrained_sd))
            model = CMCANet(enc, dropout=0.20).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())

            enc_p = list(model.encoder.parameters())
            head_p = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
            opt = torch.optim.AdamW([
                {"params": enc_p, "lr": lr_enc if pretrained_sd is not None else lr_head, "weight_decay": wd},
                {"params": head_p, "lr": lr_head, "weight_decay": wd},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_head * 0.01)

            tr_idx = torch.from_numpy(np.where(tr)[0]).to(DEVICE)
            te_idx = torch.from_numpy(np.where(te)[0]).to(DEVICE)
            x_tr, y_tr_z = x_all[tr_idx], (y_all[tr_idx] - y_mean) / y_std
            n_tr, ema_y, ema_cnt = len(x_tr), torch.zeros(len(te_idx), device=DEVICE), 0

            for ep in range(epochs):
                if pretrained_sd is not None:
                    for p in enc_p:
                        p.requires_grad_(ep >= freeze_warmup)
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
            if map_fn is not None:
                model.eval()
                mp = map_fn(model, y_mean, y_std).astype(np.float64)
                map_sum = mp if map_sum is None else map_sum + mp
                map_sq = mp * mp if map_sq is None else map_sq + mp * mp
                map_cnt += 1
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
    res = {"metrics": met, "oof": ens_oof}
    if map_sum is not None:
        mm = map_sum / map_cnt
        res["map_mean"] = mm.astype(np.float32)
        res["map_std"] = np.sqrt(np.maximum(map_sq / map_cnt - mm * mm, 0.0)).astype(np.float32)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssl-ckpt", default=None, help="Optional pre-trained encoder checkpoint to reuse")
    parser.add_argument("--epochs-ssl", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    d = np.load(OUT_DIR / "luwei_10m_clean.npz")
    rows, cols = d["rows"], d["cols"]
    folds2d, foldsew = d["folds_2d80"], d["folds_ew5"]
    y_mass = d["y_mass"]
    ch_lo, ch_hi, mean, std = d["ssl_ch_lo"], d["ssl_ch_hi"], d["ssl_mean"], d["ssl_std"]
    pn = normalize_patches(d["patches5"], ch_lo, ch_hi, mean, std)

    cube21 = add_physical_indices(sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32))
    lbl = sio.loadmat("data/yrd2509new/label.mat")["label"].astype(np.int32)

    if args.ssl_ckpt and Path(args.ssl_ckpt).exists():
        ssl_sd = torch.load(args.ssl_ckpt, map_location="cpu")
        print(f"Loaded pretrained encoder from {args.ssl_ckpt}", flush=True)
    else:
        pool = build_full_unlabeled_pool(cube21, ch_lo, ch_hi, mean, std)
        ssl_sd = pretrain_pg_mae(pool, dim=48, epochs=args.epochs_ssl, batch_size=1024, seed=2026)
        del pool
        torch.save(ssl_sd, OUT_DIR / "cmca_ssl_encoder.pt")

    map_fn = make_map_fn(cube21, ch_lo, ch_hi, mean, std)
    results = {}
    for split_name, fl in [("2D_80m_blocks", folds2d), ("EW_5strips", foldsew)]:
        splits = make_buffer_masks(rows, cols, fl, buffer_px=3)
        r_scr = run_cv_cmca(pn, y_mass, splits, pretrained_sd=None, dim=48)
        r_ssl = run_cv_cmca(pn, y_mass, splits, pretrained_sd=ssl_sd, dim=48, map_fn=map_fn if split_name == "2D_80m_blocks" else None)
        results[split_name] = {"CMCA_Scratch": r_scr["metrics"], "CMCA_SSL": r_ssl["metrics"]}
        print(f"[{split_name}] Scratch R2={r_scr['metrics']['r2']:+.4f} -> SSL R2={r_ssl['metrics']['r2']:+.4f} RMSE={r_ssl['metrics']['rmse']:.2f}", flush=True)
        if split_name == "2D_80m_blocks":
            amap = r_ssl["map_mean"].copy()
            amap[rows, cols] = r_ssl["oof"]
            np.savez_compressed(
                OUT_DIR / "cmca_fullmap.npz",
                agb=amap, model_std=r_ssl["map_std"], label=lbl.astype(np.uint8),
                uav_rows=rows, uav_cols=cols, uav_oof=r_ssl["oof"], uav_true=y_mass,
            )

    with open(OUT_DIR / "cmca_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Done in {time.time()-t0:.1f}s -> {OUT_DIR / 'cmca_results.json'}")


if __name__ == "__main__":
    main()
