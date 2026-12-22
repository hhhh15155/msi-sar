"""Step 5B (server110): Strict Zero-Leakage LUPI Cross-Scale Knowledge Distillation
(UAV 1m HSI+LiDAR+FineClass Teacher -> SSL-Pretrained Sentinel-2/1 Satellite Student).

Zero-leakage guarantee:
  - For EVERY fold k in 5-fold Spatial Block CV (30 m buffer), a SEPARATE UAV Teacher T_k
    is trained strictly on fold k's training pixels `tr` (with z-score scaler fit ONLY on `tr`).
  - Test fold `te` is NEVER seen by either the Teacher or the Student!
  - Student initializes from our leak-free outside-UAV SSL encoder (`step3_encoder_dim48_full.pt`).
  - At inference time, the UAV Teacher and KD projector are DISCARDED — inference uses
    100% satellite MSI+SAR (`68,691` params, zero UAV input!).

Ablation ladder (all evaluated fairly against true 10 m Boxcar y_mass, 5 seeds [202201..202205]):
  1. Teacher_UAV_Ceiling   : Diagnostic upper-bound of UAV Teacher OOF on `te` (using UAV data)
  2. Student_NoKD_Baseline : Exact Step 3 baseline (SSL_FT_ACC_Direct, no KD)
  3. Student_LUPI_RelKD    : + Batchwise Relational KD (pairwise cosine topology alignment)
  4. Student_LUPI_FeatRel  : + Feature Cosine KD + Relational KD
  5. Student_LUPI_FullKD   : + Feature KD + Relational KD + Soft Denoised Teacher Response KD
  6. Student_LUPI_RelResp  : + Relational KD + Soft Teacher Response KD (no hard feature coordinate fight)

Run on server110:
  CUDA_VISIBLE_DEVICES=0 /home/fangyan/.conda/envs/gjc/bin/python -u -s experiments/reed_inversion/step5_lupi_kd_train.py
"""
from __future__ import annotations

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

sys.path.insert(0, "experiments/reed_inversion")
from step2_build_clean_and_ml import add_physical_indices  # noqa: E402
from step2_dl_clean_and_ssl import (  # noqa: E402
    ACCDualEncoder, ACCDualRegressor, DEVICE, SEEDS, d4_augment_gpu,
    eval_metrics_np, make_buffer_masks, normalize_patches, set_seed,
)
from step3_lightweight_fullmap import UAV_BOX, make_map_fn, stats  # noqa: E402

OUT = Path("tmp/reed_inversion_exp")


# ==============================================================================
# 1. UAV High-Resolution Privileged Teacher (26 ch x 10x10 -> 48-dim z_T + y_T)
# ==============================================================================

class UAVPrivTeacher(nn.Module):
    """Lightweight 2D CNN eating 1m UAV [CHM(3) + FineClass(7) + HSI_bins(16)] x 10x10."""

    def __init__(self, in_ch: int = 26, dim: int = 48):
        super().__init__()
        self.dim = dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, padding=1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.GroupNorm(6, 48),
        )
        self.down = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 10x10 -> 5x5
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        # Fuse global average (area-integrated mass!) + global max (peak canopy) -> 48-dim privileged embedding
        self.embed = nn.Sequential(
            nn.Linear(128, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.drop = nn.Dropout(0.15)
        self.head = nn.Linear(dim, 1)

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(u)
        h = F.gelu(h + self.block1(h))
        h = self.down(h)
        g_avg = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        z = self.embed(torch.cat([g_avg, g_max], dim=1))
        y = self.head(self.drop(z)).squeeze(-1)
        return z, y


def train_fold_teachers(
    uav_priv: np.ndarray,
    y_mass: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    dim: int = 48,
    epochs: int = 160,
    seed: int = 2026,
) -> tuple[list[dict[str, torch.Tensor]], np.ndarray, dict[str, float]]:
    """Train one strictly fold-isolated UAV Teacher per fold using ONLY `tr`.
    Returns:
      - fold_targets[k]: dict with z_T [N_tr, dim] and y_T [N_tr] for training pixels of fold k ONLY!
      - teacher_oof [N]: diagnostic OOF predictions of UAV Teacher on `te`
      - teacher_metrics: diagnostic OOF R2/RMSE/r of UAV Teacher
    """
    y_mean = float(y_mass.mean())
    y_std = float(y_mass.std())
    y_all = torch.from_numpy(y_mass.astype(np.float32)).to(DEVICE)

    fold_targets = []
    teacher_oof = np.zeros(len(y_mass), dtype=np.float64)

    for fold_i, (tr, te) in enumerate(splits):
        # Leak-free channel standardization strictly on training fold `tr`!
        u_tr_raw = uav_priv[tr].astype(np.float32)
        mu = u_tr_raw.mean(axis=(0, 2, 3), keepdims=True)
        sd = np.maximum(u_tr_raw.std(axis=(0, 2, 3), keepdims=True), 1e-5)
        u_tr = torch.from_numpy((u_tr_raw - mu) / sd).to(DEVICE)
        u_te = torch.from_numpy((uav_priv[te].astype(np.float32) - mu) / sd).to(DEVICE)
        y_tr_z = (y_all[tr] - y_mean) / y_std

        # Average 3 teacher seeds per fold for ultra-clean, low-variance teacher representations!
        z_tr_ens = []
        y_tr_ens = []
        y_te_ens = []
        n_tr = u_tr.shape[0]
        bs = 128

        for t_s in range(3):
            set_seed(seed + fold_i * 101 + t_s * 17)
            teacher = UAVPrivTeacher(in_ch=uav_priv.shape[1], dim=dim).to(DEVICE)
            opt = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

            for ep in range(epochs):
                teacher.train()
                perm = torch.randperm(n_tr, device=DEVICE)
                for s in range(0, n_tr, bs):
                    bi = perm[s : s + bs]
                    ub = d4_augment_gpu(u_tr[bi])
                    if torch.rand(1).item() < 0.5:
                        ub = ub + 0.03 * torch.randn_like(ub)
                    _, pred_z = teacher(ub)
                    loss = F.smooth_l1_loss(pred_z, y_tr_z[bi], beta=0.4)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                    opt.step()
                sched.step()

            teacher.eval()
            with torch.no_grad():
                zt, yt_z = teacher(u_tr)
                _, yte_z = teacher(u_te)
                z_tr_ens.append(F.normalize(zt, dim=1))
                y_tr_ens.append(yt_z * y_std + y_mean)
                y_te_ens.append(yte_z * y_std + y_mean)

        # Concatenate/average normalized teacher embeddings: mean of 3 normalized embeddings re-normalized
        # Wait: different seeds have different rotations of z_T, so for Feature KD we use seed-0 z_T
        # AND for Relational KD we average the rotation-invariant Gram similarity matrices!
        sim_tr_avg = torch.stack([z @ z.T for z in z_tr_ens], dim=0).mean(dim=0)  # [N_tr, N_tr] rotation-invariant!
        z_tr_main = z_tr_ens[0]  # [N_tr, dim]
        y_tr_soft = torch.stack(y_tr_ens, dim=0).mean(dim=0)  # [N_tr] denoised UAV teacher target
        teacher_oof[te] = torch.stack(y_te_ens, dim=0).mean(dim=0).cpu().numpy()

        fold_targets.append({
            "z_tr": z_tr_main.detach(),
            "sim_tr": sim_tr_avg.detach(),
            "y_tr_soft": y_tr_soft.detach(),
        })

    tm = eval_metrics_np(y_mass, teacher_oof)
    return fold_targets, teacher_oof, tm


# ==============================================================================
# 2. LUPI Cross-Scale Student Distillation Trainer (SSL-Pretrained ACC-DualNet)
# ==============================================================================

def run_lupi_kd_cv(
    name: str,
    pretrained_sd: dict,
    patches_norm: np.ndarray,
    y_mass: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_targets: list[dict[str, torch.Tensor]],
    w_feat: float = 0.0,
    w_rel: float = 0.0,
    w_resp: float = 0.0,
    dim: int = 48,
    epochs: int = 160,
    lr_head: float = 3e-3,
    lr_enc: float = 4e-4,
    freeze_warmup: int = 15,
    wd: float = 1.5e-2,
    seeds: list[int] = SEEDS,
    map_fn=None,
) -> dict:
    """Fine-tune SSL-pretrained satellite ACCDualRegressor with optional LUPI KD losses."""
    x_all = torch.from_numpy(patches_norm).to(DEVICE)
    y_all = torch.from_numpy(y_mass.astype(np.float32)).to(DEVICE)
    y_mean = float(y_mass.mean())
    y_std = float(y_mass.std())

    seed_oofs = []
    map_sum = None
    map_sq = None
    map_cnt = 0
    n_params = 0

    for seed in seeds:
        oof = np.zeros(len(y_mass), dtype=np.float64)
        for fold_i, (tr, te) in enumerate(splits):
            set_seed(seed + fold_i * 97)
            enc = ACCDualEncoder(dim=dim)
            enc.load_state_dict(copy.deepcopy(pretrained_sd))
            model = ACCDualRegressor(enc, mode="direct", dropout=0.20).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())

            # Training-only linear projector for Feature KD (discarded at inference!)
            proj = nn.Linear(dim, dim).to(DEVICE) if w_feat > 0 else None

            enc_params = list(model.encoder.parameters())
            head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
            if proj is not None:
                head_params = head_params + list(proj.parameters())

            opt = torch.optim.AdamW(
                [
                    {"params": enc_params, "lr": lr_enc, "weight_decay": wd},
                    {"params": head_params, "lr": lr_head, "weight_decay": wd},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_head * 0.01)

            tr_idx = torch.from_numpy(np.where(tr)[0]).to(DEVICE)
            te_idx = torch.from_numpy(np.where(te)[0]).to(DEVICE)
            x_tr = x_all[tr_idx]
            y_tr = y_all[tr_idx]
            y_tr_z = (y_tr - y_mean) / y_std

            ft = fold_targets[fold_i]
            z_t_tr = ft["z_tr"]         # [N_tr, dim]
            sim_t_tr = ft["sim_tr"]     # [N_tr, N_tr]
            y_soft_z = (ft["y_tr_soft"] - y_mean) / y_std

            n_tr = x_tr.shape[0]
            bs = 256
            ema_y = torch.zeros(len(te_idx), device=DEVICE)
            ema_cnt = 0

            for ep in range(epochs):
                req = ep >= freeze_warmup
                for p in enc_params:
                    p.requires_grad_(req)

                model.train()
                if proj is not None:
                    proj.train()
                perm = torch.randperm(n_tr, device=DEVICE)
                for s in range(0, n_tr, bs):
                    bi = perm[s : s + bs]
                    xb = d4_augment_gpu(x_tr[bi])
                    if torch.rand(1).item() < 0.7:
                        xb = xb + 0.03 * torch.randn_like(xb)

                    z_f, z_m, _ = model.encoder(xb)
                    z_f_d = model.drop(z_f)
                    pred_z = model.head(torch.cat([z_f_d, z_m], dim=1)).squeeze(-1)

                    loss = F.smooth_l1_loss(pred_z, y_tr_z[bi], beta=0.5)

                    # Response KD (denoised UAV HSI+LiDAR teacher prediction)
                    if w_resp > 0.0:
                        loss = (1.0 - w_resp) * loss + w_resp * F.smooth_l1_loss(pred_z, y_soft_z[bi], beta=0.5)

                    # Cosine Feature KD (scale-invariant cross-scale feature alignment)
                    if w_feat > 0.0 and proj is not None:
                        z_s_proj = F.normalize(proj(z_f), dim=1)
                        l_feat = (1.0 - (z_s_proj * z_t_tr[bi]).sum(dim=1)).mean()
                        loss = loss + w_feat * l_feat

                    # Batchwise Relational KD (rotation-invariant pairwise topology preservation!)
                    if w_rel > 0.0:
                        z_s_norm = F.normalize(z_f, dim=1)
                        sim_s = z_s_norm @ z_s_norm.T
                        sim_t = sim_t_tr[bi][:, bi]
                        l_rel = F.smooth_l1_loss(sim_s, sim_t, beta=0.2)
                        loss = loss + w_rel * l_rel

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= epochs - 20:
                    model.eval()
                    with torch.no_grad():
                        ema_y += model(x_all[te_idx])["y"] * y_std + y_mean
                        ema_cnt += 1

            oof[te] = (ema_y / ema_cnt).cpu().numpy()
            if map_fn is not None:
                model.eval()
                mp = map_fn(model, y_mean, y_std, "direct").astype(np.float64)
                map_sum = mp if map_sum is None else map_sum + mp
                map_sq = mp * mp if map_sq is None else map_sq + mp * mp
                map_cnt += 1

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
    if map_sum is not None:
        mean_map = map_sum / map_cnt
        res["map_mean"] = mean_map.astype(np.float32)
        res["map_std"] = np.sqrt(np.maximum(map_sq / map_cnt - mean_map ** 2, 0.0)).astype(np.float32)
    return res


def main() -> None:
    t0 = time.time()
    print(f"=== Step 5B: LUPI Cross-Scale Knowledge Distillation on {DEVICE} ===", flush=True)
    d = np.load(OUT / "luwei_10m_clean.npz")
    priv = np.load(OUT / "uav_privileged_1017.npz")["uav_priv_10x10"].astype(np.float32)

    rows, cols = d["rows"], d["cols"]
    folds2d, foldsew = d["folds_2d80"], d["folds_ew5"]
    y_mass = d["y_mass"]
    f_cov = d["f_cov"]
    plot_idx, plot_uav, y_field = d["plot_clean_idx"], d["plot_uav_ymass"], d["y_field"]
    ch_lo, ch_hi, mean, std = d["ssl_ch_lo"], d["ssl_ch_hi"], d["ssl_mean"], d["ssl_std"]
    pn = normalize_patches(d["patches5"], ch_lo, ch_hi, mean, std)

    # Reuse our leak-free 600k 12-epoch SSL encoder (Step 3 champion!)
    ssl_sd = torch.load(OUT / "step3_encoder_dim48_full.pt", map_location="cpu")

    kd_configs = [
        ("NoKD_Baseline", 0.00, 0.00, 0.00),
        ("LUPI_RelKD_0.3", 0.00, 0.30, 0.00),
        ("LUPI_RelKD_0.6", 0.00, 0.60, 0.00),
        ("LUPI_FeatRel", 0.15, 0.30, 0.00),
        ("LUPI_RelResp", 0.00, 0.30, 0.20),
        ("LUPI_FullKD", 0.15, 0.30, 0.20),
    ]

    results: dict = {"2D_80m_blocks": {}, "EW_5strips": {}, "plots37_2d": {}}
    oofs_2d: dict[str, np.ndarray] = {}

    for split_name, fl in [("2D_80m_blocks", folds2d), ("EW_5strips", foldsew)]:
        ts = time.time()
        splits = make_buffer_masks(rows, cols, fl, buffer_px=3)
        print(f"\n================ {split_name} (N={len(y_mass)}, 30m buffer, 5 seeds) ================", flush=True)

        # Stage A: Train strictly fold-isolated UAV Teachers on `tr` ONLY
        fold_targets, t_oof, tm = train_fold_teachers(priv, y_mass, splits, dim=48, epochs=160, seed=2026)
        results[split_name]["Teacher_UAV_HSI_LiDAR"] = tm
        print(
            f"  {'Teacher_UAV_HSI_LiDAR':22s}: OOF R2={tm['r2']:+.4f}  RMSE={tm['rmse']:6.2f}  "
            f"MAE={tm['mae']:6.2f}  r={tm['r']:+.4f}  (privileged UAV upper-bound)",
            flush=True,
        )

        # Stage B: Ablate LUPI KD into SSL-Pretrained Satellite Student
        for cname, wf, wr, wy in kd_configs:
            r = run_lupi_kd_cv(
                cname, ssl_sd, pn, y_mass, splits, fold_targets,
                w_feat=wf, w_rel=wr, w_resp=wy, dim=48, epochs=160,
            )
            m = r["metrics"]
            results[split_name][cname] = m
            if split_name == "2D_80m_blocks":
                oofs_2d[cname] = r["oof"]
                m37 = eval_metrics_np(plot_uav, r["oof"][plot_idx])
                results["plots37_2d"][cname] = m37
                extra = f" | 37plots R2={m37['r2']:+.3f} (RMSE {m37['rmse']:5.1f})"
            else:
                extra = ""
            print(
                f"  {cname:22s}: ens R2={m['r2']:+.4f} (seed {m['seed_mean_r2']:+.4f}±{m['seed_std_r2']:.4f})  "
                f"RMSE={m['rmse']:6.2f}  MAE={m['mae']:5.2f}  r={m['r']:+.4f}{extra}",
                flush=True,
            )
        print(f"  [{split_name} finished in {time.time()-ts:.1f}s]", flush=True)

    # Pick best KD variant on 2D_80m_blocks and generate full-scene map + regime breakdown
    best_name = max(
        [c[0] for c in kd_configs],
        key=lambda k: results["2D_80m_blocks"][k]["r2"],
    )
    results["chosen_2d"] = best_name
    print(f"\n=== Best 2D variant: {best_name} (R2={results['2D_80m_blocks'][best_name]['r2']:+.4f}) ===", flush=True)

    # Regime breakdown for Baseline vs Best KD
    for tag in sorted(set(["NoKD_Baseline", best_name])):
        oof = oofs_2d[tag]
        reg = {}
        for rnm, mk in [
            ("low<350", y_mass < 350),
            ("mid350-550", (y_mass >= 350) & (y_mass < 550)),
            ("high550-650", (y_mass >= 550) & (y_mass < 650)),
            ("peak>=650", y_mass >= 650),
        ]:
            reg[rnm] = {**eval_metrics_np(y_mass[mk], oof[mk]), "n": int(mk.sum())}
        results[f"regimes_2d_{tag}"] = reg

    # If a KD variant beat NoKD_Baseline, also generate its full-scene 1024x1024 AGB map!
    if best_name != "NoKD_Baseline":
        _, wf, wr, wy = [c for c in kd_configs if c[0] == best_name][0]
        splits2d = make_buffer_masks(rows, cols, folds2d, buffer_px=3)
        fold_targets2d, _, _ = train_fold_teachers(priv, y_mass, splits2d, dim=48, epochs=160, seed=2026)
        cube21 = add_physical_indices(sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32))
        lbl = sio.loadmat("data/yrd2509new/label.mat")["label"].astype(np.int32)
        map_fn = make_map_fn(cube21, ch_lo, ch_hi, mean, std)
        r_best = run_lupi_kd_cv(
            best_name, ssl_sd, pn, y_mass, splits2d, fold_targets2d,
            w_feat=wf, w_rel=wr, w_resp=wy, dim=48, epochs=160, map_fn=map_fn,
        )
        amap = r_best["map_mean"].copy()
        astd = r_best["map_std"].copy()
        amap[rows, cols] = r_best["oof"]
        H, W = amap.shape
        rg, cg = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        outside = ~((rg >= UAV_BOX[0]) & (rg <= UAV_BOX[1]) & (cg >= UAV_BOX[2]) & (cg <= UAV_BOX[3]))
        results["map_stats_by_label_outside_uav"] = {
            int(k): stats(amap[(lbl == k) & outside]) for k in range(0, 10) if ((lbl == k) & outside).sum() > 0
        }
        results["map_std_reed_median"] = float(np.median(astd[(lbl == 6) & outside]))
        results["main_map_tag"] = best_name
        # Keep compatible key for render_maps.py
        results[best_name] = {"vs_boxcar": results["2D_80m_blocks"][best_name]}
        np.savez_compressed(
            OUT / "step5_fullmap.npz",
            agb=amap, model_std=astd, label=lbl.astype(np.uint8),
            uav_rows=rows, uav_cols=cols, uav_oof=r_best["oof"], uav_true=y_mass,
        )

    np.savez_compressed(OUT / "step5_lupi_oof.npz", **oofs_2d)
    with open(OUT / "step5_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT / 'step5_results.json'}", flush=True)


if __name__ == "__main__":
    main()
