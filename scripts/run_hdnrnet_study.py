"""Unified ablation, parameter sensitivity, few-shot, and complexity study runner for HDNRNet.

Follows the project mghofnet-v1 protocol and strict repository governance:
- Never re-runs already-completed experiments (skips valid 5-seed outputs).
- Does not create extra YAML files under configs/ or extra models under models/.
- Supports Stage 0 (8-model complexity & timing benchmark) and 4 prioritized
  training stages matching MG-HOF Net (IEEE GRSL 2026):
    1. ablation         : Modality, missing macro combos, and CMNR internal ablations (3 datasets)
    2. fewshot          : Ns in {5, 10, 20, 30} vs DFI-Net & NCGLF2 (yrd2509new, yrd)
    3. sensitivity_core : Patch size P in {5,7,9,13,15} & (L, D) grid (3 datasets)
    4. sensitivity_cmnr : CMNR groups G, context kernel k_ctx, center prior tau (3 datasets)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = [202201, 202202, 202203, 202204, 202205]
DATASETS_ORDERED = ("yrd2509new", "grss07", "yrd")
FEWSHOT_DATASETS = ("yrd2509new", "yrd")
FEWSHOT_MODELS = ("hdnrnet", "dfinet", "ncglf2")
FEWSHOT_SHOTS = (5, 10, 20, 30)
ACTIVE_MODELS = ("hdnrnet", "dfinet", "ncglf2", "s2atnet", "softformer", "dcmnet", "thsgr", "msfmamba")
STAGE_ORDER = ("ablation", "fewshot", "sensitivity_core", "sensitivity_cmnr")
ALL_STAGES = ("main", *STAGE_ORDER)

DATASET_BASE_CONFIG = {
    "yrd": "yrd_fs50",
    "yrd2509new": "yrd2509new_fs50",
    "grss07": "grss07_custom",
}

DATASET_OUTPUT_FOLDER = {
    "yrd": "fs50",
    "yrd2509new": "fs50",
    "grss07": "grss07_custom",
}

DATASET_SPECS = {
    "yrd": {"ms": 10, "sar": 4, "classes": 8, "train_n": 400, "test_n": 2440123},
    "yrd2509new": {"ms": 10, "sar": 4, "classes": 9, "train_n": 450, "test_n": 144271},
    "grss07": {"ms": 6, "sar": 1, "classes": 5, "train_n": 2982, "test_n": 56638},
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _hdnrnet_task(
    stage: str,
    group: str,
    variant: str,
    dataset: str,
    study_root: Path,
    cli_flags: list[str],
    meta: dict[str, Any],
) -> dict[str, Any]:
    target = study_root / stage / group / variant / dataset
    config = f"configs/hdnrnet_{DATASET_BASE_CONFIG[dataset]}.yaml"
    return {
        "key": f"{stage}__{group}__{variant}__{dataset}",
        "stage": stage,
        "group": group,
        "variant": variant,
        "model": "hdnrnet",
        "dataset": dataset,
        "config": config,
        "cli_flags": cli_flags,
        "target": str(target.relative_to(ROOT).as_posix()),
        "meta": meta,
        "status": "pending",
    }


def make_study_tasks(study_root: Path, stages: tuple[str, ...] = STAGE_ORDER) -> list[dict[str, Any]]:
    """Build the ordered list of uncompleted main / ablation / sensitivity tasks."""
    tasks: list[dict[str, Any]] = []

    if "main" in stages:
        for dataset in DATASETS_ORDERED:
            setting = DATASET_BASE_CONFIG[dataset]
            folder = DATASET_OUTPUT_FOLDER[dataset]
            for model in ACTIVE_MODELS:
                tasks.append(
                    {
                        "key": f"main__{model}__{dataset}",
                        "stage": "main",
                        "group": "main",
                        "variant": model,
                        "model": model,
                        "dataset": dataset,
                        "config": f"configs/{model}_{setting}.yaml",
                        "target": f"runs_fewshot/{folder}/{model}/{dataset}/run_001",
                        "require_maps": True,
                        "meta": {"setting": setting},
                        "status": "pending",
                    }
                )

    if "ablation" in stages:
        ablation_specs: list[tuple[str, str, list[str], dict[str, Any]]] = [
            # Modality ablation (MSI-only / SAR-only under HDNRNet)
            ("modality", "msi_only", ["--modality", "msi_only"], {"modality": "msi_only"}),
            ("modality", "sar_only", ["--modality", "sar_only"], {"modality": "sar_only"}),
            # Missing macro module combinations (paired with completed 116/110 runs -> full 2^3 table)
            ("macro", "msse_cmnr", ["--depth", "0"], {"use_stem": True, "depth": 0, "fusion_mode": "spatial"}),
            ("macro", "fhde_cmnr", ["--no-stem"], {"use_stem": False, "depth": 2, "fusion_mode": "spatial"}),
            # Fine-grained CMNR internal ablation (paired with completed mean/global/spatial)
            ("cmnr", "fusion_concat", ["--fusion-mode", "concat"], {"fusion_mode": "concat"}),
            ("cmnr", "fusion_pointwise", ["--fusion-mode", "pointwise"], {"fusion_mode": "pointwise"}),
            ("cmnr", "cmnr_no_prior", ["--center-prior", "0.0"], {"center_prior": 0.0}),
            ("cmnr", "cmnr_no_mask", ["--no-boundary-mask"], {"use_boundary_mask": False}),
            ("cmnr", "cmnr_k3", ["--context-kernel", "3"], {"context_kernel": 3}),
        ]
        for dataset in DATASETS_ORDERED:
            for group, variant, flags, meta in ablation_specs:
                tasks.append(_hdnrnet_task("ablation", group, variant, dataset, study_root, flags, meta))

    if "fewshot" in stages:
        for dataset in FEWSHOT_DATASETS:
            for shot in FEWSHOT_SHOTS:
                for model in FEWSHOT_MODELS:
                    target = study_root / "fewshot" / f"ns{shot}" / model / dataset / "run_001"
                    base_cfg = f"configs/{model}_{DATASET_BASE_CONFIG[dataset]}.yaml"
                    if model == "hdnrnet":
                        tasks.append(
                            {
                                "key": f"fewshot__ns{shot}__{model}__{dataset}",
                                "stage": "fewshot",
                                "group": f"ns{shot}",
                                "variant": model,
                                "model": model,
                                "dataset": dataset,
                                "config": base_cfg,
                                "cli_flags": ["--train-count-per-class", str(shot)],
                                "target": str(target.relative_to(ROOT).as_posix()),
                                "meta": {"train_count_per_class": shot},
                                "status": "pending",
                            }
                        )
                    else:
                        tasks.append(
                            {
                                "key": f"fewshot__ns{shot}__{model}__{dataset}",
                                "stage": "fewshot",
                                "group": f"ns{shot}",
                                "variant": model,
                                "model": model,
                                "dataset": dataset,
                                "config": base_cfg,
                                "output_root": str((study_root / "fewshot" / f"ns{shot}").relative_to(ROOT).as_posix()),
                                "train_count_per_class": shot,
                                "target": str(target.relative_to(ROOT).as_posix()),
                                "meta": {"train_count_per_class": shot},
                                "status": "pending",
                            }
                        )

    if "sensitivity_core" in stages:
        core_specs: list[tuple[str, str, list[str], dict[str, Any]]] = []
        # Fig. 6(a) Patch size P in {5, 7, 9, 13, 15} (P=11 already completed)
        for patch in (5, 7, 9, 13, 15):
            core_specs.append(("patch_size", f"p{patch}", ["--patch-size", str(patch)], {"patch_size": patch}))
        # Fig. 6(b) Depth L in {1, 2, 3} x Dim D in {32, 64, 128} excluding completed (L=2, D=64)
        for depth in (1, 2, 3):
            for dim in (32, 64, 128):
                if depth == 2 and dim == 64:
                    continue
                core_specs.append(
                    (
                        "depth_dim",
                        f"L{depth}_D{dim}",
                        ["--depth", str(depth), "--dim", str(dim)],
                        {"depth": depth, "dim": dim},
                    )
                )
        for dataset in DATASETS_ORDERED:
            for group, variant, flags, meta in core_specs:
                tasks.append(_hdnrnet_task("sensitivity_core", group, variant, dataset, study_root, flags, meta))

    if "sensitivity_cmnr" in stages:
        cmnr_specs: list[tuple[str, str, list[str], dict[str, Any]]] = []
        # Channel groups G in {1, 2, 4, 16} (G=8 completed)
        for groups in (1, 2, 4, 16):
            cmnr_specs.append(("groups", f"g{groups}", ["--groups", str(groups)], {"groups": groups}))
        # Context kernel k_ctx in {5, 9} (k=3 in Stage 1 ablation, k=7 completed)
        for kernel in (5, 9):
            cmnr_specs.append(("context_kernel", f"k{kernel}", ["--context-kernel", str(kernel)], {"context_kernel": kernel}))
        # Center prior tau in {1.5, 5.0} (tau=0.0 in Stage 1 ablation, tau=3.5 completed)
        for prior in (1.5, 5.0):
            tag = str(prior).replace(".", "p")
            cmnr_specs.append(("center_prior", f"tau{tag}", ["--center-prior", str(prior)], {"center_prior": prior}))
        for dataset in DATASETS_ORDERED:
            for group, variant, flags, meta in cmnr_specs:
                tasks.append(_hdnrnet_task("sensitivity_cmnr", group, variant, dataset, study_root, flags, meta))

    return tasks


def is_valid_completed(target: Path, require_maps: bool = False) -> bool:
    metrics_path = target / "metrics.json"
    protocol_path = target / "training_protocol.json"
    if not metrics_path.is_file() or not protocol_path.is_file():
        return False
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        runs = metrics.get("runs", [])
        if [int(r["seed"]) for r in runs] != SEEDS:
            return False
        for record in runs:
            if not all(math.isfinite(float(record[k])) for k in ("oa", "aa", "kappa")):
                return False
            if not (target / "checkpoints" / f"run_{record['run']}" / "model_best.pth").is_file():
                return False
        if protocol.get("training_protocol") != "mghofnet-v1" or int(protocol.get("epochs", 0)) != 200:
            return False
        if require_maps:
            if not (target / "labeled_prediction.tif").is_file() or not (target / "labeled_map_info.json").is_file():
                return False
        return True
    except Exception:
        return False


def _prepare_command(task: dict[str, Any], study_root: Path) -> list[str]:
    if task["stage"] == "main":
        return [
            sys.executable,
            f"scripts/train_eval_{task['model']}.py",
            "--config",
            task["config"],
        ]
    target = ROOT / task["target"]
    if task["model"] == "hdnrnet":
        return [
            sys.executable,
            "scripts/train_eval_hdnrnet.py",
            "--config",
            task["config"],
            *task["cli_flags"],
            "--run-dir",
            str(target),
            "--skip-maps",
            "--no-intermediate-ckpts",
        ]
    # Baseline few-shot task (DFI-Net / NCGLF2): materialize effective YAML inside study_root (never configs/)
    base_cfg = yaml.safe_load((ROOT / task["config"]).read_text(encoding="utf-8"))
    cfg = deepcopy(base_cfg)
    cfg["output_root"] = task["output_root"]
    cfg["split"] = {
        "method": "fixed_train_counts",
        "train_count_per_class": int(task["train_count_per_class"]),
    }
    cfg["eval"] = {
        "enabled": False,
        "run_index": "best",
        "batch_size": int(cfg.get("test_batch_size", 1024)),
        "save_labeled_maps": False,
    }
    cfg_dir = study_root / "_generated_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / f"{task['key']}.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return [
        sys.executable,
        f"scripts/train_eval_{task['model']}.py",
        "--config",
        str(cfg_file),
    ]


def _build_active_model(model_name: str, dataset: str):
    """Instantiate each of the 8 active models with exact main-experiment settings."""
    cfg_path = ROOT / "configs" / f"{model_name}_{DATASET_BASE_CONFIG[dataset]}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    spec = DATASET_SPECS[dataset]
    ms, sar, num_classes = spec["ms"], spec["sar"], spec["classes"]
    patch_size = int(cfg["patch_size"])

    if model_name == "hdnrnet":
        from models.hdnrnet import HDNRNet

        return HDNRNet(num_classes=num_classes, patch_size=patch_size, spectral_channels=ms, sar_channels=sar), "packed"
    if model_name == "dfinet":
        from baselines.dfinet.model import DFINet

        return DFINet(num_classes=num_classes, patch_size=patch_size, spectral_channels=ms, sar_channels=sar), "packed"
    if model_name == "ncglf2":
        from baselines.ncglf2.model import NCGLF2

        return NCGLF2(
            num_classes=num_classes,
            patch_size=patch_size,
            spectral_channels=ms,
            sar_channels=sar,
            encoder_dim=int(cfg.get("encoder_dim", 64)),
            depth=int(cfg.get("depth", 2)),
        ), "packed"
    if model_name == "s2atnet":
        from baselines.s2atnet.model import S2ATNet

        return S2ATNet(num_classes=num_classes, patch_size=patch_size, spectral_channels=ms, sar_channels=sar), "packed"
    if model_name == "dcmnet":
        from baselines.dcmnet.model import DCMNet

        return DCMNet(num_classes=num_classes, patch_size=patch_size, spectral_channels=ms, sar_channels=sar), "packed"
    if model_name == "thsgr":
        from baselines.thsgr.model import THSGR

        return THSGR(num_classes=num_classes, patch_size=patch_size, spectral_channels=ms, sar_channels=sar), "packed"
    if model_name == "softformer":
        from baselines.softformer.model import SoftFormerBaseline

        return SoftFormerBaseline(
            img_size=int(cfg.get("model_img_size", 8)),
            opt_chans=ms,
            sar_chans=sar,
            num_classes=num_classes,
            stem_chans=int(cfg.get("stem_chans", 16)),
            embed_dim=cfg.get("embed_dim", [24, 48, 96]),
            num_heads=cfg.get("num_heads", [4, 8, 16]),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
            depths=cfg.get("depths", [2, 8, 2]),
            drop=float(cfg.get("drop", 0.0)),
            attn_drop=float(cfg.get("attn_drop", 0.1)),
            drop_path_rate=float(cfg.get("drop_path_rate", 0.1)),
            use_isa=bool(cfg.get("use_isa", True)),
        ), "dual"
    if model_name == "msfmamba":
        from baselines.msfmamba.model import MSFMamba

        return MSFMamba(
            ms_channels=ms,
            sar_channels=sar,
            num_classes=num_classes,
            patch_size=patch_size,
            d_state=int(cfg.get("d_state", 16)),
            expand=float(cfg.get("expand", 0.75)),
            num_layers=int(cfg.get("num_layers", 1)),
        ), "dual"
    raise ValueError(f"Unknown model: {model_name}")


def run_complexity_benchmark(study_root: Path, gpu: int = 0) -> dict[str, Any]:
    """Measure Params (K), FLOPs/MACs (M), and GPU train/test timing for all 8 active models."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    study_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for dataset in DATASETS_ORDERED:
        spec = DATASET_SPECS[dataset]
        ms, sar, num_classes = spec["ms"], spec["sar"], spec["classes"]
        train_batches_per_epoch = math.ceil(spec["train_n"] / 128)
        total_train_steps = train_batches_per_epoch * 200
        test_batches = spec["test_n"] / 1024.0

        for model_name in ACTIVE_MODELS:
            print(f"[complexity] benchmarking {model_name} on {dataset}...", flush=True)
            try:
                model, mode = _build_active_model(model_name, dataset)
            except Exception as exc:
                print(f"[complexity] skipping {model_name} on {dataset}: {exc}", flush=True)
                results.append(
                    {
                        "dataset": dataset,
                        "model": model_name,
                        "status": "skipped",
                        "error": str(exc),
                        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                    }
                )
                continue
            model = model.to(device)
            params = sum(p.numel() for p in model.parameters())

            def make_inputs(bs: int):
                if mode == "packed":
                    return (torch.randn(bs, 1, ms + sar, 11, 11, device=device),)
                return (
                    torch.randn(bs, ms, 11, 11, device=device),
                    torch.randn(bs, sar, 11, 11, device=device),
                )

            # 1) Single-patch FLOPs (using PyTorch built-in FlopCounterMode, eval mode)
            model.eval()
            sample_in = make_inputs(1)
            flops_1: int | None = None
            try:
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = model(*sample_in)
                flops_1 = int(fc.get_total_flops())
            except Exception as exc:
                print(f"[complexity] FlopCounterMode fallback for {model_name}/{dataset}: {exc}", flush=True)

            # 2) GPU Training step timing (batch_size=128, AdamW, 10 timed steps after 3 warmup)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            train_in = make_inputs(128)
            targets = torch.randint(0, num_classes, (128,), device=device)
            for _ in range(3):
                optimizer.zero_grad()
                out = model(*train_in)
                logits = out["logits"] if isinstance(out, dict) else out
                loss = torch.nn.functional.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            timed_steps = 10
            t0 = time.perf_counter()
            for _ in range(timed_steps):
                optimizer.zero_grad()
                out = model(*train_in)
                logits = out["logits"] if isinstance(out, dict) else out
                loss = torch.nn.functional.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_s = (time.perf_counter() - t0) / timed_steps
            est_train_200ep_s = step_s * total_train_steps

            # 3) GPU Testing batch timing (batch_size=1024, 10 timed batches after 3 warmup)
            model.eval()
            test_bs = 1024
            test_in = make_inputs(test_bs)
            with torch.no_grad():
                for _ in range(3):
                    _ = model(*test_in)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timed_eval = 10
                t0 = time.perf_counter()
                for _ in range(timed_eval):
                    _ = model(*test_in)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                eval_batch_s = (time.perf_counter() - t0) / timed_eval
            est_test_s = eval_batch_s * test_batches

            row = {
                "dataset": dataset,
                "model": model_name,
                "params": params,
                "params_k": round(params / 1e3, 2),
                "flops_1patch": flops_1,
                "flops_m": round(flops_1 / 1e6, 2) if flops_1 is not None else None,
                "macs_m": round(flops_1 / 2e6, 2) if flops_1 is not None else None,
                "train_step_ms_b128": round(step_s * 1e3, 3),
                "train_200ep_gpu_s": round(est_train_200ep_s, 2),
                "test_batch_ms_b1024": round(eval_batch_s * 1e3, 3),
                "test_full_gpu_s": round(est_test_s, 2),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            }
            results.append(row)
            del model, optimizer, train_in, test_in
            if device.type == "cuda":
                torch.cuda.empty_cache()

    payload = {
        "generated": now(),
        "note": "FLOPs via torch.utils.flop_counter.FlopCounterMode (2*MACs); timings are pure GPU forward/backward compute on fixed batch sizes (train=128, test=1024) excluding CPU DataLoader overhead.",
        "results": results,
    }
    (study_root / "complexity_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# 8 Active Models Computational Complexity & GPU Timing Benchmark",
        "",
        f"Generated: `{payload['generated']}`",
        "",
    ]
    for dataset in DATASETS_ORDERED:
        lines.append(f"## Dataset: `{dataset}`")
        lines.append("")
        lines.append("| Model | Params (K) | FLOPs (M) | MACs (M) | Train 200ep GPU (s) | Test GPU (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in [r for r in results if r["dataset"] == dataset]:
            if row.get("status") == "skipped":
                lines.append(f"| `{row['model']}` | skipped | skipped | skipped | skipped | skipped |")
                continue
            flops_str = f"{row['flops_m']:.2f}" if row["flops_m"] is not None else "N/A"
            macs_str = f"{row['macs_m']:.2f}" if row["macs_m"] is not None else "N/A"
            lines.append(
                f"| `{row['model']}` | {row['params_k']:.2f} | {flops_str} | {macs_str} "
                f"| {row['train_200ep_gpu_s']:.2f} | {row['test_full_gpu_s']:.2f} |"
            )
        lines.append("")
    (study_root / "complexity_benchmark.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[complexity] saved to {study_root / 'complexity_benchmark.md'}", flush=True)
    return payload


def summarize_study(study_root: Path, stages: tuple[str, ...] = STAGE_ORDER) -> Path:
    """Aggregate all completed study outputs into Markdown and JSON reports."""
    tasks = make_study_tasks(study_root, stages=stages)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        target = ROOT / task["target"]
        done = is_valid_completed(target, require_maps=bool(task.get("require_maps", False)))
        entry = {
            "key": task["key"],
            "stage": task["stage"],
            "group": task["group"],
            "variant": task["variant"],
            "model": task["model"],
            "dataset": task["dataset"],
            "completed": done,
            "target": task["target"],
        }
        if done:
            metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
            agg = metrics.get("aggregate") or {}
            entry.update(
                {
                    "oa_mean": agg.get("oa_mean"),
                    "oa_std": agg.get("oa_std"),
                    "aa_mean": agg.get("aa_mean"),
                    "aa_std": agg.get("aa_std"),
                    "kappa_mean": agg.get("kappa_mean"),
                    "kappa_std": agg.get("kappa_std"),
                }
            )
        rows.append(entry)

    completed_count = sum(1 for r in rows if r["completed"])
    summary = {"generated": now(), "completed": completed_count, "total": len(rows), "rows": rows}
    study_root.mkdir(parents=True, exist_ok=True)
    (study_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# HDNRNet Experiment Queue Summary",
        "",
        f"Updated: `{summary['generated']}` — Completed: **{completed_count}/{len(rows)}**",
        "",
    ]
    for stage in stages:
        stage_rows = [r for r in rows if r["stage"] == stage]
        done_n = sum(1 for r in stage_rows if r["completed"])
        lines.append(f"## Stage: `{stage}` ({done_n}/{len(stage_rows)})")
        lines.append("")
        lines.append("| Group | Variant | Dataset | OA (%) | AA (%) | Kappa (%) | Status |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
        for r in stage_rows:
            if r["completed"]:
                lines.append(
                    f"| `{r['group']}` | `{r['variant']}` | `{r['dataset']}` "
                    f"| {r['oa_mean']:.2f} ± {r['oa_std']:.2f} "
                    f"| {r['aa_mean']:.2f} ± {r['aa_std']:.2f} "
                    f"| {r['kappa_mean']:.2f} ± {r['kappa_std']:.2f} | done |"
                )
            else:
                lines.append(f"| `{r['group']}` | `{r['variant']}` | `{r['dataset']}` | — | — | — | pending |")
        lines.append("")
    md_path = study_root / "summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _gpu_free_mib(gpu: int) -> tuple[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    total, free = map(int, out.split(","))
    return total, free


def _save_state(study_root: Path, state: dict[str, Any]) -> None:
    state["updated"] = now()
    tmp = study_root / "queue_status.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(study_root / "queue_status.json")
    counts = {}
    for t in state["tasks"]:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    header = f"status={state['status']} updated={state['updated']} counts={counts}"
    lines = [header] + [
        f"{t['status']:10s} {t['stage']:16s} {t['key']:44s} pid={str(t.get('pid', '-')):>7s} {t.get('error', '')}"
        for t in state["tasks"]
    ]
    (study_root / "queue_status.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_queue(
    study_root: Path,
    stages: tuple[str, ...],
    gpu: int,
    workers: int,
    reserve_mib: int,
    run_complexity: bool,
) -> int:
    study_root.mkdir(parents=True, exist_ok=True)
    log_dir = study_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    lock_file = (study_root / "queue.lock").open("w", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass

    if run_complexity and not (study_root / "complexity_benchmark.json").is_file():
        print(f"{now()} [stage 0] starting complexity benchmark on GPU {gpu}", flush=True)
        run_complexity_benchmark(study_root, gpu=gpu)

    tasks = make_study_tasks(study_root, stages=stages)
    for task in tasks:
        target = ROOT / task["target"]
        task["log"] = str((log_dir / f"{task['key']}.log").relative_to(ROOT).as_posix())
        if is_valid_completed(target, require_maps=bool(task.get("require_maps", False))):
            task["status"] = "skipped_done"

    state: dict[str, Any] = {
        "status": "running",
        "started": now(),
        "launcher_pid": os.getpid(),
        "gpu": gpu,
        "workers": workers,
        "reserve_mib": reserve_mib,
        "stages": list(stages),
        "tasks": tasks,
    }
    _save_state(study_root, state)
    active: dict[str, tuple[subprocess.Popen, Any, dict[str, Any]]] = {}

    while active or any(t["status"] == "pending" for t in tasks):
        # Poll running workers
        for key, (proc, stream, task) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            stream.close()
            task["returncode"] = code
            task["finished"] = now()
            target = ROOT / task["target"]
            req_maps = bool(task.get("require_maps", False))
            if code == 0 and is_valid_completed(target, require_maps=req_maps):
                task["status"] = "completed"
            else:
                task["status"] = "failed"
                task["error"] = f"exit={code} valid={is_valid_completed(target, require_maps=req_maps)}"
            del active[key]
            print(f"{now()} {task['status']:10s} {key}", flush=True)
            _save_state(study_root, state)
            summarize_study(study_root, stages=stages)

        # Launch pending tasks when worker slot & VRAM allow
        if len(active) < workers and any(t["status"] == "pending" for t in tasks):
            try:
                _, free_mib = _gpu_free_mib(gpu)
            except Exception:
                free_mib = reserve_mib * workers + 2048
            for task in tasks:
                if len(active) >= workers:
                    break
                if task["status"] != "pending":
                    continue
                if free_mib < reserve_mib + 1024:
                    break
                target = ROOT / task["target"]
                req_maps = bool(task.get("require_maps", False))
                if target.exists() and not is_valid_completed(target, require_maps=req_maps):
                    # Clean incomplete leftover from a previously interrupted attempt of this task only
                    import shutil

                    allowed_root = (ROOT / "runs_fewshot").resolve() if task["stage"] == "main" else study_root.resolve()
                    if not target.resolve().is_relative_to(allowed_root):
                        raise RuntimeError(f"Refusing to touch path outside allowed root: {target}")
                    shutil.rmtree(target)
                cmd = _prepare_command(task, study_root)
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(gpu),
                    "OMP_NUM_THREADS": "2",
                    "MKL_NUM_THREADS": "2",
                    "PYTHONUNBUFFERED": "1",
                }
                log_path = ROOT / task["log"]
                stream = log_path.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                task.update(status="running", pid=proc.pid, started=now(), command=cmd)
                active[task["key"]] = (proc, stream, task)
                free_mib -= reserve_mib
                print(f"{now()} started    {task['key']} pid={proc.pid}", flush=True)
                _save_state(study_root, state)

        if active or any(t["status"] == "pending" for t in tasks):
            time.sleep(10)

    failures = [t for t in tasks if t["status"] == "failed"]
    state["status"] = "completed" if not failures else "finished_with_failures"
    state["finished"] = now()
    _save_state(study_root, state)
    summarize_study(study_root, stages=stages)
    print(f"{now()} queue finished: status={state['status']} failures={len(failures)}", flush=True)
    return 0 if not failures else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", default="runs/hdnrnet_study")
    parser.add_argument(
        "--stages",
        default=",".join(STAGE_ORDER),
        help="Comma-separated stages to run: main,ablation,fewshot,sensitivity_core,sensitivity_cmnr",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--reserve-mib", type=int, default=3500)
    parser.add_argument("--skip-complexity", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    study_root = (ROOT / args.study_root).resolve()
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    for stage in stages:
        if stage not in ALL_STAGES:
            parser.error(f"Unknown stage {stage!r}; choose from {ALL_STAGES}")
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")

    if args.summarize:
        path = summarize_study(study_root, stages=stages)
        print(f"wrote summary: {path}")
        return
    if args.benchmark_only:
        run_complexity_benchmark(study_root, gpu=args.gpu)
        return

    tasks = make_study_tasks(study_root, stages=stages)
    if args.dry_run:
        by_stage: dict[str, int] = {}
        for t in tasks:
            by_stage[t["stage"]] = by_stage.get(t["stage"], 0) + 1
        print(json.dumps({"total_tasks": len(tasks), "by_stage": by_stage, "tasks": tasks}, indent=2))
        return

    raise SystemExit(
        run_queue(
            study_root=study_root,
            stages=stages,
            gpu=args.gpu,
            workers=args.workers,
            reserve_mib=args.reserve_mib,
            run_complexity=not args.skip_complexity,
        )
    )


if __name__ == "__main__":
    main()
