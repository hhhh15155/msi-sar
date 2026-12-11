"""Train HDNRNet under the unified mghofnet-v1 protocol and render labeled maps."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.hdnrnet import FUSION_MODES, MODALITIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HDNRNet and report test metrics.")
    parser.add_argument("--config", default="configs/hdnrnet_yrd_fs50.yaml")
    parser.add_argument("--fusion-mode", choices=FUSION_MODES, default=None,
                        help="Optional fusion ablation override.")
    parser.add_argument("--modality", choices=MODALITIES, default=None,
                        help="Optional modality ablation override: both, msi_only, sar_only.")
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--groups", type=int, default=None)
    parser.add_argument("--context-kernel", type=int, default=None)
    parser.add_argument("--center-prior", type=float, default=None)
    parser.add_argument("--no-stem", action="store_true", help="Replace 2-layer 3x3 MSSE stem with zero-pad projection.")
    parser.add_argument("--no-boundary-mask", action="store_true", help="Disable CMNR out-of-bounds -inf mask.")
    parser.add_argument("--train-count-per-class", type=int, default=None,
                        help="Override split to fixed balanced train_count_per_class (for few-shot sensitivity).")
    parser.add_argument("--run-dir", default=None, help="Explicit output directory for ablation/sensitivity runs.")
    parser.add_argument("--skip-maps", action="store_true", help="Skip rendering labeled prediction maps after test eval.")
    parser.add_argument("--no-intermediate-ckpts", action="store_true", help="Only save final epoch checkpoint.")
    args = parser.parse_args()

    from baselines.io import load_yaml
    from models.hdnrnet_runner import run_training, save_labeled_maps

    overrides: dict = {}
    for key, value in (
        ("modality", args.modality),
        ("patch_size", args.patch_size),
        ("dim", args.dim),
        ("depth", args.depth),
        ("groups", args.groups),
        ("context_kernel", args.context_kernel),
        ("center_prior", args.center_prior),
    ):
        if value is not None:
            overrides[key] = value
    if args.no_stem:
        overrides["use_stem"] = False
    if args.no_boundary_mask:
        overrides["use_boundary_mask"] = False
    if args.train_count_per_class is not None:
        overrides["split"] = {
            "method": "fixed_train_counts",
            "train_count_per_class": int(args.train_count_per_class),
        }
    if args.skip_maps:
        overrides["eval"] = {"enabled": False, "save_labeled_maps": False}
    if args.no_intermediate_ckpts:
        overrides["save_intermediate_checkpoints"] = False

    run_dir = run_training(
        args.config,
        fusion_mode=args.fusion_mode,
        overrides=overrides or None,
        run_dir=args.run_dir,
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    print(f"finished: {run_dir}")
    for result in metrics["runs"]:
        print("run={run} seed={seed} OA={oa:.2f} AA={aa:.2f} Kappa={kappa:.2f}".format(**result))
        for class_name, class_acc in zip(result["class_names"], result["class_acc"]):
            print(f"  {class_name}: {class_acc:.2f}")

    aggregate = metrics.get("aggregate")
    if aggregate:
        print(
            "mean OA={oa_mean:.2f}+-{oa_std:.2f} AA={aa_mean:.2f}+-{aa_std:.2f} "
            "Kappa={kappa_mean:.2f}+-{kappa_std:.2f}".format(**aggregate)
        )

    run_config_path = run_dir / "config.yaml"
    eval_config = load_yaml(run_config_path).get("eval", {}) if run_config_path.exists() else {}
    if eval_config.get("enabled", True):
        eval_output = save_labeled_maps(run_dir, run_index=eval_config.get("run_index", "best"))
        print(f"selected run for labeled maps: {eval_output['run']} seed={eval_output['seed']}")
        for group, paths in eval_output.get("outputs", {}).items():
            for path in paths:
                print(f"{group}: {path}")


if __name__ == "__main__":
    main()
