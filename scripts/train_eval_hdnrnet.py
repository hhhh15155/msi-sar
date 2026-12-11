"""Train HDNRNet under the unified mghofnet-v1 protocol and render labeled maps."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.hdnrnet import FUSION_MODES


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HDNRNet and report test metrics.")
    parser.add_argument("--config", default="configs/hdnrnet_yrd_fs50.yaml")
    parser.add_argument("--fusion-mode", choices=FUSION_MODES, default=None,
                        help="Optional ablation override: spatial (default), global, or mean.")
    args = parser.parse_args()

    from baselines.io import load_yaml
    from models.hdnrnet_runner import run_training, save_labeled_maps

    run_dir = run_training(args.config, fusion_mode=args.fusion_mode)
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
