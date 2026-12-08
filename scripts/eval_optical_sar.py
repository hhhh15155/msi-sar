"""Re-evaluate or render a completed run of an adapted optical–SAR model."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from baselines.data import load_dataset
from baselines.io import load_yaml, save_json
from baselines.map_selection import select_map_run
from baselines.m2heat.infer import save_label_outputs
from baselines.m2heat.metrics import aggregate_metrics, classification_metrics
from baselines.prediction import infer_full_image, predict_labeled_samples
from baselines.protocol import effective_dataset_config
from scripts.train_eval_msi_sar_candidates import _draw_labels, _read_json, _restore


def evaluate(run_dir: Path, mode: str, device_name: str | None) -> Path:
    run_dir = run_dir.resolve()
    config = load_yaml(run_dir / "config.yaml")
    if config.get("model") != "optical_sar":
        raise ValueError("Expected a run from an optical–SAR adaptation")
    results = _read_json(run_dir / "metrics.json")["runs"]
    if [result["seed"] for result in results] != config["seeds"]:
        raise ValueError("Expected all configured seeds in the saved result")
    device = torch.device(device_name or config["device"])
    data_config = effective_dataset_config(load_yaml(run_dir / "dataset_config.yaml"), config)
    image, labels, classes = load_dataset(data_config)

    if mode == "labeled":
        _draw_labels(run_dir, config, image, labels, classes, device, results)
        return run_dir / "labeled_map_info.json"
    if mode == "full":
        selection = select_map_run(run_dir, config["eval"]["run_index"])
        checkpoint = Path(results[selection["run"]]["checkpoint"])
        model = _restore(config, classes, checkpoint, device)
        scores = infer_full_image(model, image, config["patch_size"], len(classes), device,
                                  batch_size=config["infer"]["batch_size"], config=config)
        paths = save_label_outputs((scores.argmax(axis=-1) + 1).astype(np.uint8),
                                   run_dir / "full_prediction", config.get("palette"))
        output = run_dir / "full_map_info.json"
        save_json({**selection, "outputs": [str(path) for path in paths]}, output)
        return output

    test_config = {**config, "eval": {"batch_size": config["test_batch_size"]}}
    evaluated = []
    for result in results:
        checkpoint = Path(result["checkpoint"])
        with np.load(checkpoint.with_name("split.npz")) as split:
            test = split["test_gt"]
        model = _restore(config, classes, checkpoint, device)
        prediction = predict_labeled_samples(model, image, test, test_config, device)
        metrics = classification_metrics(prediction, test, len(classes))
        evaluated.append({**metrics, "run": result["run"], "seed": result["seed"], "class_names": classes})
    output = run_dir / "eval_metrics.json"
    save_json({"runs": evaluated, "aggregate": aggregate_metrics(evaluated)}, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("test", "labeled", "full"), default="test")
    parser.add_argument("--device", help="Override the saved device for evaluation")
    args = parser.parse_args()
    print(evaluate(args.run_dir, args.mode, args.device))


if __name__ == "__main__":
    main()
