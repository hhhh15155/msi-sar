"""Train the registered MSI–SAR candidates on verified main-experiment splits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader

from baselines.data import PatchDataset, load_dataset
from baselines.io import load_yaml, resolve_path, save_json, save_yaml
from baselines.map_selection import select_map_run
from baselines.m2heat.infer import save_label_outputs
from baselines.m2heat.metrics import aggregate_metrics, classification_metrics
from baselines.optical_sar import OPTICAL_SAR_VARIANTS
from baselines.prediction import predict_labeled_samples
from baselines.protocol import effective_dataset_config, prepare_training_config
from baselines.split import split_from_config
from baselines.training import build_optimizer_scheduler, record_protocol, set_seed, train_epoch
from models.msi_sar_candidates import MSISARCandidate, VARIANTS as BACKBONE_VARIANTS
from models.msi_sar_representation import MSISARRepresentationCandidate, REPRESENTATION_VARIANTS, representation_recipe
from models.msi_sar_residual import MSISARResidualCandidate, RESIDUAL_VARIANTS, residual_recipe
from models.msi_sar_spatial import MSISARSpatialCandidate, SPATIAL_VARIANTS


CUSTOM_OBJECTIVE_VARIANTS = RESIDUAL_VARIANTS + REPRESENTATION_VARIANTS
VARIANTS = BACKBONE_VARIANTS + SPATIAL_VARIANTS + OPTICAL_SAR_VARIANTS + CUSTOM_OBJECTIVE_VARIANTS
MAIN_CONFIGS = {
    "yrd": "configs/m2heat_yrd_fs50.yaml",
    "yrd2509new": "configs/m2heat_yrd2509new_fs50.yaml",
    "grss07": "configs/m2heat_grss07_custom.yaml",
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(data, path):
    temporary = path.with_suffix(".json.tmp")
    save_json(data, temporary)
    temporary.replace(path)


def _make_model(config, classes):
    variant = config["variant"]
    if variant in OPTICAL_SAR_VARIANTS:
        from baselines.optical_sar.model import OpticalSARBaseline

        return OpticalSARBaseline(variant, config["spectral_channels"], config["sar_channels"],
                                  config["patch_size"], len(classes))
    if variant in RESIDUAL_VARIANTS:
        model_class = MSISARResidualCandidate
    elif variant in REPRESENTATION_VARIANTS:
        model_class = MSISARRepresentationCandidate
    elif variant in SPATIAL_VARIANTS:
        model_class = MSISARSpatialCandidate
    else:
        model_class = MSISARCandidate
    return model_class(variant, config["spectral_channels"], config["sar_channels"],
                       config["patch_size"], len(classes))


def _config(dataset, variant):
    path = MAIN_CONFIGS[dataset]
    if variant in OPTICAL_SAR_VARIANTS:
        path = path.replace("m2heat_", "optical_sar_", 1)
    base = load_yaml(resolve_path(path))
    base.pop("output_root", None)
    family = "optical_sar" if variant in OPTICAL_SAR_VARIANTS else "msi_sar_candidate"
    if variant in RESIDUAL_VARIANTS:
        family = "m2heat_residual"
        base.update(residual_recipe(variant))
    elif variant in REPRESENTATION_VARIANTS:
        family = "m2heat_representation"
        base.update(representation_recipe(variant))
    return prepare_training_config({**base, "model": family, "variant": variant})


def _reference_path(reference, dataset, seed):
    if (reference / dataset).is_dir():
        return reference / dataset / f"seed_{seed}" / "split.npz"
    group = "grss07_custom" if dataset == "grss07" else "fs50"
    unified = reference / group / "m2heat" / dataset / "run_001"
    reference_seeds = load_yaml(unified / "config.yaml")["seeds"]
    if reference_seeds.count(seed) != 1:
        raise ValueError(f"Expected a single run for seed {seed} in {unified}")
    return unified / "splits" / f"run_{reference_seeds.index(seed)}.npz"


def _verified_splits(labels, config, reference):
    for seed in config["seeds"]:
        path = _reference_path(reference, config["dataset"], seed)
        train, test = split_from_config(labels, config, seed)
        with np.load(path) as archived:
            if not np.array_equal(archived["train_gt"], train) or not np.array_equal(archived["test_gt"], test):
                raise ValueError(f"Main experiment split differs from {path}")
        print(f"stage=split_verified dataset={config['dataset']} seed={seed} train={(train >= 0).sum()}"
              f" test={(test >= 0).sum()}", flush=True)


def _restore(config, classes, path, device):
    model = _make_model(config, classes).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def _fit_seed(config, image, train, test, classes, index, seed, attempt, device):
    set_seed(seed)
    data = PatchDataset(image, train, config["patch_size"], data_aug=config["data_aug"],
                        pad_mode=config["pad_mode"])
    loader = DataLoader(data, batch_size=config["batch_size"], shuffle=True)
    model = _make_model(config, classes).to(device)
    optimizer, scheduler = build_optimizer_scheduler(model, config)
    description = f"dataset={config['dataset']} variant={config['variant']} seed={seed}"
    epochs = config["epochs"]
    batch_loss = model.batch_objective if config["variant"] in CUSTOM_OBJECTIVE_VARIANTS else None
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, optimizer, device, config, batch_loss=batch_loss)
        scheduler.step()
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite training loss at epoch {epoch} for {description}")
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f"{description} stage=train epoch={epoch}/{epochs} loss={loss:.6f}", flush=True)

    checkpoint = attempt / "model_final.pth"
    torch.save(model.state_dict(), checkpoint)
    parameters = sum(p.numel() for p in model.parameters())
    del model, batch_loss, optimizer, scheduler, loader, data
    model = _restore(config, classes, checkpoint, device)
    print(f"{description} stage=test", flush=True)
    test_config = {**config, "eval": {"batch_size": config["test_batch_size"]}}
    predictions = predict_labeled_samples(model, image, test, test_config, device)
    metrics = classification_metrics(predictions, test, len(classes))
    result = {**metrics, "run": index, "seed": seed, "class_names": classes, "parameters": parameters,
              "test_count": int((test >= 0).sum()), "checkpoint": str(checkpoint)}
    _write_json(result, attempt / "metrics.json")
    print(f"{description} stage=seed_completed oa={metrics['oa']:.4f}", flush=True)
    return result


def _draw_labels(directory, config, image, labels, classes, device, results):
    selection = select_map_run(directory, config["eval"]["run_index"])
    checkpoint = Path(results[selection["run"]]["checkpoint"])
    model = _restore(config, classes, checkpoint, device)
    prediction = predict_labeled_samples(model, image, labels, config, device)
    paths = save_label_outputs((prediction + 1).astype(np.uint8), directory / "labeled_prediction",
                               config.get("palette"))
    _write_json({**selection, "scope": "all labeled pixels", "labeled_count": int((labels >= 0).sum()),
                 "checkpoint": str(checkpoint), "outputs": [str(path) for path in paths]},
                directory / "labeled_map_info.json")


def _run_variant(config, dataset_config, image, labels, classes, directory, reference, device):
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.yaml"
    if config_path.exists():
        if load_yaml(config_path) != config or load_yaml(directory / "dataset_config.yaml") != dataset_config:
            raise ValueError(f"Existing run snapshots differ at {directory}")
    else:
        save_yaml(config, config_path)
        record_protocol(config, dataset_config, directory)
        save_json({"reference_splits": str(reference), "initialization": "from scratch",
                   "host": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)},
                  directory / "run_info.json")

    results = []
    for index, seed in enumerate(config["seeds"]):
        seed_dir = directory / f"seed_{seed}"
        attempts = sorted(seed_dir.glob("attempt_*"))
        completed = [path / "metrics.json" for path in attempts if (path / "metrics.json").is_file()]
        if completed:
            if len(completed) != 1:
                raise ValueError(f"Multiple completed attempts for {seed_dir}")
            result = _read_json(completed[0])
            if result["run"] != index or result["seed"] != seed or not Path(result["checkpoint"]).is_file():
                raise ValueError(f"Saved result identity or checkpoint differs at {seed_dir}")
            results.append(result)
            continue
        train, test = split_from_config(labels, config, seed)
        attempt = seed_dir / f"attempt_{len(attempts) + 1:03d}"
        attempt.mkdir(parents=True)
        np.savez_compressed(attempt / "split.npz", train_gt=train, test_gt=test)
        results.append(_fit_seed(config, image, train, test, classes, index, seed, attempt, device))

    _write_json({"runs": results, "aggregate": aggregate_metrics(results)}, directory / "metrics.json")
    if config["eval"].get("save_labeled_maps", True) and not (directory / "labeled_map_info.json").exists():
        _draw_labels(directory, config, image, labels, classes, device, results)
    print(f"stage=job_completed dataset={config['dataset']} variant={config['variant']} output={directory}", flush=True)


def _parse_job(value):
    dataset, delimiter, variant = value.partition(":")
    if not delimiter or dataset not in MAIN_CONFIGS or variant not in VARIANTS:
        raise argparse.ArgumentTypeError("Expected DATASET:VARIANT from the MSI–SAR main experiment")
    return dataset, variant


def _execute_job(config, dataset_config, image, labels, classes, directory, reference):
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / "status.json"
    identity = {"dataset": config["dataset"], "variant": config["variant"]}
    with FileLock(str(directory / ".job.lock"), timeout=0):
        _write_json({**identity, "status": "running"}, status)
        try:
            _run_variant(config, dataset_config, image, labels, classes, directory, reference,
                         torch.device(config["device"]))
        except Exception as exc:
            _write_json({**identity, "status": "failed", "error": str(exc)}, status)
            raise
        _write_json({**identity, "status": "completed"}, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=_parse_job, nargs="+", required=True, metavar="DATASET:VARIANT")
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True,
                        help="M2Heat P split archive or the runs_fewshot directory")
    parser.add_argument("--check-splits-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.job)) != len(args.job):
        parser.error("Each dataset and variant pair can appear only once in a queue")

    reference = args.reference_root.resolve()
    batch = args.batch_dir.resolve()
    print(f"stage=queue jobs={args.job} output={batch}", flush=True)
    if not args.check_splits_only and not torch.cuda.is_available():
        raise RuntimeError("Main experiment queues require an available CUDA device")
    active_dataset = None
    verified = set()
    failed = []
    for dataset, variant in args.job:
        if args.check_splits_only and dataset in verified:
            continue
        config = _config(dataset, variant)
        directory = batch / dataset / variant
        try:
            if dataset != active_dataset:
                active_dataset = None
                dataset_config = effective_dataset_config(load_yaml(resolve_path(config["dataset_config"])), config)
                if config["spectral_channels"] + config["sar_channels"] != dataset_config["num_channels"]:
                    raise ValueError(f"Unexpected MSI and SAR channel counts for {dataset}")
                image, labels, classes = load_dataset(dataset_config)
                if dataset not in verified:
                    _verified_splits(labels, config, reference)
                    verified.add(dataset)
                active_dataset = dataset
            if not args.check_splits_only:
                _execute_job(config, dataset_config, image, labels, classes, directory, reference)
        except Exception:
            traceback.print_exc()
            failed.append((dataset, variant))
    if failed:
        raise SystemExit(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
