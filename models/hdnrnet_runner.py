"""Training, evaluation, and map-rendering runner for HDNRNet under mghofnet-v1."""
from __future__ import annotations

from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from baselines.data import PatchDataset, load_dataset
from baselines.io import ensure_dir, load_yaml, save_json, save_yaml
from baselines.map_selection import select_map_run
from baselines.prediction import infer_full_image, predict_labeled_samples
from baselines.protocol import effective_dataset_config, prepare_training_config
from baselines.split import split_from_config
from baselines.training import build_optimizer_scheduler, record_protocol, set_seed, train_epoch
from models.hdnrnet import FUSION_MODES, MODALITIES, HDNRNet

DEFAULT_PALETTE = {
    "background": [0, 0, 0],
    "colors": [
        [62, 69, 191],
        [224, 190, 82],
        [158, 219, 74],
        [77, 214, 83],
        [63, 197, 153],
        [174, 205, 45],
        [181, 77, 218],
        [255, 250, 0],
    ],
}


def classification_metrics(prediction: np.ndarray, target: np.ndarray, n_classes: int) -> dict:
    mask = (target >= 0) & (target < n_classes) & (prediction >= 0) & (prediction < n_classes)
    t = target[mask].astype(np.int64, copy=False)
    p = prediction[mask].astype(np.int64, copy=False)
    cm = np.bincount(t * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    total = int(np.sum(cm))
    oa = float(np.trace(cm) / total) if total else 0.0
    class_acc = np.zeros(n_classes, dtype=np.float64)
    for i in range(n_classes):
        row_sum = int(np.sum(cm[i, :]))
        class_acc[i] = cm[i, i] / row_sum if row_sum else 0.0
    pe = float(np.sum(np.sum(cm, axis=0) * np.sum(cm, axis=1))) / float(total * total) if total else 0.0
    kappa = (oa - pe) / (1.0 - pe) if (1.0 - pe) else 0.0
    return {
        "confusion_matrix": cm.tolist(),
        "oa": oa * 100.0,
        "aa": float(np.mean(class_acc) * 100.0),
        "kappa": float(kappa * 100.0),
        "class_acc": (class_acc * 100.0).tolist(),
    }


def aggregate_metrics(results: list[dict]) -> dict:
    aggregate = {}
    for key in ["oa", "aa", "kappa"]:
        values = np.asarray([item[key] for item in results], dtype=np.float64)
        aggregate[f"{key}_mean"] = float(np.mean(values))
        aggregate[f"{key}_std"] = float(np.std(values))
    return aggregate


def save_label_outputs(label_map: np.ndarray, output_prefix: str | Path, palette: dict | None = None) -> list[Path]:
    output_prefix = Path(output_prefix)
    tif_path = output_prefix.with_suffix(".tif")
    png_path = output_prefix.with_suffix(".png")
    ensure_dir(output_prefix.parent)
    imageio.imwrite(tif_path, label_map.astype(np.uint8))
    palette = palette or DEFAULT_PALETTE
    colors = [palette.get("background", [0, 0, 0])] + palette.get("colors", DEFAULT_PALETTE["colors"])
    rgb = np.zeros(label_map.shape + (3,), dtype=np.uint8)
    for value, color in enumerate(colors):
        rgb[label_map == value] = np.asarray(color, dtype=np.uint8)
    imageio.imwrite(png_path, rgb)
    return [tif_path, png_path]


def resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested {device_name}, but CUDA is unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_name)


def build_model(config: dict, num_classes: int) -> HDNRNet:
    fusion_mode = str(config.get("fusion_mode", "spatial"))
    if fusion_mode not in FUSION_MODES:
        raise ValueError(f"Unsupported fusion_mode {fusion_mode!r}; expected one of {FUSION_MODES}")
    modality = str(config.get("modality", "both"))
    if modality not in MODALITIES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {MODALITIES}")
    return HDNRNet(
        num_classes=num_classes,
        patch_size=int(config["patch_size"]),
        spectral_channels=int(config.get("spectral_channels", 10)),
        sar_channels=int(config.get("sar_channels", 4)),
        dim=int(config.get("dim", 64)),
        depth=int(config.get("depth", 2)),
        groups=int(config.get("groups", 8)),
        fusion_mode=fusion_mode,
        modality=modality,
        use_stem=bool(config.get("use_stem", True)),
        context_kernel=int(config.get("context_kernel", 7)),
        center_prior=float(config.get("center_prior", 3.5)),
        use_boundary_mask=bool(config.get("use_boundary_mask", True)),
        raw_logits=bool(config.get("raw_logits", False)),
    )


def load_model(config: dict, labels: list[str], checkpoint: Path, device: torch.device) -> HDNRNet:
    model = build_model(config, len(labels)).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if any(k.startswith(("net.private.", "private.")) for k in state):
        state = HDNRNet.convert_ls_spatial_state_dict(state, dim=model.dim)
    model.load_state_dict(state)
    return model.eval()


def next_run_dir(output_root: str | Path, dataset_name: str, fusion_mode: str = "spatial") -> Path:
    model_tag = "hdnrnet" if fusion_mode == "spatial" else f"hdnrnet_{fusion_mode}"
    root = Path(output_root) / model_tag / dataset_name
    ensure_dir(root)
    return root / f"run_{len([path for path in root.glob('run_*') if path.is_dir()]) + 1:03d}"


def _log(message: str, log_file: Path) -> None:
    print(message)
    with log_file.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def train_one_run(
    config: dict,
    image: np.ndarray,
    gt: np.ndarray,
    labels: list[str],
    run_dir: Path,
    run_index: int,
    seed: int,
    device: torch.device,
) -> dict:
    set_seed(seed)
    train_gt, test_gt = split_from_config(gt, config, seed)
    ensure_dir(run_dir / "splits")
    np.savez_compressed(run_dir / "splits" / f"run_{run_index}.npz", train_gt=train_gt, test_gt=test_gt)

    patch_size = int(config["patch_size"])
    train_loader = DataLoader(
        PatchDataset(image, train_gt, patch_size, data_aug=bool(config.get("data_aug", True)), pad_mode=config["pad_mode"]),
        batch_size=int(config["batch_size"]),
        shuffle=True,
    )

    model = build_model(config, len(labels)).to(device)
    optimizer, scheduler = build_optimizer_scheduler(model, config)
    checkpoint_dir = ensure_dir(run_dir / "checkpoints" / f"run_{run_index}")
    log_file = run_dir / "log.txt"

    epochs = int(config["epochs"])
    save_intermediate = bool(config.get("save_intermediate_checkpoints", True))
    train_start = time.perf_counter()
    for epoch in tqdm(range(1, epochs + 1), desc=f"run {run_index}"):
        loss_value = train_epoch(model, train_loader, optimizer, device, config)
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            _log(f"run={run_index} epoch={epoch} loss={loss_value:.6f}", log_file)
        if save_intermediate and epoch % 10 == 0:
            torch.save(model.state_dict(), checkpoint_dir / "model.pth")
    train_seconds = time.perf_counter() - train_start

    final_checkpoint = checkpoint_dir / "model_best.pth"
    torch.save(model.state_dict(), final_checkpoint)
    parameters = sum(p.numel() for p in model.parameters())
    model = load_model(config, labels, final_checkpoint, device)
    test_config = {**config, "eval": {"batch_size": int(config.get("test_batch_size", 1024))}}
    test_start = time.perf_counter()
    prediction = predict_labeled_samples(model, image, test_gt, test_config, device)
    test_seconds = time.perf_counter() - test_start
    metrics = classification_metrics(prediction, test_gt, len(labels))
    metrics.update(
        {
            "run": run_index,
            "seed": seed,
            "class_names": labels,
            "parameters": parameters,
            "train_seconds": round(train_seconds, 3),
            "test_seconds": round(test_seconds, 3),
        }
    )
    save_json(metrics, run_dir / f"metrics_run_{run_index}.json")
    return metrics


def _apply_overrides(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if key == "split":
            base[key] = dict(value)
        elif isinstance(value, dict) and isinstance(base.get(key), dict):
            _apply_overrides(base[key], value)
        else:
            base[key] = value
    return base


def run_training(
    config_path: str | Path,
    fusion_mode: str | None = None,
    overrides: dict | None = None,
    run_dir: str | Path | None = None,
) -> Path:
    raw_config = load_yaml(config_path)
    if fusion_mode is not None:
        raw_config["fusion_mode"] = fusion_mode
    if overrides:
        _apply_overrides(raw_config, overrides)
    config = prepare_training_config(raw_config)
    dataset_config = effective_dataset_config(load_yaml(config["dataset_config"]), config)
    target_dir = (
        Path(run_dir)
        if run_dir is not None
        else next_run_dir(config.get("output_root", "runs_fewshot/fs50"), config["dataset"], config.get("fusion_mode", "spatial"))
    )
    ensure_dir(target_dir)
    save_yaml(config, target_dir / "config.yaml")
    record_protocol(config, dataset_config, target_dir)

    image, gt, labels = load_dataset(dataset_config)
    device = resolve_device(config.get("device", "cuda:0"))
    _log(
        f"dataset={config['dataset']} fusion_mode={config.get('fusion_mode', 'spatial')} "
        f"modality={config.get('modality', 'both')} patch={config['patch_size']} "
        f"dim={config.get('dim', 64)} depth={config.get('depth', 2)} groups={config.get('groups', 8)} "
        f"image_shape={image.shape} labels={len(labels)}",
        target_dir / "log.txt",
    )
    _log(f"device={device} run_dir={target_dir}", target_dir / "log.txt")

    seeds = list(config["seeds"])[: int(config["num_runs"])]
    results = []
    for run_index, seed in enumerate(seeds):
        result = train_one_run(config, image, gt, labels, target_dir, run_index, int(seed), device)
        results.append(result)
        _log(f"run={run_index} oa={result['oa']:.2f} aa={result['aa']:.2f} kappa={result['kappa']:.2f}", target_dir / "log.txt")
    save_json({"runs": results, "aggregate": aggregate_metrics(results) if len(results) > 1 else None}, target_dir / "metrics.json")
    return target_dir


def evaluate_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    config = load_yaml(run_dir / "config.yaml")
    dataset_config = load_yaml(run_dir / "dataset_config.yaml" if (run_dir / "dataset_config.yaml").exists() else config["dataset_config"])
    image, _, labels = load_dataset(effective_dataset_config(dataset_config, config))
    device = resolve_device(config.get("device", "cuda:0"))
    results = []
    for split_file in sorted((run_dir / "splits").glob("run_*.npz")):
        run_index = int(split_file.stem.split("_")[-1])
        model = load_model(config, labels, run_dir / "checkpoints" / f"run_{run_index}" / "model_best.pth", device)
        with np.load(split_file) as split:
            test_gt = split["test_gt"].copy()
        prediction = predict_labeled_samples(
            model, image, test_gt,
            {**config, "eval": {"batch_size": int(config.get("test_batch_size", 1024))}},
            device,
        )
        metrics = classification_metrics(prediction, test_gt, len(labels))
        metrics["run"] = run_index
        metrics["class_names"] = labels
        results.append(metrics)
    output = {"runs": results, "aggregate": aggregate_metrics(results) if len(results) > 1 else None}
    save_json(output, run_dir / "eval_metrics.json")
    return output


def save_labeled_maps(run_dir: str | Path, run_index: int | str = "best") -> dict:
    run_dir = Path(run_dir)
    selection = select_map_run(run_dir, run_index)
    chosen = selection["run"]
    config = load_yaml(run_dir / "config.yaml")
    dataset_config = load_yaml(run_dir / "dataset_config.yaml" if (run_dir / "dataset_config.yaml").exists() else config["dataset_config"])
    image, gt, labels = load_dataset(effective_dataset_config(dataset_config, config))
    device = resolve_device(config.get("device", "cuda:0"))
    model = load_model(config, labels, run_dir / "checkpoints" / f"run_{chosen}" / "model_best.pth", device)
    eval_config = config.get("eval", {})
    palette = config.get("palette")

    prediction = predict_labeled_samples(model, image, gt, config, device)
    mask = gt >= 0
    labeled_gt = np.zeros_like(gt, dtype=np.uint8)
    labeled_prediction = np.zeros_like(gt, dtype=np.uint8)
    labeled_gt[mask] = gt[mask].astype(np.uint8) + 1
    labeled_prediction[mask] = prediction[mask].astype(np.uint8) + 1

    output = {"mode": "labeled", **selection, "labeled_count": int(mask.sum())}
    paths = {}
    if eval_config.get("save_labeled_maps", True):
        gt_paths = save_label_outputs(labeled_gt, run_dir / "labeled_gt", palette)
        pred_paths = save_label_outputs(labeled_prediction, run_dir / "labeled_prediction", palette)
        paths = {
            "labeled_gt": [str(path) for path in gt_paths],
            "labeled_prediction": [str(path) for path in pred_paths],
        }
    output["outputs"] = paths
    save_json(output, run_dir / "labeled_map_info.json")
    return output


def save_full_map(run_dir: str | Path, run_index: int | str = "best", output_prefix: str | Path | None = None) -> list[Path]:
    run_dir = Path(run_dir)
    selection = select_map_run(run_dir, run_index)
    chosen = selection["run"]
    config = load_yaml(run_dir / "config.yaml")
    dataset_config = load_yaml(run_dir / "dataset_config.yaml" if (run_dir / "dataset_config.yaml").exists() else config["dataset_config"])
    image, _, labels = load_dataset(effective_dataset_config(dataset_config, config))
    device = resolve_device(config.get("device", "cuda:0"))
    model = load_model(config, labels, run_dir / "checkpoints" / f"run_{chosen}" / "model_best.pth", device)
    probabilities = infer_full_image(
        model,
        image,
        int(config["patch_size"]),
        len(labels),
        device,
        batch_size=int(config.get("infer", {}).get("batch_size", 1024)),
        config=config,
    )
    prediction = np.argmax(probabilities, axis=-1).astype(np.uint8) + 1
    prefix = Path(output_prefix) if output_prefix else run_dir / "full_prediction"
    paths = save_label_outputs(prediction, prefix, config.get("palette"))
    save_json({"mode": "full", **selection, "outputs": [str(path) for path in paths]}, prefix.parent / (prefix.name + "_info.json"))
    return paths
