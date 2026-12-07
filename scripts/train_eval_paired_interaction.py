"""Fit independent streams, cross-fit teachers, and compare four joint corrections."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from baselines.data import PatchDataset, load_dataset
from baselines.io import load_yaml, resolve_path, save_json, save_yaml
from baselines.m2heat.infer import save_label_outputs
from baselines.m2heat.metrics import aggregate_metrics, classification_metrics
from baselines.map_selection import select_map_run
from baselines.prediction import _predictions
from baselines.protocol import effective_dataset_config, prepare_training_config
from baselines.split import split_from_config
from baselines.training import build_optimizer_scheduler, record_protocol, set_seed, train_epoch
from models.paired_interaction import JOINT_HEADS, VARIANTS, PairedEncoder, PairedInteraction


PROTOCOL_CONFIGS = {
    "yrd": "configs/m2heat_yrd_fs50.yaml",
    "yrd2509new": "configs/m2heat_yrd2509new_fs50.yaml",
    "grss07": "configs/m2heat_grss07_custom.yaml",
}
INTERACTION = {"width": 56, "rank": 16, "folds": 2, "pair_weight": 0.5, "swap_per_class": 64}


class ExperimentReadouts(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, patch):
        return self.model.forward_variants(patch)


def _new_encoder(config, num_classes):
    return PairedEncoder(config["spectral_channels"], config["sar_channels"], num_classes,
                         config["patch_size"], config["interaction"]["width"])


def _patches(image, gt, config, *, augment=False):
    return PatchDataset(image, gt, config["patch_size"], data_aug=augment,
                        pad_mode=config["pad_mode"])


def _unimodal_ce(logits, target):
    return F.cross_entropy(logits.flatten(0, 1), target.repeat_interleave(2))


def _fit_encoder(image, labels, config, seed, device, num_classes, stage):
    set_seed(seed)
    encoder = _new_encoder(config, num_classes).to(device)
    loader = DataLoader(_patches(image, labels, config, augment=config["data_aug"]),
                        batch_size=config["batch_size"], shuffle=True)
    optimizer, scheduler = build_optimizer_scheduler(encoder, config)
    for epoch in range(1, config["epochs"] + 1):
        loss = train_epoch(encoder, loader, optimizer, device, config, criterion=_unimodal_ce)
        scheduler.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == config["epochs"]:
            print(f"seed={seed} stage={stage} epoch={epoch} loss={loss:.5f}", flush=True)
    return encoder.eval()


def _stratified_folds(labels, seed, n_folds):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == label))
        if len(rows) < n_folds:
            raise ValueError(f"Class {label} has fewer training labels than folds")
        folds[rows] = np.arange(len(rows)) % n_folds
    return folds


def _mask_from_rows(gt, flat_positions):
    result = np.full_like(gt, -1)
    result.flat[flat_positions] = gt.flat[flat_positions]
    return result


def _flat_coords(coords, shape):
    return np.ravel_multi_index(coords.T, shape)


def _crossfit(image, train_gt, flat, folds, config, seed, device, num_classes):
    predictions = np.empty((len(flat), 2, num_classes), dtype=np.float32)
    for fold in range(config["interaction"]["folds"]):
        held = folds == fold
        fit_gt = _mask_from_rows(train_gt, flat[~held])
        held_gt = _mask_from_rows(train_gt, flat[held])
        teacher = _fit_encoder(image, fit_gt, config, seed, device, num_classes, f"fold_{fold}")
        for coords, scores in _predictions(teacher, image, held_gt, config, device,
                                          config["test_batch_size"]):
            predictions[np.searchsorted(flat, _flat_coords(coords, train_gt.shape))] = scores
        del teacher
    return predictions


@torch.no_grad()
def _training_reference(model, image, train_gt, flat, config, device):
    inputs = _patches(image, train_gt, config)
    rows = np.searchsorted(flat, _flat_coords(inputs.indices - inputs.pad_size, train_gt.shape))
    logits = np.empty((len(flat), 2, model.encoder.num_classes), dtype=np.float32)
    msi_sum = torch.zeros_like(model.msi_ref, dtype=torch.float64)
    sar_sum = torch.zeros_like(model.sar_ref, dtype=torch.float64)
    offset = 0
    for patches, _ in DataLoader(inputs, batch_size=config["test_batch_size"]):
        scores, msi, sar = model.encoder.encode(patches.to(device))
        logits[rows[offset:offset + len(patches)]] = scores.cpu().numpy()
        offset += len(patches)
        msi_sum += msi.sum(dim=0, dtype=torch.float64)
        sar_sum += sar.sum(dim=0, dtype=torch.float64)
    model.msi_ref.copy_(msi_sum / len(flat))
    model.sar_ref.copy_(sar_sum / len(flat))
    return logits


def _competitor(scores, labels):
    truth = F.one_hot(labels, scores.shape[-1]).bool()
    return scores.masked_fill(truth, -torch.inf).argmax(dim=-1)


def _pair_targets(logits, labels):
    additive = torch.from_numpy(logits).sum(dim=1)
    labels = torch.from_numpy(labels)
    rivals = _competitor(additive, labels)
    rows = torch.arange(len(labels))
    margins = additive[rows, labels] - additive[rows, rivals]
    return rivals, margins


def _pair_loss(correction, labels, rivals, margins):
    rows = torch.arange(len(labels), device=labels.device)
    corrected = margins + correction[rows, labels] - correction[rows, rivals]
    return (torch.sigmoid(-margins) * F.softplus(-corrected)).mean()


class CorrectionPatches(Dataset):
    def __init__(self, patches, flat, fitted, crossfit):
        self.patches = patches
        rows = np.searchsorted(flat, _flat_coords(patches.indices - patches.pad_size, patches.label.shape))
        rivals, margins = zip(fitted, crossfit)
        self.rivals = torch.stack(rivals, dim=1)[rows]
        self.margins = torch.stack(margins, dim=1)[rows]

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        patch, target = self.patches[index]
        return patch, target, self.rivals[index], self.margins[index]


def _fit_corrections(model, image, train_gt, flat, fitted, crossfit, config, seed, device):
    set_seed(seed)
    patches = _patches(image, train_gt, config, augment=config["data_aug"])
    loader = DataLoader(CorrectionPatches(patches, flat, fitted, crossfit),
                        batch_size=config["batch_size"], shuffle=True)
    optimizer, scheduler = build_optimizer_scheduler(model.joint, config)
    pair_weight = config["interaction"]["pair_weight"]
    for epoch in range(1, config["epochs"] + 1):
        losses = np.zeros(len(JOINT_HEADS))
        for patches, labels, rivals, margins in loader:
            with torch.no_grad():
                logits, msi, sar = model.encoder.encode(patches.to(device))
                additive = logits.sum(dim=1)
            labels, rivals, margins = labels.to(device), rivals.to(device), margins.to(device)
            corrections = model.corrections(msi, sar)
            batch_losses = [F.cross_entropy(additive + corrections[name], labels) for name in JOINT_HEADS]
            for column, name in enumerate(("in_sample", "crossfit")):
                index = JOINT_HEADS.index(name)
                batch_losses[index] = batch_losses[index] + pair_weight * _pair_loss(
                    corrections[name], labels, rivals[:, column], margins[:, column])
            optimizer.zero_grad()
            torch.stack(batch_losses).sum().backward()
            optimizer.step()
            losses += torch.stack(batch_losses).detach().cpu().numpy()
        scheduler.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == config["epochs"]:
            averages = " ".join(f"{name}={loss / len(loader):.5f}" for name, loss in zip(JOINT_HEADS, losses))
            print(f"seed={seed} stage=joint epoch={epoch} {averages}", flush=True)


def _evaluate(model, image, test_gt, config, device, num_classes):
    predictions, targets = [], []
    for coords, scores in _predictions(ExperimentReadouts(model), image, test_gt, config, device,
                                      config["test_batch_size"]):
        predictions.append(scores.argmax(axis=-1))
        targets.append(test_gt[tuple(coords.T)])
    predictions, targets = np.concatenate(predictions), np.concatenate(targets)
    correct = predictions == targets[:, None]
    additive_ok = correct[:, VARIANTS.index("additive")]
    missed_by_both = ~correct[:, :2].any(axis=1)
    missed_by_all = missed_by_both & ~additive_ok
    metrics = {}
    for index, name in enumerate(VARIANTS):
        valid = correct[:, index]
        metrics[name] = classification_metrics(predictions[:, index], targets, num_classes)
        metrics[name].update({
            "fixed_additive_errors": int((valid & ~additive_ok).sum()),
            "introduced_errors": int((~valid & additive_ok).sum()),
            "correct_when_both_unimodal_wrong": int((valid & missed_by_both).sum()),
            "correct_when_unimodal_and_additive_wrong": int((valid & missed_by_all).sum()),
        })
    return metrics, {"test_count": len(targets), "both_unimodal_wrong": int(missed_by_both.sum()),
                     "unimodal_and_additive_wrong": int(missed_by_all.sum())}


def _same_class_pairs(test_gt, seed, patch_size, num_classes, limit):
    rng = np.random.default_rng(seed)
    anchors, donors = [], []
    for label in range(num_classes):
        coords = np.argwhere(test_gt == label)
        ordered = coords[rng.permutation(len(coords))]
        for anchor in ordered[:limit]:
            distant = np.max(np.abs(ordered - anchor), axis=1) >= patch_size
            possible = np.flatnonzero(distant)
            if possible.size:
                anchors.append(anchor)
                donors.append(ordered[rng.choice(possible)])
    return np.asarray(anchors, dtype=np.int64).reshape(-1, 2), np.asarray(donors, dtype=np.int64).reshape(-1, 2)


@torch.no_grad()
def _swap_diagnostic(model, image, test_gt, config, seed, device, num_classes, run_dir):
    anchors, donors = _same_class_pairs(test_gt, seed, config["patch_size"], num_classes,
                                      config["interaction"]["swap_per_class"])
    if not len(anchors):
        return {"n_pairs": 0, "variants": {}}
    anchor_flat = _flat_coords(anchors, test_gt.shape)
    donor_flat = _flat_coords(donors, test_gt.shape)
    flat = np.union1d(anchor_flat, donor_flat)
    selection = _mask_from_rows(test_gt, flat)
    inputs = _patches(image, selection, config)
    rows = np.argsort(_flat_coords(inputs.indices - inputs.pad_size, test_gt.shape))
    batches = [model.encoder.encode(patches.to(device))
               for patches, _ in DataLoader(inputs, batch_size=config["test_batch_size"])]
    scores, msi, sar = (torch.cat(tensors, dim=0)[rows] for tensors in zip(*batches))
    a = np.searchsorted(flat, anchor_flat)
    d = np.searchsorted(flat, donor_flat)
    paired = model.classify(scores[a], msi[a], sar[a])
    swapped = model.classify(torch.stack((scores[a, 0], scores[d, 1]), dim=1), msi[a], sar[d])
    labels = torch.from_numpy(test_gt[tuple(anchors.T)]).to(device)
    true_class = F.one_hot(labels, num_classes).bool().unsqueeze(1)
    variants = {}
    for name, logits in (("paired", paired), ("swapped", swapped)):
        correct = (logits.argmax(dim=-1) == labels[:, None]).float().mean(dim=0) * 100
        margin = (logits.masked_fill(~true_class, -torch.inf).amax(dim=-1)
                  - logits.masked_fill(true_class, -torch.inf).amax(dim=-1)).mean(dim=0)
        for variant, oa, value in zip(VARIANTS, correct.tolist(), margin.tolist()):
            variants.setdefault(variant, {}).update({f"{name}_oa": oa, f"{name}_margin": value})
    np.savez_compressed(run_dir / "swap_pairs.npz", anchors=anchors, donors=donors, labels=labels.cpu().numpy())
    return {"n_pairs": len(anchors), "variants": variants}


def _load_final(config, num_classes, checkpoint, device):
    model = PairedInteraction(_new_encoder(config, num_classes), config["interaction"]["rank"]).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


def _run_seed(config, image, train_gt, test_gt, class_names, seed, run_dir, device):
    start = perf_counter()
    num_classes = len(class_names)
    flat = np.flatnonzero(train_gt >= 0)
    labels = train_gt.flat[flat]
    folds = _stratified_folds(labels, seed, config["interaction"]["folds"])
    np.savez_compressed(run_dir / "split.npz", train_gt=train_gt, test_gt=test_gt)
    crossfit = _crossfit(image, train_gt, flat, folds, config, seed, device, num_classes)
    encoder = _fit_encoder(image, train_gt, config, seed, device, num_classes, "all_train")
    model = PairedInteraction(encoder, config["interaction"]["rank"]).to(device)
    model.freeze_encoder()
    fitted = _training_reference(model, image, train_gt, flat, config, device)
    np.savez_compressed(run_dir / "training_evidence.npz", coords=np.column_stack(np.unravel_index(flat, train_gt.shape)),
                        labels=labels, folds=folds, crossfit_logits=crossfit, fitted_logits=fitted)
    _fit_corrections(model, image, train_gt, flat, _pair_targets(fitted, labels),
                     _pair_targets(crossfit, labels), config, seed, device)
    checkpoint = run_dir / "model_final.pth"
    torch.save(model.state_dict(), checkpoint)
    model = _load_final(config, num_classes, checkpoint, device)
    print(f"seed={seed} stage=test", flush=True)
    variants, support = _evaluate(model, image, test_gt, config, device, num_classes)
    swap = _swap_diagnostic(model, image, test_gt, config, seed, device, num_classes, run_dir)
    encoder_params = sum(parameter.numel() for parameter in model.encoder.parameters())
    joint_params = sum(parameter.numel() for parameter in model.joint["crossfit"].parameters())
    result = {"seed": seed, "class_names": class_names, "variants": variants, "support": support,
              "swap": swap, "params": {"two_encoders": encoder_params, "one_joint_head": joint_params},
              "elapsed_seconds": perf_counter() - start}
    save_json(result, run_dir / "metrics.json.tmp")
    (run_dir / "metrics.json.tmp").replace(run_dir / "metrics.json")
    print(" ".join([f"seed={seed} stage=completed"] +
                   [f"{name}={variants[name]['oa']:.4f}" for name in VARIANTS]), flush=True)
    return result


def _labeled_maps(results, dataset_dir, image, gt, config, device, class_names):
    by_seed = defaultdict(dict)
    for variant in VARIANTS:
        map_dir = dataset_dir / variant
        runs = [{"run": run, "seed": result["seed"], **result["variants"][variant]}
                for run, (_, result) in enumerate(results)]
        save_json({"runs": runs, "aggregate": aggregate_metrics(runs)}, map_dir / "metrics.json")
        if not (map_dir / "labeled_map_info.json").exists():
            selection = select_map_run(map_dir, config["eval"]["run_index"])
            by_seed[selection["run"]][variant] = selection
    for run, selections in by_seed.items():
        source = results[run][0]
        model = _load_final(config, len(class_names), source / "model_final.pth", device)
        labels = {name: np.zeros(gt.shape, dtype=np.uint8) for name in selections}
        for coords, logits in _predictions(ExperimentReadouts(model), image, gt, config, device,
                                          config["eval"]["batch_size"]):
            for name, label_map in labels.items():
                label_map[tuple(coords.T)] = logits[:, VARIANTS.index(name)].argmax(axis=-1) + 1
        for name, selection in selections.items():
            map_dir = dataset_dir / name
            outputs = save_label_outputs(labels[name], map_dir / "labeled_map", config["palette"])
            save_json({**selection, "scope": "all labeled pixels", "checkpoint": str(source / "model_final.pth"),
                       "outputs": [str(path) for path in outputs]}, map_dir / "labeled_map_info.json")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fit_dataset(dataset, batch_dir, reference):
    config = load_yaml(resolve_path(PROTOCOL_CONFIGS[dataset]))
    config = prepare_training_config({**config, "model": "paired_interaction", "interaction": INTERACTION})
    config.pop("output_root", None)
    dataset_config = effective_dataset_config(load_yaml(resolve_path(config["dataset_config"])), config)
    device = torch.device(config["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The registered main experiments require CUDA")
    if config["spectral_channels"] + config["sar_channels"] != dataset_config["num_channels"]:
        raise ValueError(f"{dataset} modality channels do not match the dataset config")
    image, gt, class_names = load_dataset(dataset_config)
    dataset_dir = batch_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    config_path = dataset_dir / "config.yaml"
    if config_path.exists():
        if load_yaml(config_path) != config or load_yaml(dataset_dir / "dataset_config.yaml") != dataset_config:
            raise ValueError(f"Existing run snapshots differ in {dataset_dir}")
    else:
        save_yaml(config, config_path)
        record_protocol(config, dataset_config, dataset_dir)
        save_json({"cuda_device": torch.cuda.get_device_name(device), "split_reference": str(reference),
                   "teacher_epochs": config["epochs"], "teacher_fits": INTERACTION["folds"],
                   "full_encoder_epochs": config["epochs"], "joint_epochs": config["epochs"]},
                  dataset_dir / "architecture_protocol.json")

    results = []
    for seed in config["seeds"]:
        seed_dir = dataset_dir / f"seed_{seed}"
        attempts = sorted(seed_dir.glob("attempt_*"))
        done = [run for run in attempts if (run / "metrics.json").is_file()]
        if done:
            if len(done) != 1:
                raise ValueError(f"Multiple completed attempts in {seed_dir}")
            results.append((done[0], _read_json(done[0] / "metrics.json")))
            print(f"dataset={dataset} seed={seed} stage=already_completed", flush=True)
            continue
        train_gt, test_gt = split_from_config(gt, config, seed)
        with np.load(reference / dataset / f"seed_{seed}" / "split.npz") as stored:
            if not np.array_equal(stored["train_gt"], train_gt) or not np.array_equal(stored["test_gt"], test_gt):
                raise ValueError(f"MSI-SAR main split differs from the archived M2Heat P split for {dataset}/{seed}")
        run_dir = seed_dir / f"attempt_{len(attempts) + 1:03d}"
        run_dir.mkdir(parents=True)
        print(f"dataset={dataset} seed={seed} stage=starting output={run_dir}", flush=True)
        results.append((run_dir, _run_seed(config, image, train_gt, test_gt, class_names, seed, run_dir, device)))

    summary = {name: aggregate_metrics([result["variants"][name] for _, result in results]) for name in VARIANTS}
    contrasts = {}
    for first, second in (("bilinear", "additive"), ("centered", "bilinear"), ("centered", "additive"),
                          ("in_sample", "centered"), ("crossfit", "centered"), ("crossfit", "in_sample")):
        deltas = [result["variants"][first]["oa"] - result["variants"][second]["oa"] for _, result in results]
        contrasts[f"{first}_minus_{second}"] = {"oa_delta_pp": deltas, "mean_pp": float(np.mean(deltas)),
                                                "std_pp": float(np.std(deltas))}
    save_json({"seeds": config["seeds"], "summary": summary, "paired_contrasts": contrasts,
               "attempts": [str(run) for run, _ in results]}, dataset_dir / "metrics.json")
    _labeled_maps(results, dataset_dir, image, gt, config, device, class_names)
    print(f"dataset={dataset} stage=completed output={dataset_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PROTOCOL_CONFIGS, nargs="+", required=True)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--private-reference", type=Path, required=True, help="M2Heat P split archive root")
    args = parser.parse_args()
    for dataset in dict.fromkeys(args.dataset):
        _fit_dataset(dataset, args.batch_dir.resolve(), args.private_reference.resolve())


if __name__ == "__main__":
    main()
