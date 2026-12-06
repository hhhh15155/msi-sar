"""Independent training and frozen-checkpoint evaluation for M2Heat redesigns."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.io import ensure_dir, load_yaml, save_json, save_yaml
from baselines.map_selection import select_map_run
from baselines.prediction import predict_labeled_samples
from baselines.protocol import prepare_training_config
from baselines.training import build_optimizer_scheduler, forward_batch, record_protocol, set_seed, train_epoch
from .ablation import M2HeatAblation
from .ablation_experiment import SEEDS, completed_metrics
from .dataset import PatchDataset, load_dataset, split_from_config
from .infer import save_label_outputs
from .metrics import aggregate_metrics, classification_metrics
from .redesign import build_redesign
from .redesign_data import PairedPatches, diagnostics, fit_prototypes, fit_train_statistics, train_special_epoch
from .redesign_specs import COUPLED_SETTINGS, FROZEN_VARIANTS, FULL_VARIANTS, PAIRED_VARIANTS, VARIANT_GROUP


def validate_redesign_config(config):
    config = prepare_training_config(config)
    if config.get('ablation') not in VARIANT_GROUP:
        raise ValueError(f"Unknown M2Heat redesign: {config.get('ablation')!r}")
    if config.get('seeds') != SEEDS or config.get('num_runs') != len(SEEDS):
        raise ValueError('Expected seeds 202201–202205')
    if config.get('model') != 'm2heat' or config.get('dataset') not in ('yrd', 'yrd2509new', 'grss07'):
        raise ValueError('Unexpected model or dataset')
    return config


def _model(config, classes, device, *, reference=False):
    arguments = dict(num_classes=classes, patch_size=config['patch_size'],
                     spectral_channels=config['spectral_channels'], sar_channels=config['sar_channels'])
    if reference:
        return M2HeatAblation('private', **arguments).to(device)
    return build_redesign(config['ablation'], **arguments).to(device)


def _record(config, dataset, target):
    save_yaml(config, target / 'config.yaml')
    record_protocol(config, dataset, target)
    details = target / 'training_protocol.json'
    info = json.loads(details.read_text(encoding='utf-8'))
    info['redesign'] = config['redesign']
    info['checkpoint'] = ('frozen P with fitted prototypes or alignment'
                          if config['redesign']['frozen'] else 'final epoch')
    save_json(info, details)


def _p_checkpoint(reference, config, dataset_config, seed, train_gt, test_gt):
    directory = reference / config['dataset'] / f'seed_{seed}'
    config_saved = load_yaml(directory / 'config.yaml')
    keys = ('dataset', 'seeds', 'training_protocol', 'split', 'patch_size', 'spectral_channels', 'sar_channels')
    if config_saved.get('ablation') != 'private' or any(config_saved.get(k) != config[k] for k in keys):
        raise ValueError(f'Saved P configuration differs for {directory}')
    if load_yaml(directory / 'dataset_config.yaml') != dataset_config:
        raise ValueError(f'Saved P dataset differs for {directory}')
    with np.load(directory / 'split.npz') as stored:
        if not np.array_equal(train_gt, stored['train_gt']) or not np.array_equal(test_gt, stored['test_gt']):
            raise ValueError(f'Pixel split differs from saved P: {directory}')
    checkpoint = directory / 'checkpoints' / 'model_best.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def _frozen_load(model, path, device):
    weights = torch.load(path, map_location=device, weights_only=True)
    state = model.load_state_dict(weights, strict=False)
    missing = {'prototype_mean', 'prototype_var'} if getattr(model, 'group', None) == 'prototype' else set()
    if set(state.missing_keys) != missing or state.unexpected_keys:
        raise ValueError(f'Invalid frozen P checkpoint identity: {state}')
    model.requires_grad_(False)
    model.eval()


@torch.no_grad()
def _test(model, loader, gt, device, config):
    model.eval()
    positions = loader.dataset.indices - loader.dataset.pad_size
    prediction = np.full_like(gt, -1)
    offset = 0
    for batch in loader:
        logits, _ = forward_batch(model, batch, device, config)
        classes = logits.argmax(1).cpu().numpy()
        coords = positions[offset:offset + len(classes)]
        prediction[coords[:, 0], coords[:, 1]] = classes
        offset += len(classes)
    return prediction


def _save_map(directory, config, image, gt, device, labels):
    selection = select_map_run(directory, 'best')
    model = _model(config, len(labels), device)
    checkpoint = directory / f"seed_{selection['seed']}" / 'checkpoints' / 'model_best.pth'
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    prediction = predict_labeled_samples(model, image, gt, config, device)
    mask = gt >= 0
    gt_map, prediction_map = np.zeros_like(gt, dtype=np.uint8), np.zeros_like(gt, dtype=np.uint8)
    gt_map[mask], prediction_map[mask] = gt[mask] + 1, prediction[mask] + 1
    paths = {}
    if config['eval'].get('save_labeled_maps', True):
        for name, values in (('labeled_gt', gt_map), ('labeled_prediction', prediction_map)):
            paths[name] = [str(p) for p in save_label_outputs(values, directory / name, config.get('palette'))]
    save_json({'mode': 'labeled', **selection, 'labeled_count': int(mask.sum()), 'outputs': paths},
              directory / 'labeled_map_info.json')


def train_redesign(config_path, batch_dir, variant, reference, seed=None):
    base = load_yaml(config_path)
    if 'ablation' in base:
        raise ValueError('Use one of the original three M2Heat training configurations')
    frozen = variant in FROZEN_VARIANTS
    paired = variant in PAIRED_VARIANTS
    group = VARIANT_GROUP[variant]
    training = 'frozen' if frozen else (
        'paired_max_ce' if variant in ('anchor_max', 'anchor_graph') else
        'paired_mean_ce' if paired else
        'ce_with_confidence_regularization' if variant == 'intervention_confidence' else
        'ce_with_modality_intervention' if group == 'intervention' else 'cross_entropy')
    context = dict(family=group, base='full' if variant in FULL_VARIANTS else 'private',
                   frozen=frozen, training=training, views_per_training_target=2 if paired else 1,
                   reference_root=str(reference))
    if group == 'coupled':
        gate_input, exchange, readout = COUPLED_SETTINGS[variant]
        context.update(gate_input=gate_input, exchange=exchange, readout=readout)
    config = validate_redesign_config(dict(base, ablation=variant, output_root=str(batch_dir), redesign=context))
    dataset_config = load_yaml(config['dataset_config'])
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    directory = ensure_dir(Path(batch_dir) / variant / config['dataset'])
    if (directory / 'config.yaml').exists():
        if load_yaml(directory / 'config.yaml') != config or load_yaml(directory / 'dataset_config.yaml') != dataset_config:
            raise ValueError(f'Output already belongs to a different experiment: {directory}')
    else:
        _record(config, dataset_config, directory)
    image, gt, labels = load_dataset(dataset_config)
    if image.shape[-1] != config['spectral_channels'] + config['sar_channels']:
        raise ValueError('MSI/SAR channel mismatch')
    for selected_seed in SEEDS if seed is None else [seed]:
        if selected_seed not in SEEDS:
            raise ValueError(f'Unexpected seed {selected_seed}')
        target = directory / f'seed_{selected_seed}'
        if (target / 'metrics.json').exists():
            result = json.loads((target / 'metrics.json').read_text(encoding='utf-8'))
            if (load_yaml(target / 'config.yaml') != config or result['seed'] != selected_seed
                    or result['ablation'] != variant or not (target / 'checkpoints' / 'model_best.pth').is_file()):
                raise ValueError(f'Existing result identity differs: {target}')
            print(f'skip completed seed {selected_seed}: {target}', flush=True)
            continue
        target.mkdir(exist_ok=False)
        _record(config, dataset_config, target)
        set_seed(selected_seed)
        train_gt, test_gt = split_from_config(gt, config, selected_seed)
        p_checkpoint = _p_checkpoint(reference, config, dataset_config, selected_seed, train_gt, test_gt)
        np.savez_compressed(target / 'split.npz', train_gt=train_gt, test_gt=test_gt)
        patch_size = config['patch_size']
        train_data = (PairedPatches(image, train_gt, patch_size, variant, selected_seed)
                      if paired else PatchDataset(image, train_gt, patch_size, data_aug=not frozen))
        train_loader = DataLoader(train_data, batch_size=config['batch_size'], shuffle=not frozen)
        test_loader = DataLoader(PatchDataset(image, test_gt, patch_size, data_aug=False),
                                 batch_size=config['test_batch_size'], shuffle=False)
        model = _model(config, len(labels), device)
        n_parameters = sum(p.numel() for p in model.parameters())
        checkpoint_dir = ensure_dir(target / 'checkpoints')
        with (target / 'log.txt').open('x', encoding='utf-8') as stream:
            def log(message):
                print(message, flush=True)
                stream.write(message + '\n')
                stream.flush()

            log(f"ablation={variant} dataset={config['dataset']} seed={selected_seed} device={device} mode={training}")
            if frozen:
                _frozen_load(model, p_checkpoint, device)
                save_json({'path': str(p_checkpoint), 'sha256': sha256(p_checkpoint.read_bytes()).hexdigest()},
                          target / 'frozen_reference.json')
                if group == 'prototype':
                    fit_prototypes(model, train_loader, device)
            else:
                fit_train_statistics(model, image, train_gt)
                optimizer, scheduler = build_optimizer_scheduler(model, config)
                for epoch in range(1, config['epochs'] + 1):
                    loss = (train_special_epoch(model, train_loader, optimizer, device)
                            if paired or variant == 'intervention_confidence'
                            else train_epoch(model, train_loader, optimizer, device, config))
                    if not np.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
                    scheduler.step()
                    if epoch == 1 or epoch % 10 == 0:
                        log(f'seed={selected_seed} epoch={epoch} loss={loss:.6f}')
                    if epoch % 10 == 0:
                        torch.save(model.state_dict(), checkpoint_dir / 'model.pth')
                del optimizer, scheduler
            checkpoint = checkpoint_dir / 'model_best.pth'
            torch.save(model.state_dict(), checkpoint)
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            prediction = _test(model, test_loader, test_gt, device, config)
            metrics = classification_metrics(prediction, test_gt, len(labels))
            metrics.update(run=SEEDS.index(selected_seed), seed=selected_seed, ablation=variant, class_names=labels,
                           parameters=n_parameters, fitted_parameters=0 if frozen else n_parameters)
            p_model = None
            if group in ('intervention', 'alignment', 'anchor', 'graph', 'rotation', 'coupled'):
                p_model = _model(config, len(labels), device, reference=True)
                _frozen_load(p_model, p_checkpoint, device)
            data = diagnostics(model, p_model, image, train_gt, test_gt, prediction, config, selected_seed, device)
            if data:
                save_json(data, target / 'diagnostics.json')
            log(json.dumps(metrics))
            save_json(metrics, target / 'metrics.json')
        del model, p_model, prediction, train_loader, test_loader, train_data
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if all((directory / f'seed_{s}' / 'metrics.json').exists() for s in SEEDS):
        results = completed_metrics(directory, config)
        save_json({'runs': results, 'aggregate': aggregate_metrics(results)}, directory / 'metrics.json')
        _save_map(directory, config, image, gt, device, labels)
    return directory
