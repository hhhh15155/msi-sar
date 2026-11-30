"""Compare center pooling and private M2Heat on identical YRD test windows."""

import argparse
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.io import load_yaml, save_json
from baselines.m2heat.ablation import CENTER_POOL_VARIANT
from baselines.m2heat.ablation_experiment import build_model, completed_metrics
from baselines.m2heat.dataset import load_dataset
from baselines.prediction import predict_labeled_samples
from baselines.training import set_seed


GROUPS = ('pure11', 'pure3_mixed11', 'mixed3')


def window_groups(gt):
    """Exclude windows with any unlabeled or out-of-bounds pixel in 11x11."""
    minimum = minimum_filter(gt, size=11, mode='constant', cval=-1)
    eligible = minimum >= 0
    pure11 = minimum == maximum_filter(gt, size=11, mode='constant', cval=-1)
    pure3 = minimum_filter(gt, size=3, mode='constant', cval=-1) == maximum_filter(
        gt, size=3, mode='constant', cval=-1)
    groups = np.full(gt.shape, -1, dtype=np.int8)
    groups[eligible & pure11] = 0
    groups[eligible & ~pure11 & pure3] = 1
    groups[eligible & ~pure3] = 2
    return groups


def test_predictions(directory, config, image, test_gt, result, map_seed, device):
    seed = result['seed']
    if seed == map_seed:
        prediction = imageio.imread(directory / 'labeled_prediction.tif').astype(np.int16) - 1
    else:
        set_seed(seed)
        model = build_model(config, len(result['class_names']), device)
        checkpoint = directory / f'seed_{seed}' / 'checkpoints' / 'model_best.pth'
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        prediction = predict_labeled_samples(model, image, test_gt, config, device)
    mask = test_gt >= 0
    correct = prediction[mask] == test_gt[mask]
    oa = 100 * correct.mean()
    if not np.isclose(oa, result['oa'], rtol=0, atol=0.001):
        raise ValueError(f'{directory} seed {seed}: test OA {oa:.6f} differs from saved {result["oa"]:.6f}')
    return correct


def compare(batch_dir, private_dir, device):
    center_dir = batch_dir / CENTER_POOL_VARIANT / 'yrd'
    directories = (private_dir, center_dir)
    configs = [load_yaml(directory / 'config.yaml') for directory in directories]
    baseline, center = configs
    expected_center = dict(baseline, ablation=CENTER_POOL_VARIANT, output_root=center['output_root'])
    if baseline['ablation'] != 'private' or baseline['dataset'] != 'yrd' or baseline['patch_size'] != 11:
        raise ValueError('Expected the original private YRD 11x11 experiment')
    if center != expected_center:
        raise ValueError('Pooling experiments must have the same training protocol')
    dataset_config = load_yaml(private_dir / 'dataset_config.yaml')
    if load_yaml(center_dir / 'dataset_config.yaml') != dataset_config:
        raise ValueError('Pooling experiments must have the same data configuration')
    results = [completed_metrics(directory, config) for directory, config in zip(directories, configs)]
    map_seeds = [json.loads((directory / 'labeled_map_info.json').read_text())['seed'] for directory in directories]
    image, gt, _ = load_dataset(dataset_config)
    groups = window_groups(gt)
    rows = []
    for pair in zip(*results):
        seed = pair[0]['seed']
        print(f'Comparing YRD seed {seed}', flush=True)
        ref_split, center_split = [directory / f'seed_{seed}' / 'split.npz' for directory in directories]
        with np.load(ref_split) as ref, np.load(center_split) as trial:
            for key in ('train_gt', 'test_gt'):
                np.testing.assert_array_equal(ref[key], trial[key], err_msg=f'{seed} {key}')
            test_gt = ref['test_gt']
        test_groups = groups[test_gt >= 0]
        correct = [test_predictions(directory, config, image, test_gt, result, map_seed, device)
                   for directory, config, result, map_seed in zip(directories, configs, pair, map_seeds)]
        for index, group in enumerate(GROUPS):
            selected = test_groups == index
            n = int(selected.sum())
            if n == 0:
                raise ValueError(f'Expected YRD samples for {group} in seed {seed}')
            base_acc, center_acc = [float(100 * hits[selected].mean()) for hits in correct]
            rows.append(dict(seed=seed, group=group, n=n, private_acc=base_acc,
                             center_pool_acc=center_acc, delta_pp=center_acc - base_acc))
    summary = {}
    for group in GROUPS:
        values = [r['delta_pp'] for r in rows if r['group'] == group]
        summary[group] = dict(delta_pp_mean=float(np.mean(values)), delta_pp_std=float(np.std(values)))
    output = batch_dir / 'yrd_window_groups.json'
    save_json(dict(runs=rows, summary=summary), output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', required=True, type=Path)
    parser.add_argument('--private-dir', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0', type=torch.device)
    args = parser.parse_args()
    compare(args.batch_dir, args.private_dir, args.device)
