"""Real paired windows, fixed held-out probes and train-only estimators."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.stats import rankdata
import torch

from baselines.data import PatchDataset
from .redesign import intervention
from .redesign_specs import GRAPH_SETTINGS

SHIFTS = ((2, 0), (-2, 0), (0, 2), (0, -2))


class PairedPatches(PatchDataset):
    def __init__(self, image, gt, patch_size, variant, seed):
        super().__init__(image, gt, patch_size, data_aug=True)
        self.variant = variant
        self.offset_rng = np.random.default_rng(seed + 913)

    def __getitem__(self, index):
        row, col = self.indices[index] - self.pad_size
        height, width = self.label.shape
        allowed = [(dr, dc) for dr, dc in SHIFTS if 0 <= row + dr < height and 0 <= col + dc < width]
        shift = (0, 0)
        if allowed and self.variant != 'anchor_duplicate':
            shift = allowed[int(self.offset_rng.integers(len(allowed)))]
        size, radius = self.patch_size, self.pad_size
        pieces = []
        for dr, dc in ((0, 0), shift):
            patch = self.data[row + dr:row + dr + size, col + dc:col + dc + size]
            marker = np.zeros((size, size, 1), dtype=patch.dtype)
            marker[radius - dr, radius - dc] = 1
            pieces.append(np.concatenate((patch, marker), axis=-1))
        # Apply the original project's single geometry transform to both crops and markers.
        packed = self._augment(np.concatenate(pieces, axis=-1))
        views, coords = [], []
        for piece in np.split(packed, 2, axis=-1):
            views.append(piece[..., :-1].transpose(2, 0, 1)[None])
            coords.append(np.unravel_index(piece[..., -1].argmax(), (size, size)))
        return (torch.from_numpy(np.stack(views).astype(np.float32, copy=False)),
                torch.tensor(coords, dtype=torch.long), torch.tensor(self.label[row, col]))


@torch.no_grad()
def fit_train_statistics(model, image, train_gt):
    if model.group != 'spectral' and not hasattr(model, 'edge_scale'):
        return
    rows, cols = np.nonzero(train_gt >= 0)
    msi_channels = model.spectral_channels
    if model.group == 'spectral':
        model.spectral_group.fit(image[rows, cols, :msi_channels])
    if hasattr(model, 'edge_scale'):
        _, source = GRAPH_SETTINGS[model.variant]
        source_values = image[..., :msi_channels] if source == 'msi' else image[..., msi_channels:]
        diff = []
        for dr, dc in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            r1, c1 = rows + dr, cols + dc
            valid = ((r1 >= 0) & (r1 < image.shape[0]) & (c1 >= 0) & (c1 < image.shape[1]))
            above = source_values[rows[valid], cols[valid]]
            below = source_values[r1[valid], c1[valid]]
            diff.append(np.abs(above - below).mean(axis=1))
        nonempty = np.concatenate(diff)
        if nonempty.size:
            model.edge_scale.fill_(max(.005, float(np.quantile(nonempty, .65))))


@torch.no_grad()
def fit_prototypes(model, loader, device):
    model.eval()
    features, targets = [], []
    for x, y in loader:
        features.append(model.prototype_features(x.to(device)))
        targets.append(y.to(device))
    feature, target = torch.cat(features), torch.cat(targets)
    centers, within, variances, counts = [], [], [], []
    for label in range(model.num_classes):
        select = feature[target == label]
        if not len(select):
            raise ValueError(f'No training support for class {label}')
        center = select.mean(0)
        centered = select - center
        centers.append(center)
        within.append(centered.square())
        variances.append(centered.square().mean(0))
        counts.append(len(select))
    pooled = torch.cat(within).mean(0)
    model.prototype_mean.copy_(torch.stack(centers, dim=1))
    for label, (variance, count) in enumerate(zip(variances, counts)):
        mix = count / (count + 32)
        model.prototype_var[:, label].copy_((mix * variance + (1 - mix) * pooled).clamp_min(1e-4))


def neighborhood_masks(train_gt, test_gt):
    labels = np.maximum(train_gt, test_gt)
    low = minimum_filter(labels, size=3, mode='constant', cval=-1)
    high = maximum_filter(labels, size=3, mode='constant', cval=-1)
    labeled = (test_gt >= 0) & (low >= 0)
    return labeled & (low != high), labeled & (low == high)


def _stratified(mask, gt, radius, seed, count):
    interior = np.zeros(mask.shape, dtype=bool)
    interior[radius:mask.shape[0] - radius, radius:mask.shape[1] - radius] = True
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(gt[mask & interior]):
        positions = np.argwhere(mask & interior & (gt == label))
        choice = rng.choice(len(positions), min(len(positions), count), replace=False)
        selected.extend(positions[choice])
    return np.asarray(selected, dtype=np.int64).reshape(-1, 2)


def _edges_summary(mask, prediction, gt, num_classes):
    actual, labels = prediction[mask], gt[mask]
    if not len(labels):
        return {'n': 0, 'accuracy': None, 'class_acc': [None] * num_classes}
    results = []
    for label in range(num_classes):
        matching = labels == label
        results.append(float(100 * np.mean(actual[matching] == label)) if matching.any() else None)
    return {'n': int(len(labels)), 'accuracy': float(100 * np.mean(actual == labels)), 'class_acc': results}


@torch.no_grad()
def _subset_scores(model, image, positions, device, *, offset=(0, 0), sar_only=False,
                   msi_channels, patch_size, mode=None, oracle_shift=None, donors=None, rotation=0):
    r = patch_size // 2
    dr, dc = offset
    result = []
    for i in range(0, len(positions), 128):
        patches = []
        for index, (row, col) in enumerate(positions[i:i + 128], start=i):
            offset_patch = image[row + dr - r:row + dr + r + 1, col + dc - r:col + dc + r + 1]
            if sar_only:
                centered = image[row - r:row + r + 1, col - r:col + r + 1]
                offset_patch = np.concatenate((centered[..., :msi_channels],
                                               offset_patch[..., msi_channels:]), axis=-1)
            elif donors is not None:
                other_row, other_col = donors[index]
                other = image[other_row - r:other_row + r + 1, other_col - r:other_col + r + 1, msi_channels:]
                offset_patch = np.concatenate((offset_patch[..., :msi_channels], other), axis=-1)
            patches.append(offset_patch.transpose(2, 0, 1))
        data = torch.from_numpy(np.stack(patches)).to(device)
        if mode is not None:
            data = intervention(data, msi_channels, mode)
        if rotation:
            data = data.rot90(rotation, dims=(-2, -1))
        data = data[:, None]
        if oracle_shift is not None:
            score = model(data, oracle_shift=oracle_shift)
        elif getattr(model, 'group', None) == 'anchor':
            coords = torch.tensor((r - dr, r - dc), device=device).expand(len(data), 2)
            score = model(data, coords)
        else:
            score = model(data)
        result.append(score.detach().cpu())
    return torch.cat(result) if result else torch.empty((0, 0))


def diagnostics(model, reference, image, train_gt, test_gt, prediction, config, seed, device):
    """Run fixed probes after the final test evaluation, with held-out targets only."""
    group = model.group
    if group not in ('graph', 'anchor', 'wavelet', 'alignment', 'intervention', 'rotation', 'coupled'):
        return {}
    size, channels = config['patch_size'], config['spectral_channels']
    common = dict(device=device, msi_channels=channels, patch_size=size)
    class_count = model.num_classes
    output = {}
    if group in ('graph', 'anchor', 'wavelet', 'coupled'):
        mixed, pure = neighborhood_masks(train_gt, test_gt)
        output['mixed_3x3'] = _edges_summary(mixed, prediction, test_gt, class_count)
        output['pure_3x3'] = _edges_summary(pure, prediction, test_gt, class_count)
        if group in ('graph', 'anchor', 'coupled'):
            for label, mask in (('mixed', mixed), ('pure', pure)):
                pos = _stratified(mask, test_gt, size // 2 + 2, seed, 48)
                key = f'shifted_{label}'
                output[key] = {'n': int(len(pos))}
                if not len(pos):
                    continue
                correct_label = test_gt[pos[:, 0], pos[:, 1]]
                for name, item in (('candidate', model), ('reference_p', reference)):
                    scores = np.stack([_subset_scores(item, image, pos, offset=delta, **common).argmax(1).numpy()
                                       for delta in ((0, 0), *SHIFTS)])
                    output[key][name] = dict(
                        all_correct=float(100 * np.mean(np.all(scores == correct_label, axis=0))),
                        any_flip=float(100 * np.mean(np.any(scores[1:] != scores[0], axis=0))),
                        per_window_accuracy=(100 * np.mean(scores == correct_label, axis=1)).tolist())
        if group == 'coupled':
            positions = _stratified(test_gt >= 0, test_gt, size // 2, seed, 64)
            labels = test_gt[positions[:, 0], positions[:, 1]]
            different = labels[:, None] != labels[None, :]
            output['sar_replacement'] = {'n': int(len(positions))}
            if different.any():
                donors = positions[different.argmax(axis=1)]
                for name, item in (('candidate', model), ('reference_p', reference)):
                    clean = _subset_scores(item, image, positions, **common).argmax(1).numpy()
                    changed = _subset_scores(item, image, positions, donors=donors, **common).argmax(1).numpy()
                    output['sar_replacement'][name] = dict(clean=float(100 * np.mean(clean == labels)),
                                                           replaced=float(100 * np.mean(changed == labels)))
        return output

    pos = _stratified(test_gt >= 0, test_gt, size // 2 + 2, seed, 64)
    output['n'] = int(len(pos))
    if not len(pos):
        return output
    actual = torch.from_numpy(test_gt[pos[:, 0], pos[:, 1]])
    if group == 'rotation':
        for name, item in (('reference_p', reference), ('candidate', model)):
            scores = torch.stack([_subset_scores(item, image, pos, rotation=k, **common).argmax(1)
                                  for k in range(4)])
            output[name] = dict(per_rotation_accuracy=(100 * (scores == actual).float().mean(1)).tolist(),
                                agreement=float(100 * (scores == scores[0]).all(0).float().mean()))
    elif group == 'alignment':
        shifts = ((0, 0), (1, 0), (0, -1), (-1, 0), (0, 1))
        for offset in shifts:
            scores = [_subset_scores(item, image, pos, offset=offset, sar_only=True, **common)
                      for item in (reference, model)]
            oracle = _subset_scores(model, image, pos, offset=offset, sar_only=True,
                                    oracle_shift=(-offset[0], -offset[1]), **common)
            output[str(offset)] = {name: float(100 * (score.argmax(1) == actual).float().mean())
                                   for name, score in zip(('original', 'estimated', 'known_shift'), (*scores, oracle))}
    else:
        labels = actual.numpy()
        different = labels[:, None] != labels[None, :]
        donor_indices = different.argmax(axis=1) if different.any() else None
        for name, item in (('reference_p', reference), ('candidate', model)):
            clean = _subset_scores(item, image, pos, **common)
            row = {'clean': float(100 * (clean.argmax(1) == actual).float().mean())}
            for mode in ('same', 'complementary', 'missing_msi', 'missing_sar'):
                score = _subset_scores(item, image, pos, mode=mode, **common)
                confidence = score.softmax(1).max(1).values
                row[mode] = dict(accuracy=float(100 * (score.argmax(1) == actual).float().mean()),
                                 confidence=float(confidence.mean()))
            if donor_indices is not None:
                conflict = _subset_scores(item, image, pos, donors=pos[donor_indices], **common)
                confidence = conflict.softmax(1).max(1).values
                clean_conf = clean.softmax(1).max(1).values
                count = len(confidence)
                ranks = rankdata(-torch.cat((clean_conf, confidence)).numpy())
                auc = (ranks[count:].sum() - count * (count + 1) / 2) / count ** 2
                row['conflict'] = dict(accuracy=float(100 * (conflict.argmax(1) == actual).float().mean()),
                                       confidence=float(confidence.mean()), detection_auroc=float(auc))
            output[name] = row
    return output


def train_special_epoch(model, loader, optimizer, device):
    """Handle only the two intentional objective changes in the redesign suite."""
    model.train()
    losses = []
    for batch in loader:
        optimizer.zero_grad()
        if model.variant == 'intervention_confidence':
            patches, targets = (item.to(device) for item in batch)
            ordinary, mismatch = model.confidence_logits(patches, targets)
            loss = torch.nn.functional.cross_entropy(ordinary, targets)
            if len(mismatch):
                uncertainty = -mismatch.log_softmax(1).mean() - math.log(model.num_classes)
                loss = loss + .1 * uncertainty
        else:
            patches, coords, targets = (item.to(device) for item in batch)
            logits = model(patches, coords)
            ce = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), targets.repeat_interleave(logits.size(1)), reduction='none')
            ce = ce.reshape_as(logits[..., 0])
            loss = ce.amax(1).mean() if model.variant in ('anchor_max', 'anchor_graph') else ce.mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))
