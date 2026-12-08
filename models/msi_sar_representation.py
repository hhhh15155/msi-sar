"""Matched MSI–SAR experiments on shared, predictable and class features."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from baselines.m2heat.ablation import M2HeatAblation


_VARIANTS = {
    "shared_private_ce": ("shared_private", "ce"),
    "shared_private_corr": ("shared_private", "correlation"),
    "sar_predict_ce": ("conditional_sar", "ce"),
    "sar_predict_aux": ("conditional_sar", "prediction"),
    "private_intra_contrast": ("private", "intra_contrast"),
    "private_cross_contrast": ("private", "cross_contrast"),
}
REPRESENTATION_VARIANTS = tuple(_VARIANTS)

_SHARED_WIDTH = 16
_PREDICTOR_WIDTH = 32
_EMBEDDING_WIDTH = 32
_AUX_WEIGHT = 0.1
_TEMPERATURE = 0.2


def representation_recipe(variant: str) -> dict:
    family, objective = _VARIANTS[variant]
    settings = {"family": family}
    if family == "shared_private":
        settings["channels_per_projection"] = _SHARED_WIDTH
    elif family == "conditional_sar":
        settings["predictor_width"] = _PREDICTOR_WIDTH
    else:
        settings["contrastive_projection_width"] = _EMBEDDING_WIDTH
    loss = {"type": "ce"}
    if objective != "ce":
        loss.update(auxiliary=objective, auxiliary_weight=_AUX_WEIGHT)
    if family == "private":
        loss["temperature"] = _TEMPERATURE
    return {"representation": settings, "objective": loss}


def _centered_unit_channels(feature):
    samples = feature.movedim(1, -1).reshape(-1, feature.shape[1])
    return F.normalize(samples - samples.mean(dim=0), dim=0, eps=1e-6)


class _CommonPrivateResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.msi_projection = nn.Sequential(nn.Conv2d(width, 2 * _SHARED_WIDTH, 1), nn.GELU())
        self.sar_projection = nn.Sequential(nn.Conv2d(width, 2 * _SHARED_WIDTH, 1), nn.GELU())
        self.residual_projection = nn.Conv2d(3 * _SHARED_WIDTH, width, 1, bias=False)
        nn.init.zeros_(self.residual_projection.weight)

    def forward(self, msi, sar):
        common_msi, private_msi = self.msi_projection(msi).chunk(2, dim=1)
        common_sar, private_sar = self.sar_projection(sar).chunk(2, dim=1)
        joint = torch.cat(((common_msi + common_sar) * 0.5, private_msi, private_sar), dim=1)
        return self.residual_projection(joint), (common_msi, common_sar, private_msi, private_sar)

    @staticmethod
    def regularize(features):
        common_msi, common_sar, private_msi, private_sar = map(_centered_unit_channels, features)
        correlation = common_msi.T @ common_sar
        diagonal = correlation.diagonal()
        aligned = (1 - diagonal).square().mean()
        off_diagonal = (correlation - torch.diag_embed(diagonal)).square().mean()
        msi_overlap = (common_msi.T @ private_msi).square().mean()
        sar_overlap = (common_sar.T @ private_sar).square().mean()
        return aligned + off_diagonal + 0.5 * (msi_overlap + sar_overlap)


class _ConditionalSARResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.predict_sar = nn.Sequential(nn.Conv2d(width, _PREDICTOR_WIDTH, 1), nn.GELU(),
                                         nn.Conv2d(_PREDICTOR_WIDTH, width, 3, padding=1))
        self.residual_projection = nn.Conv2d(width, width, 1, bias=False)
        nn.init.zeros_(self.residual_projection.weight)

    def forward(self, msi, sar):
        actual = F.normalize(sar, dim=1, eps=1e-6)
        predicted = F.normalize(self.predict_sar(msi), dim=1, eps=1e-6)
        return self.residual_projection(actual - predicted), (predicted, actual)

    @staticmethod
    def regularize(features):
        predicted, actual = features
        return (1 - (predicted * actual.detach()).sum(dim=1)).mean()


def _supervised_contrast(left, right, targets):
    if len(targets) < 2:
        return (left.sum() + right.sum()) * 0.0
    diagonal = torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    positives = (targets[:, None] == targets[None, :]) & ~diagonal
    count = positives.sum(dim=1)
    scores = (left @ right.T) / _TEMPERATURE
    log_probability = scores.masked_fill(diagonal, -torch.inf).log_softmax(dim=1)
    positive_loss = -log_probability.masked_fill(~positives, 0.0).sum(dim=1) / count.clamp_min(1)
    return positive_loss.sum() / (count > 0).sum().clamp_min(1)


class MSISARRepresentationCandidate(M2HeatAblation):
    def __init__(self, variant: str, spectral_channels: int, sar_channels: int,
                 patch_size: int, num_classes: int):
        super().__init__("private", num_classes, patch_size, spectral_channels, sar_channels)
        self.family, self.objective = _VARIANTS[variant]
        self.variant = variant
        width = self.net.model.feature_width
        # Keep P initialization and the data shuffle sequence aligned across contrasts.
        with torch.random.fork_rng(devices=[]):
            if self.family == "shared_private":
                self.residual = _CommonPrivateResidual(width)
            elif self.family == "conditional_sar":
                self.residual = _ConditionalSARResidual(width)
            else:
                self.contrast_projection = nn.Linear(width, _EMBEDDING_WIDTH, bias=False)

    def _private_features(self, patches):
        patches = self._unpack_patch(patches)
        core = self.net.model
        msi, sar, _, _ = core._stem_features(patches[:, :self.spectral_channels],
                                              patches[:, self.spectral_channels:])
        return core._private_features(msi, sar)

    def _joint_features(self, msi, sar):
        base = (msi + sar) * 0.5
        if self.family == "private":
            return base, (msi, sar)
        residual, components = self.residual(msi, sar)
        return base + residual, components

    def _logits(self, features):
        classifier = self.net.model.cls
        return classifier.head(classifier.features(features)).flatten(1)

    def forward(self, patches):
        features, _ = self._joint_features(*self._private_features(patches))
        return self._logits(features)

    def batch_objective(self, patches, targets):
        features, components = self._joint_features(*self._private_features(patches))
        ce = F.cross_entropy(self._logits(features), targets)
        if self.objective == "ce":
            return ce
        if self.family != "private":
            return ce + _AUX_WEIGHT * self.residual.regularize(components)
        msi, sar = (F.normalize(self.contrast_projection(feature.mean((-2, -1))), dim=1)
                    for feature in components)
        if self.objective == "cross_contrast":
            contrast = (_supervised_contrast(msi, sar, targets) + _supervised_contrast(sar, msi, targets)) * 0.5
        else:
            contrast = (_supervised_contrast(msi, msi, targets) + _supervised_contrast(sar, sar, targets)) * 0.5
        return ce + _AUX_WEIGHT * contrast
