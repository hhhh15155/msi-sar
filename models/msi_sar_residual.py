"""M2Heat P fusion and objective candidates for paired MSI–SAR patches."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from baselines._hsi_adapters.m2heat_patch import M2HeatPatch
from baselines.m2heat.ablation import M2HeatAblation
from models.msi_sar_representation import (
    _AUX_WEIGHT as _CONTRAST_WEIGHT,
    _EMBEDDING_WIDTH as _CONTRAST_EMBEDDING_WIDTH,
    _TEMPERATURE as _CONTRAST_TEMPERATURE,
    _supervised_contrast,
)


@dataclass(frozen=True)
class _Design:
    residual: str
    gate: str
    objective: str = "ce"


_DESIGNS = {
    "shared_fixed": _Design("joint", "fixed"),
    "shared_global": _Design("joint", "global"),
    "shared_global_intra_contrast": _Design("joint", "global", "intra_contrast"),
    "full_intra_contrast": _Design("full", "full", "intra_contrast"),
    "full_anchor_intra_contrast": _Design("full", "full", "anchor_intra_contrast"),
    "shared_patch": _Design("joint", "patch"),
    "shared_group": _Design("joint", "group"),
    "shared_gain": _Design("joint", "patch", "gain"),
    "shared_guard": _Design("joint", "patch", "guard"),
    "shared_orthogonal": _Design("orthogonal_joint", "patch"),
    "sar_patch": _Design("sar", "patch"),
    "sar_gain": _Design("sar", "patch", "gain"),
    "private_focal": _Design("none", "none", "focal"),
    "private_hard_pair": _Design("none", "none", "hard_pair"),
}
RESIDUAL_VARIANTS = tuple(_DESIGNS)

_BASE_CE_WEIGHT = 0.25
_GAIN_WEIGHT = 1.0
_GUARD_WEIGHT = 0.5
_HARD_PAIR_WEIGHT = 0.2
_HARD_PAIR_MARGIN = 0.2
_FOCAL_GAMMA = 2.0
_GATE_GROUPS = 8


def residual_recipe(variant: str) -> dict:
    """Include the objective and fixed coefficients in the effective run config."""
    design = _DESIGNS[variant]
    loss = {"type": design.objective}
    if design.residual not in ("none", "full") or design.objective == "anchor_intra_contrast":
        loss["base_ce_weight"] = _BASE_CE_WEIGHT
    loss.update({
        "gain": {"gain_weight": _GAIN_WEIGHT},
        "guard": {"guard_weight": _GUARD_WEIGHT},
        "hard_pair": {"margin_weight": _HARD_PAIR_WEIGHT, "cosine_margin": _HARD_PAIR_MARGIN},
        "focal": {"gamma": _FOCAL_GAMMA},
        "intra_contrast": {
            "contrast_weight": _CONTRAST_WEIGHT,
            "temperature": _CONTRAST_TEMPERATURE,
            "contrastive_projection_width": _CONTRAST_EMBEDDING_WIDTH,
        },
        "anchor_intra_contrast": {
            "contrast_weight": _CONTRAST_WEIGHT,
            "temperature": _CONTRAST_TEMPERATURE,
            "contrastive_projection_width": _CONTRAST_EMBEDDING_WIDTH,
        },
    }.get(design.objective, {}))
    fusion = {"residual": design.residual, "gate": design.gate}
    if design.gate == "group":
        fusion["gate_groups"] = _GATE_GROUPS
    return {"fusion": fusion, "objective": loss}


class MSISARResidualCandidate(M2HeatAblation):
    def __init__(self, variant: str, spectral_channels: int, sar_channels: int,
                 patch_size: int, num_classes: int):
        design = _DESIGNS[variant]
        if design.residual == "full":
            nn.Module.__init__(self)
            if int(patch_size) <= 0 or int(patch_size) % 2 != 1:
                raise ValueError("patch_size must be a positive odd integer")
            self.patch_size = int(patch_size)
            self.spectral_channels = int(spectral_channels)
            self.num_channels = self.spectral_channels + int(sar_channels)
            self.net = M2HeatPatch(ms_channels=self.spectral_channels, sar_channels=int(sar_channels),
                                   num_classes=int(num_classes), patch_size=self.patch_size)
            width = 64
        else:
            joint = design.residual in ("joint", "orthogonal_joint")
            super().__init__("private_shared" if joint else "private", num_classes, patch_size,
                             spectral_channels, sar_channels)
            width = self.net.model.feature_width
        self.design = design
        self.variant = variant
        if design.gate == "global":
            self.gate_bias = nn.Parameter(torch.zeros(()))
        if design.objective in ("intra_contrast", "anchor_intra_contrast"):
            # Keep the base encoder initialization and batch order aligned with the reference architecture.
            with torch.random.fork_rng(devices=[]):
                self.contrast_projection = nn.Linear(width, _CONTRAST_EMBEDDING_WIDTH, bias=False)
        if design.gate in ("patch", "group"):
            gates = _GATE_GROUPS if design.gate == "group" else 1
            # Adding the gate should preserve the seeded encoder and shuffled batch order.
            with torch.random.fork_rng(devices=[]):
                self.gate = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 32),
                                          nn.GELU(), nn.Linear(32, gates))
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)

    def _branch_features(self, patches):
        patches = self._unpack_patch(patches)
        core = self.net.model
        msi, sar, msi_joint, sar_joint = core._stem_features(
            patches[:, :self.spectral_channels], patches[:, self.spectral_channels:])
        msi, sar = core._private_features(msi, sar)
        base = (msi + sar) * 0.5
        if self.design.residual == "none":
            return msi, sar, base, None
        if self.design.residual == "sar":
            return msi, sar, base, sar
        residual = core._shared_features(msi_joint, sar_joint)
        if self.design.residual == "orthogonal_joint":
            axes = (-3, -2, -1)
            cross = (base * residual).sum(axes, keepdim=True)
            energy = base.square().sum(axes, keepdim=True).clamp_min(1e-8)
            residual = residual - (cross / energy) * base
        return msi, sar, base, residual

    def _features(self, patches):
        _, _, base, residual = self._branch_features(patches)
        return base, residual

    def _gate_logits(self, base, residual):
        if self.design.gate == "fixed":
            return base.new_zeros((len(base), 1))
        if self.design.gate == "global":
            return self.gate_bias.expand(len(base), 1)
        pooled = torch.cat((base.mean((-2, -1)), residual.mean((-2, -1))), dim=1)
        return self.gate(pooled)

    def _fuse(self, base, residual, gate_logits):
        gate = gate_logits.sigmoid()
        if self.design.gate == "group":
            gate = gate.repeat_interleave(base.shape[1] // _GATE_GROUPS, dim=1)
        if self.design.residual == "sar":
            gate = gate - 0.5
        return base + gate[:, :, None, None] * residual

    def _readout(self, feature):
        classifier = self.net.model.cls
        embedding = classifier.features(feature)
        return classifier.head(embedding).flatten(1), embedding.flatten(1)

    def _full_features(self, patches):
        patches = self._unpack_patch(patches)
        core = self.net.model
        msi = core.stem_hsi(patches[:, :self.spectral_channels])
        sar = core.stem_aux(patches[:, self.spectral_channels:])
        msi, msi_joint = msi.chunk(2, dim=1)
        sar, sar_joint = sar.chunk(2, dim=1)
        msi = core.hclayer_hsi(msi, core.fves_hsi)
        sar = core.hclayer_aux(sar, core.fves_aux)
        shared = core.hclayer_fuse(torch.cat((msi_joint, sar_joint), dim=1), core.fves_fuse)
        fused = core.cff(msi, sar) * core.cof1 + core.proj(shared) * core.cof2
        base = (msi + sar) * 0.5
        return msi, sar, base, fused

    def _intra_contrast_loss(self, msi, sar, targets):
        msi_emb = F.normalize(self.contrast_projection(msi.mean((-2, -1))), dim=1)
        sar_emb = F.normalize(self.contrast_projection(sar.mean((-2, -1))), dim=1)
        return (_supervised_contrast(msi_emb, msi_emb, targets)
                + _supervised_contrast(sar_emb, sar_emb, targets)) * 0.5

    def forward(self, patches):
        if self.design.residual == "full":
            _, _, _, fused = self._full_features(patches)
            return self._readout(fused)[0]
        base, residual = self._features(patches)
        if residual is not None:
            base = self._fuse(base, residual, self._gate_logits(base, residual))
        return self._readout(base)[0]

    def _private_objective(self, base, targets):
        logits, embedding = self._readout(base)
        if self.design.objective == "focal":
            ce = F.cross_entropy(logits, targets, reduction="none")
            return ((-torch.expm1(-ce)).pow(_FOCAL_GAMMA) * ce).mean()

        classifier_weights = self.net.model.cls.head.weight.flatten(1)
        cosines = F.normalize(embedding, dim=1) @ F.normalize(classifier_weights, dim=1).T
        label_mask = F.one_hot(targets, num_classes=logits.shape[1]).bool()
        competitor = logits.detach().masked_fill(label_mask, -torch.inf).argmax(1, keepdim=True)
        positive = cosines.gather(1, targets[:, None])
        negative = cosines.gather(1, competitor)
        margin = F.relu(_HARD_PAIR_MARGIN + negative - positive).mean()
        return F.cross_entropy(logits, targets) + _HARD_PAIR_WEIGHT * margin

    def batch_objective(self, patches, targets):
        """Compute the configured training loss on the registered, labeled patch."""
        if self.design.residual == "full":
            msi, sar, base, fused = self._full_features(patches)
            if self.design.objective == "anchor_intra_contrast":
                fused_logits, base_logits = self._readout(torch.cat((fused, base), dim=0))[0].chunk(2, dim=0)
                loss = F.cross_entropy(fused_logits, targets) + _BASE_CE_WEIGHT * F.cross_entropy(base_logits, targets)
            else:
                loss = F.cross_entropy(self._readout(fused)[0], targets)
            return loss + _CONTRAST_WEIGHT * self._intra_contrast_loss(msi, sar, targets)
        msi, sar, base, residual = self._branch_features(patches)
        if residual is None:
            return self._private_objective(base, targets)

        gate_logits = self._gate_logits(base, residual)
        fused = self._fuse(base, residual, gate_logits)
        if self.design.residual == "sar":
            views = (fused, base, base - 0.5 * residual, base + 0.5 * residual)
        else:
            views = (fused, base, base + residual)
        # A single readout gives all views the same weights and BatchNorm statistics.
        predictions = self._readout(torch.cat(views, dim=0))[0].chunk(len(views), dim=0)
        fused_logits, base_logits = predictions[:2]
        loss = F.cross_entropy(fused_logits, targets) + _BASE_CE_WEIGHT * F.cross_entropy(base_logits, targets)

        label_index = targets[:, None]
        if self.design.objective == "gain":
            with torch.no_grad():
                low, high = predictions[-2:]
                gain = (high.softmax(1) - low.softmax(1)).gather(1, label_index)
            gate_loss = F.binary_cross_entropy_with_logits(
                gate_logits, (gain > 0).to(gain.dtype), weight=gain.abs(), reduction="mean")
            loss = loss + _GAIN_WEIGHT * gate_loss
        if self.design.objective == "guard":
            base_score = base_logits.detach().softmax(1).gather(1, label_index)
            fused_score = fused_logits.softmax(1).gather(1, label_index)
            loss = loss + _GUARD_WEIGHT * F.relu(base_score - fused_score).mean()
        if self.design.objective == "intra_contrast":
            loss = loss + _CONTRAST_WEIGHT * self._intra_contrast_loss(msi, sar, targets)
        return loss
