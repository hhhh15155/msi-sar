"""M2Heat redesign adapters. The original P and Full code are imported unchanged."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .ablation import M2HeatAblation
from .redesign_fusion import (
    CorrelationFusion, CrossModalMixer, FrequencyFusion, HaarFusion, InteractionFusion,
    MaskedViews, ModalCorrection, PhaseAmplitudeFusion,
)
from .redesign_spatial import (
    BandConditioning, DirectionalStemInput, FourierKernel, GraphHeat, PatchAlignment,
    RotatedKernel, SpectralGroups, _interior, graph_neighbors,
)
from .redesign_specs import COUPLED_SETTINGS, FULL_VARIANTS, GRAPH_SETTINGS, VARIANT_GROUP


def build_redesign(variant, **kwargs):
    if variant in COUPLED_SETTINGS:
        from .coupled import CoupledM2Heat

        return CoupledM2Heat(variant, **kwargs)
    return M2HeatRedesign(variant, **kwargs)


def intervention(x, msi_channels, mode, active=None):
    """Hide selected regions or one modality while leaving the target label intact."""
    x = x.clone()
    if active is None:
        active = torch.ones(x.size(0), device=x.device, dtype=torch.bool)
    if mode in ('missing_msi', 'missing_sar'):
        start, stop = (0, msi_channels) if mode == 'missing_msi' else (msi_channels, x.size(1))
        x[active, start:stop] = 0
        return x
    if mode not in ('same', 'complementary'):
        raise ValueError(f'Unsupported intervention {mode!r}')
    size = min(3, x.size(-1) // 2)
    x[active, :msi_channels, :size, :size] = 0
    corner = slice(0, size) if mode == 'same' else slice(-size, None)
    x[active, msi_channels:, corner, corner] = 0
    return x


class M2HeatRedesign(M2HeatAblation):
    def __init__(self, variant, *, num_classes, patch_size, spectral_channels, sar_channels):
        self.group = VARIANT_GROUP[variant]
        if self.group == 'coupled':
            raise ValueError('Use build_redesign for coupled heat variants')
        if int(patch_size) < 5:
            raise ValueError('Redesign experiments require an odd patch size of at least 5')
        if (int(spectral_channels), int(sar_channels)) not in ((10, 4), (6, 1)):
            raise ValueError('Expected a project 10+4 or 6+1 input')
        self.full = variant in FULL_VARIANTS
        reference = 'private'
        if self.full:
            reference = 'wo_shared_hco' if self.group == 'shared' else 'wo_cff'
        super().__init__(reference, num_classes, patch_size, spectral_channels, sar_channels)
        self.variant = variant
        self.num_classes = int(num_classes)
        core = self.net.model
        width = core.feature_width
        self.graph = GRAPH_SETTINGS.get(variant)

        if self.group == 'fdconv':
            stem = core.stem_hsi if '_msi' in variant else core.stem_aux
            stem.conv2 = FourierKernel(stem.conv2, adaptive=not variant.endswith('_static'))
        elif self.group == 'rotation':
            core.stem_hsi.conv2 = RotatedKernel(core.stem_hsi.conv2)
        elif self.group == 'spectral':
            self.spectral_group = SpectralGroups(self.spectral_channels, variant)
        elif self.group == 'direction':
            core.stem_aux.conv1 = DirectionalStemInput(core.stem_aux.conv1, directional=variant == 'direction_sar')
        elif self.group == 'sensor':
            self.bands = BandConditioning(self.spectral_channels, sar_channels, metadata=variant == 'sensor_metadata')

        if self.graph:
            branch, source = self.graph
            layer_name, fve_name = ('hclayer_hsi', 'fves_hsi') if branch == 'msi' else ('hclayer_aux', 'fves_aux')
            for block in getattr(core, layer_name).layers:
                block['hco'] = GraphHeat(block['hco'])
            delattr(core, fve_name)
            if source != 'uniform':
                self.register_buffer('edge_scale', torch.tensor(.1))

        self.fusion = None
        if self.group == 'wavelet':
            self.fusion = HaarFusion(width, detail='_low_' not in variant)
        elif self.group == 'frequency':
            self.fusion = FrequencyFusion(width, self.patch_size, variant)
        elif self.group == 'pad':
            self.fusion = PhaseAmplitudeFusion(width, variant)
        elif self.group == 'masked':
            self.fusion = MaskedViews(width, self.patch_size, variant)
        elif self.group == 'cafm':
            self.fusion = CorrelationFusion(width, correlated=variant == 'fusion_cafm')
        elif self.group == 'interaction':
            self.fusion = InteractionFusion(width, variant)
        elif self.group == 'mafi':
            self.correct_msi = ModalCorrection(width) if variant in ('mafi_sar_to_msi', 'mafi_both') else None
            self.correct_sar = ModalCorrection(width) if variant in ('mafi_msi_to_sar', 'mafi_both') else None
        elif self.group == 'shared':
            self.correct_msi = ModalCorrection(width, spatial_first=True)
            self.correct_sar = ModalCorrection(width, spatial_first=True)
            self.cross_modal = CrossModalMixer(width) if variant == 'shared_fcm_ffm' else None
        elif self.group == 'anchor':
            self.target_weight = nn.Parameter(torch.zeros((self.num_classes, width // 2)))
        elif self.group == 'prototype':
            views = 1 if variant == 'prototype_joint' else 2
            self.register_buffer('prototype_mean', torch.zeros(views, self.num_classes, width))
            self.register_buffer('prototype_var', torch.ones_like(self.prototype_mean))
        elif self.group == 'alignment':
            self.alignment = PatchAlignment()

    def _unpack(self, x):
        x = x.squeeze(1)
        if x.ndim != 4 or x.shape[1:] != (self.num_channels, self.patch_size, self.patch_size):
            raise ValueError(f'Expected packed M2Heat patches, got {tuple(x.shape)}')
        return x

    def streams(self, x, oracle_shift=None):
        core = self.net.model
        x = self._unpack(x)
        if self.group == 'sensor':
            x = self.bands(x)
        if self.group == 'intervention' and self.training and self.variant != 'intervention_confidence':
            active = torch.rand(x.size(0), device=x.device) < .25
            mode = self.variant.removeprefix('intervention_')
            if mode == 'missing':
                choose = torch.rand(x.size(0), device=x.device) < .5
                x = intervention(x, self.spectral_channels, 'missing_msi', active & choose)
                x = intervention(x, self.spectral_channels, 'missing_sar', active & ~choose)
            else:
                x = intervention(x, self.spectral_channels, mode, active)
        msi, sar = x[:, :self.spectral_channels], x[:, self.spectral_channels:]
        if self.group == 'spectral':
            msi = self.spectral_group(msi)
        m, m_shared = core.stem_hsi(msi).chunk(2, dim=1)
        s, s_shared = core.stem_aux(sar).chunk(2, dim=1)
        m_fve, s_fve = getattr(core, 'fves_hsi', None), getattr(core, 'fves_aux', None)
        if self.graph:
            branch, source = self.graph
            reference = msi if source == 'msi' else sar
            weights = graph_neighbors(reference, getattr(self, 'edge_scale', None))
            if branch == 'msi':
                m_fve = weights
            else:
                s_fve = weights
        m = core.hclayer_hsi(m, m_fve)
        s = core.hclayer_aux(s, s_fve)
        if oracle_shift is not None:
            # The same valid interior as the estimated alignment. The rim is unchanged.
            aligned = s.clone()
            aligned[..., 1:-1, 1:-1] = _interior(s, *oracle_shift)
            s = aligned
        elif self.group == 'alignment':
            s = self.alignment(msi, sar, s)
        return m, s, m_shared, s_shared

    def prototype_features(self, x):
        m, s, _, _ = self.streams(x)
        if self.variant == 'prototype_joint':
            return ((m + s) * .5).mean((-2, -1)).unsqueeze(1)
        return torch.stack((m.mean((-2, -1)), s.mean((-2, -1))), dim=1)

    def _classify(self, x, coords, oracle_shift):
        if self.group == 'prototype':
            embedding = self.prototype_features(x)
            distance = (embedding[:, :, None] - self.prototype_mean).square() / self.prototype_var
            return -(distance + self.prototype_var.log()).mean((1, 3))
        core = self.net.model
        m, s, m_shared, s_shared = self.streams(x, oracle_shift)
        if self.group == 'mafi':
            m, s = (self.correct_msi(m, s) if self.correct_msi is not None else m,
                    self.correct_sar(s, m) if self.correct_sar is not None else s)
        if self.group == 'shared':
            feature = core.cff(m, s)
        else:
            feature = (m + s) * .5 if self.fusion is None else self.fusion(m, s)
        if self.full:
            if self.group == 'shared':
                m_shared, s_shared = self.correct_msi(m_shared, s_shared), self.correct_sar(s_shared, m_shared)
                if self.cross_modal is not None:
                    m_shared, s_shared = self.cross_modal(m_shared, s_shared)
                shared = torch.cat((m_shared, s_shared), dim=1)
            else:
                shared = core.hclayer_fuse(torch.cat((m_shared, s_shared), dim=1), core.fves_fuse)
            feature = core.cof1 * feature + core.cof2 * core.proj(shared)
        if self.group != 'anchor':
            return core.cls(feature).clamp_min(1e-7).log()
        for layer in tuple(core.cls.features)[:-1]:
            feature = layer(feature)
        pooled = core.cls.features[-1](feature)
        logits = core.cls.head(pooled).flatten(1)
        if coords is None or self.variant == 'anchor_fixed':
            target = feature[:, :, self.patch_size // 2, self.patch_size // 2]
        else:
            indices = torch.arange(feature.size(0), device=feature.device)
            target = feature.permute(0, 2, 3, 1)[indices, coords[:, 0], coords[:, 1]]
        logits = logits + F.linear(target - pooled.flatten(1), self.target_weight)
        return logits.softmax(dim=1).clamp_min(1e-7).log()

    def forward(self, x, coords=None, *, oracle_shift=None):
        if x.ndim == 6:
            if coords is None or coords.shape != (*x.shape[:2], 2):
                raise ValueError('Each paired crop requires a matching target coordinate')
            logits = self._classify(x.flatten(0, 1), coords.flatten(0, 1), None)
            return logits.reshape(*x.shape[:2], self.num_classes)
        return self._classify(x, coords, oracle_shift)

    def confidence_logits(self, x, targets):
        """Produce ordinary predictions and intentionally mismatched modality predictions."""
        m, s, _, _ = self.streams(x)
        match = targets[:, None] != targets[None, :]
        valid = match.any(1)
        other = match.int().argmax(1)
        clean = .5 * (m + s)
        altered = .5 * (m[valid] + s[other[valid]])
        logits = self.net.model.cls(torch.cat((clean, altered), dim=0)).clamp_min(1e-7).log()
        return logits[:len(targets)], logits[len(targets):]
