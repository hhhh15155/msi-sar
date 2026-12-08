"""M2Heat branch combinations and a raw-patch linear reference."""
from __future__ import annotations

import torch
from torch import nn

from baselines._hsi_adapters.m2heat_patch import _m2heat
from .heat_compensation import LocalHeatCompensation

VARIANTS = ('wo_specific_hco', 'wo_shared_hco', 'wo_cff')
MODULE_VARIANTS = ('linear_base', 'private', 'private_shared', 'private_fusion')
PRIVATE_PART_VARIANTS = ('private_neither', 'private_stem_only', 'private_hclayer_only')
CENTER_POOL_VARIANT = 'private_center_pool'
DIFFERENCE_FUSION_VARIANT = 'private_difference_fusion'
HEAT_COMPENSATION_VARIANTS = ('private_hco_local_conv', 'private_hco_residual_conv')
SUITE_VARIANTS = {
    'legacy': VARIANTS,
    'modules': MODULE_VARIANTS,
    'private_parts': PRIVATE_PART_VARIANTS,
    'private_pooling': (CENTER_POOL_VARIANT,),
    'private_difference': (DIFFERENCE_FUSION_VARIANT,),
    'private_heat_compensation': HEAT_COMPENSATION_VARIANTS,
}
CONFIGURED_VARIANTS = (MODULE_VARIANTS + PRIVATE_PART_VARIANTS + HEAT_COMPENSATION_VARIANTS
                       + (CENTER_POOL_VARIANT, DIFFERENCE_FUSION_VARIANT))

_NO_PRIVATE_HCLAYERS = ('wo_specific_hco', 'private_neither', 'private_stem_only')
_NO_STEMS = ('private_neither', 'private_hclayer_only')
_PRIVATE_ONLY = (('private', CENTER_POOL_VARIANT, DIFFERENCE_FUSION_VARIANT)
                 + PRIVATE_PART_VARIANTS + HEAT_COMPENSATION_VARIANTS)


class _CenterGlobalAveragePool(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        row, col = (size // 2 for size in x.shape[-2:])
        center = x[..., row - 1:row + 2, col - 1:col + 2]
        global_mean = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        return (global_mean + center.mean(dim=(-2, -1), keepdim=True)) * 0.5


class _MeanDifferenceProjection(nn.Module):
    """Reuse P's 1x1 on the mean and add a bias-free 1x1 on the signed difference."""

    def __init__(self, projection: nn.Conv2d):
        super().__init__()
        self.weight = projection.weight
        self.bias = projection.bias
        self.difference_weight = nn.Parameter(torch.zeros_like(self.weight))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        msi, sar = features.chunk(2, dim=1)
        mean = torch.nn.functional.conv2d((msi + sar) / 2, self.weight, self.bias)
        difference = torch.nn.functional.conv2d((msi - sar) / 2, self.difference_weight)
        return mean + difference


class _AblatedCore(_m2heat.M2Heat):
    def __init__(self, variant: str, **kwargs):
        if variant not in VARIANTS + CONFIGURED_VARIANTS or variant == 'linear_base':
            raise ValueError(f'Unsupported M2Heat core variant: {variant!r}')
        # Construct in the original order before removing bypassed parameters:
        # all retained weights and the RNG state match the original initialization.
        super().__init__(**kwargs)
        self.variant = variant
        self.feature_width = kwargs['dim']
        if variant in _NO_STEMS and sum(kwargs['num_patches']) > self.feature_width:
            raise ValueError('Raw modalities must fit in disjoint slots of the feature width')
        removed = {
            'wo_shared_hco': ('hclayer_fuse', 'fves_fuse'),
            'wo_cff': ('cff',),
            'private_shared': ('cff', 'cof1', 'cof2'),
            'private_fusion': ('hclayer_fuse', 'fves_fuse', 'proj', 'cof2'),
        }.get(variant, ())
        if variant in _PRIVATE_ONLY:
            removed += ('hclayer_fuse', 'fves_fuse', 'proj', 'cff', 'cof1', 'cof2')
        if variant in _NO_PRIVATE_HCLAYERS:
            removed += ('hclayer_hsi', 'hclayer_aux', 'fves_hsi', 'fves_aux')
        if variant in _NO_STEMS:
            removed += ('stem_hsi', 'stem_aux')
        for name in removed:
            delattr(self, name)
        if variant == CENTER_POOL_VARIANT:
            self.cls.features[-1] = _CenterGlobalAveragePool()
        if variant == DIFFERENCE_FUSION_VARIANT:
            self.cls.features[0] = _MeanDifferenceProjection(self.cls.features[0])
        if variant in HEAT_COMPENSATION_VARIANTS:
            for layer in (self.hclayer_hsi, self.hclayer_aux):
                block = layer.layers[-1]
                block['hco'] = LocalHeatCompensation(block['hco'], use_residual=variant == 'private_hco_residual_conv')

    def _stem_features(self, hsi, auxiliary):
        hsi, hsi_gate = self.stem_hsi(hsi).chunk(2, dim=1)
        auxiliary, aux_gate = self.stem_aux(auxiliary).chunk(2, dim=1)
        return hsi, auxiliary, hsi_gate, aux_gate

    def _private_features(self, hsi, auxiliary):
        return self.hclayer_hsi(hsi, self.fves_hsi), self.hclayer_aux(auxiliary, self.fves_aux)

    def _shared_features(self, hsi_gate, aux_gate):
        fused = torch.cat((hsi_gate, aux_gate), dim=1)
        if self.variant != 'wo_shared_hco':
            fused = self.hclayer_fuse(fused, self.fves_fuse)
        return self.proj(fused)

    def forward(self, hsi, auxiliary):
        if self.variant in _NO_STEMS:
            msi_channels, sar_channels = hsi.shape[1], auxiliary.shape[1]
            # Disjoint slots keep the original MSI/SAR bands separate before the mean.
            hsi = torch.nn.functional.pad(hsi, (0, 0, 0, 0, 0, self.feature_width - msi_channels))
            auxiliary = torch.nn.functional.pad(auxiliary, (0, 0, 0, 0, msi_channels,
                                                             self.feature_width - msi_channels - sar_channels))
        else:
            hsi, auxiliary, hsi_gate, aux_gate = self._stem_features(hsi, auxiliary)
        if self.variant not in _NO_PRIVATE_HCLAYERS:
            hsi, auxiliary = self._private_features(hsi, auxiliary)
        if self.variant == DIFFERENCE_FUSION_VARIANT:
            return self.cls(torch.cat((hsi, auxiliary), dim=1))
        if self.variant in _PRIVATE_ONLY:
            return self.cls((hsi + auxiliary) / 2)
        if self.variant == 'private_fusion':
            return self.cls(self.cff(hsi, auxiliary) * self.cof1)

        residual = self._shared_features(hsi_gate, aux_gate)
        if self.variant == 'private_shared':
            return self.cls((hsi + auxiliary) / 2 + residual)
        specific = (hsi + auxiliary) / 2 if self.variant == 'wo_cff' else self.cff(hsi, auxiliary)
        return self.cls(specific * self.cof1 + residual * self.cof2)


class M2HeatAblation(nn.Module):
    def __init__(self, variant: str, num_classes=8, patch_size=11,
                 spectral_channels=10, sar_channels=4):
        super().__init__()
        if int(patch_size) <= 0 or int(patch_size) % 2 != 1:
            raise ValueError('patch_size must be a positive odd integer')
        self.patch_size = int(patch_size)
        if variant == CENTER_POOL_VARIANT and self.patch_size < 3:
            raise ValueError('Center pooling requires patch_size >= 3')
        self.spectral_channels = int(spectral_channels)
        self.num_channels = self.spectral_channels + int(sar_channels)
        self.variant = variant
        if variant == 'linear_base':
            self.classifier = nn.Linear(self.num_channels * self.patch_size ** 2, int(num_classes))
            return
        # Preserve original checkpoint key prefixes and original log-prob interface.
        self.net = nn.Module()
        self.net.model = _AblatedCore(
            variant=variant, patch_size=self.patch_size, num_classes=int(num_classes),
            num_patches=(self.spectral_channels, int(sar_channels)), dim=64,
            hidden_dim=64, depth=2, fves_init='trunc_normal', fves_std=0.02,
            fves_trainable=True)

    def _unpack_patch(self, x):
        x = x.squeeze(dim=1)
        if x.ndim != 4 or x.shape[1] != self.num_channels or x.shape[-2:] != (self.patch_size, self.patch_size):
            raise ValueError(f'Expected [B,1,{self.num_channels},{self.patch_size},{self.patch_size}], got {tuple(x.shape)}')
        return x

    def forward(self, x):
        x = self._unpack_patch(x)
        if self.variant == 'linear_base':
            return self.classifier(x.flatten(1))
        probabilities = self.net.model(x[:, :self.spectral_channels], x[:, self.spectral_channels:])
        return torch.log(probabilities.clamp_min(1e-7))
