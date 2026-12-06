"""Couple the private heat responses and reuse exchange rates for center readout."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .ablation import M2HeatAblation
from .heat_compensation import heat_output, heat_response
from .redesign_spatial import neighbor_sum
from .redesign_specs import COUPLED_SETTINGS


def response_energy(feature: torch.Tensor) -> torch.Tensor:
    return feature.square().mean(dim=-1).clamp_min(1e-8).sqrt().unsqueeze(1)


def local_correlation(msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
    moments = torch.cat((msi, sar, msi.square(), sar.square(), msi * sar), dim=1)
    mean_m, mean_s, square_m, square_s, product = F.avg_pool2d(
        moments, 3, stride=1, padding=1, count_include_pad=False
    ).chunk(5, dim=1)
    variance_m = (square_m - mean_m.square()).clamp_min(0)
    variance_s = (square_s - mean_s.square()).clamp_min(0)
    scale = (variance_m * variance_s).clamp_min(1e-10).sqrt()
    return ((product - mean_m * mean_s) / scale).clamp(-1, 1)


def exchange_pair(msi: torch.Tensor, sar: torch.Tensor, rate: torch.Tensor):
    transfer = rate * (sar - msi)
    return msi + transfer, sar - transfer


def spatial_affinities(structure: torch.Tensor, residual_energy: torch.Tensor):
    horizontal = (structure[:, :, 1:] - structure[:, :, :-1]).abs().mean(dim=-1).unsqueeze(1)
    vertical = (structure[:, 1:] - structure[:, :-1]).abs().mean(dim=-1).unsqueeze(1)
    horizontal_energy = (residual_energy[..., 1:] - residual_energy[..., :-1]).abs()
    vertical_energy = (residual_energy[..., 1:, :] - residual_energy[..., :-1, :]).abs()
    dimensions = (-2, -1)
    scale = (horizontal.mean(dimensions, keepdim=True) + vertical.mean(dimensions, keepdim=True)) * .5
    energy_scale = (horizontal_energy.mean(dimensions, keepdim=True)
                    + vertical_energy.mean(dimensions, keepdim=True)) * .5
    scale = scale.clamp_min(1e-4)
    energy_scale = energy_scale.clamp_min(1e-4)
    return (
        (-horizontal / scale - .5 * horizontal_energy / energy_scale).clamp_min(-12).exp(),
        (-vertical / scale - .5 * vertical_energy / energy_scale).clamp_min(-12).exp(),
    )


def center_weights(msi_edges, sar_edges, rate: torch.Tensor) -> torch.Tensor:
    """Propagate unit mass from the registered center with patch-local edges."""
    ones = torch.ones_like(rate)
    msi_degree = ones + neighbor_sum(ones, *msi_edges)
    sar_degree = ones + neighbor_sum(ones, *sar_edges)
    seed = torch.zeros_like(rate)
    seed[..., rate.shape[-2] // 2, rate.shape[-1] // 2] = .5
    msi, sar = seed, seed
    for _ in range(2):
        msi, sar = msi / msi_degree, sar / sar_degree
        msi, sar = exchange_pair(msi + neighbor_sum(msi, *msi_edges),
                                 sar + neighbor_sum(sar, *sar_edges), rate)
    weights = msi + sar
    return weights / weights.sum(dim=(-2, -1), keepdim=True)


class CoupledM2Heat(M2HeatAblation):
    group = 'coupled'

    def __init__(self, variant, *, num_classes, patch_size, spectral_channels, sar_channels):
        if int(patch_size) < 5:
            raise ValueError('Coupled M2Heat requires an odd patch size of at least 5')
        if (int(spectral_channels), int(sar_channels)) not in ((10, 4), (6, 1)):
            raise ValueError('Expected a project 10+4 or 6+1 input')
        super().__init__('private', num_classes, patch_size, spectral_channels, sar_channels)
        self.variant = variant
        self.num_classes = int(num_classes)
        self.gate_input, self.exchange_mode, self.readout = COUPLED_SETTINGS[variant]
        self.exchange_channels = self.net.model.feature_width // 4
        self.exchange_slope = nn.Parameter(torch.zeros(()))
        self.exchange_bias = nn.Parameter(torch.tensor(-3.0))
        if self.readout != 'gap':
            self.readout_logit = nn.Parameter(torch.tensor(-3.0))

    def _readout_weights(self, msi_response, sar_response, msi_energy, sar_energy, rate):
        if self.readout == 'geometric':
            uniform = torch.ones_like(rate[..., 1:]), torch.ones_like(rate[..., 1:, :])
            return center_weights(uniform, uniform, torch.zeros_like(rate))
        msi_edges = spatial_affinities(msi_response, msi_energy)
        sar_edges = spatial_affinities(sar_response, sar_energy)
        if self.readout == 'mean_exchange':
            rate = rate.mean(dim=(-2, -1), keepdim=True).expand_as(rate)
        return center_weights(msi_edges, sar_edges, rate)

    def forward(self, x):
        x = x.squeeze(1)
        if x.ndim != 4 or x.shape[1:] != (self.num_channels, self.patch_size, self.patch_size):
            raise ValueError(f'Expected packed Coupled M2Heat patches, got {tuple(x.shape)}')
        core = self.net.model
        msi, sar = x.split((self.spectral_channels, self.num_channels - self.spectral_channels), dim=1)
        msi = core.stem_hsi(msi)[:, :core.feature_width]
        sar = core.stem_aux(sar)[:, :core.feature_width]
        msi_layers, sar_layers = core.hclayer_hsi.layers, core.hclayer_aux.layers
        first_msi, first_sar = msi_layers[0], sar_layers[0]
        msi_hco, sar_hco = first_msi['hco'], first_sar['hco']
        msi_input, msi_diffusion, msi_gate = heat_response(msi_hco, first_msi['norm1'](msi), core.fves_hsi)
        sar_input, sar_diffusion, sar_gate = heat_response(sar_hco, first_sar['norm1'](sar), core.fves_aux)

        k = self.exchange_channels
        msi_shared, msi_private = msi_diffusion.split((k, core.feature_width - k), dim=-1)
        sar_shared, sar_private = sar_diffusion.split((k, core.feature_width - k), dim=-1)
        msi_feature, sar_feature = msi_input[..., :k], sar_input[..., :k]
        if self.gate_input == 'residual':
            msi_feature, sar_feature = msi_feature - msi_shared, sar_feature - sar_shared
        msi_energy, sar_energy = response_energy(msi_feature), response_energy(sar_feature)
        agreement = local_correlation(msi_energy, sar_energy)
        rate = .5 * (F.softplus(self.exchange_slope) * agreement + self.exchange_bias).sigmoid()
        if self.exchange_mode == 'global':
            rate = rate.mean(dim=(-2, -1), keepdim=True).expand_as(rate)
        spatial_rate = rate.permute(0, 2, 3, 1)

        if self.exchange_mode == 'add':
            transferred_msi = msi_shared + spatial_rate * sar_shared
            transferred_sar = sar_shared + spatial_rate * msi_shared
        else:
            transferred_msi, transferred_sar = exchange_pair(msi_shared, sar_shared, spatial_rate)
        msi_response = torch.cat((transferred_msi, msi_private), dim=-1)
        sar_response = torch.cat((transferred_sar, sar_private), dim=-1)
        msi = msi + heat_output(msi_hco, msi_response, msi_gate)
        sar = sar + heat_output(sar_hco, sar_response, sar_gate)
        msi = msi + first_msi['ffn'](first_msi['norm2'](msi))
        sar = sar + first_sar['ffn'](first_sar['norm2'](sar))

        for msi_block, sar_block in zip(msi_layers[1:], sar_layers[1:]):
            msi = msi + msi_block['hco'](msi_block['norm1'](msi), core.fves_hsi)
            sar = sar + sar_block['hco'](sar_block['norm1'](sar), core.fves_aux)
            msi = msi + msi_block['ffn'](msi_block['norm2'](msi))
            sar = sar + sar_block['ffn'](sar_block['norm2'](sar))
        features = .5 * (msi + sar)
        if self.readout == 'gap':
            return core.cls(features).clamp_min(1e-7).log()
        weights = self._readout_weights(msi_shared, sar_shared, msi_energy, sar_energy, rate)
        for layer in list(core.cls.features)[:-1]:
            features = layer(features)
        global_mean = core.cls.features[-1](features)
        center_mean = (features * weights).sum(dim=(-2, -1), keepdim=True)
        pooled = global_mean.lerp(center_mean, self.readout_logit.sigmoid())
        return core.cls.head(pooled).flatten(1).softmax(dim=1).clamp_min(1e-7).log()
