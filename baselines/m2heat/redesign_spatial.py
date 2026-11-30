"""Small-patch changes to the inputs, stems and heat propagation."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _conv(layer, x, weight):
    return F.conv2d(x, weight, layer.bias, layer.stride, layer.padding, layer.dilation, layer.groups)


class RotatedKernel(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        kernel = torch.stack([self.layer.weight.rot90(k, (-2, -1)) for k in range(4)]).mean(0)
        return _conv(self.layer, x, kernel)


class FourierKernel(nn.Module):
    """A 3×3 kernel with three disjoint Fourier bands; gates can be static or sample-wise."""

    def __init__(self, layer, *, adaptive):
        super().__init__()
        self.layer = layer
        self.adaptive = adaptive
        radius = torch.fft.fftfreq(3)[:, None].square() + torch.fft.rfftfreq(3)[None, :].square()
        self.register_buffer('bands', torch.stack((radius == 0, (radius > 0) & (radius < .16),
                                                   radius >= .16)), persistent=False)
        self.scale = nn.Linear(layer.in_channels, 3)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, x):
        summary = x.mean(dim=(-2, -1))
        if not self.adaptive:
            summary = torch.ones_like(summary)
            weights = 1 + self.scale(summary[:1]).tanh()
        else:
            weights = 1 + self.scale(summary).tanh()
        fft = torch.fft.rfft2(self.layer.weight)
        band_kernels = torch.fft.irfft2(fft[None] * self.bands[:, None, None], s=(3, 3))
        if self.adaptive:
            components = [F.conv2d(x, kernel, padding=1) for kernel in band_kernels]
            return sum(part * weights[:, i, None, None, None] for i, part in enumerate(components)) + (
                self.layer.bias[None, :, None, None])
        kernel = (band_kernels * weights.flatten()[:, None, None, None, None]).sum(0)
        return _conv(self.layer, x, kernel)


class DirectionalStemInput(nn.Module):
    """Compare signed axial/diagonal differences with equal-width gradient input."""

    def __init__(self, layer, *, directional):
        super().__init__()
        self.directional = directional
        self.projection = nn.Conv2d(5 * layer.in_channels, layer.out_channels, 3, padding=1)
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.weight[:, :layer.in_channels].copy_(layer.weight)
            self.projection.bias.copy_(layer.bias)

    def forward(self, x):
        p = F.pad(x, (1, 1, 1, 1), mode='replicate')
        dx = (p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) * .5
        dy = (p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) * .5
        if self.directional:
            a = (p[..., 2:, 2:] - p[..., :-2, :-2]) * .5
            b = (p[..., 2:, :-2] - p[..., :-2, 2:]) * .5
            extra = (dx, dy, a, b)
        else:
            magnitude = (dx.square() + dy.square() + 1e-8).sqrt()
            extra = (dx, dy, magnitude, F.avg_pool2d(magnitude, 3, stride=1, padding=1))
        return self.projection(torch.cat((x, *extra), dim=1))


# The 10-channel order is verified by the YRD preparation and export metadata.
SENTINEL2_NM = (490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190)
SENTINEL2_RESOLUTION_M = (10, 10, 10, 20, 20, 20, 10, 20, 20, 20)


class BandConditioning(nn.Module):
    def __init__(self, msi_channels, sar_channels, *, metadata):
        super().__init__()
        channels = msi_channels + sar_channels
        descriptor = torch.zeros((channels, 4))
        descriptor[msi_channels:, 3] = 1
        if metadata:
            if msi_channels == 10:
                descriptor[:msi_channels, 0] = torch.tensor(SENTINEL2_NM) / 2500
                descriptor[:msi_channels, 1] = torch.tensor(SENTINEL2_RESOLUTION_M) / 30
                descriptor[:msi_channels, 2] = 1  # per-band metadata known
            else:
                # The six-channel file has no verified per-band order. Only use
                # Landsat's nominal optical sampling class, without wavelengths.
                descriptor[:msi_channels, 1] = 1
        else:
            descriptor[:msi_channels, 0] = torch.linspace(0, 1, msi_channels)
            descriptor[msi_channels:, 0] = torch.linspace(0, 1, sar_channels)
            descriptor[:, 2] = 1
        self.register_buffer('descriptor', descriptor)
        self.scale = nn.Sequential(nn.Linear(4, 12), nn.GELU(), nn.Linear(12, 1))
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)

    def forward(self, x):
        gain = 1 + self.scale(self.descriptor).flatten().tanh()
        return x * gain[None, :, None, None]


class SpectralGroups(nn.Module):
    """Three summaries and one common projection with matched parameter counts."""

    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode
        self.channels = channels
        self.gain = nn.Parameter(torch.ones(channels))
        self.project = nn.Conv2d(3, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.register_buffer('membership', torch.zeros(3, channels))
        self.fit(None)

    @torch.no_grad()
    def fit(self, pixels):
        if self.mode == 'spectral_global':
            phase = torch.arange(self.channels, device=self.membership.device) * (2 * torch.pi / self.channels)
            offsets = torch.arange(3, device=phase.device)[:, None] * (2 * torch.pi / 3)
            weights = .5 + .4 * (phase + offsets).cos()
        else:
            if self.channels == 10:
                groups = ((0, 1, 2), (3, 4, 5, 6, 7), (8, 9))
            elif pixels is not None:
                # A training-only correlation grouping when band identities are unknown.
                centered = pixels - pixels.mean(0)
                unit = centered / np.maximum(np.sqrt((centered ** 2).sum(0)), 1e-8)
                correlation = np.abs(unit.T @ unit)
                unused = set(range(self.channels))
                groups = []
                while unused:
                    pair = max(combinations(sorted(unused), 2), key=lambda p: correlation[p])
                    groups.append(pair)
                    unused.difference_update(pair)
            else:
                groups = ((0, 1), (2, 3), (4, 5))
            if self.mode == 'spectral_shuffled':
                permutation = np.random.default_rng(29).permutation(self.channels)
                groups = [tuple(int(permutation[i]) for i in group) for group in groups]
            weights = torch.zeros_like(self.membership)
            for i, group in enumerate(groups):
                weights[i, list(group)] = 1
        self.membership.copy_(weights / weights.sum(1, keepdim=True))

    def forward(self, x):
        weights = self.membership * self.gain[None, :]
        mean = torch.einsum('gc,bchw->bghw', weights, x)
        return x + self.project(mean)


def graph_neighbors(x, scale=None):
    horizontal = (x[..., 1:] - x[..., :-1]).abs().mean(1, keepdim=True)
    vertical = (x[..., 1:, :] - x[..., :-1, :]).abs().mean(1, keepdim=True)
    if scale is None:
        return torch.ones_like(horizontal), torch.ones_like(vertical)
    return tuple((-.5 * (edge / scale).square()).clamp_min(-12).exp() for edge in (horizontal, vertical))


def neighbor_sum(x, horizontal, vertical):
    return (
        F.pad(x[..., 1:] * horizontal, (0, 1, 0, 0))
        + F.pad(x[..., :-1] * horizontal, (1, 0, 0, 0))
        + F.pad(x[..., 1:, :] * vertical, (0, 0, 0, 1))
        + F.pad(x[..., :-1, :] * vertical, (0, 0, 1, 0))
    )


class GraphHeat(nn.Module):
    """Keep the original input gate and output projection, swap only the propagator."""

    def __init__(self, original):
        super().__init__()
        self.dwconv = original.dwconv
        self.linear = original.linear
        self.out_norm = original.out_norm
        self.out_linear = original.out_linear

    def forward(self, x, edges):
        x, gate = self.linear(self.dwconv(x).permute(0, 2, 3, 1)).chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2)
        degree = neighbor_sum(torch.ones_like(x[:, :1]), *edges).clamp_min(1e-6)
        for _ in range(2):
            x = .5 * (x + neighbor_sum(x, *edges) / degree)
        x = self.out_norm(x.permute(0, 2, 3, 1)) * F.silu(gate)
        return self.out_linear(x).permute(0, 3, 1, 2).contiguous()


CARDINAL_SHIFTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


def _interior(x, dr, dc):
    return x[..., 1 + dr:x.shape[-2] - 1 + dr, 1 + dc:x.shape[-1] - 1 + dc]


def _structure(x):
    hp = F.pad((x[..., 1:] - x[..., :-1]).abs(), (0, 1, 0, 0))
    vp = F.pad((x[..., 1:, :] - x[..., :-1, :]).abs(), (0, 0, 0, 1))
    return (hp + vp).mean(1, keepdim=True)


class PatchAlignment(nn.Module):
    """Estimate a cardinal shift from structure similarity, with an identity fallback."""

    def forward(self, msi, sar, features):
        msi = _interior(_structure(msi), 0, 0).flatten(1)
        msi = F.normalize(msi - msi.mean(1, keepdim=True), dim=-1, eps=1e-6)
        sar = _structure(sar)
        scores = []
        for dr, dc in CARDINAL_SHIFTS:
            window = _interior(sar, dr, dc).flatten(1)
            window = F.normalize(window - window.mean(1, keepdim=True), dim=-1, eps=1e-6)
            scores.append((msi * window).sum(-1))
        values, selected = torch.stack(scores, dim=1).topk(2, dim=1)
        confident = (values[:, 0] >= .4) & (values[:, 0] - values[:, 1] >= .1)
        inner = _interior(features, 0, 0)
        for i, (dr, dc) in enumerate(CARDINAL_SHIFTS[1:], 1):
            pick = (confident & (selected[:, 0] == i))[:, None, None, None]
            inner = torch.where(pick, _interior(features, dr, dc), inner)
        output = features.clone()
        output[..., 1:-1, 1:-1] = inner
        return output
