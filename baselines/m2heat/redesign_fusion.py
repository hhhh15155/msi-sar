"""Fusion operators for the independent small-patch M2Heat comparisons."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class ModalCorrection(nn.Module):
    def __init__(self, channels, *, spatial_first=False):
        super().__init__()
        self.spatial_first = spatial_first
        self.channel = nn.Sequential(nn.Conv2d(channels, 8, 1), nn.GELU(), nn.Conv2d(8, channels, 1))
        self.spatial = nn.Conv2d(2, 1, 3, padding=1)
        self.strength = nn.Parameter(torch.zeros(2))

    def forward(self, current, other):
        descriptors = torch.cat((other.mean(1, keepdim=True), other.amax(1, keepdim=True)), dim=1)
        spatial = 2 * self.spatial(descriptors).sigmoid() - 1
        if self.spatial_first:
            current = current + self.strength[0] * other * spatial
            pooled = (other * (1 + spatial)).mean((-2, -1), keepdim=True)
            channel = 2 * self.channel(pooled).sigmoid() - 1
            return current + self.strength[1] * other * channel
        channel = 2 * self.channel(other.mean((-2, -1), keepdim=True)).sigmoid() - 1
        current = current + self.strength[0] * current * channel
        return current + self.strength[1] * current * spatial


class CrossModalMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, msi, sar):
        m = self.norm(msi.flatten(2).transpose(1, 2))
        s = self.norm(sar.flatten(2).transpose(1, 2))
        m_update, _ = self.attention(m, s, s, need_weights=False)
        s_update, _ = self.attention(s, m, m, need_weights=False)
        return tuple(image + self.scale * update.transpose(1, 2).reshape_as(image)
                     for image, update in ((msi, m_update), (sar, s_update)))


def _haar(x):
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    return torch.stack((a + b + c + d, a - b + c - d,
                        a + b - c - d, a - b - c + d), dim=2) * .5


def _inverse_haar(spectrum, height, width):
    low, h, v, d = spectrum.unbind(dim=2)
    blocks = torch.stack((low + h + v + d, low - h + v - d,
                          low + h - v - d, low - h - v + d), dim=2) * .5
    return F.pixel_shuffle(blocks.flatten(1, 2), 2)[..., :height, :width].contiguous()


class HaarFusion(nn.Module):
    def __init__(self, channels, *, detail):
        super().__init__()
        self.detail = nn.Conv2d(channels * 2, channels, 1) if detail else None

    def forward(self, msi, sar):
        m, s = _haar(msi), _haar(sar)
        low = .5 * (m[:, :, 0:1] + s[:, :, 0:1])
        if self.detail is None:
            high = torch.zeros_like(m[:, :, 1:])
        else:
            bands = torch.cat((m[:, :, 1:], s[:, :, 1:]), dim=1)
            shape = bands.shape
            mix = self.detail(bands.transpose(1, 2).flatten(0, 1))
            high = mix.reshape(shape[0], 3, low.shape[1], *shape[-2:]).transpose(1, 2)
        return _inverse_haar(torch.cat((low, high), dim=2), *msi.shape[-2:])


class FrequencyFusion(nn.Module):
    """Matched projections for spatial, hard-band and trainable soft-band fusion."""

    def __init__(self, channels, patch_size, mode):
        super().__init__()
        self.mode = mode
        self.low = nn.Conv2d(2 * channels, channels, 1)
        self.high = nn.Conv2d(2 * channels, channels, 1)
        radius = (torch.fft.fftfreq(patch_size)[:, None].square()
                  + torch.fft.rfftfreq(patch_size)[None, :].square()).sqrt()
        self.register_buffer('radius', radius, persistent=False)
        if mode == 'frequency_soft':
            self.boundary = nn.Parameter(torch.zeros(()))

    def forward(self, msi, sar):
        features = torch.cat((msi, sar), dim=1)
        if self.mode == 'frequency_spatial':
            return .5 * (self.low(features) + self.high(features))
        if self.mode == 'frequency_soft':
            cutoff = .05 + .4 * self.boundary.sigmoid()
            mask = (20 * (cutoff - self.radius)).sigmoid()
        else:
            mask = self.radius <= .25
        low = torch.fft.irfft2(torch.fft.rfft2(features) * mask, s=features.shape[-2:])
        return self.low(low) + self.high(features - low)


class PhaseAmplitudeFusion(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        self.spatial = nn.Conv2d(2 * channels, channels, 1)
        self.amp = nn.Conv2d(channels, channels, 1) if mode in ('pad_amp', 'pad_both') else None
        self.phase = nn.Conv2d(channels, channels, 1) if mode in ('pad_phase', 'pad_both') else None
        for layer in (self.amp, self.phase):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, msi, sar):
        combined = self.spatial(torch.cat((msi, sar), dim=1))
        spectrum = torch.fft.rfft2(combined)
        amplitude = spectrum.abs()
        phase = torch.atan2(spectrum.imag, spectrum.real + 1e-7)
        if self.amp is not None:
            amplitude = amplitude * (1 + .5 * self.amp(amplitude).tanh())
        if self.phase is not None:
            phase = phase + math.pi * self.phase(phase).tanh()
        corrected = torch.polar(amplitude, phase)
        return combined + torch.fft.irfft2(corrected - spectrum, s=combined.shape[-2:])


class MaskedViews(nn.Module):
    """Spatial and channel tokens; only the training branch samples token masks."""

    def __init__(self, channels, patch_size, mode):
        super().__init__()
        self.mode = mode
        self.pixels = nn.Linear(channels, 16)
        self.channels = nn.Linear(patch_size ** 2, 16)
        self.mix = nn.MultiheadAttention(16, 2, batch_first=True)
        self.project = nn.Linear(16, channels)
        self.norm = nn.LayerNorm(16)

    def forward(self, msi, sar):
        m, s = msi.flatten(2), sar.flatten(2)
        length = m.shape[-1]
        features = self.norm(torch.cat((self.pixels(m.transpose(1, 2)),
                                        self.pixels(s.transpose(1, 2)),
                                        self.channels(m), self.channels(s)), dim=1))
        mask = None
        if self.training:
            if self.mode == 'masked_dropout':
                features = F.dropout(features, p=.1)
            elif self.mode == 'masked_views':
                mask = torch.rand(features.shape[:2], device=features.device) < .1
                mask[:, length // 2] = False
                mask[:, length + length // 2] = False
        tokens, _ = self.mix(features[:, :2 * length], features, features,
                             key_padding_mask=mask, need_weights=False)
        a, b = self.project(tokens).chunk(2, dim=1)
        response = .5 * (a + b).transpose(1, 2).reshape_as(msi)
        return .5 * (msi + sar) + response


class CorrelationFusion(nn.Module):
    def __init__(self, channels, *, correlated):
        super().__init__()
        self.correlated = correlated
        self.projection = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, msi, sar):
        if self.correlated:
            m, s = msi.flatten(2), sar.flatten(2)
            cross = F.normalize(m, dim=2) @ F.normalize(s, dim=2).transpose(1, 2)
            increment_m = (cross * 4).softmax(-1) @ s
            increment_s = (cross.transpose(1, 2) * 4).softmax(-1) @ m
            msi = msi + increment_m.reshape_as(msi)
            sar = sar + increment_s.reshape_as(sar)
        return self.projection(torch.cat((msi, sar), dim=1))


class InteractionFusion(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode
        self.msi = nn.Conv2d(channels, 8, 1, bias=False)
        self.sar = nn.Conv2d(channels, 8, 1, bias=False)
        self.output = nn.Conv2d(8, channels, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, msi, sar):
        m = self.msi(msi - msi.mean((-2, -1), keepdim=True))
        s = self.sar(sar - sar.mean((-2, -1), keepdim=True))
        if self.mode == 'interaction_shifted':
            s = s.roll(2, dims=-1)
        response = m + s if self.mode == 'interaction_add' else m * s
        return .5 * (msi + sar) + self.output(response)
