"""End-to-end MSI–SAR candidates and matched architecture controls."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from baselines.m2heat.ablation import M2HeatAblation
from baselines.m2heat.redesign_fusion import _haar, _inverse_haar


VARIANTS = ("heat_gate", "multiorder_cross", "wavelet_joint", "multiorder_self", "polyphase_joint")
WIDTH = 64


def _stem(channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(channels, WIDTH, 3, padding=1, bias=False),
                         nn.BatchNorm2d(WIDTH), nn.GELU())


def _channel_mixer() -> nn.Sequential:
    return nn.Sequential(nn.BatchNorm2d(WIDTH), nn.Conv2d(WIDTH, 2 * WIDTH, 1),
                         nn.GELU(), nn.Conv2d(2 * WIDTH, WIDTH, 1))


class HeatGate(nn.Module):
    """Keep the P encoders and classifier and learn a convex feature mixture."""

    def __init__(self, spectral_channels: int, sar_channels: int, patch_size: int, num_classes: int):
        super().__init__()
        self.private = M2HeatAblation("private", num_classes, patch_size, spectral_channels, sar_channels)
        self.norm = nn.GroupNorm(8, WIDTH, affine=False)
        self.gate = nn.Sequential(nn.Conv2d(2 * WIDTH, WIDTH // 2, 1), nn.GELU(),
                                  nn.Conv2d(WIDTH // 2, WIDTH, 3, padding=1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, msi, sar):
        core = self.private.net.model
        msi = core.hclayer_hsi(core.stem_hsi(msi).chunk(2, dim=1)[0], core.fves_hsi)
        sar = core.hclayer_aux(core.stem_aux(sar).chunk(2, dim=1)[0], core.fves_aux)
        weight = self.gate(torch.cat((self.norm(msi), self.norm(sar)), dim=1)).sigmoid()
        fused = (1 - weight) * msi + weight * sar
        return core.cls(fused).clamp_min(1e-7).log()


class MultiOrderBlock(nn.Module):
    """MogaNet-style multi-order gating with dilation suited to small patches."""

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.BatchNorm2d(WIDTH), nn.Conv2d(WIDTH, WIDTH, 1))
        self.decomposition_scale = nn.Parameter(torch.full((1, WIDTH, 1, 1), 0.01))
        self.gate = nn.Conv2d(WIDTH, WIDTH, 1)
        self.local = nn.Conv2d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH)
        self.split_widths = (WIDTH // 8, 3 * WIDTH // 8, WIDTH // 2)
        _, medium, wide = self.split_widths
        self.medium = nn.Conv2d(medium, medium, 3, padding=2, dilation=2, groups=medium)
        self.wide = nn.Conv2d(wide, wide, 3, padding=3, dilation=3, groups=wide)
        self.value = nn.Conv2d(WIDTH, WIDTH, 1)
        self.output = nn.Conv2d(WIDTH, WIDTH, 1)
        self.channels = _channel_mixer()

    def forward(self, features):
        spatial = self.input(features)
        contrast = spatial - spatial.mean(dim=(-2, -1), keepdim=True)
        spatial = F.silu(spatial + self.decomposition_scale * contrast)
        local, medium, wide = self.local(spatial).split(self.split_widths, dim=1)
        value = self.value(torch.cat((local, self.medium(medium), self.wide(wide)), dim=1))
        features = features + self.output(F.silu(self.gate(spatial)) * F.silu(value))
        return features + self.channels(features)


class ChannelCovarianceFusion(nn.Module):
    """Adapt channel attention from XCiT to two aligned feature maps."""

    def __init__(self, cross_modal: bool):
        super().__init__()
        self.cross_modal = cross_modal
        self.heads = 4
        self.query = nn.Conv2d(WIDTH, WIDTH, 1, bias=False)
        self.key = nn.Conv2d(WIDTH, WIDTH, 1, bias=False)
        self.value = nn.Conv2d(WIDTH, WIDTH, 1, bias=False)
        self.temperature = nn.Parameter(torch.ones(self.heads, 1, 1))
        self.output = nn.Conv2d(WIDTH, WIDTH, 1, bias=False)
        self.sar_scale = nn.Parameter(torch.full((1, WIDTH, 1, 1), 0.1))

    def _heads(self, features):
        return features.reshape(features.shape[0], self.heads, WIDTH // self.heads, -1)

    def _standardize(self, features):
        features = self._heads(features)
        return F.normalize(features - features.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)

    def forward(self, msi, sar):
        query = self._standardize(self.query(msi))
        key = self._standardize(self.key(sar if self.cross_modal else msi))
        affinity = (query @ key.transpose(-1, -2)) * self.temperature
        value = self._heads(self.value(sar))
        update = (affinity.softmax(dim=-1) @ value).reshape_as(msi)
        return msi + self.sar_scale * self.output(update)


class CenterContextHead(nn.Module):
    """Read the center, its immediate neighbors and the wider context separately."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.classifier = nn.Sequential(nn.LayerNorm(3 * WIDTH), nn.Linear(3 * WIDTH, num_classes))

    def forward(self, features):
        height, width = features.shape[-2:]
        row, col = height // 2, width // 2
        center = features[:, :, row, col]
        neighborhood = features[:, :, row - 1:row + 2, col - 1:col + 2].sum(dim=(-2, -1))
        near = (neighborhood - center) / 8
        outer = (features.sum(dim=(-2, -1)) - neighborhood) / (height * width - 9)
        return self.classifier(torch.cat((center, near, outer), dim=1))


class MultiOrderModel(nn.Module):
    def __init__(self, spectral_channels: int, sar_channels: int, num_classes: int, cross_modal: bool):
        super().__init__()
        self.msi = nn.Sequential(_stem(spectral_channels), MultiOrderBlock(), MultiOrderBlock())
        self.sar = nn.Sequential(_stem(sar_channels), MultiOrderBlock(), MultiOrderBlock())
        self.fusion = ChannelCovarianceFusion(cross_modal)
        self.refine = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(WIDTH), nn.GELU())
        self.head = CenterContextHead(num_classes)

    def forward(self, msi, sar):
        joint = self.fusion(self.msi(msi), self.sar(sar))
        return self.head(joint + self.refine(joint))


class SubbandBlock(nn.Module):
    """WTConv-style one-level transform, subband filters and a local path."""

    def __init__(self, wavelet: bool):
        super().__init__()
        self.wavelet = wavelet
        self.norm = nn.BatchNorm2d(WIDTH)
        self.local = nn.Conv2d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH)
        self.subband = nn.Conv2d(4 * WIDTH, 4 * WIDTH, 3, padding=1, groups=4 * WIDTH)
        self.subband_scale = nn.Parameter(torch.full((1, 4 * WIDTH, 1, 1), 0.1))
        self.channels = _channel_mixer()

    def forward(self, features):
        height, width = features.shape[-2:]
        value = self.norm(features)
        even = F.pad(value, (0, width % 2, 0, height % 2))
        bands = _haar(even).flatten(1, 2) if self.wavelet else F.pixel_unshuffle(even, 2)
        filtered = self.subband(bands) * self.subband_scale
        if self.wavelet:
            restored = _inverse_haar(filtered.unflatten(1, (WIDTH, 4)), height, width)
        else:
            restored = F.pixel_shuffle(filtered, 2)[..., :height, :width]
        features = features + self.local(value) + restored
        return features + self.channels(features)


class SubbandModel(nn.Module):
    def __init__(self, spectral_channels: int, sar_channels: int, num_classes: int, wavelet: bool):
        super().__init__()
        self.msi = _stem(spectral_channels)
        self.sar = _stem(sar_channels)
        self.fusion = nn.Sequential(nn.Conv2d(2 * WIDTH, WIDTH, 1, bias=False),
                                    nn.BatchNorm2d(WIDTH), nn.GELU())
        self.encoder = nn.Sequential(SubbandBlock(wavelet), SubbandBlock(wavelet), SubbandBlock(wavelet))
        self.head = CenterContextHead(num_classes)

    def forward(self, msi, sar):
        msi, sar = self.msi(msi), self.sar(sar)
        joint = msi + self.fusion(torch.cat((msi, sar), dim=1))
        return self.head(self.encoder(joint))


class MSISARCandidate(nn.Module):
    def __init__(self, variant: str, spectral_channels: int, sar_channels: int,
                 patch_size: int, num_classes: int):
        super().__init__()
        if patch_size < 5 or patch_size % 2 == 0:
            raise ValueError("MSI–SAR candidates require an odd patch_size of at least 5")
        self.spectral_channels = spectral_channels
        self.shape = (1, spectral_channels + sar_channels, patch_size, patch_size)
        if variant == "heat_gate":
            self.net = HeatGate(spectral_channels, sar_channels, patch_size, num_classes)
        elif variant in ("multiorder_cross", "multiorder_self"):
            self.net = MultiOrderModel(spectral_channels, sar_channels, num_classes, variant == "multiorder_cross")
        elif variant in ("wavelet_joint", "polyphase_joint"):
            self.net = SubbandModel(spectral_channels, sar_channels, num_classes, variant == "wavelet_joint")
        else:
            raise ValueError(f"Unknown MSI–SAR candidate {variant!r}")

    def forward(self, patch):
        if patch.ndim != 5 or tuple(patch.shape[1:]) != self.shape:
            raise ValueError(f"Expected MSI–SAR patch [B, {self.shape}], got {tuple(patch.shape)}")
        return self.net(patch[:, 0, :self.spectral_channels], patch[:, 0, self.spectral_channels:])
