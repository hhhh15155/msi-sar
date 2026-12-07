"""Spatial fusion, latent exchange and large-kernel encoder experiments."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from baselines.m2heat.ablation import M2HeatAblation
from .msi_sar_candidates import WIDTH, _channel_mixer, _stem


SPATIAL_VARIANTS = ("ls_spatial", "latent_exchange", "large_kernel", "ls_global", "latent_late")


def _private_core(msi_channels, sar_channels, patch_size, classes):
    return M2HeatAblation("private", classes, patch_size, msi_channels, sar_channels).net.model


class LargeSmallFusion(nn.Module):
    """Generate group-wise weights for both aligned 3×3 neighborhoods."""

    def __init__(self, patch_size: int, spatial: bool):
        super().__init__()
        self.spatial = spatial
        self.groups = 8
        self.context = nn.Sequential(
            nn.Conv2d(2 * WIDTH, WIDTH, 1, bias=False),
            nn.BatchNorm2d(WIDTH),
            nn.GELU(),
            nn.Conv2d(WIDTH, WIDTH, 7, padding=3, groups=WIDTH, bias=False),
            nn.BatchNorm2d(WIDTH),
            nn.GELU(),
            nn.Conv2d(WIDTH, self.groups * 18, 1),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        valid = F.unfold(torch.ones(1, 1, patch_size, patch_size), 3, padding=1).bool()
        self.register_buffer("valid", valid.repeat(1, 2, 1).unsqueeze(1), persistent=False)
        prior = torch.zeros(1, 1, 18, 1)
        prior[:, :, [4, 13]] = 3.5
        self.register_buffer("center_prior", prior, persistent=False)

    def weights(self, msi, sar):
        logits = self.context(torch.cat((msi, sar), dim=1))
        if not self.spatial:
            logits = logits.mean(dim=(-2, -1), keepdim=True).expand_as(logits)
        logits = logits.reshape(msi.shape[0], self.groups, 18, -1) + self.center_prior
        return logits.masked_fill(~self.valid, -torch.inf).softmax(dim=2)

    def _aggregate(self, features, weights):
        patches = F.unfold(features, kernel_size=3, padding=1)
        patches = patches.reshape(features.shape[0], self.groups, WIDTH // self.groups, 9, -1)
        return torch.einsum("bgdkn,bgkn->bgdn", patches, weights).reshape_as(features)

    def forward(self, msi, sar):
        msi_weights, sar_weights = self.weights(msi, sar).split(9, dim=2)
        return self._aggregate(msi, msi_weights) + self._aggregate(sar, sar_weights)


class LargeSmallHeat(nn.Module):
    """Replace same-site P averaging with spatial and modality reassembly."""

    def __init__(self, msi_channels, sar_channels, patch_size, classes, spatial):
        super().__init__()
        self.private = _private_core(msi_channels, sar_channels, patch_size, classes)
        self.fusion = LargeSmallFusion(patch_size, spatial)

    def forward(self, msi, sar):
        core = self.private
        msi = core.hclayer_hsi(core.stem_hsi(msi).chunk(2, dim=1)[0], core.fves_hsi)
        sar = core.hclayer_aux(core.stem_aux(sar).chunk(2, dim=1)[0], core.fves_aux)
        return core.cls(self.fusion(msi, sar)).clamp_min(1e-7).log()


class TokenUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.target_norm = nn.LayerNorm(WIDTH)
        self.source_norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)

    def forward(self, target, source):
        context = self.source_norm(source)
        update, _ = self.attention(self.target_norm(target), context, context, need_weights=False)
        return target + update


class LatentExchangeLayer(nn.Module):
    def __init__(self, exchange: bool):
        super().__init__()
        self.exchange = exchange
        self.collect_msi = TokenUpdate()
        self.collect_sar = TokenUpdate()
        self.update_msi = TokenUpdate()
        self.update_sar = TokenUpdate()

    def forward(self, msi, sar, msi_slots, sar_slots):
        msi_slots = self.collect_msi(msi_slots, msi)
        sar_slots = self.collect_sar(sar_slots, sar)
        if self.exchange:
            msi_slots = sar_slots = (msi_slots + sar_slots) * 0.5
        return self.update_msi(msi, msi_slots), self.update_sar(sar, sar_slots), msi_slots, sar_slots


class LatentPatchModel(nn.Module):
    """Two exchanges through four learned slots, with dense features kept on the grid."""

    def __init__(self, msi_channels, sar_channels, patch_size, classes, exchange):
        super().__init__()
        self.msi_stem = _stem(msi_channels)
        self.sar_stem = _stem(sar_channels)
        self.position = nn.Parameter(torch.empty(1, patch_size ** 2, WIDTH))
        self.slots = nn.Parameter(torch.empty(1, 4, WIDTH))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.slots, std=0.02)
        self.layers = nn.ModuleList(LatentExchangeLayer(exchange) for _ in range(2))
        self.classifier = nn.Sequential(nn.LayerNorm(3 * WIDTH), nn.Linear(3 * WIDTH, classes))

    def forward(self, msi, sar):
        msi = self.msi_stem(msi).flatten(2).transpose(1, 2) + self.position
        sar = self.sar_stem(sar).flatten(2).transpose(1, 2) + self.position
        msi_slots = sar_slots = self.slots.expand(msi.shape[0], -1, -1)
        for layer in self.layers:
            msi, sar, msi_slots, sar_slots = layer(msi, sar, msi_slots, sar_slots)
        center = msi.shape[1] // 2
        context = ((msi_slots + sar_slots) * 0.5).mean(dim=1)
        return self.classifier(torch.cat((msi[:, center], sar[:, center], context), dim=1))


class LargeKernelBlock(nn.Module):
    """The 7×7 dilated reparameterizable depthwise block on the patch grid."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(WIDTH, WIDTH, kernel, padding=dilation * (kernel // 2),
                                    dilation=dilation, groups=WIDTH, bias=False),
                          nn.BatchNorm2d(WIDTH))
            for kernel, dilation in ((7, 1), (5, 1), (3, 2), (3, 3))
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(WIDTH, WIDTH // 4, 1), nn.GELU(),
            nn.Conv2d(WIDTH // 4, WIDTH, 1), nn.Sigmoid(),
        )
        self.channels = _channel_mixer()

    def forward(self, features):
        spatial = sum(branch(features) for branch in self.branches)
        return features + self.channels(spatial * self.channel_gate(spatial))


class LargeKernelPrivate(nn.Module):
    """Replace both heat encoders while retaining the P stems, fusion and head."""

    def __init__(self, msi_channels, sar_channels, patch_size, classes):
        super().__init__()
        core = _private_core(msi_channels, sar_channels, patch_size, classes)
        self.msi_stem = core.stem_hsi
        self.sar_stem = core.stem_aux
        self.classifier = core.cls
        self.msi_encoder = nn.Sequential(LargeKernelBlock(), LargeKernelBlock())
        self.sar_encoder = nn.Sequential(LargeKernelBlock(), LargeKernelBlock())

    def forward(self, msi, sar):
        msi = self.msi_encoder(self.msi_stem(msi).chunk(2, dim=1)[0])
        sar = self.sar_encoder(self.sar_stem(sar).chunk(2, dim=1)[0])
        return self.classifier((msi + sar) * 0.5).clamp_min(1e-7).log()


class MSISARSpatialCandidate(nn.Module):
    def __init__(self, variant, spectral_channels, sar_channels, patch_size, num_classes):
        super().__init__()
        if patch_size < 5 or patch_size % 2 == 0:
            raise ValueError("Spatial candidates require an odd patch_size of at least 5")
        self.shape = (1, spectral_channels + sar_channels, patch_size, patch_size)
        self.spectral_channels = spectral_channels
        args = spectral_channels, sar_channels, patch_size, num_classes
        if variant in ("ls_spatial", "ls_global"):
            self.net = LargeSmallHeat(*args, spatial=variant == "ls_spatial")
        elif variant in ("latent_exchange", "latent_late"):
            self.net = LatentPatchModel(*args, exchange=variant == "latent_exchange")
        elif variant == "large_kernel":
            self.net = LargeKernelPrivate(*args)
        else:
            raise ValueError(f"Unknown MSI–SAR spatial candidate {variant!r}")

    def forward(self, patch):
        if patch.ndim != 5 or tuple(patch.shape[1:]) != self.shape:
            raise ValueError(f"Expected MSI–SAR patch [B, {self.shape}], got {tuple(patch.shape)}")
        return self.net(patch[:, 0, :self.spectral_channels], patch[:, 0, self.spectral_channels:])
