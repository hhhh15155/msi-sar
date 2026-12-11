"""HDNRNet: Heat-Diffusion and Cross-Modal Neighborhood Reassembly Network.

Standalone MSI-SAR center-pixel classification architecture comprising:
1. Modality-Specific Shallow Embedding (MSSE): independent dual 3x3 stems.
2. Frequency-Domain Heat-Diffusion Encoder (FHDE): dual 2D-DCT heat-conduction
   blocks with residual feed-forward updates.
3. Context-Guided Cross-Modal Neighborhood Reassembly (CMNR): 7x7 depthwise
   context perception predicting 18-way joint simplex weights over aligned 3x3
   MSI and SAR neighborhoods (with clean ablation switches for global/mean).
4. Compact global-average classification head.

By default (``fusion_mode='spatial'``, ``raw_logits=False``), forward inference
is mathematically equivalent to the verified ``ls_spatial`` configuration while
eliminating unused stem channels so 100% of parameters are active.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

FUSION_MODES = ("spatial", "global", "mean")


class LayerNorm2d(nn.LayerNorm):
    """Channel-wise LayerNorm for channels-first tensors [B, C, H, W]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1).contiguous()
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2).contiguous()


class FeedForward(nn.Module):
    """Bottleneck channel MLP operating on [B, C, H, W] feature maps."""

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or (dim // 2)
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ModalityShallowEmbedding(nn.Module):
    """Two-layer 3x3 convolutional stem mapping one modality into feature width D."""

    def __init__(self, in_channels: int, dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, dim, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(dim)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm1(self.conv1(x)))
        return self.norm2(self.conv2(x))


class HeatDiffusionBlock(nn.Module):
    """Anisotropic 2D-DCT heat-diffusion operator with multiplicative gating."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.linear = nn.Linear(dim, 2 * dim)
        self.out_norm = nn.LayerNorm(dim)
        self.out_linear = nn.Linear(dim, dim)
        self.to_k = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())

    @staticmethod
    def cosine_map(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = (torch.arange(size, device=device, dtype=dtype)[None, :] + 0.5) / size
        frequencies = torch.arange(size, device=device, dtype=dtype)[:, None]
        basis = torch.cos(frequencies * positions * math.pi) * math.sqrt(2.0 / size)
        basis[0] /= math.sqrt(2.0)
        return basis

    @staticmethod
    def decay_map(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        rows = torch.linspace(0.0, math.pi, height + 1, device=device, dtype=dtype)[:height, None]
        cols = torch.linspace(0.0, math.pi, width + 1, device=device, dtype=dtype)[:width, None].T
        return torch.exp(-(rows.square() + cols.square()))

    def forward(self, x: torch.Tensor, freq_embed: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        x = self.dwconv(x)
        x = self.linear(x.permute(0, 2, 3, 1).contiguous())
        x, gate = x.chunk(2, dim=-1)

        cosine_h = self.cosine_map(height, x.device, x.dtype)
        cosine_w = self.cosine_map(width, x.device, x.dtype)
        decay = self.decay_map(height, width, x.device, x.dtype)
        k_eff = self.to_k(freq_embed)

        modes_h, modes_w = cosine_h.shape[0], cosine_w.shape[0]
        x = F.conv1d(x.reshape(batch, height, -1), cosine_h.reshape(modes_h, height, 1))
        x = F.conv1d(x.reshape(-1, width, channels), cosine_w.reshape(modes_w, width, 1))
        x = x.reshape(batch, modes_h, modes_w, channels)
        x = torch.einsum("bnmc,nmc->bnmc", x, decay[:, :, None].pow(k_eff))
        x = F.conv1d(x.reshape(batch, modes_h, -1), cosine_h.T.reshape(height, modes_h, 1))
        x = F.conv1d(x.reshape(-1, modes_w, channels), cosine_w.T.reshape(width, modes_w, 1))
        x = x.reshape(batch, height, width, channels)

        x = self.out_norm(x) * F.silu(gate)
        return self.out_linear(x).permute(0, 3, 1, 2).contiguous()


class HeatDiffusionEncoder(nn.Module):
    """Stacked 2D-DCT heat-diffusion blocks with pre-LN residual FFN updates."""

    def __init__(self, patch_size: int, dim: int, depth: int = 2, fve_std: float = 0.02) -> None:
        super().__init__()
        self.freq_embed = nn.Parameter(torch.zeros(patch_size, patch_size, dim))
        nn.init.trunc_normal_(self.freq_embed, std=fve_std)
        self.layers = nn.ModuleList(
            nn.ModuleDict(
                {
                    "norm1": LayerNorm2d(dim),
                    "hco": HeatDiffusionBlock(dim),
                    "norm2": LayerNorm2d(dim),
                    "ffn": FeedForward(dim, dim // 2),
                }
            )
            for _ in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer["hco"](layer["norm1"](x), self.freq_embed)
            x = x + layer["ffn"](layer["norm2"](x))
        return x


class CMNRFusion(nn.Module):
    """Context-Guided Cross-Modal Neighborhood Reassembly (18-way joint simplex)."""

    def __init__(self, dim: int, patch_size: int, groups: int = 8, spatial: bool = True) -> None:
        super().__init__()
        if dim % groups != 0:
            raise ValueError(f"dim ({dim}) must be divisible by groups ({groups})")
        self.dim = dim
        self.groups = groups
        self.spatial = spatial
        self.context = nn.Sequential(
            nn.Conv2d(2 * dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, groups * 18, 1),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        valid = F.unfold(torch.ones(1, 1, patch_size, patch_size), 3, padding=1).bool()
        self.register_buffer("valid", valid.repeat(1, 2, 1).unsqueeze(1), persistent=False)
        prior = torch.zeros(1, 1, 18, 1)
        prior[:, :, [4, 13]] = 3.5
        self.register_buffer("center_prior", prior, persistent=False)

    def weights(self, msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        logits = self.context(torch.cat((msi, sar), dim=1))
        if not self.spatial:
            logits = logits.mean(dim=(-2, -1), keepdim=True).expand_as(logits)
        logits = logits.reshape(msi.shape[0], self.groups, 18, -1) + self.center_prior
        return logits.masked_fill(~self.valid, -torch.inf).softmax(dim=2)

    def _aggregate(self, features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        patches = F.unfold(features, kernel_size=3, padding=1)
        patches = patches.reshape(features.shape[0], self.groups, self.dim // self.groups, 9, -1)
        return torch.einsum("bgdkn,bgkn->bgdn", patches, weights).reshape_as(features)

    def forward(self, msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        msi_weights, sar_weights = self.weights(msi, sar).split(9, dim=2)
        return self._aggregate(msi, msi_weights) + self._aggregate(sar, sar_weights)


class ClassificationHead(nn.Module):
    """Global-average classification head matching the verified evaluation protocol."""

    def __init__(self, dim: int, num_classes: int, raw_logits: bool = False) -> None:
        super().__init__()
        self.raw_logits = raw_logits
        self.features = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 1),
            nn.BatchNorm2d(dim // 2),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Conv2d(dim // 2, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.features(x)).flatten(1)
        if self.raw_logits:
            return logits
        return F.softmax(logits, dim=1).clamp_min(1e-7).log()


class HDNRNet(nn.Module):
    """Main MSI-SAR center-pixel classification model (HDNR-Net)."""

    def __init__(
        self,
        num_classes: int,
        patch_size: int = 11,
        spectral_channels: int = 10,
        sar_channels: int = 4,
        dim: int = 64,
        depth: int = 2,
        groups: int = 8,
        fusion_mode: str = "spatial",
        raw_logits: bool = False,
    ) -> None:
        super().__init__()
        patch_size = int(patch_size)
        if patch_size < 5 or patch_size % 2 == 0:
            raise ValueError("HDNRNet requires an odd patch_size of at least 5")
        if fusion_mode not in FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode {fusion_mode!r}; expected one of {FUSION_MODES}")

        self.num_classes = int(num_classes)
        self.patch_size = patch_size
        self.spectral_channels = int(spectral_channels)
        self.sar_channels = int(sar_channels)
        self.num_channels = self.spectral_channels + self.sar_channels
        self.dim = int(dim)
        self.depth = int(depth)
        self.groups = int(groups)
        self.fusion_mode = fusion_mode
        self.raw_logits = bool(raw_logits)

        self.msi_stem = ModalityShallowEmbedding(self.spectral_channels, self.dim)
        self.sar_stem = ModalityShallowEmbedding(self.sar_channels, self.dim)
        self.msi_encoder = HeatDiffusionEncoder(self.patch_size, self.dim, self.depth)
        self.sar_encoder = HeatDiffusionEncoder(self.patch_size, self.dim, self.depth)
        self.fusion: CMNRFusion | None = (
            None
            if fusion_mode == "mean"
            else CMNRFusion(self.dim, self.patch_size, groups=self.groups, spatial=(fusion_mode == "spatial"))
        )
        self.classifier = ClassificationHead(self.dim, self.num_classes, raw_logits=self.raw_logits)

    def _unpack(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 5 and x.shape[1] == 1:
            x = x.squeeze(dim=1)
        expected = (self.num_channels, self.patch_size, self.patch_size)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"Expected input [B, 1, {expected[0]}, {expected[1]}, {expected[2]}], got {tuple(x.shape)}")
        return x[:, :self.spectral_channels], x[:, self.spectral_channels:]

    def forward_features(self, msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        msi_feat = self.msi_encoder(self.msi_stem(msi))
        sar_feat = self.sar_encoder(self.sar_stem(sar))
        if self.fusion is None:
            return (msi_feat + sar_feat) * 0.5
        return self.fusion(msi_feat, sar_feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        msi, sar = self._unpack(x)
        return self.classifier(self.forward_features(msi, sar))

    @staticmethod
    def convert_ls_spatial_state_dict(state_dict: dict[str, torch.Tensor], dim: int = 64) -> dict[str, torch.Tensor]:
        """Map a verified legacy ``ls_spatial`` / ``ls_global`` state_dict into HDNRNet keys.

        Legacy checkpoints kept an unused second half [dim:2*dim] in stem conv2/norm2;
        slicing [:dim] preserves bit-for-bit forward outputs with zero dead parameters.
        """
        mapped: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            name = key[4:] if key.startswith("net.") else key
            if name.startswith("private.stem_hsi."):
                tail = name[len("private.stem_hsi."):]
                target = f"msi_stem.{tail}"
                mapped[target] = value[:dim].clone() if tail.startswith(("conv2.", "norm2.")) and value.ndim >= 1 else value.clone()
            elif name.startswith("private.stem_aux."):
                tail = name[len("private.stem_aux."):]
                target = f"sar_stem.{tail}"
                mapped[target] = value[:dim].clone() if tail.startswith(("conv2.", "norm2.")) and value.ndim >= 1 else value.clone()
            elif name == "private.fves_hsi":
                mapped["msi_encoder.freq_embed"] = value.clone()
            elif name == "private.fves_aux":
                mapped["sar_encoder.freq_embed"] = value.clone()
            elif name.startswith("private.hclayer_hsi."):
                mapped[f"msi_encoder.{name[len('private.hclayer_hsi.'):]}"] = value.clone()
            elif name.startswith("private.hclayer_aux."):
                mapped[f"sar_encoder.{name[len('private.hclayer_aux.'):]}"] = value.clone()
            elif name.startswith("private.cls."):
                mapped[f"classifier.{name[len('private.cls.'):]}"] = value.clone()
            elif name.startswith("fusion."):
                mapped[name] = value.clone()
            else:
                raise KeyError(f"Unrecognized legacy ls_spatial parameter key: {key!r}")
        return mapped


__all__ = [
    "FUSION_MODES",
    "ModalityShallowEmbedding",
    "HeatDiffusionBlock",
    "HeatDiffusionEncoder",
    "CMNRFusion",
    "ClassificationHead",
    "HDNRNet",
]
