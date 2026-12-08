"""Core AFDINet model for OPT-SAR semantic segmentation.

This file keeps only the model components needed by the released training
framework: ConvNeXt optical encoder, VMamba SAR encoder, learnable wavelet
high/low-frequency fusion, and a SegFormer-style decoder.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange
from timm.models.layers import DropPath

from .swin_umamba import VSSMEncoder
from utils.checkpoint import load_torch_file


class ConvNormAct(nn.Module):
    """Convolution followed by batch normalization and an optional activation."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        dilation=1,
        stride=1,
        bias=False,
        activation="relu6",
        norm_eps=1e-5,
        norm_momentum=0.1,
    ):
        super().__init__()
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )
        self.norm = nn.BatchNorm2d(out_channels, eps=norm_eps, momentum=norm_momentum)
        if activation == "relu6":
            self.activation = nn.ReLU6(inplace=True)
        elif activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation is None:
            self.activation = nn.Identity()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class DepthwisePointwiseConv(nn.Module):
    """Depthwise spatial filtering followed by a pointwise channel projection."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super().__init__()
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.norm(self.depthwise(x)))


class SpatialFeedForward(nn.Module):
    def __init__(self, in_channels, hidden_channels=None, out_channels=None, drop=0.0):
        super().__init__()
        hidden_channels = hidden_channels or in_channels
        out_channels = out_channels or in_channels
        self.expand = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)
        self.activation = nn.ReLU6(inplace=True)
        self.project = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)
        self.drop_probability = float(drop)

    def forward(self, x):
        x = self.activation(self.expand(x))
        x = F.dropout(x, p=self.drop_probability, training=self.training)
        x = self.project(x)
        return F.dropout(x, p=self.drop_probability, training=self.training)


class PyramidFusionDecoder(nn.Module):
    """Fuse four encoder scales with per-pixel linear projections."""

    def __init__(self, in_channels, embedding_dim=768, dropout_ratio=0.1, num_classes=20):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(channels, embedding_dim) for channels in in_channels])
        self.fuse = ConvNormAct(
            embedding_dim * len(in_channels),
            embedding_dim,
            kernel_size=1,
            activation="relu",
            norm_eps=0.001,
            norm_momentum=0.03,
        )
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.classifier = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.reset_parameters()

    def reset_parameters(self):
        # Match the research implementation: only the prediction layer is
        # explicitly reinitialized; projections and the fusion convolution
        # retain PyTorch's default initialization.
        nn.init.kaiming_normal_(self.classifier.weight, a=1)
        if self.classifier.bias is not None:
            nn.init.zeros_(self.classifier.bias)

    def forward(self, features, output_size):
        if len(features) != len(self.projections):
            raise ValueError(f"Expected {len(self.projections)} feature maps, got {len(features)}")

        batch_size = features[0].shape[0]
        target_size = features[0].shape[-2:]
        projected_maps = []
        for feature, projection in zip(features, self.projections):
            tokens = feature.flatten(2).transpose(1, 2)
            mapped = projection(tokens).transpose(1, 2)
            mapped = mapped.reshape(batch_size, -1, feature.shape[-2], feature.shape[-1])
            if mapped.shape[-2:] != target_size:
                mapped = F.interpolate(mapped, size=target_size, mode="bilinear", align_corners=False)
            projected_maps.append(mapped)

        fused = self.fuse(torch.cat(projected_maps[::-1], dim=1))
        logits = self.classifier(self.dropout(fused))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class ChannelLayerNorm2d(nn.Module):
    """Apply layer normalization over channels at every spatial location."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(variance + 1e-5)
        x = x * self.norm.weight + self.norm.bias
        return x.permute(0, 3, 1, 2).contiguous()


class CrossModalAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = ChannelLayerNorm2d(dim)
        self.norm2 = ChannelLayerNorm2d(dim)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1)
        kernels = (7, 11, 21)
        self.x_h = nn.ModuleList([nn.Conv2d(dim, dim, (1, k), padding=(0, k // 2), groups=dim) for k in kernels])
        self.x_v = nn.ModuleList([nn.Conv2d(dim, dim, (k, 1), padding=(k // 2, 0), groups=dim) for k in kernels])
        self.y_h = nn.ModuleList([nn.Conv2d(dim, dim, (1, k), padding=(0, k // 2), groups=dim) for k in kernels])
        self.y_v = nn.ModuleList([nn.Conv2d(dim, dim, (k, 1), padding=(k // 2, 0), groups=dim) for k in kernels])

    @staticmethod
    def _multi_axis_conv(x, h_layers, v_layers):
        # Preserve the left-to-right accumulation order used by the research
        # implementation.  The order is mathematically equivalent but avoids
        # avoidable floating-point drift when loading its trained weights.
        layers = [*h_layers, *v_layers]
        out = layers[0](x)
        for layer in layers[1:]:
            out = out + layer(x)
        return out

    def forward(self, x1, x2):
        b, c, h, w = x1.shape
        x1 = self.norm1(x1)
        x2 = self.norm2(x2)
        out1 = self.project_out(self._multi_axis_conv(x1, self.x_h, self.x_v))
        out2 = self.project_out(self._multi_axis_conv(x2, self.y_h, self.y_v))

        k1 = rearrange(out1, "b (head c) h w -> b head h (w c)", head=self.num_heads)
        v1 = rearrange(out1, "b (head c) h w -> b head h (w c)", head=self.num_heads)
        k2 = rearrange(out2, "b (head c) h w -> b head w (h c)", head=self.num_heads)
        v2 = rearrange(out2, "b (head c) h w -> b head w (h c)", head=self.num_heads)
        q1 = rearrange(out2, "b (head c) h w -> b head h (w c)", head=self.num_heads)
        q2 = rearrange(out1, "b (head c) h w -> b head w (h c)", head=self.num_heads)

        q1 = F.normalize(q1, dim=-1)
        q2 = F.normalize(q2, dim=-1)
        k1 = F.normalize(k1, dim=-1)
        k2 = F.normalize(k2, dim=-1)
        out3 = (q1 @ k1.transpose(-2, -1)).softmax(dim=-1) @ v1 + q1
        out4 = (q2 @ k2.transpose(-2, -1)).softmax(dim=-1) @ v2 + q2
        out3 = rearrange(out3, "b head h (w c) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        out4 = rearrange(out4, "b head w (h c) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        return self.project_out(out3) + self.project_out(out4) + x1 + x2


class LearnableWaveletDecomposition(nn.Module):
    def __init__(self, in_channels, out_channels, k=2, qmf=True, init="haar", learn_high=False):
        super().__init__()
        if k % 2 != 0 and k != 2:
            raise ValueError("Wavelet kernel length must be 2 or an even number.")
        self.in_ch = in_channels
        self.k = k
        self.qmf = qmf
        self.learn_high = learn_high

        if init == "haar" or k == 2:
            base = torch.ones(k) / (2 ** 0.5)
        else:
            t = torch.linspace(-1, 1, steps=k)
            base = torch.exp(-(t ** 2) / 0.5)
            base = base / base.sum()
        self.lp = nn.Parameter(base.clone().float())
        self.register_buffer("qmf_sign", torch.tensor([(-1) ** i for i in range(k)], dtype=torch.float32))
        self.hp = nn.Parameter((-base.flip(0)).clone().float()) if learn_high and not qmf else None
        # The original LFD projections use Conv2d(bias=True), BatchNorm2d,
        # and ReLU.  Keeping these details preserves both training behaviour
        # and strict compatibility with the paper checkpoints.
        self.hf_proj = ConvNormAct(
            in_channels * 3, in_channels, kernel_size=1, bias=True, activation="relu"
        )
        self.hf_proj2 = ConvNormAct(
            in_channels, out_channels, kernel_size=1, bias=True, activation="relu"
        )
        self.lf_proj = ConvNormAct(
            in_channels, out_channels, kernel_size=1, bias=True, activation="relu"
        )

    @staticmethod
    def _make_2d_filters(lp_1d, hp_1d):
        ll = torch.einsum("i,j->ij", lp_1d, lp_1d)
        lh = torch.einsum("i,j->ij", lp_1d, hp_1d)
        hl = torch.einsum("i,j->ij", hp_1d, lp_1d)
        hh = torch.einsum("i,j->ij", hp_1d, hp_1d)
        return ll, lh, hl, hh

    def forward(self, x):
        b, c, _, _ = x.shape
        if c != self.in_ch:
            raise ValueError(f"expected {self.in_ch} channels, got {c}")
        pad = self.k - 1
        pad_mode = "reflect" if min(x.shape[-2:]) > pad else "replicate"
        x = F.pad(x, (pad // 2, pad - pad // 2, pad // 2, pad - pad // 2), mode=pad_mode)

        lp = self.lp / (self.lp.norm(p=2) + 1e-12)
        hp = self.hp if self.hp is not None else self.lp.flip(0) * self.qmf_sign
        hp = hp / (hp.norm(p=2) + 1e-12)
        kernels = torch.stack(self._make_2d_filters(lp, hp), dim=0)
        kernels = kernels.unsqueeze(1).repeat(c, 1, 1, 1).view(c * 4, 1, self.k, self.k)
        kernels = kernels.to(device=x.device, dtype=x.dtype)

        out = F.conv2d(x, kernels, stride=2, groups=c)
        out = out.view(b, c, 4, out.shape[-2], out.shape[-1])
        ll = out[:, :, 0].contiguous()
        hf = torch.cat([out[:, :, 1], out[:, :, 2], out[:, :, 3]], dim=1).contiguous()
        return self.lf_proj(ll), self.hf_proj2(self.hf_proj(hf))


class GatedHFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, opt_h, sar_h):
        gate = self.gate(torch.cat([opt_h, sar_h], dim=1))
        return self.proj(gate * opt_h + (1.0 - gate) * sar_h)


class HLFusion(nn.Module):
    def __init__(self, dim=256, ssmdims=256, num_heads=8, window_size=8):
        super().__init__()
        if dim != ssmdims:
            self.sar_align = nn.Conv2d(ssmdims, dim, kernel_size=1)
        else:
            self.sar_align = nn.Identity()
        self.opt_wd = LearnableWaveletDecomposition(dim, dim)
        self.sar_wd = LearnableWaveletDecomposition(dim, dim)
        self.ll_fusion = CrossModalAttention(dim, num_heads=num_heads)
        self.local1 = ConvNormAct(dim, dim, kernel_size=1, activation=None)
        self.local2 = ConvNormAct(dim, dim, kernel_size=3, activation=None)
        self.local3 = ConvNormAct(dim, dim, kernel_size=5, activation=None)
        self.proj = DepthwisePointwiseConv(dim, dim, kernel_size=window_size)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.gate = GatedHFusion(dim)

    def forward(self, opt, sar):
        _, _, h, w = opt.shape
        sar = self.sar_align(sar)
        opt_low, opt_high = self.opt_wd(opt)
        sar_low, sar_high = self.sar_wd(sar)
        low = self.ll_fusion(opt_low, sar_low)
        high = self.gate(opt_high, sar_high)
        high = self.local1(high) + self.local2(high) + self.local3(high)
        out = self.upsample(high) + self.upsample(low)
        out = self.proj(out)
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


class HLFusionBlock(nn.Module):
    def __init__(self, dim=256, ssmdims=256, num_heads=8, mlp_ratio=4.0, drop=0.0, drop_path=0.0, window_size=8):
        super().__init__()
        self.normx = nn.BatchNorm2d(dim)
        self.normy = nn.BatchNorm2d(ssmdims)
        self.attn = HLFusion(dim, ssmdims, num_heads=num_heads, window_size=window_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp = SpatialFeedForward(dim, hidden_channels=int(dim * mlp_ratio), drop=drop)
        self.norm2 = nn.BatchNorm2d(dim)

    def forward(self, x, y):
        x = x + self.drop_path(self.attn(self.normx(x), self.normy(y)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class SimpleFusion(nn.Module):
    def __init__(self, opt_channels, sar_channels):
        super().__init__()
        self.align = nn.Conv2d(sar_channels, opt_channels, kernel_size=1) if opt_channels != sar_channels else nn.Identity()

    def forward(self, opt_feat, sar_feat):
        return opt_feat + self.align(sar_feat)


def create_timm_feature_backbone(name, pretrained=True, out_indices=(0, 1, 2, 3)):
    kwargs = dict(features_only=True, out_indices=out_indices, pretrained=pretrained)
    try:
        return timm.create_model(name, output_stride=32, **kwargs)
    except TypeError:
        return timm.create_model(name, **kwargs)


class AFDINet(nn.Module):
    """ConvNeXt-VMamba OPT-SAR segmentation network.

    Args:
        fuse_scale: If None, use HLFusionBlock at all four feature scales.
            If 0..3, use HLFusionBlock only at that scale and simple addition
            elsewhere. This matches the stage ablation script in the research code.
    """

    def __init__(
        self,
        num_classes=6,
        backbone_name="convnext_tiny.in12k_ft_in1k_384",
        pretrained=True,
        decoder_dim=768,
        dropout=0.1,
        window_size=8,
        fuse_scale=None,
    ):
        super().__init__()
        if fuse_scale is not None and (type(fuse_scale) is not int or fuse_scale not in range(4)):
            raise ValueError("fuse_scale must be null/None or an integer from 0 to 3.")
        self.opt_backbone = create_timm_feature_backbone(backbone_name, pretrained=pretrained)
        self.sar_stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=7, stride=2, padding=3),
            nn.InstanceNorm2d(48, eps=1e-5, affine=True),
        )
        self.vssm_encoder = VSSMEncoder(patch_size=2, in_chans=48)
        encoder_channels = self.opt_backbone.feature_info.channels()
        ssm_dims = [96, 192, 384, 768]
        self.fuse = nn.ModuleList()
        self.decoder = PyramidFusionDecoder(encoder_channels, decoder_dim, dropout, num_classes)
        for i, (opt_ch, sar_ch) in enumerate(zip(encoder_channels, ssm_dims)):
            if fuse_scale is None or fuse_scale == i:
                self.fuse.append(HLFusionBlock(opt_ch, sar_ch, window_size=window_size))
            else:
                self.fuse.append(SimpleFusion(opt_ch, sar_ch))

    def forward(self, opt, sar):
        if opt.shape[-2:] != sar.shape[-2:]:
            raise ValueError(
                f"Optical and SAR inputs must share a spatial size, got "
                f"{tuple(opt.shape[-2:])} and {tuple(sar.shape[-2:])}."
            )
        out_h, out_w = sar.shape[-2:]
        sar_feats = self.vssm_encoder(self.sar_stem(sar))
        opt_feats = self.opt_backbone(opt)
        fused = []
        for i, (fusion, opt_feat) in enumerate(zip(self.fuse, opt_feats)):
            sar_feat = sar_feats[i + 1]
            if sar_feat.shape[-2:] != opt_feat.shape[-2:]:
                sar_feat = F.interpolate(sar_feat, size=opt_feat.shape[-2:], mode="bilinear", align_corners=False)
            fused.append(fusion(opt_feat, sar_feat))
        return self.decoder(fused, output_size=(out_h, out_w))


def load_vmamba_pretrained(model, ckpt_path, encoder_prefix="vssm_encoder"):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"VMamba checkpoint not found: {ckpt_path}")
    state = load_torch_file(ckpt_path, map_location="cpu")
    source = state.get("model", state) if isinstance(state, dict) else state
    if not isinstance(source, dict):
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")

    # Preserve the initialization used by the research runs: the VMamba
    # patch-embedding projection and norm weight are skipped, while the
    # compatible (non-zero) patch_embed.norm.bias is loaded.
    skip = {
        "norm.weight",
        "norm.bias",
        "head.weight",
        "head.bias",
        "patch_embed.proj.weight",
        "patch_embed.proj.bias",
        "patch_embed.norm.weight",
    }
    model_state = model.state_dict()
    loaded = 0
    for key, value in source.items():
        if key in skip:
            continue
        target_key = f"{encoder_prefix}.{key}"
        if "downsample" in target_key:
            match = re.findall(r"layers\.(\d+)\.downsample", target_key)
            if match:
                idx = int(match[0])
                target_key = target_key.replace(f"layers.{idx}.downsample", f"downsamples.{idx}")
        if target_key in model_state and model_state[target_key].shape == value.shape:
            model_state[target_key] = value
            loaded += 1
    if loaded == 0:
        raise RuntimeError(
            f"No compatible VMamba encoder tensors were found in {ckpt_path}. "
            "Check the checkpoint architecture and key prefixes."
        )
    model.load_state_dict(model_state, strict=False)
    print(f"Loaded {loaded} VMamba tensors from {ckpt_path}")
    return model


__all__ = [
    "AFDINet",
    "load_vmamba_pretrained",
]
