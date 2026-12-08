"""Layers shared by the small-patch adapters."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conv_norm(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.GELU(),
    )


def resize(features, size):
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


def center_vector(features):
    """Read the center after bilinear resizing to an odd-sized input grid."""
    height, width = features.shape[-2:]
    return features[..., (height - 1) // 2:height // 2 + 1, (width - 1) // 2:width // 2 + 1].mean((-2, -1))


class OverlapTransformer(nn.Module):
    """A small Mix Transformer stage with spatially reduced keys and values."""

    def __init__(self, in_channels, width, reduction=1):
        super().__init__()
        self.embed = nn.Conv2d(in_channels, width, 3, stride=2, padding=1)
        self.pre_attention = nn.LayerNorm(width)
        self.reduce = nn.AvgPool2d(reduction, ceil_mode=True)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.pre_ffn = nn.GroupNorm(1, width)
        self.ffn = nn.Sequential(
            nn.Conv2d(width, width * 2, 1),
            nn.Conv2d(width * 2, width * 2, 3, padding=1, groups=width * 2),
            nn.GELU(),
            nn.Conv2d(width * 2, width, 1),
        )

    def forward(self, features):
        features = self.embed(features)
        batch, width, height, length = features.shape
        query = self.pre_attention(features.flatten(2).transpose(1, 2))
        context = self.reduce(query.transpose(1, 2).reshape(batch, width, height, length))
        context = context.flatten(2).transpose(1, 2)
        update, _ = self.attention(query, context, context, need_weights=False)
        features = features + update.transpose(1, 2).reshape_as(features)
        return features + self.ffn(self.pre_ffn(features))
