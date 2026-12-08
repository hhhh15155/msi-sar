"""Closed-set implementation of the Dual-Encoder Fusion equations in MM-OVSeg."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .common import OverlapTransformer, center_vector, conv_norm, resize


class DualEncoderFusion(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.optical_projection = nn.Conv2d(width, width, 1)
        self.radar_projection = nn.Conv2d(width, width, 1)
        self.local_similarity = nn.Conv2d(classes, classes, 3, padding=1)
        self.global_similarity = nn.Conv2d(classes, classes, 3, padding=1)
        self.fuse_similarity = nn.Conv2d(classes * 2, classes, 3, padding=1)

    def forward(self, optical, radar, semantic, categories):
        dense = self.optical_projection(optical) + self.radar_projection(radar)
        local_scores = torch.einsum("bchw,kc->bkhw", F.normalize(dense, dim=1), categories)
        global_scores = torch.einsum("bchw,kc->bkhw", F.normalize(semantic, dim=1), categories)
        local_scores = self.local_similarity(local_scores).sigmoid()
        global_scores = self.global_similarity(global_scores).sigmoid()
        combined = self.fuse_similarity(torch.cat((local_scores, global_scores), dim=1)).sigmoid()
        return center_vector(torch.cat((dense, semantic, global_scores + combined), dim=1))


class MMOVSegDEF(nn.Module):
    def __init__(self, msi_channels, sar_channels, classes):
        super().__init__()
        width = 32
        self.semantic = OverlapTransformer(msi_channels, width)
        self.optical = nn.ModuleList([conv_norm(msi_channels, width, stride=2),
                                      conv_norm(width, width, stride=2), conv_norm(width, width, stride=2)])
        self.radar = nn.ModuleList([conv_norm(sar_channels, width, stride=2),
                                    conv_norm(width, width, stride=2), conv_norm(width, width, stride=2)])
        self.category_embeddings = nn.Parameter(torch.empty(classes, width))
        nn.init.trunc_normal_(self.category_embeddings, std=width ** -0.5)
        self.fusion = nn.ModuleList(DualEncoderFusion(width, classes) for _ in self.optical)
        self.classifier = nn.Sequential(nn.Linear((2 * width + classes) * len(self.optical), 64),
                                        nn.LayerNorm(64), nn.GELU(), nn.Linear(64, classes))

    def forward(self, msi, sar):
        semantic = self.semantic(msi)
        categories = F.normalize(self.category_embeddings, dim=1)
        levels = []
        for optical, radar, fusion in zip(self.optical, self.radar, self.fusion):
            msi, sar = optical(msi), radar(sar)
            levels.append(fusion(msi, sar, resize(semantic, msi.shape[-2:]), categories))
        return self.classifier(torch.cat(levels, dim=1))
