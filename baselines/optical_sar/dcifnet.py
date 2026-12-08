"""Small-patch PyTorch port of DCIFNet's correction and interaction.

FDEM/TSAM are based on LiuBo's Apache-2.0 implementation in fusion_utils.py.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import OverlapTransformer, center_vector


class DifferenceWeights(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(2 * width, width, 1),
                                  nn.Conv2d(width, width // 4, 1), nn.ReLU(),
                                  nn.Conv2d(width // 4, width, 1), nn.Sigmoid())

    def forward(self, difference):
        return self.gate(torch.cat((difference.mean((-2, -1), keepdim=True),
                                    difference.amax((-2, -1), keepdim=True)), dim=1))


class GatedMixture(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Conv2d(2 * width, width, 1)

    def forward(self, first, second):
        weight = self.gate(torch.cat((first, second), dim=1)).sigmoid()
        return weight * first + (1 - weight) * second


class CorrectionInteraction(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.optical_difference = DifferenceWeights(width)
        self.radar_difference = DifferenceWeights(width)
        self.channel = nn.Sequential(nn.Conv2d(4 * width, 4 * width, 1), nn.ReLU(),
                                     nn.Conv2d(4 * width, 2 * width, 1))
        self.spatial = nn.Sequential(nn.Conv2d(2, 1, 1), nn.ReLU(), nn.Conv2d(1, 2, 1))
        self.optical_gate = GatedMixture(width)
        self.radar_gate = GatedMixture(width)
        self.fuse = GatedMixture(width)

    def forward(self, optical, radar):
        difference = optical - radar
        corrected_optical = optical + self.radar_difference(-difference) * radar
        corrected_radar = radar + self.optical_difference(difference) * optical
        pair = torch.cat((corrected_optical, corrected_radar), dim=1)
        channel_stats = torch.cat((pair.mean((-2, -1), keepdim=True), pair.amax((-2, -1), keepdim=True)), dim=1)
        spatial_stats = torch.cat((pair.mean(dim=1, keepdim=True), pair.amax(dim=1, keepdim=True)), dim=1)
        channel = self.channel(channel_stats).unflatten(1, (2, optical.shape[1])).softmax(dim=1)
        spatial = self.spatial(spatial_stats).softmax(dim=1).unsqueeze(2)
        optical_output = self.optical_gate(corrected_optical * channel[:, 0], corrected_optical * spatial[:, 0])
        radar_output = self.radar_gate(corrected_radar * channel[:, 1], corrected_radar * spatial[:, 1])
        return corrected_optical, corrected_radar, self.fuse(optical_output, radar_output)


class DCIFNetMSI(nn.Module):
    def __init__(self, msi_channels, sar_channels, classes):
        super().__init__()
        widths = (24, 40, 64)
        reductions = (2, 1, 1)
        self.optical = nn.ModuleList(OverlapTransformer(before, after, reduction) for before, after, reduction
                                    in zip((msi_channels, *widths), widths, reductions))
        self.radar = nn.ModuleList(OverlapTransformer(before, after, reduction) for before, after, reduction
                                  in zip((sar_channels, *widths), widths, reductions))
        self.fusion = nn.ModuleList(CorrectionInteraction(width) for width in widths)
        self.projections = nn.ModuleList(nn.Linear(width, 32) for width in widths)
        self.classifier = nn.Sequential(nn.Linear(32 * len(widths), 64), nn.LayerNorm(64), nn.GELU(),
                                        nn.Dropout(0.1), nn.Linear(64, classes))

    def forward(self, msi, sar):
        levels = []
        for optical, radar, fusion, projection in zip(self.optical, self.radar, self.fusion, self.projections):
            msi, sar, fused = fusion(optical(msi), radar(sar))
            levels.append(projection(center_vector(fused)))
        return self.classifier(torch.cat(levels, dim=1))
