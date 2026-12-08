"""Center-pixel PICNet implementation based on the published FIM and PICM equations."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .common import conv_norm, resize


class FrequencyInteraction(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.compress = nn.Conv2d(width * depth, width, 1)
        self.restore = nn.Conv2d(width, width * depth, 1)
        self.low_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width // 4, 1),
                                      nn.ReLU(), nn.Conv2d(width // 4, width, 1), nn.Sigmoid())
        self.high = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.mix = conv_norm(2 * width, width)

    def separate(self, feature):
        low = F.avg_pool2d(feature, 2, ceil_mode=True, count_include_pad=False)
        high = feature - resize(low, feature.shape[-2:])
        return low * (1 + self.low_gate(low)), self.high(high)

    def forward(self, optical, radar):
        optical_low, optical_high = self.separate(self.compress(optical.flatten(1, 2)))
        radar_low, radar_high = self.separate(radar)
        size = radar.shape[-2:]
        enhanced_optical = self.mix(torch.cat((resize(optical_low + radar_low, size), optical_high), dim=1))
        enhanced_radar = self.mix(torch.cat((resize(radar_low, size), radar_high + optical_high), dim=1))
        return optical + self.restore(enhanced_optical).reshape_as(optical), radar + enhanced_radar


class PICNetMSI(nn.Module):
    def __init__(self, msi_channels, sar_channels, patch_size, classes):
        super().__init__()
        widths = (16, 24, 40)
        self.optical = nn.ModuleList()
        self.radar = nn.ModuleList()
        self.interaction = nn.ModuleList()
        depth = msi_channels
        optical_in, radar_in = 1, sar_channels
        for width in widths:
            self.optical.append(nn.Sequential(
                nn.Conv3d(optical_in, width, 3, stride=(2, 1, 1), padding=(1, 0, 0), bias=False),
                nn.BatchNorm3d(width), nn.ReLU(),
            ))
            self.radar.append(nn.Sequential(nn.Conv2d(radar_in, width, 3, bias=False),
                                            nn.BatchNorm2d(width), nn.ReLU()))
            depth = (depth + 1) // 2
            self.interaction.append(FrequencyInteraction(width, depth))
            optical_in = radar_in = width
        width = widths[-1]
        self.optical_projection = conv_norm(width * depth, width)
        tokens = (patch_size - 6) ** 2
        self.optical_prototype = nn.Parameter(torch.empty(1, tokens, width))
        self.radar_prototype = nn.Parameter(torch.empty(1, tokens, width))
        nn.init.trunc_normal_(self.optical_prototype, mean=1.0, std=0.02)
        nn.init.trunc_normal_(self.radar_prototype, mean=1.0, std=0.02)
        self.compensation = nn.MultiheadAttention(width, 4, batch_first=True)
        self.dropout = nn.Dropout(0.6)
        self.optical_head = nn.Linear(4 * width, classes)
        self.radar_head = nn.Linear(4 * width, classes)
        self.fused_head = nn.Linear(8 * width, classes)
        self.weights = nn.Parameter(torch.ones(2))

    def compensate(self, source, other_prototype):
        tokens = source.flatten(2).transpose(1, 2)
        query = other_prototype.expand(tokens.shape[0], -1, -1)
        update, _ = self.compensation(query, tokens, tokens, need_weights=False)
        return source + update.transpose(1, 2).reshape_as(source)

    def forward(self, msi, sar):
        msi = msi.unsqueeze(1)
        for optical, radar, interaction in zip(self.optical, self.radar, self.interaction):
            msi, sar = interaction(optical(msi), radar(sar))
        optical = self.compensate(self.optical_projection(msi.flatten(1, 2)), self.radar_prototype)
        radar = self.compensate(sar, self.optical_prototype)
        optical = F.adaptive_max_pool2d(optical, (2, 2)).flatten(1)
        radar = F.adaptive_max_pool2d(radar, (2, 2)).flatten(1)
        weights = self.weights.sigmoid()
        fused = self.fused_head(self.dropout(torch.cat((optical, radar), dim=1)))
        return fused + weights[0] * self.optical_head(self.dropout(optical)) + weights[1] * self.radar_head(self.dropout(radar))
