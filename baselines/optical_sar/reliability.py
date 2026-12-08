"""Adapted from Vulli, Liu and Huang's MIT-licensed reliability model."""
from __future__ import annotations

import math

import torch
from torch import nn


class SmallEncoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(128, 128)

    def forward(self, patch):
        return self.projection(self.features(patch).flatten(1))


def confidence_features(logits):
    probabilities = logits.softmax(dim=1)
    top = probabilities.topk(2, dim=1).values
    entropy = -(probabilities * logits.log_softmax(dim=1)).sum(dim=1, keepdim=True)
    return torch.cat((top[:, :1], top[:, :1] - top[:, 1:], entropy / math.log(logits.shape[1])), dim=1)


def optical_quality_features(msi):
    pixels = msi.flatten(1)
    mean = pixels.mean(dim=1, keepdim=True)
    deviation = pixels.std(dim=1, keepdim=True, unbiased=False)
    near_zero = (pixels.abs() < 1e-6).to(msi.dtype).mean(dim=1, keepdim=True)
    extreme = ((pixels - mean).abs() > 2.5 * deviation).to(msi.dtype).mean(dim=1, keepdim=True)
    return torch.cat((pixels.abs().mean(dim=1, keepdim=True), deviation, near_zero, extreme), dim=1)


class ReliabilityFusion(nn.Module):
    def __init__(self, msi_channels, sar_channels, classes):
        super().__init__()
        self.optical = SmallEncoder(msi_channels)
        self.radar = SmallEncoder(sar_channels)
        self.optical_head = nn.Linear(128, classes)
        self.radar_head = nn.Linear(128, classes)
        self.gate = nn.Sequential(nn.Linear(266, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, msi, sar):
        optical, radar = self.optical(msi), self.radar(sar)
        optical_logits, radar_logits = self.optical_head(optical), self.radar_head(radar)
        evidence = torch.cat((radar, optical, confidence_features(radar_logits),
                              confidence_features(optical_logits), optical_quality_features(msi)), dim=1)
        weights = self.gate(evidence).softmax(dim=1)
        return weights[:, :1] * radar_logits + weights[:, 1:] * optical_logits
