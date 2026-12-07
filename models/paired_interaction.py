"""Independent MSI/SAR evidence with a reference-centered bilinear correction."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


JOINT_HEADS = ("bilinear", "centered", "in_sample", "crossfit")
VARIANTS = ("msi_only", "sar_only", "additive", *JOINT_HEADS)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, features):
        return F.relu(features + self.residual(features))


class ModalityEncoder(nn.Module):
    def __init__(self, channels, width, num_classes):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            ResidualBlock(width),
            ResidualBlock(width),
        )
        self.classifier = nn.Linear(2 * width, num_classes)

    def classify(self, features):
        height, width = features.shape[-2:]
        pooled = torch.cat((features[:, :, height // 2, width // 2],
                            features.mean(dim=(-2, -1))), dim=-1)
        return self.classifier(pooled)


class PairedEncoder(nn.Module):
    def __init__(self, msi_channels, sar_channels, num_classes, patch_size, width):
        super().__init__()
        if patch_size < 3 or patch_size % 2 == 0:
            raise ValueError("Paired interaction requires an odd patch_size of at least 3")
        self.msi_channels = msi_channels
        self.sar_channels = sar_channels
        self.patch_size = patch_size
        self.width = width
        self.num_classes = num_classes
        self.msi = ModalityEncoder(msi_channels, width, num_classes)
        self.sar = ModalityEncoder(sar_channels, width, num_classes)

    def feature_maps(self, patch):
        expected = (1, self.msi_channels + self.sar_channels, self.patch_size, self.patch_size)
        if patch.ndim != 5 or tuple(patch.shape[1:]) != expected:
            raise ValueError(f"Expected packed patch [B, {expected}], got {tuple(patch.shape)}")
        msi, sar = patch[:, 0].split((self.msi_channels, self.sar_channels), dim=1)
        return self.msi.spatial(msi), self.sar.spatial(sar)

    def logits(self, msi, sar):
        return torch.stack((self.msi.classify(msi), self.sar.classify(sar)), dim=1)

    def regions(self, features):
        pooled = F.adaptive_avg_pool2d(features, (3, 3)).flatten(2).transpose(1, 2)
        return F.layer_norm(pooled, (self.width,))

    def forward(self, patch):
        return self.logits(*self.feature_maps(patch))

    def encode(self, patch):
        msi, sar = self.feature_maps(patch)
        return self.logits(msi, sar), self.regions(msi), self.regions(sar)


class BilinearScore(nn.Module):
    def __init__(self, width, rank, num_classes):
        super().__init__()
        self.msi = nn.Linear(width, rank, bias=False)
        self.sar = nn.Linear(width, rank, bias=False)
        self.classifier = nn.Linear(2 * rank, num_classes, bias=False)
        nn.init.zeros_(self.classifier.weight)

    def forward(self, msi, sar):
        product = self.msi(msi) * self.sar(sar)
        return self.classifier(torch.cat((product[:, 4], product.mean(dim=1)), dim=-1))


class PairedInteraction(nn.Module):
    """The four controlled joint heads share the same frozen additive evidence."""

    def __init__(self, encoder, rank):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("msi_ref", torch.zeros(9, encoder.width))
        self.register_buffer("sar_ref", torch.zeros(9, encoder.width))
        head = BilinearScore(encoder.width, rank, encoder.num_classes)
        self.joint = nn.ModuleDict({name: deepcopy(head) for name in JOINT_HEADS})

    def freeze_encoder(self):
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def corrections(self, msi, sar):
        msi_centered = msi - self.msi_ref
        sar_centered = sar - self.sar_ref
        return {
            name: head(msi, sar) if name == "bilinear" else head(msi_centered, sar_centered)
            for name, head in self.joint.items()
        }

    def classify(self, logits, msi, sar):
        additive = logits.sum(dim=1)
        corrections = self.corrections(msi, sar)
        return torch.stack((logits[:, 0], logits[:, 1], additive,
                            *(additive + corrections[name] for name in JOINT_HEADS)), dim=1)

    def forward(self, patch):
        logits, msi, sar = self.encoder.encode(patch)
        correction = self.joint["crossfit"](msi - self.msi_ref, sar - self.sar_ref)
        return logits.sum(dim=1) + correction

    def forward_variants(self, patch):
        return self.classify(*self.encoder.encode(patch))
