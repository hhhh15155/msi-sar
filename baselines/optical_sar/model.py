"""Project patch interface for the five adapted paper mechanisms."""
from __future__ import annotations

from torch import nn

from .afdinet import AFDINetMSI
from .dcifnet import DCIFNetMSI
from .mmovseg import MMOVSegDEF
from .picnet import PICNetMSI
from .reliability import ReliabilityFusion


class OpticalSARBaseline(nn.Module):
    def __init__(self, variant, spectral_channels, sar_channels, patch_size, num_classes):
        super().__init__()
        minimum = 9 if variant == "picnet_msi" else 5
        if patch_size < minimum or patch_size % 2 != 1:
            raise ValueError(f"{variant} requires an odd patch size of at least {minimum}")
        if spectral_channels < 1 or sar_channels < 1 or num_classes < 2:
            raise ValueError("Expected two non-empty modalities and at least two classes")
        self.msi_channels = spectral_channels
        self.sar_channels = sar_channels
        self.patch_size = patch_size
        if variant == "picnet_msi":
            self.network = PICNetMSI(spectral_channels, sar_channels, patch_size, num_classes)
        else:
            constructor = {
                "vulli_reliability": ReliabilityFusion,
                "dcifnet_msi": DCIFNetMSI,
                "mmovseg_def": MMOVSegDEF,
                "afdinet_msi": AFDINetMSI,
            }[variant]
            self.network = constructor(spectral_channels, sar_channels, num_classes)

    def forward(self, packed):
        expected = (1, self.msi_channels + self.sar_channels, self.patch_size, self.patch_size)
        if packed.ndim != 5 or packed.shape[1:] != expected:
            raise ValueError(f"Expected packed patches [B, {expected}], got {tuple(packed.shape)}")
        msi, sar = packed.squeeze(1).split((self.msi_channels, self.sar_channels), dim=1)
        return self.network(msi, sar)
