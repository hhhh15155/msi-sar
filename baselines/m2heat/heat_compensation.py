"""Local compensation at the spatial output of a private M2Heat heat operator."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from baselines._hsi_adapters.m2heat_patch import _m2heat


def heat_response(block: _m2heat.HCBlock, x: torch.Tensor, freq_embed: torch.Tensor):
    """Expose the two spatial tensors on either side of the original heat decay."""
    batch, channels, height, width = x.shape
    projected = block.linear(block.dwconv(x).permute(0, 2, 3, 1).contiguous())
    before_heat, gate = projected.chunk(2, dim=-1)
    cosine_h = block.cosine_map(height, x.device, before_heat.dtype)
    cosine_w = block.cosine_map(width, x.device, before_heat.dtype)
    decay = block.decay_map(height, width, x.device, before_heat.dtype)
    k_eff = block.to_k(freq_embed)

    height_modes, width_modes = cosine_h.shape[0], cosine_w.shape[0]
    spectrum = F.conv1d(before_heat.reshape(batch, height, -1), cosine_h.reshape(height_modes, height, 1))
    spectrum = F.conv1d(spectrum.reshape(-1, width, channels), cosine_w.reshape(width_modes, width, 1))
    spectrum = spectrum.reshape(batch, height_modes, width_modes, channels)
    spectrum = torch.einsum('bnmc,nmc->bnmc', spectrum, decay[:, :, None].pow(k_eff))
    diffused = F.conv1d(spectrum.reshape(batch, height_modes, -1), cosine_h.T.reshape(height, height_modes, 1))
    diffused = F.conv1d(diffused.reshape(-1, width_modes, channels), cosine_w.T.reshape(width, width_modes, 1))
    return before_heat, diffused.reshape(batch, height, width, channels), gate


def heat_output(block: _m2heat.HCBlock, response: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    gated = block.out_norm(response) * F.silu(gate)
    return block.out_linear(gated).permute(0, 3, 1, 2).contiguous()


class LocalHeatCompensation(nn.Module):
    def __init__(self, block: _m2heat.HCBlock, *, use_residual: bool):
        super().__init__()
        self.block = block
        self.use_residual = use_residual
        self.local_weight = nn.Parameter(torch.zeros_like(block.dwconv.weight))

    def forward(self, x: torch.Tensor, freq_embed: torch.Tensor) -> torch.Tensor:
        before_heat, diffused, gate = heat_response(self.block, x, freq_embed)
        local_input = before_heat - diffused if self.use_residual else before_heat
        correction = F.conv2d(local_input.permute(0, 3, 1, 2), self.local_weight,
                              padding=1, groups=x.shape[1])
        compensated = diffused + correction.permute(0, 2, 3, 1)
        return heat_output(self.block, compensated, gate)
