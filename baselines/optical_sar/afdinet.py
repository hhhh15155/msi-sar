"""Small-patch AFDINet port. See the upstream Apache-2.0 and VMamba notices."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .common import center_vector, conv_norm, resize


class OpticalStage(nn.Module):
    def __init__(self, in_channels, width):
        super().__init__()
        self.downsample = nn.Conv2d(in_channels, width, 3, stride=2, padding=1)
        self.depthwise = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, features):
        features = self.downsample(features)
        update = self.mlp(self.depthwise(features).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return features + update


def scan_recurrence(decay, input_term):
    """Associative prefix evaluation of state[t] = decay[t] * state[t-1] + input[t]."""
    step = 1
    length = input_term.shape[2]
    while step < length:
        later = decay[:, :, step:]
        input_term = torch.cat((input_term[:, :, :step], input_term[:, :, step:] + later * input_term[:, :, :-step]), dim=2)
        decay = torch.cat((decay[:, :, :step], later * decay[:, :, :-step]), dim=2)
        step *= 2
    return input_term


class RadarStage(nn.Module):
    """VMamba-style selective scan with four image traversal orders."""

    def __init__(self, in_channels, width):
        super().__init__()
        state_size = 4
        self.dt_rank = 2
        self.state_size = state_size
        self.downsample = nn.Conv2d(in_channels, width, 3, stride=2, padding=1)
        self.norm = nn.GroupNorm(1, width)
        self.input_proj = nn.Conv2d(width, 2 * width, 1)
        self.depthwise = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.scan_proj = nn.Parameter(torch.empty(4, self.dt_rank + 2 * state_size, width))
        self.dt_proj = nn.Parameter(torch.empty(4, width, self.dt_rank))
        self.dt_bias = nn.Parameter(torch.full((4, width), -3.0))
        self.a_log = nn.Parameter(torch.arange(1, state_size + 1, dtype=torch.float32).log().repeat(4, width, 1))
        self.skip = nn.Parameter(torch.ones(4, width))
        nn.init.uniform_(self.scan_proj, -width ** -0.5, width ** -0.5)
        nn.init.uniform_(self.dt_proj, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        self.output_norm = nn.GroupNorm(1, width)
        self.output_proj = nn.Conv2d(width, width, 1)

    def forward(self, features):
        features = self.downsample(features)
        values, gate = self.input_proj(self.norm(features)).chunk(2, dim=1)
        values = F.silu(self.depthwise(values))
        height, width = values.shape[-2:]
        rows = values.flatten(2).transpose(1, 2)
        columns = values.transpose(-2, -1).flatten(2).transpose(1, 2)
        sequence = torch.stack((rows, columns, rows.flip((1,)), columns.flip((1,))), dim=1)
        parameters = torch.einsum("bkld,kpd->bklp", sequence, self.scan_proj)
        steps, drive, observe = parameters.split((self.dt_rank, self.state_size, self.state_size), dim=-1)
        steps = F.softplus(torch.einsum("bklr,kdr->bkld", steps, self.dt_proj) + self.dt_bias[None, :, None])
        decay = (-steps.unsqueeze(-1) * self.a_log.exp()[None, :, None]).exp()
        state = scan_recurrence(decay, (steps * sequence).unsqueeze(-1) * drive.unsqueeze(-2))
        response = (state * observe.unsqueeze(-2)).sum(-1) + sequence * self.skip[None, :, None]
        rows = response[:, 0] + response[:, 2].flip((1,))
        columns = response[:, 1] + response[:, 3].flip((1,))
        rows = rows.transpose(1, 2).reshape_as(values)
        columns = columns.transpose(1, 2).reshape(values.shape[0], values.shape[1], width, height).transpose(-2, -1)
        response = self.output_norm(rows + columns)
        return features + self.output_proj(response * F.silu(gate))


class LearnableWavelet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.low_pass = nn.Parameter(torch.full((2,), 2 ** -0.5))
        self.register_buffer("quadrature_sign", torch.tensor([1.0, -1.0]))
        self.low_projection = conv_norm(width, width, kernel=1)
        self.high_projection = nn.Sequential(conv_norm(3 * width, width, kernel=1), conv_norm(width, width, kernel=1))

    def forward(self, feature):
        low = F.normalize(self.low_pass, dim=0)
        high = low.flip((0,)) * self.quadrature_sign
        kernels = torch.stack((torch.outer(low, low), torch.outer(low, high),
                               torch.outer(high, low), torch.outer(high, high)))
        kernels = kernels[:, None].repeat(self.width, 1, 1, 1)
        pad_mode = "reflect" if min(feature.shape[-2:]) > 1 else "replicate"
        out = F.conv2d(F.pad(feature, (0, 1, 0, 1), mode=pad_mode), kernels, stride=2, groups=self.width)
        out = out.unflatten(1, (self.width, 4))
        details = out[:, :, 1:].transpose(1, 2).flatten(1, 2)
        return self.low_projection(out[:, :, 0]), self.high_projection(details)


class AxialLowFrequencyFusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.optical_norm = nn.GroupNorm(1, width)
        self.radar_norm = nn.GroupNorm(1, width)
        self.optical_context = self.axis_convolutions(width)
        self.radar_context = self.axis_convolutions(width)
        self.project = nn.Conv2d(width, width, 1)

    @staticmethod
    def axis_convolutions(width):
        return nn.ModuleList(nn.Conv2d(width, width, kernel, padding=(kernel[0] // 2, kernel[1] // 2), groups=width)
                             for kernel in ((1, 3), (3, 1), (1, 5), (5, 1)))

    @staticmethod
    def mix(source, guide):
        # Each head attends over rows, using channels and columns as features.
        batch, channels, height, width = source.shape
        value = source.reshape(batch, 4, channels // 4, height, width).transpose(2, 3).flatten(3)
        query = guide.reshape(batch, 4, channels // 4, height, width).transpose(2, 3).flatten(3)
        query = F.normalize(query, dim=-1)
        key = F.normalize(value, dim=-1)
        update = (query @ key.transpose(-2, -1)).softmax(dim=-1) @ value + query
        return update.reshape(batch, 4, height, channels // 4, width).transpose(2, 3).reshape_as(source)

    def forward(self, optical, radar):
        optical, radar = self.optical_norm(optical), self.radar_norm(radar)
        optical_context = self.project(sum(layer(optical) for layer in self.optical_context))
        radar_context = self.project(sum(layer(radar) for layer in self.radar_context))
        rows = self.mix(optical_context, radar_context)
        columns = self.mix(radar_context.transpose(-2, -1), optical_context.transpose(-2, -1)).transpose(-2, -1)
        return optical + radar + self.project(rows) + self.project(columns)


class HighLowFrequencyFusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.optical_wavelet = LearnableWavelet(width)
        self.radar_wavelet = LearnableWavelet(width)
        self.low_fusion = AxialLowFrequencyFusion(width)
        self.high_gate = nn.Conv2d(2 * width, width, 3, padding=1)
        self.high_projection = nn.Conv2d(width, width, 1)
        self.high_context = nn.ModuleList(nn.Conv2d(width, width, kernel, padding=kernel // 2)
                                         for kernel in (1, 3, 5))
        self.project = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, groups=width),
                                     nn.Conv2d(width, width, 1))
        self.ffn = nn.Sequential(nn.GroupNorm(1, width), nn.Conv2d(width, 2 * width, 1), nn.GELU(),
                                 nn.Conv2d(2 * width, width, 1))

    def forward(self, optical, radar):
        optical_low, optical_high = self.optical_wavelet(optical)
        radar_low, radar_high = self.radar_wavelet(radar)
        low = self.low_fusion(optical_low, radar_low)
        gate = self.high_gate(torch.cat((optical_high, radar_high), dim=1)).sigmoid()
        high = self.high_projection(gate * optical_high + (1 - gate) * radar_high)
        high = sum(layer(high) for layer in self.high_context)
        fused = optical + self.project(resize(low + high, optical.shape[-2:]))
        return fused + self.ffn(fused)


class AFDINetMSI(nn.Module):
    def __init__(self, msi_channels, sar_channels, classes):
        super().__init__()
        widths = (24, 32, 48)
        self.optical = nn.ModuleList(OpticalStage(before, after) for before, after in zip((msi_channels, *widths), widths))
        self.radar = nn.ModuleList(RadarStage(before, after) for before, after in zip((sar_channels, *widths), widths))
        self.fusion = nn.ModuleList(HighLowFrequencyFusion(width) for width in widths)
        self.projections = nn.ModuleList(nn.Linear(width, 32) for width in widths)
        self.classifier = nn.Sequential(nn.Linear(32 * len(widths), 64), nn.LayerNorm(64), nn.GELU(),
                                        nn.Dropout(0.1), nn.Linear(64, classes))

    def forward(self, msi, sar):
        levels = []
        for optical, radar, fusion, project in zip(self.optical, self.radar, self.fusion, self.projections):
            msi, sar = optical(msi), radar(sar)
            levels.append(project(center_vector(fusion(msi, sar))))
        return self.classifier(torch.cat(levels, dim=1))
