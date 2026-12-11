"""NCGLF2 (Information Fusion 2024) patch-classification adaptation for MSI-SAR.

Vendored source: ``vendor/NCGLF2-original`` (renqi1998/NCGLF2,
commit b4dd6032037e77a29b3896746300958a0c6e97a3, Apache-2.0).

Preserves the upstream SIA (multi-scale CNN encoder), SIL-Trans (Transformer +
relative-coordinate GCN part-structure encoder), INN (DetailFeatureExtraction
with InvertedResidualBlock affine coupling nodes), ECA, and classifier head.

Necessary minimal adaptations over the untouched vendor file:
1. Device-agnostic tensor allocation (removes hardcoded ``.cuda()`` calls in
   ``RelativeCoordPredictor`` and ``CNN_Encoder``) and vectorized channel
   aggregation in ``CNN_Encoder`` (numerically identical to the upstream loop).
2. Explicit MSI/SAR channel slicing by ``spectral_channels`` / ``sar_channels``
   instead of the upstream ``x[:, :-1]`` / ``x[:, -1:]`` 1-channel assumption.
3. Fixes ``F.dropout(x, self.dropout)`` in upstream ``GCN.forward`` to pass
   ``training=self.training`` so evaluation is deterministic.
4. Vectorizes ``Part_Structure`` CLS-token update out-of-place for autograd
   safety.
5. Removes dead upstream attributes never invoked in ``forward``
   (``Encoder.attention_norm``, ``Encoder.part_layer``, ``Part_Structure.act_fn``,
   ``Part_Structure.dropout``, ``NCGLF.feature_extract_1``,
   ``NCGLF.feature_extract_2``) so every registered parameter receives gradients.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "NCGLF2-original"


def _load_vendor_model():
    path = _VENDOR / "model.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing vendored NCGLF2 source: {path}")
    spec = importlib.util.spec_from_file_location("_ncglf2_vendor_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load vendored NCGLF2 module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_vendor = _load_vendor_model()


class _RelativeCoordPredictor(nn.Module):
    """Device-agnostic equivalent of upstream RelativeCoordPredictor."""

    def forward(self, x: torch.Tensor):
        n, c, h, w = x.shape
        device = x.device
        mask = torch.sum(x, dim=1).view(n, h * w)
        thresholds = torch.mean(mask, dim=1, keepdim=True)
        binary_mask = (mask > thresholds).to(x.dtype).view(n, h, w)

        masked_x = x * binary_mask.view(n, 1, h, w)
        masked_x = masked_x.view(n, c, h * w).transpose(1, 2).contiguous()
        _, reduced_x_max_index = torch.max(torch.mean(masked_x, dim=-1), dim=-1)

        basic_index = torch.arange(n, device=device, dtype=torch.long)
        grid_i, grid_j = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.long),
            torch.arange(w, device=device, dtype=torch.long),
            indexing="ij",
        )
        label = torch.stack((grid_i, grid_j), dim=-1).unsqueeze(0).expand(n, h, w, 2).reshape(n, h * w, 2)
        basic_anchor = label[basic_index, reduced_x_max_index, :].unsqueeze(1)  # (N, 1, 2)

        relative_coord = (label - basic_anchor).to(x.dtype) / float(h)
        relative_dist = torch.sqrt(torch.sum(relative_coord ** 2, dim=-1))
        relative_angle = torch.atan2(relative_coord[:, :, 1], relative_coord[:, :, 0])
        relative_angle = (relative_angle / np.pi + 1.0) / 2.0

        binary_relative_mask = binary_mask.view(n, h * w)
        relative_dist = relative_dist * binary_relative_mask
        relative_angle = relative_angle * binary_relative_mask

        basic_anchor = basic_anchor.squeeze(1)
        relative_coord_total = torch.cat((relative_dist.unsqueeze(2), relative_angle.unsqueeze(2)), dim=-1)

        position_weight = torch.mean(masked_x, dim=-1).unsqueeze(2)
        position_weight = torch.matmul(position_weight, position_weight.transpose(1, 2))
        return relative_coord_total, basic_anchor, position_weight


class _GCN(nn.Module):
    """Upstream 2-layer GraphConvolution with proper eval-mode dropout gating."""

    def __init__(self, nfeat: int, nhid: int, nclass: int, dropout: float):
        super().__init__()
        self.gc1 = _vendor.GraphConvolution(nfeat, nhid)
        self.gc2 = _vendor.GraphConvolution(nhid, nclass)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        return self.gc2(x, adj)


class _PartStructure(nn.Module):
    """Vectorized, autograd-safe equivalent of upstream Part_Structure."""

    def __init__(self, encoder_dim: int):
        super().__init__()
        self.relative_coord_predictor = _RelativeCoordPredictor()
        self.gcn = _GCN(2, 32, encoder_dim, dropout=0.2)

    def forward(self, hidden_states: torch.Tensor, attention_map: torch.Tensor) -> torch.Tensor:
        b, _, h, _ = attention_map.shape
        structure_info, basic_anchor, position_weight = self.relative_coord_predictor(attention_map)
        structure_info = self.gcn(structure_info, position_weight)
        batch_idx = torch.arange(b, device=hidden_states.device)
        anchor_idx = (basic_anchor[:, 0] * h + basic_anchor[:, 1]).long()
        delta = structure_info[batch_idx, anchor_idx, :].unsqueeze(1)
        return torch.cat((hidden_states[:, :1, :] + delta, hidden_states[:, 1:, :]), dim=1)


class _SILTransEncoder(nn.Module):
    """Upstream SIL-Trans Encoder without unused dead submodules."""

    def __init__(self, encoder_dim: int, depth: int):
        super().__init__()
        self.layer = nn.ModuleList(copy.deepcopy(_vendor.Block(encoder_dim)) for _ in range(depth))
        self.part_select = _vendor.Part_Attention()
        self.part_norm = nn.LayerNorm(encoder_dim, eps=1e-6)
        self.part_structure = _PartStructure(encoder_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layer:
            hidden_states, weights = layer(hidden_states)
            a_map = self.part_select([weights])
            hidden_states = self.part_structure(hidden_states, a_map)
            hidden_states = self.part_norm(hidden_states)
        return hidden_states


class _BaseFeatureExtraction(nn.Module):
    def __init__(self, encoder_dim: int, depth: int):
        super().__init__()
        self.encoder = _SILTransEncoder(encoder_dim, depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class _CNNEncoder(nn.Module):
    """Vectorized, device-agnostic equivalent of upstream SIA CNN_Encoder."""

    def __init__(self, in_channels: int, middle_dim: int):
        super().__init__()
        self.conv11 = nn.Sequential(
            nn.Conv2d(in_channels, middle_dim, 3, 1, 1),
            nn.BatchNorm2d(middle_dim),
            nn.ReLU(),
        )
        self.conv12 = nn.Sequential(
            nn.Conv2d(in_channels, middle_dim, 5, 1, 2),
            nn.BatchNorm2d(middle_dim),
            nn.ReLU(),
        )
        self.conv13 = nn.Sequential(
            nn.Conv2d(in_channels, middle_dim, 7, 1, 3),
            nn.BatchNorm2d(middle_dim),
            nn.ReLU(),
        )
        self.conv = nn.Conv2d(3, 1, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_add1 = self.conv11(x)
        x_add2 = self.conv12(x)
        x_add3 = self.conv13(x)
        stacked = torch.stack((x_add1, x_add2, x_add3), dim=2)  # [B, C, 3, H, W]
        addout = stacked.sum(dim=2, keepdim=True)
        avgout = stacked.mean(dim=2, keepdim=True)
        maxout = stacked.max(dim=2, keepdim=True).values
        fused = torch.cat((addout, avgout, maxout), dim=2)  # [B, C, 3, H, W]
        b, dim, _, h, w = fused.shape
        return self.conv(fused.reshape(b * dim, 3, h, w)).reshape(b, dim, h, w)


class NCGLF2Patch(nn.Module):
    """Adapted NCGLF2 backbone receiving explicit (msi, sar) tensors."""

    def __init__(
        self,
        spectral_channels: int,
        sar_channels: int,
        num_classes: int,
        patch_size: int = 11,
        encoder_dim: int = 64,
        depth: int = 2,
    ):
        super().__init__()
        if encoder_dim != 64:
            raise ValueError("Vendored NCGLF2 Embeddings fixes token width to encoder_dim=64")
        self.CNN_Encoder1 = _CNNEncoder(spectral_channels, encoder_dim)
        self.CNN_Encoder2 = _CNNEncoder(sar_channels, encoder_dim)

        self.embeddings = _vendor.Embeddings(img_size=patch_size, in_channels=encoder_dim)
        self.BaseFuseLayer = _BaseFeatureExtraction(encoder_dim=encoder_dim, depth=depth)
        self.BaseFuseLayer1 = _BaseFeatureExtraction(encoder_dim=encoder_dim * 2, depth=1)

        self.detailFeature = _vendor.DetailFeatureExtraction(encoder_dim=encoder_dim, num_layers=depth)
        self.detailFeature1 = _vendor.DetailFeatureExtraction(encoder_dim=encoder_dim * 2, num_layers=1)

        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.conv_cls_head = nn.Linear(encoder_dim * 2, encoder_dim // 2)
        self.trans_norm = nn.LayerNorm(encoder_dim * 2)
        self.trans_cls_head = nn.Linear(encoder_dim * 2, encoder_dim // 2)

        self.Classifier = nn.Sequential(
            nn.Linear(encoder_dim, num_classes),
            nn.ELU(inplace=True),
            nn.BatchNorm1d(num_classes),
        )
        self.eca = _vendor.ECAAttention(kernel_size=3)
        self.loss_fun2 = nn.MSELoss()

    def forward_with_aux(self, msi: torch.Tensor, sar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = msi.shape[0]
        data1 = self.CNN_Encoder1(msi)
        data2 = self.CNN_Encoder2(sar)

        embedding_output1 = self.embeddings(data1)
        base_feature1 = self.BaseFuseLayer(embedding_output1)

        embedding_output2 = self.embeddings(data2)
        base_feature2 = self.BaseFuseLayer(embedding_output2)

        base_feature = torch.cat((base_feature1, base_feature2), dim=2)
        basefeature = self.BaseFuseLayer1(base_feature)
        con_loss1 = self.loss_fun2(base_feature1, base_feature2)

        x_t = self.trans_norm(basefeature)
        tran_cls = self.trans_cls_head(x_t[:, 0])

        detail_feature1 = self.detailFeature(data1)
        detail_feature2 = self.detailFeature(data2)

        detail_feature = torch.cat((detail_feature1, detail_feature2), dim=1)
        detailfeature = self.detailFeature1(detail_feature)
        con_loss2 = self.loss_fun2(detail_feature1, detail_feature2)

        detailfeature = self.pooling(detailfeature).flatten(1)
        conv_cls = self.conv_cls_head(detailfeature)

        final_class = torch.cat((tran_cls, conv_cls), dim=1)
        final_class = self.eca(final_class)
        final_class = self.Classifier(final_class).view(b, -1)

        con_loss = con_loss2 ** 2 / (con_loss1 + 1.01)
        return final_class, con_loss

    def forward(self, msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_aux(msi, sar)
        return logits
