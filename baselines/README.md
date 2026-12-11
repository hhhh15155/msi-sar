`baselines/` 存放各现役对比方法的**项目内包装**。2026-12-11 按用户要求引入 **NCGLF2**（Information Fusion 2024），并将暂不入主表的 `mghofnet`、`mft`、`dffnet`、`gfsfn` 归档至 [`baselines/archive/`](archive/)（详见 [归档记录](../docs/archive/2026-12-11-archived-baselines.md)）；此前已移除旧 V0–V8、`hslinets`、`frekfuse`、`m2heat` 与 `optical_sar`（未删除 `runs/`、`runs_fewshot/` 历史结果）。本索引只列当前现役的 **7 个 2024–2026 统一对比基线**。

通用入口约定（见 [模型与代码入口](../docs/models/README.md)）：`scripts/train_eval_<model>.py`、`scripts/eval_<model>.py`、`scripts/infer_<model>.py`。

## 现役对比基线总表（7 个 2024–2026 方法）

| 目录 | 方法 | 来源 | 状态 | 入口 / 配置 |
| --- | --- | --- | --- | --- |
| `dfinet/` | DFI-Net（IEEE JSTARS 2024，原生 Sentinel-1/2） | [vendor/DFI-Net-original](../vendor/DFI-Net-original) | **已按统一协议完成 110 主实验** | `scripts/train_eval_dfinet.py`；`configs/dfinet_*.yaml` |
| `softformer/` | SoftFormer（ISPRS JPRS 2024，原生 SAR–Optical） | [vendor/SoftFormer-original](../vendor/SoftFormer-original) | **已按统一协议完成 110 主实验** | `scripts/train_eval_softformer.py`；`configs/softformer_*.yaml` |
| `ncglf2/` | NCGLF2（Information Fusion 2024，含 GRSS-DFC-2007 MSI–SAR） | [vendor/NCGLF2-original](../vendor/NCGLF2-original) | **适配完成、合成数据验证通过、未完成正式实验** | `scripts/train_eval_ncglf2.py`；`configs/ncglf2_*.yaml` |
| `dcmnet/` | DCMNet（IEEE TGRS 2025，动态跨模态特征交互） | [vendor/DCMNet-original](../vendor/DCMNet-original) | **已按统一协议完成 110 主实验** | `scripts/train_eval_dcmnet.py`；`configs/dcmnet_*.yaml` |
| `s2atnet/` | S²ATNet（IEEE GRSL 2025，选择性空谱 Transformer） | [vendor/S2ATNet-original](../vendor/S2ATNet-original) | **已按统一协议完成 110 主实验** | `scripts/train_eval_s2atnet.py`；`configs/s2atnet_*.yaml` |
| `msfmamba/` | MSFMamba（IEEE TGRS 2025，Mamba/SSM） | [vendor/MSFMamba-original](../vendor/MSFMamba-original) | **已按统一协议完成 110 主实验** | `scripts/train_eval_msfmamba.py`；`configs/msfmamba_*.yaml` |
| `thsgr/` | THSGR（IEEE TGRS 2026，Transformer 异构显著图） | [vendor/THSGR-original](../vendor/THSGR-original) | **已按统一协议完成 110 主实验** | `scripts/train_eval_thsgr.py`；`configs/thsgr_*.yaml` |

## 共享实现与归档

- [`_hsi_adapters/`](_hsi_adapters)：第三方适配基线（`ncglf2` / `dcmnet` / `thsgr` / `s2atnet`）的共享适配层，直接加载 `vendor/` 中未改动的上游核心模块。**它不是可训练基线**，不要按模型名引用。
- [`archive/`](archive/)：暂不入当前主表的 4 个归档基线（`mghofnet`、`mft`、`dffnet`、`gfsfn`），代码与结果均保留未删。
- 公共训练与数据流程为 [`protocol.py`](protocol.py)、[`data.py`](data.py)、[`training.py`](training.py)、[`prediction.py`](prediction.py)、[`split.py`](split.py)、[`map_selection.py`](map_selection.py)。全部模型统一采用 `mghofnet-v1` 协议，执行规则见 [训练 skill](../.agents/skills/msi-sar-training-protocol/SKILL.md)。

## 新增基线时必须做

所有 agent 必须先读 [项目适配 skill](../.agents/skills/msi-sar-baseline-adaptation/SKILL.md) 与 [模型适配规则](../docs/models/baseline-adaptation.md)，在引入任务内主动完成输入、模型接口、训练／评估和配置适配。仅 vendor 收录不算集成完成；纯调研任务不触发实现。
