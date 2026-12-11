# 模型与代码入口

本页只索引当前仓库中现役的主模型与对比基线入口；归档与历史删除项见底部记录。引入或修改 baseline 前必读 [模型适配规则](baseline-adaptation.md) 与 [项目 skill](../../.agents/skills/msi-sar-baseline-adaptation/SKILL.md)。

## 自研主模型

- **`hdnrnet`（HDNRNet）**：双流频域热扩散编码 + 上下文引导 18 项跨模态邻域重装配（CMNR），支持 `fusion_mode: spatial / global / mean` 消融开关。实现见 [models/hdnrnet.py](../../models/hdnrnet.py) 与 [models/hdnrnet_runner.py](../../models/hdnrnet_runner.py)，入口为 `scripts/{train_eval,eval,infer}_hdnrnet.py`，配置 `configs/hdnrnet_*.yaml`。详情见 [HDNRNet 实验说明](../experiments/hdnrnet.md)。

## 现役对比基线（7 个 2024–2026 统一主基线）

| 模型标识 | 核心实现／类 | 训练入口 | 模态参数 | patch 与适配要点 | 专用说明 |
| --- | --- | --- | --- | --- | --- |
| `dfinet` | [model.py](../../baselines/dfinet/model.py)：`DFINet` | [train.py](../../baselines/dfinet/train.py)；`scripts/train_eval_dfinet.py` | `spectral_channels`、`sar_channels` | IEEE JSTARS 2024（原生 Sentinel-1/2）；**已按统一协议完成 110 主实验** | [README](../../baselines/dfinet/README.md) |
| `softformer` | [model.py](../../baselines/softformer/model.py)：`SoftFormer` | [train.py](../../baselines/softformer/train.py)；`scripts/train_eval_softformer.py` | `hsi_channels`、`aux_channels` | ISPRS JPRS 2024（原生 SAR–Optical）；内部 `model_img_size=8` 中心裁剪；**已完成 110 主实验** | [README](../../baselines/softformer/README.md) |
| `ncglf2`（第三方适配） | [model.py](../../baselines/ncglf2/model.py)：`NCGLF2` | [train.py](../../baselines/ncglf2/train.py)；`scripts/train_eval_ncglf2.py` | `spectral_channels`、`sar_channels` | Information Fusion 2024（原生含 GRSS-DFC-2007 MSI–SAR）；奇数 patch≥3；**合成数据验证通过、未完成正式实验** | [README](../../baselines/ncglf2/README.md) |
| `dcmnet`（第三方适配） | [model.py](../../baselines/dcmnet/model.py)：`DCMNet` | [train.py](../../baselines/dcmnet/train.py)；`scripts/train_eval_dcmnet.py` | `spectral_channels`、`sar_channels` | IEEE TGRS 2025；奇数 patch≥9；谱核深度 1；**已完成 110 主实验** | [README](../../baselines/dcmnet/README.md) |
| `s2atnet`（第三方适配） | [model.py](../../baselines/s2atnet/model.py)：`S2ATNet` | [train.py](../../baselines/s2atnet/train.py)；`scripts/train_eval_s2atnet.py` | `spectral_channels`、`sar_channels` | IEEE GRSL 2025；正奇数 patch、token 数 P²；**已完成 110 主实验** | [README](../../baselines/s2atnet/README.md) |
| `msfmamba` | [model.py](../../baselines/msfmamba/model.py)：`MSFMamba` → 作者 `Syn_layer` | [train.py](../../baselines/msfmamba/train.py)；`scripts/train_eval_msfmamba.py` | `ms_channels`、`sar_channels` | IEEE TGRS 2025；Mamba/SSM，patch=11、GRSS07 6→9 零填充；**已完成 110 主实验** | [README](../../baselines/msfmamba/README.md) |
| `thsgr`（第三方适配） | [model.py](../../baselines/thsgr/model.py)：`THSGR` | [train.py](../../baselines/thsgr/train.py)；`scripts/train_eval_thsgr.py` | `spectral_channels`、`sar_channels` | IEEE TGRS 2026；奇数 patch≥9；mean-forward 仅训练启用；**已完成 110 主实验** | [README](../../baselines/thsgr/README.md) |

入口命名约定：`scripts/train_eval_<model>.py`（训练 + 测试指标 + 标签图）、`scripts/eval_<model>.py`（已有 run 的评估）、`scripts/infer_<model>.py`（整图推理）。训练与推理脚本只在用户明确授权后执行。

## 已归档与已删除记录

- **2026-12-11 归档（代码与结果均保留未删）**：暂不入主表的 4 个基线（`mghofnet`、`mft`、`dffnet`、`gfsfn`）移至 `baselines/archive/`、`configs/archive/`、`scripts/archive/`、`vendor/archive/` 与 `tests/archive/`，详情见 [2026-12-11 归档记录](../archive/2026-12-11-archived-baselines.md)。
- **2026-12-11 移除**：`FreKFuse`、`M2Heat` 与 5 项 `optical_sar` 适配从本地源码/配置/脚本/vendor 移除（历史存于 Git 提交，未删除 `runs/`、`runs_fewshot/` 结果）。
- **2026-11-02 删除**：HSLiNets 连同 110 结果整体删除，记录见 [2026-11-02 操作记录](../operations/2026-11-02-hslinets-removal.md)。
- **2026-10-23 删除**：旧 V0–V8 版本线连同全部结果删除，历史只存于 Git 提交。

## 来源与工程边界

- 第三方快照位于 `vendor/`（见 [vendor/README.md](../../vendor/README.md)）；公开源码与复用许可证需分别核对（`NCGLF2`、`THSGR`、`DFI-Net`、`SoftFormer` 附明确开源许可证，其余多数未见明确 LICENSE）。
- `models/` 仅包含自研主模型 `hdnrnet.py`、`hdnrnet_runner.py`。
- 所有模型统一采用 [统一训练 skill](../../.agents/skills/msi-sar-training-protocol/SKILL.md)（`mghofnet-v1`），模型结构保留各自设计。
