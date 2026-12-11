# MSI–SAR 地物分类项目

2026-10-31：全部 baseline 后续统一使用 MGHOFNet 训练流程，见[当前实验协议](docs/experiments/README.md)与[项目训练 skill](.agents/skills/msi-sar-training-protocol/SKILL.md)。已有结果保留原配置；本次只统一代码，不启动正式实验。

空间配准的多光谱与 SAR 邻域 patch 输入，预测中心像素地物类别。

**2026-12-11 状态更新**：按用户要求确立自研主模型 **[HDNRNet](docs/experiments/hdnrnet.md)**（`models/hdnrnet.py`，独立封装自已验证的 `ls_spatial` 双流热扩散 + 跨模态邻域重装配架构，内置 `spatial / global / mean` 消融开关），引入原生评测过 GRSS-DFC-2007 的 **NCGLF2**（Information Fusion 2024，已完成合成验证、未跑正式训练），将暂不入主表的 4 个基线（MGHOFNet、MFT、DFFNet、GFSFN）归档至各目录 `archive/` 子目录（见 [归档记录](docs/archive/2026-12-11-archived-baselines.md)），并清理本地废弃变体、`FreKFuse`、`M2Heat` 与 `optical_sar`（均未删除本地或远端 `runs/`、`runs_fewshot/` 结果）。当前现役统一主基线为 **7 个 2024–2026 方法**（DFI-Net、SoftFormer、NCGLF2、DCMNet、S²ATNet、MSFMamba、THSGR）。详见 [模型索引](docs/models/README.md) 与 [对比方法索引](baselines/README.md)。

**先读 [文档总目录](docs/README.md)**。当前说明以对应配置和实际入口为依据。

| 想了解什么 | 入口 |
| --- | --- |
| 数据集、通道、类别与预处理 | [数据集说明](docs/datasets/README.md) |
| 模型、代码入口与输入限制 | [模型索引](docs/models/README.md)、[对比方法索引](baselines/README.md) |
| 训练、评估、推理与结果解释 | [实验说明](docs/experiments/README.md) |
| 配置哪些是当前有效、哪些是历史网格 | [配置索引](configs/README.md) |
| 脚本入口怎么选 | [脚本索引](scripts/README.md) |
| 第三方源码快照与来源 | [vendor 说明](vendor/README.md) |
| 2025—2026 论文与源码调研全文 | [调研索引](docs/research/README.md)、[完整报告](docs/research/2025-2026-multisource-classification-review.md) |
| 本地、GitHub 与服务器的版本约定 | [AGENTS.md](AGENTS.md)、[统一记录](docs/operations/2026-10-17-version-unification.md) |

## 目录约定

```text
AGENTS.md        仓库结构化治理原则、协作约束、服务器路径与同步流程
models/          自研主模型 HDNRNet（hdnrnet.py / hdnrnet_runner.py）
baselines/       7 个现役 2024–2026 对比基线（暂不入主表的 4 个归档于 archive/）
configs/         现役 8 模型 × 3 数据集 = 24 份主实验配置；datasets/ 仅 3 份目标数据集 YAML（旧网格归档于 archive/）
scripts/         现役 8 模型三件套 CLI 与 4 个核心工具（建库／分析／旧网格归档于 archive/）
vendor/          7 个现役基线一一对应的上游只读快照（归档基线快照位于 archive/）
tests/           现役模型与公共协议回归测试（历史网格测试归档于 archive/）
docs/            人阅读的说明、文献调研、操作记录与归档索引
data/            本地 3 个目标数据集原始文件（不纳入 Git）
runs/ runs_fewshot/  历史与正式实验结果（不纳入 Git）
```

默认流程：**Windows 本地开发并提交 → GitHub `main` → server110／server116 快进更新**。110 项目目录为 `/ssd/gaojianchun/msi-sar`，116 为 `/data/gjc/msi-sar`。环境、权重和结果分别管理，见 [双服务器运行说明](docs/operations/2026-10-17-dual-server-setup.md)。

## 常用命令

以下命令会实际启动训练或推理，只有在用户明确授权后执行。

```bash
# 检查数据配置与协议一致性（只读）
python scripts/check_dataset.py --dataset grss07
python -s scripts/check_training_protocol.py

# 主模型 HDNRNet（仅在明确授权后启动训练）
python scripts/train_eval_hdnrnet.py --config configs/hdnrnet_yrd_fs50.yaml
```

运行时以具体 YAML 为准；新适配基线的输入假设、与原文差异和已知限制见 `baselines/<model>/README.md`。旧 V0–V8 结果与说明已删除，历史记录只存在于 Git 提交。
