# HDNRNet 主模型实验说明

**HDNRNet**（*Heat-Diffusion and Cross-Modal Neighborhood Reassembly Network*）是本项目当前唯一自研主模型，采用四阶段端到端双流架构：

1. **模态专属浅层嵌入（MSSE）**：MSI 与 SAR 两路独立两层 `3×3` 卷积映射至统一宽度 `D=64`。
2. **频域热扩散表征编码（FHDE）**：两路独立堆叠 2 层 2D-DCT 各向异性热扩散门控块与瓶颈 FFN，实现模态内去斑与多尺度结构表征。
3. **上下文引导跨模态邻域重装配（CMNR）**：拼接双路特征经 `1×1` 压缩与 `7×7` 深度大核卷积感知宽视野上下文，经零初始化 `1×1` 投影、中心先验（索引 4、13 置 `+3.5`）与边界有效性掩码后，在 `G=8` 个通道组上对双模态 `3×3` 共 18 项邻域执行联合 `Softmax₁₈` 归一化与分组动态重装配。
4. **分类决策头**：`1×1(64→32) → BN → LeakyReLU → GAP → 1×1(32→K)`。

核心实现见 [models/hdnrnet.py](../../models/hdnrnet.py)，统一训练／评估／出图编排见 [models/hdnrnet_runner.py](../../models/hdnrnet_runner.py)。

## 轻量消融与参数敏感性开关

模型通过配置文件字段或 `scripts/train_eval_hdnrnet.py` CLI 参数统一支持完整论文消融与参数敏感性实验，不在 `configs/` 或 `models/` 中复制零散变体：

| 开关维度 | 参数 / 选项 | 用途 |
| --- | --- | --- |
| 输入模态 | `--modality both\|msi_only\|sar_only` | MSI 单模态、SAR 单模态与双模态融合消融 |
| 宏观模块 | `--no-stem`、`--depth 0` | 去除 MSSE（零填充映射）或去除 FHDE（保留 MSSE+CMNR），配合 116 已完成基线补齐完整 2³ 模块消融 |
| 融合方式 | `--fusion-mode spatial\|global\|mean\|concat\|pointwise` | CMNR 空间重装配、全局共享权重、直接均值、传统 Concat+1×1、7×7 上下文 1×1 逐像元 2 路门控 |
| CMNR 内部机制 | `--center-prior`、`--no-boundary-mask`、`--context-kernel` | 中心残差先验 $\tau$、边界有效性掩码、大核上下文尺寸 $k_{\text{ctx}}$ 消融与敏感性 |
| 结构与样本敏感性 | `--patch-size`、`--depth`、`--dim`、`--groups`、`--train-count-per-class` | 空间窗口 $P$、深度×宽度 $(L,D)$、分组数 $G$ 及少样本量 $N_s$ 敏感性分析 |

批量队列编排入口见 [run_hdnrnet_study.py](../../scripts/run_hdnrnet_study.py)（含 Stage 0 8 模型复杂度/耗时基准 + 4 阶段 114 项未完成消融与敏感性队列，自动跳过已完成项）。

> 与原 110 已验证 `ls_spatial` 权重逐位等价：独立重构后的 `HDNRNet` 移除了旧原型中闲置的后半 64 通道 Stem 权重（省去 74,112 个零梯度参数），并通过 `HDNRNet.convert_ls_spatial_state_dict` 无损兼容已有 110 checkpoint（CPU 合成前向最大绝对误差 `0.000e+00`）。

## 已有 5-seed 主实验参考结果

以下为 `server110` 与 `server116` 按统一 `mghofnet-v1` 协议（patch 11、200 epochs、AdamW + CosineAnnealingLR、FP32、5 seeds `202201–202205`）已完成的实测记录（OA%，总体标准差 `ddof=0`）：

| 方案（历史档案来源） | YRD OA | YRD2509NEW OA | GRSS07 OA | 三集均值 |
| --- | ---: | ---: | ---: | ---: |
| **HDNRNet (`spatial` / `ls_spatial`，110 实测)** | **92.94 ± 0.45** | **96.15 ± 0.41** | **96.64 ± 0.34** | **95.24** |
| HDNRNet (`global` / `ls_global`，110 同参数对照) | 92.91 ± 0.47 | 95.98 ± 0.36 | 96.47 ± 0.27 | 95.12 |
| HDNRNet (`mean` / `P`，116 无重装配对照) | 92.94 ± 0.40 | 96.28 ± 0.51 | 96.12 ± 0.23 | 95.11 |
| DFI-Net（JSTARS 2024，现役 110 统一基线最高参考） | 90.74 ± 1.07 | 95.66 ± 0.45 | 95.52 ± 0.15 | 93.97 |
| SoftFormer（ISPRS JPRS 2024，现役原生光学–SAR 参考） | 89.82 ± 0.83 | 93.20 ± 0.87 | 88.86 ± 0.68 | 90.63 |

> 已完成的实验不自动重跑；上述 `ls_spatial` / `ls_global` 历史结果保留在 `server110` `runs/msi_sar_spatial/20261207_110_0f70d72/`，`P` 保留在 `server116` `runs/m2heat_ablation/20261108_modules_116/private/`。

## 配置与命令

三份主实验配置位于：
- [hdnrnet_yrd_fs50.yaml](../../configs/hdnrnet_yrd_fs50.yaml)
- [hdnrnet_yrd2509new_fs50.yaml](../../configs/hdnrnet_yrd2509new_fs50.yaml)
- [hdnrnet_grss07_custom.yaml](../../configs/hdnrnet_grss07_custom.yaml)

```bash
# 仅做本地合成检查与协议审计（不启动训练）
python -s scripts/check_training_protocol.py
python -m unittest tests/test_hdnrnet.py

# 训练 + 测试评估 + 按最高测试 OA 生成全部标注像元图（仅在明确授权后运行）
python scripts/train_eval_hdnrnet.py --config configs/hdnrnet_yrd_fs50.yaml
# 如需运行消融模式：增加 --fusion-mode global 或 --fusion-mode mean

# 仅在保存的测试划分上重评估
python scripts/eval_hdnrnet.py --run <run目录>

# 出图（默认仅标注像元，显式 --mode full 才跑全图）
python scripts/infer_hdnrnet.py --run <run目录>
```
