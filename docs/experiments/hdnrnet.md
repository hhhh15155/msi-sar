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

## 统一目录与命名规范

全部 `HDNRNet` 与现役 7 基线实验结果采用统一命名，不再保留历史探索代号：

| 目录 | 用途与统一命名 |
| --- | --- |
| `runs_fewshot/{fs50,grss07_custom}/<model>/<dataset>/run_001/` | 8 个现役模型（`hdnrnet`、`dfinet`、`ncglf2`、`s2atnet`、`softformer`、`dcmnet`、`thsgr`、`msfmamba`）× 3 数据集主实验（含 5-seed 逐类指标、最终权重与最佳 OA 分类图） |
| `runs/hdnrnet_study/ablation/modality/{msi_only,sar_only}/<dataset>/` | 模态消融（单 MSI / 单 SAR） |
| `runs/hdnrnet_study/ablation/macro/{base_none,msse_only,fhde_only,msse_fhde,msse_cmnr,fhde_cmnr}/<dataset>/` | 完整 2³ 宏观模块消融（配合主模型 `hdnrnet`） |
| `runs/hdnrnet_study/ablation/cmnr/{fusion_concat,fusion_pointwise,cmnr_no_prior,cmnr_no_mask,cmnr_k3}/<dataset>/` | CMNR 核心模块细粒度内部消融 |
| `runs/hdnrnet_study/fewshot/ns{5,10,20,30}/{hdnrnet,dfinet,ncglf2}/<dataset>/run_001/` | 少样本量 $N_s$ 鲁棒性对比 |
| `runs/hdnrnet_study/sensitivity_core/{patch_size,depth_dim}/<variant>/<dataset>/` | 空间窗口 $P$ 与网络深度×宽度 $(L, D)$ 参数敏感性 |
| `runs/hdnrnet_study/sensitivity_cmnr/{groups,context_kernel,center_prior}/<variant>/<dataset>/` | CMNR 分组数 $G$、大核尺寸 $k_{\text{ctx}}$ 与中心先验 $\tau$ 敏感性 |

## 已有 5-seed 参考结果（`mghofnet-v1`，5 seeds `202201–202205`，OA% `ddof=0`）

| 模型 / 宏观消融项 | YRD OA | YRD2509NEW OA | GRSS07 OA | 三集均值 |
| --- | ---: | ---: | ---: | ---: |
| **HDNRNet（完整模型：MSSE + FHDE + CMNR）** | **92.94 ± 0.45** | **96.15 ± 0.41** | **96.64 ± 0.34** | **95.24** |
| `base_none`（无 MSSE / FHDE / CMNR，116 已测） | 83.18 ± 2.04 | 83.65 ± 1.56 | 79.36 ± 0.26 | 82.06 |
| `msse_only`（仅 MSSE，116 已测） | 92.78 ± 0.40 | 95.07 ± 0.40 | 90.05 ± 0.16 | 92.63 |
| `fhde_only`（仅 FHDE，116 已测） | 92.33 ± 0.30 | 94.30 ± 1.16 | 93.79 ± 0.21 | 93.47 |
| `msse_fhde`（MSSE + FHDE + Mean，116 已测） | 92.94 ± 0.40 | 96.28 ± 0.51 | 96.12 ± 0.23 | 95.11 |
| DFI-Net（JSTARS 2024，110 统一基线参考） | 90.74 ± 1.07 | 95.66 ± 0.45 | 95.52 ± 0.15 | 93.97 |
| NCGLF2（Information Fusion 2024，110 统一基线参考） | 91.29 ± 1.21 | 94.58 ± 1.52 | 91.67 ± 0.81 | 92.51 |

> 完整 8 模型 × 3 数据集主实验（含逐类精度与最佳 OA 分类图）及 114 项消融／敏感性实验已按上述统一目录部署至 `server116`（GPU 1，V100 32GB）。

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
