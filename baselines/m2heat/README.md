# M2Heat（TCSVT 2026，热传导 + 跨频域融合）

独立的 [M2Heat 小窗口改造](../../docs/experiments/m2heat-redesign.md) 用现有配置比较 18 个方向，复用 P 和 Full 的已完成结果。

[MSI–SAR 耦合热传导实验](../../docs/experiments/m2heat-coupled.md) 在 P 上验证热残差驱动的逐位置交换和中心连通读出，复用相同数据集、划分与训练入口。

[MSI–SAR 残差融合与训练目标](../../docs/experiments/msi-sar-residual.md) 对照共享分支和 SAR 的增益门控，以及基于 P 的难样本损失。

2026-11-06 新增独立[核心模块消融](../../docs/experiments/m2heat-ablation.md)：不改本模型及原训练入口，Full复用已有结果，只新增三个变体。

> **2026-10-31 当前流程**：所有后续运行统一使用 MGHOFNet 训练协议 `mghofnet-v1`，公共实现为 `baselines/{protocol,data,training,prediction}.py`；优化、补零、增强和随机性设置以[当前实验协议](../../docs/experiments/README.md)为准。已完成实验仍属于各自保存的旧配置，本文此前的验证/运行记录不能视为新协议精度。此次只改代码，不启动正式实验；历史重评估按原填充处理。

本目录是 **第三方方法在本项目 MSI–SAR 数据上的基线适配**，不是原论文整网复现。

- 来源：[Weikan0425/M2Heat_HSI_LiDAR](https://github.com/Weikan0425/M2Heat_HSI_LiDAR)，commit `8fcdce85e92a5d8b92c0a86ca78f835113dd3e3f`；只读快照见 [`vendor/M2Heat-original/`](../../vendor/M2Heat-original)（未复制 LFS 数据集）。
- 论文：*Toward Interpretable Multimodal Fusion: Heat Conduction Modeling for Hyperspectral and LiDAR Joint Classification*, IEEE TCSVT 2026。
- 适配实现：[`baselines/_hsi_adapters/m2heat_patch.py`](../_hsi_adapters/m2heat_patch.py)，直接实例化 vendor 中未改动的 `M2Heat`。

## 接口

```python
M2Heat(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4)
# forward(x): x = [B, 1, C, H, W]（MSI 在前，SAR 在后）→ [B, num_classes] logits
```

## 与原仓库的差异

1. 原分类器末尾是 `softmax`；这里取 `log(prob)` 作为 logits 交给统一交叉熵训练协议（等价于 NLL，排序与评价不变，但概率数值不是原样输出）。
2. 辅助模态改为本项目的 SAR（1/4 通道）；原 demo 使用 1 通道 LiDAR/DSM，模型本身对辅助通道数不敏感。
3. patch 11（原 demo 默认 13，可配置）；FVE（频率值嵌入）参数随 patch 尺寸在 `__init__` 中创建。
4. 无预训练。

## 已知限制

- **CPU 合成数据验证通过，未完成正式实验**：Windows 本机已有 PyTorch 2.5.1 环境验证了 MSI/SAR `6/1`、`10/4` 和 patch `11/13` 的前向、反向、有限梯度、优化器参数覆盖与 checkpoint 重载一致性；未使用真实数据、未做 GPU 或精度验证。
- 原仓库**未见明确 LICENSE**；仅作研究对照。
- 原论文 Trento/Houston2013/Augsburg 精度不能直接迁移。

## 配置与运行

```powershell
python scripts/train_eval_m2heat.py --config configs/m2heat_yrd_fs50.yaml
```

配置：`configs/m2heat_yrd_fs50.yaml`、`configs/m2heat_yrd2509new_fs50.yaml`、`configs/m2heat_grss07_custom.yaml`。

已对齐当前主实验的训练数量、5 seeds `202201–202205`、patch 11、200 epochs、train128／test1024、FP32 与统一 AdamW/余弦调度；按最高测试 OA 的运行出图，保留全部运行及汇总指标。详细参数见 [配置索引](../../configs/README.md#新适配基线的主实验配置)。配置／出图流程回归检查通过；正式实验尚未运行。

## 测试与两种出图

`eval_m2heat.py --run <目录>` 只对保存的测试划分重评估。`infer_m2heat.py --run <目录>` 默认选测试 OA 最高的最终 checkpoint，推理全部有标注位置（包括训练位置）出图，不重新计分；图及 `labeled_map_info.json` 与测试指标分开保存。只有用户需要时，加 `--mode full` 才运行全图推理。上述脚本均位于 `scripts/`，默认训练入口仅生成标注图，`infer.save_full_map: false`。
