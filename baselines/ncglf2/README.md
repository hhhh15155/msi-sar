# NCGLF2（Information Fusion 2024，多源全局/局部特征融合）

> **统一训练流程**：遵循项目 MGHOFNet 统一训练协议 `mghofnet-v1`，公共实现为 `baselines/{protocol,data,training,prediction}.py`；具体优化、补零、增强、随机性、测试与出图约定见 [当前实验协议](../../docs/experiments/README.md)。

## 来源

- **论文**：Bing Tu, Qi Ren, Jun Li, Zhaolou Cao, Yunyun Chen, Antonio Plaza, *NCGLF2: Network combining global and local features for fusion of multisource remote sensing data*, **Information Fusion**, Vol. 104, 102192, 2024（ScienceDirect `S1566253523005080`）。
- **作者仓库**：[renqi1998/NCGLF2](https://github.com/renqi1998/NCGLF2)，固定 commit `b4dd6032037e77a29b3896746300958a0c6e97a3`。
- **许可证**：**Apache-2.0**（原始 `LICENSE` 与代码快照完整保存在 [`vendor/NCGLF2-original/`](../../vendor/NCGLF2-original/)，`SOURCE.json` 记录各源码文件 SHA256；排除了上游二进制权重 `best_model.pth.tar`、`figs/`、`datasets/` 与 `__pycache__/`）。
- **模态贴合性**：原论文已直接在 `GRSS-DFC-2007`（6 波段 Landsat MSI + 1 波段 ERS SAR，`11×11` patch，`[674, 1481, 752, 45, 30]` 划分）上评测多光谱–SAR 分类。

## 接口与结构

[`model.py`](model.py)`::NCGLF2` 接收 `[B, 1, C_msi + C_sar, P, P]`（MSI 在前、SAR 在后），返回 `[B, num_classes]` logits。`patch_size` 可配置（要求正奇数且 ≥ 3，默认 11）。

核心实现位于 [`baselines/_hsi_adapters/ncglf2_patch.py`](../_hsi_adapters/ncglf2_patch.py)，直接复用 `vendor/NCGLF2-original/model.py` 中的 `Embeddings`、`Block`、`Part_Attention`、`GraphConvolution`、`DetailFeatureExtraction`（INN 仿射耦合层）与 `ECAAttention`，完整保留 SIA 多尺度卷积编码（3×3 / 5×5 / 7×7）、SIL-Trans（Transformer + 相对极坐标 GCN 结构学习）、INN 高频细节分支、ECA 与分类头（默认宽度 `encoder_dim=64`、`depth=2`，无 Mamba、无预训练）。

## 必要适配与已知差异

1. **显式双模态通道分流**：原 `NCGLF.forward` 写死 `x[:, :-1]` 与 `x[:, -1:]`（只支持 1 通道辅助模态），导致 4 通道 SAR 报错；适配层改为按 `spectral_channels`（10/6）与 `sar_channels`（4/1）显式切分，不做 PCA、不插值或复制波段，不将 SAR 视为高度。
2. **去除硬编码 `.cuda()` 与向量化**：原 `RelativeCoordPredictor` 与 `CNN_Encoder` 中硬编码 `.cuda()` 且采用通道 Python 循环写入；适配层改为按输入张量 `device`/`dtype` 向量化计算，数值与原实现等价且支持 CPU/GPU 通用运行。
3. **修复 `GCN.forward` 评估期随机 Dropout 缺陷**：上游 `F.dropout(x, self.dropout)` 遗漏 `training=self.training`，导致 `eval()` 模式下仍做随机丢弃；适配层补齐 `training=self.training`，保证推理与重评估确定性。
4. **修复 `Part_Structure` 原地赋值并清理未调用死模块**：将 CLS token 加法改为非原地向量化更新；移除上游注册但 `forward` 从未调用的 `Encoder.attention_norm`、`Encoder.part_layer`、`Part_Structure.{act_fn,dropout}`、`NCGLF.{feature_extract_1,feature_extract_2}`，保证优化器中全部参数均有有效梯度。
5. **训练协议对齐 `mghofnet-v1`**：统一使用普通交叉熵（替代原仓库 `0.2 * FocalLoss + 0.8 * con_loss`）、AdamW（lr `0.001`、wd `0.01`）+ CosineAnnealingLR（至 `1e-6`）、200 epochs、batch `128/1024`、FP32、整图逐通道 min-max、constant 补零、统一同步增强与最终 checkpoint 测试（不同于原仓库 80 epochs、Adam `1e-4`、`StepLR`、`StandardScaler` 与验证集挑最好 epoch）。

上述差异影响与原论文数值的直接可比性，不承诺复现原论文数字。

## 配置与命令

三份主实验配置：
- [`configs/ncglf2_yrd_fs50.yaml`](../../configs/ncglf2_yrd_fs50.yaml)（10+4、8 类每类 50）
- [`configs/ncglf2_yrd2509new_fs50.yaml`](../../configs/ncglf2_yrd2509new_fs50.yaml)（10+4、9 类每类 50）
- [`configs/ncglf2_grss07_custom.yaml`](../../configs/ncglf2_grss07_custom.yaml)（6+1、5 类 `[674, 1481, 752, 45, 30]`）

```bash
# 训练 + 测试指标 + 按最高测试 OA 生成全部标注像元图（仅在明确授权后运行）
python scripts/train_eval_ncglf2.py --config configs/ncglf2_yrd_fs50.yaml
python scripts/train_eval_ncglf2.py --config configs/ncglf2_yrd2509new_fs50.yaml
python scripts/train_eval_ncglf2.py --config configs/ncglf2_grss07_custom.yaml

# 仅在保存的测试划分上重评估
python scripts/eval_ncglf2.py --run <run目录>

# 出图（默认全部标注位置；显式 --mode full 才跑全图）
python scripts/infer_ncglf2.py --run <run目录>
```

## 验证状态

- **合成数据验证通过、未完成正式实验**：在 Windows 本地 `gjc`（PyTorch 2.5.1）通过 `tests/test_ncglf2.py`（覆盖 `6/1` 与 `10/4`、5/8/9 类、patch `7/11/13`、前向/反向有限梯度、优化器全参数覆盖、checkpoint 保存重载一致性、eval 单样本/逆序确定性、与原 `vendor/NCGLF2-original/model.py` 等权重数值等价对照，以及临时合成 `.mat` 1 epoch 端到端训练/重评估/标注图流程）及 `scripts/check_training_protocol.py`、`tests/test_training_protocol.py`、`tests/test_baseline_map_protocol.py`。
- **尚未在真实数据集上运行 5-seed 正式训练**（等待用户明确授权远端 GPU 训练）。
