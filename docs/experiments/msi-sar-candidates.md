# MSI–SAR 端到端候选模型

输入为共配准的 MSI、SAR 邻域 patch，预测中心像元的地物类别。上一轮在冻结的独立编码器上直接相加分类分数，三个数据集均低于同一编码器的 MSI 单路。本轮用最终分类损失联合训练编码器和融合模块，保留一条以 M2Heat P 为起点的路线，并加入两种独立的空间编码路线。

## 结构与对照

| 运行标识 | 特征提取 | 模态融合 | 分类读出 |
| --- | --- | --- | --- |
| `heat_gate` | M2Heat P 的两路卷积 Stem 与热传导编码 | 从两个对齐特征预测逐位置、逐通道的 SAR 权重，对 MSI 和 SAR 作凸组合。门控初始化为 0.5，与 P 的融合相同 | 复用 P 的投影和全窗口平均分类头 |
| `multiorder_cross` | 两路各用两个 MogaNet 风格的多阶门控块。三组通道使用有效尺度不同的深度卷积 | XCiT 风格的通道注意力。用全部对应位置的 MSI 查询和 SAR 键估计通道相关性，混合 SAR 值并回加到 MSI 特征 | 局部卷积细化后，分别读出中心、周围八像元和外圈的特征 |
| `multiorder_self` | 与 `multiorder_cross` 一致 | 键由 MSI 生成，查询与键来自同一模态，SAR 值参与更新。其余计算与参数量一致 | 与 `multiorder_cross` 一致 |
| `wavelet_joint` | 两路先各用一个 3×3 Stem，融合后在联合特征上堆叠三个 WTConv 风格的块 | 两路拼接后投影并回加到 MSI 特征。每块并行处理全分辨率局部特征和一级 Haar 子带，再逆变换回原网格 | 分别读出中心、周围八像元和外圈的特征 |
| `polyphase_joint` | 与 `wavelet_joint` 一致，把一级 Haar 基替换为 2×2 像元拆分 | 相同的早融合、逐子带卷积及逆重排，参数量与 `wavelet_joint` 一致 | 与 `wavelet_joint` 一致 |

`heat_gate` 检验相同热传导特征和分类头下，自适应权重相对 P 的固定平均是否改善分类。后两组匹配对照分别检验跨模态键和固定 Haar 分解的作用。编码器宽度均为 64。新读出以中心像元为预测目标，保留不同距离的空间特征。模型支持奇数 patch，最小为 5。一级子带分解遇到奇数边长时在右侧和下侧补零，重建后裁回输入尺寸。

## 参考实现与适配

- 多阶门控保留 MogaNet 的分通道多空洞尺度及门控聚合。MSI–SAR 版本在原 patch 网格上使用更小的卷积核，保留中心索引。上游 Apache-2.0。 [MogaNet 官方实现，ICLR 2024](https://github.com/Westlake-AI/MogaNet/tree/c83e328b513289fddd2921e17a9143b0f966c0a1)
- 通道混合参照 XCiT 的空间维归一化及通道注意力矩阵，用两路传感器特征替换自注意力的输入。上游 Apache-2.0。 [XCiT 论文，NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/a655fbe4b8d7439994aa37ddad80de56-Abstract.html) · [XCiT 官方实现](https://github.com/facebookresearch/xcit/tree/82f5291f412604970c39a912586e008ec009cdca)
- 子带卷积参照 WTConv 的局部路径和变换路径。小窗口版本使用项目已有的 Haar 正、逆变换，每块只做一级分解。上游 MIT。 [WTConv 论文，ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7137_ECCV_2024_paper.php) · [WTConv 官方实现](https://github.com/BGU-CS-VIL/WTConv/tree/4a84da2218924b3973de2235d641f2ecf969c346)

## 训练与产物

五种结构均采用三个主数据集和五个种子，共 75 次新训练。YRD、YRD2509NEW 的通道数为 10＋4，GRSS07 为 6＋1。沿用现有主实验 YAML 的数据路径、patch 11、200 epochs 和 `mghofnet-v1` 训练设置。从随机初始化开始，逐种子核对训练及测试掩码和归档 M2Heat P 一致。P 的归档指标作为同划分参考。

每个变体保存配置和数据快照，每个种子保存划分、最终权重、测试 OA／AA／Kappa 及混淆矩阵。所有种子的测试完成后，以最高测试 OA 的运行绘制全部标注像元的分类图。测试指标和分类图分别保存。每组操作由独占文件锁保护，继续调度时会跳过已有最终指标和权重的种子。

```bash
python scripts/train_eval_msi_sar_candidates.py \
  --job grss07:heat_gate yrd2509new:multiorder_cross \
  --batch-dir runs/msi_sar_candidates/example \
  --reference-root runs/m2heat_ablation/20261108_modules_116/private
```

在同一命令后加 `--check-splits-only` 可检查数据和划分。实际批次的 screen 日志、逐组运行状态、逐种子结果及汇总保存在各自的 `--batch-dir`。
