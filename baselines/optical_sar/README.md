# 光学–SAR 论文的中心像元分类适配

共享包装接收 `[B,1,C,H,W]` 并输出中心像元的 `[B,类别数]` logits。YRD 和 YRD2509NEW 输入 MSI 10＋SAR 4，GRSS07 输入 MSI 6＋SAR 1。主实验使用 `11×11`，`picnet_msi` 接受 ≥9 的奇数尺寸，其余接受 ≥5 的奇数尺寸。

## 方法和改动

| 标识 | 适配保留的机制 | 对当前监督与窗口的调整 |
| --- | --- | --- |
| `vulli_reliability` | 双 CNN 和预测置信度描述（最大概率、分类间隔、归一化熵），MSI 质量统计及两路分类分数门控 | 用 MSI 和 SAR 的真实通道数，池化分类改用中心像元标签。极值比例在当前 patch 内按 2.5 倍标准差计算。训练沿用融合分数交叉熵。 |
| `dcifnet_msi` | FDEM 差异校正、TSAM 通道与空间交互，以及三级门控融合 | Paddle 转 PyTorch，MiT-B5 压缩为三级小窗口编码。模态权重按样本各自分流。多尺度预测读中心点。 |
| `mmovseg_def` | DEF 残差融合，局部双模态和光学全局语义分别计算类别相似度，再联合读出 | 封闭集机制对照。从头训练光学语义和双模态局部编码器，用可学习类嵌入代替文本编码。原版 CMU 依赖外部配准语料、冻结 DINO 教师和对比蒸馏。 |
| `afdinet_msi` | ConvNeXt 风格的 MSI 编码、四方向选择性扫描的 SAR 编码、可学习 QMF 分解和高低频异构融合 | 三个紧凑尺度，缩小轴向卷积核与状态宽度。状态递推用纯 PyTorch 的前缀扫描，训练环境使用现有依赖。多尺度分支读出中心。 |
| `picnet_msi` | 3D/2D 双路编码，池化频带拆分与非对称交互，双模态原型查询及三头加权分类 | 三层谱核均为 3、步长 2，6/10 个波段均保留有效输出。谱压缩和还原在构造时注册，共享原型沿样本维展开。训练沿用融合分数交叉熵。 |

五项统一使用 `mghofnet-v1`、FP32、200 epochs、训练 batch 128、测试 batch 1024、五种子和从头训练。Vulli 原版额外使用光学退化增广和辅助分类损失，PICNet 原版另有模态一致性损失。这里的结果对应共享数据与训练流程下的适配模型。

## 论文和代码来源

| 论文 | 作者提交与许可 |
| --- | --- |
| [Vulli 等，Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/15/2484) | [0bd7c7a](https://github.com/srinivasvulli/Reliability-Aware-SAR-Optical-Fusion/tree/0bd7c7ab8048fcc7d470d254a72a095102218a55)，MIT。[许可证和 notebook 模型代码摘录](../../vendor/VulliReliability-original) |
| [DCIFNet，TGRS 2025](https://ieeexplore.ieee.org/document/11164558/) | [69265ea](https://github.com/XD-MG/DCIFNet/tree/69265ea436afcf8c80069dc9c79e8ab14f5f11e0)，保存的两个核心文件含 Apache-2.0 声明。[原始实现](../../vendor/DCIFNet-original) |
| [MM-OVSeg，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wei_MM-OVSeg_Multimodal_Optical-SAR_Fusion_for_Open-Vocabulary_Segmentation_in_Remote_Sensing_CVPR_2026_paper.pdf#page=4) | [b373e15](https://github.com/Jimmyxichen/MM-OVSeg/tree/b373e1539c769daf1d69246bbd0bd0473a13b5cd)，未见仓库级许可。项目代码按论文 DEF 方程实现。 |
| [AFDINet，JAG 2026](https://www.sciencedirect.com/science/article/pii/S1569843226003225) | [4482283](https://github.com/XD-MG/AFDINet/tree/4482283113591abeb7fc3ec25c7e6aa3d05c43a0)，Apache-2.0。[核心快照和第三方声明](../../vendor/AFDINet-original) |
| [PICNet，TGRS 2025](https://arxiv.org/html/2505.04003v1) | [a73650d](https://github.com/oucailab/PICNet/tree/a73650dc4f74a4a14b2a6d15974889c6ec19a1fe)，未见仓库级许可。项目代码按论文的 FIM、PICM 方程实现。 |

## 运行和核查

复用 `configs/optical_sar_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml`。训练前逐像元对比同种子的已存 M2Heat 划分。`--reference-root` 接受 M2Heat P 归档或具备正式 M2Heat 划分的 `runs_fewshot`。`--batch-dir` 下每个数据集和模型都有独立目录，已完成的种子会读取保存结果。默认按最高测试 OA 生成全部标注位置的图。

```bash
python -s scripts/check_training_protocol.py
python scripts/check_optical_sar_adapters.py
python scripts/check_optical_sar_adapters.py --device cuda:0 --profile
python scripts/train_eval_msi_sar_candidates.py --job grss07:picnet_msi \
  --batch-dir runs/optical_sar_adaptations/example --reference-root runs_fewshot
python scripts/eval_optical_sar.py --run-dir runs/optical_sar_adaptations/example/grss07/picnet_msi
```

评估默认在保存的测试划分上写入 `eval_metrics.json`。`--mode labeled` 生成标注位置图，`--mode full` 为独立的全图入口。每个模型目录保存实际配置、数据快照、协议、运行环境、各种子的划分和最终 checkpoint，以及逐次与汇总 OA、AA、Kappa。

本地 CPU 合成检查覆盖 `10+4` 和 `6+1`，验证形状、前向／反向、参数注册、checkpoint 重载、单样本评估和 9／11 像元窗口。统一训练与出图的现有测试通过 14 项。正式精度以各服务器最终保存的五种子结果为准。
