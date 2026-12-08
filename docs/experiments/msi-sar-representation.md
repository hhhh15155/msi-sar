# MSI–SAR 共同特征、条件残差与对比学习

前一批 `shared_gain` 在已完成的 YRD2509NEW 和 GRSS07 上改善了匹配的 `shared_patch`，各提升 0.21 和 0.17 个百分点。下一批沿用 M2Heat P 的双路热传导特征和分类头，检验共同与专属成分、SAR 条件残差和跨模态类别约束。所有方案以 $B=(M+S)/2$ 为分类特征的起点，其中 $M$ 和 $S$ 分别是 MSI 和 SAR 特征。

## 文献依据

2026-12-08 定向检索 2025—2026 年的多模态遥感分类与配准 MSI–SAR 表征学习，优先核对正式发表论文、作者代码和许可证。

| 论文 | 原任务与可借鉴机制 |
| --- | --- |
| DCU-Net，IEEE TGRS 2025 | HSI–LiDAR 地物分类。原方法用跨模态注意力和分模态卷积建模共同、专属信息。这里把这个问题缩成两个小投影和通道相关约束。作者仓库含模型与模块代码，核验的提交未见明确许可证。 [论文](https://ieeexplore.ieee.org/document/11143554/) · [作者模型](https://github.com/wanglei1588/Comon_Unique/blob/41800c5931ac2f8b7ec03f8db07f02f7c7ecc9c2/model.py) |
| Galileo，ICML 2025 | 接受 MSI、SAR 等遥感观测，用可见部分预测被掩盖的局部或全局特征。这里借用局部预测目标，以 MSI 预测同位置的 SAR 特征，再检验差值的分类作用。作者代码采用 MIT 许可证。 [论文](https://proceedings.mlr.press/v267/tseng25a.html) · [作者损失实现](https://github.com/nasaharvest/galileo/blob/0f0b5b95ac81acef4b74cf4686dc877202f4541b/src/loss.py) |
| CLCNet，IEEE TGRS 2026 | HSI–LiDAR 地物分类。原方法在对比预训练中处理假负例并逐步加入困难负例。这里用中心标签和同一训练批构造同类正对、异类负对。作者仓库含模型与预训练代码，核验的提交未见明确许可证。 [论文](https://ieeexplore.ieee.org/document/11550195/) · [作者预训练入口](https://github.com/chaoreee/CLCNet/blob/bc13c5f906af4928961b6740efce51a21423de76/CLCNet/CLCpretrain.py) |
| MACL，Image and Vision Computing 2025 | HSI–LiDAR 地物分类。原方法为两种模态构造不同的对比视图并用独立投影头，支持把对比约束放在特征投影上。作者仓库含投影与融合源码，核验的提交未见明确许可证。 [论文](https://www.sciencedirect.com/science/article/pii/S0262885625002574) · [作者模型](https://github.com/zlyrs1/MACL/blob/b2b435322564b5802341ceaf514a80f2faaeaec7/model.py) |

MoSAiC 的预印本研究配对光学–SAR 场景级多标签对比学习。其作者代码状态待核实，本轮方案的依据为上表的已发表工作。 [预印本](https://arxiv.org/abs/2507.08683)

## 方案与对照

| 匹配对照 | 改动及检验问题 |
| --- | --- |
| `shared_private_ce` / `shared_private_corr` | 两路各投影为 16 通道共同特征和 16 通道专属特征。将共同特征平均后与两路专属特征拼接，投影为加到 $B$ 的残差。第二组增加通道相关损失，要求两路共同成分的相关矩阵接近单位阵，并压低各模态共同与专属成分的线性相关。 |
| `sar_predict_ce` / `sar_predict_aux` | 用 MSI 特征的局部卷积预测对应位置的 SAR 特征，归一化后的 SAR 实测特征减去预测特征，再投影并加到 $B$。第二组增加余弦预测损失，SAR 目标停止梯度。两组结构一致，可检验显式预测监督是否改善这条残差。 |
| `private_intra_contrast` / `private_cross_contrast` | 保留 P 的推理结构，把两路全局均值投影到 32 维。第一组在模态内部做监督对比，第二组在 MSI 和 SAR 间双向对比。两组都排除同一个 patch 的对角项，使用相同的同类、异类样本索引；没有正对的锚点跳过。 |

所有变体保留分类交叉熵。共同通道的损失由对角项、非对角项和两种模态共同与专属通道的相关平方均值组成。预测损失为逐位置的余弦距离。辅助损失权重统一为 0.1，对比温度为 0.2。两个融合组的残差投影零初始化，起始分类等于 P。每个匹配组从相同种子初始化。代码独立实现，分类使用当前项目的两路配准 patch，辅助信号来自训练样本和训练标签。

## 运行记录

沿用三组主实验、5 个种子 `202201–202205`、patch 11、200 epochs 和 `mghofnet-v1`，共六个方案、18 组、90 次训练。使用 [候选模型入口](../../scripts/train_eval_msi_sar_candidates.py) 读取共享配置并核对归档掩码。测试使用最后一个 epoch 的 checkpoint。五个种子均完成后按项目规则生成标注图。

110 负责 GRSS07，116 负责 YRD2509NEW 和 YRD。同一服务器的本批任务在其残差融合批次退出后开始。队列保存独立的代码提交、任务清单和 `screen.log`，与前一批分别记录测试指标。
