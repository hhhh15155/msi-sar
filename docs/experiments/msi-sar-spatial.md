# MSI–SAR 空间编码与交互候选

这批实验沿用共配准 MSI／SAR 邻域与中心像元标签。三条路线分别检验空间位置对融合权重的影响、少量共享令牌能否传递跨模态信息，以及大核卷积能否替代热传导编码。近期光学–SAR 地表覆盖研究也关注空间错位、斑点和两路细节保留，为第一条路线提供任务背景。 [GFS-Net，2026](https://www.sciencedirect.com/science/article/pii/S1569843226004656) · [CRFNet，2026](https://www.tandfonline.com/doi/full/10.1080/27669645.2026.2731529)

## 三条路线和匹配对照

| 运行标识 | 特征提取 | 交互与读出 |
| --- | --- | --- |
| `ls_spatial` | M2Heat P 两路 Stem 与热传导编码 | 将两路特征交给 7×7 上下文卷积，为每个位置和通道组预测两路各 3×3 的邻域权重。在 18 项上联合归一化，排除超出 patch 的位置。融合后接 P 分类头。 |
| `ls_global` | 与 `ls_spatial` 一致 | 在 patch 内对权重预测取均值，再在各位置按有效邻域归一化。保留图块级的权重自适应，检验位置相关权重的贡献。 |
| `latent_exchange` | 独立卷积 Stem 与共注册的可学习位置编码 | 两轮交互各从两路局部特征汇聚 4 个令牌，合并后再写回各路。最终读取 MSI、SAR 的中心令牌及共享上下文。 |
| `latent_late` | 与 `latent_exchange` 一致 | 4 个令牌各自在本模态汇聚并写回，到分类头再联合。参数张量与 `latent_exchange` 一致。 |
| `large_kernel` | 保留 P 的两路 Stem，用两个 7×7 大核多分支块完整替换每路的热传导编码 | 并行的深度卷积采用 7×7、5×5 及两组有不同空洞率的 3×3 卷积。保留 P 的同位置平均和分类头，便于比较整段编码替换。 |

两路特征及新模块均从随机初始化端到端训练。动态邻域融合控制组与主方案的参数量相同，共享令牌也与晚融合对照保持同参数。大核路线使用训练分支直接评估，此轮记录结构和分类指标。

## 论文与代码来源

- **LSNet，CVPR 2025** 给出大核感知生成小核动态聚合权重的机制。这里按论文描述独立实现两路邻域的联合归一化。作者仓库提供模型源码，核验的提交中未见许可证文件。 [会议论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_LSNet_See_Large_Focus_Small_CVPR_2025_paper.pdf) · [作者源码](https://github.com/jameslahm/lsnet/tree/cbe737c92b7c43ecf02d08545a07f03f1010177c)
- **MBT，NeurIPS 2021** 提供共享瓶颈令牌的思想。这里用低开销的双向读写适配成两路空间 patch。上游 Apache-2.0。 [会议论文](https://proceedings.neurips.cc/paper/2021/hash/76ba9f564ebbc35b1014ac498fafadd0-Abstract.html) · [Scenic 作者实现](https://github.com/google-research/scenic/tree/77d19427a71d9fb8318b656d9710d4dfd7af0ba7/scenic/projects/mbt) · [许可证](https://github.com/google-research/scenic/blob/77d19427a71d9fb8318b656d9710d4dfd7af0ba7/LICENSE)
- **UniRepLKNet，CVPR 2024** 的大小核和空洞卷积分支可替换空间编码。这里采用适合小窗口的 7×7 分支和全分辨率特征图。上游 Apache-2.0。 [会议论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Ding_UniRepLKNet_A_Universal_Perception_Large-Kernel_ConvNet_for_Audio_Video_Point_CVPR_2024_paper.pdf) · [作者实现](https://github.com/AILab-CVC/UniRepLKNet/tree/b5677d8fb0e7b8af61eac39c1bf02727f5afc1d5) · [许可证](https://github.com/AILab-CVC/UniRepLKNet/blob/b5677d8fb0e7b8af61eac39c1bf02727f5afc1d5/LICENSE)

## 运行协议

三个主数据集各用五个种子、patch 11、200 epochs 和统一的 `mghofnet-v1` 协议。五个结构共 75 次训练。server110 用本机 M2Heat 主实验档案逐种子验证训练、测试掩码，按档案记录的种子顺序定位划分。每个种子保存最终权重、测试指标和划分，五次运行结束后按既有规则选择标注像元分类图。

```bash
python scripts/train_eval_msi_sar_candidates.py \
  --job grss07:ls_spatial grss07:latent_exchange grss07:large_kernel \
  --batch-dir runs/msi_sar_spatial/example \
  --reference-root runs_fewshot
```

使用 `--check-splits-only` 可以先验证对应档案。正式批次的后台日志、逐组状态和结果均保存在各自的 `--batch-dir`。
