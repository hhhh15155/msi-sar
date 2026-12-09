# MSI–SAR 残差融合与训练目标

沿用 M2Heat P 的独立热传导编码和全局平均分类头，训练使用 Softmax 前的 logits。令 MSI 特征为 $M$、SAR 特征为 $S$，双路平均特征为 $B=(M+S)/2$。共享热传导分支复用 P＋共享的路径，输出投影到同一宽度的残差 $R$。逐样本门控根据 $B$ 和残差的全 patch 通道均值计算权重。门控的输出层零初始化，每个可学习门控初始权重为 0.5。

| 方案 | 结构或训练目标 | 对照 |
| --- | --- | --- |
| `shared_fixed` | $B+0.5R$ | 固定残差权重 |
| `shared_global` | $B+gR$，整个数据集共享一个学习权重 | `shared_fixed` |
| `shared_patch` | $B+gR$，每个 patch 学习一个权重 | `shared_global` |
| `shared_group` | 每个 patch 学习八个通道组的共享残差权重 | `shared_patch` |
| `shared_gain` | 在 `shared_patch` 上用训练样本的真类概率增益监督门控 | `shared_patch` |
| `shared_guard` | 在 `shared_patch` 上惩罚融合后的真类概率下滑 | `shared_patch` |
| `shared_orthogonal` | 逐样本移除 $R$ 沿 $B$ 的投影，再应用逐样本门控。该投影同时改变残差方向及能量 | `shared_patch` |
| `sar_patch` | $B+(g-0.5)S$。MSI 系数固定为 0.5，SAR 可增可减 | P 与既有 `heat_gate` |
| `sar_gain` | 在 `sar_patch` 上用 SAR 系数 0 和 1 之间的真类概率增益监督门控 | `sar_patch` |
| `private_focal` | P 加 Focal Loss，$\gamma=2$，无类别权重 | P · [Focal Loss，ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf) |
| `private_hard_pair` | P 加真类与最高分错误类的余弦间隔。间隔设为 0.2，权重设为 0.2，类别方向由分类头权重给出 | P 与 `private_focal` |

门控组统一使用融合特征的交叉熵加 0.25 倍的 $B$ 路径交叉熵。每组的融合特征及对照端点共同通过同一个分类头，使用共享批归一化统计。`shared_gain` 的两个端点为 $B$ 和 $B+R$。`sar_gain` 的两个端点为 $0.5M$ 和 $0.5M+S$。记 $\Delta$ 为启用残差端点相对关闭端点的真类概率差，对 $\Delta$ 停止梯度，并以 $|\Delta|$ 加权门控的二元交叉熵。`shared_guard` 增加 $0.5\max(0,p_B(y)-p_F(y))$，基础路径的概率在这一项停止梯度。训练信号全部取自当前配准 patch 和训练标签。推理仅计算已训练门控选出的融合路径。

## 执行与记录

11 个方案各跑 YRD、YRD2509NEW、GRSS07 和 5 个既定种子，共 33 组、165 次训练。沿用三份 M2Heat 主实验配置的划分、增强、patch 11、200 epochs、FP32、AdamW 和余弦衰减。每次从随机初始化开始，和已有归档逐种子核对训练及测试掩码。P、P＋共享和 `heat_gate` 引用各自的历史记录。门控组额外训练了基础路径，门控损失的效果优先用表中的匹配对照检验。

使用 [候选模型入口](../../scripts/train_eval_msi_sar_candidates.py) 的 `--job DATASET:VARIANT`、`--batch-dir` 和 `--reference-root` 参数。`--check-splits-only` 验证数据和划分。有效配置记录目标函数和系数。各组保存所有种子的最终 checkpoint、测试 OA、AA、Kappa、混淆矩阵与汇总结果，再按最高测试 OA 的种子生成标注分类图。

## 组合验证：`shared_global_intra_contrast`（2026-12-09）

在 `shared_global`（$F=B+gR$，$g=\sigma(\theta)$，主损失 $\mathrm{CE}(F)+0.25\,\mathrm{CE}(B)$）的训练目标上叠加 `private_intra_contrast` 的模态内监督对比损失（32 维无偏置线性投影、温度 0.2、权重 0.1，作用于专属分支 $M,S$ 的全局均值特征），推理阶段结构与 `shared_global` 完全一致。三组主实验与 5 个既定种子沿用同一协议与归档划分校验，110 负责 `grss07`，116（GPU 1）负责 `yrd2509new` 与 `yrd`。

## 完整架构损失对照：`full_intra_contrast` 与 `full_anchor_intra_contrast`（2026-12-09）

完整保留三支路扩散编码、2D-FFT 跨频融合与双路径加权融合（`M2Heat Full` 结构），测试两项仅训练期生效的损失改进（推理结构与完整模型一致）：

- `full_intra_contrast`：使用 Softmax 前 logits 计算主交叉熵 $\mathrm{CE}(F)$，并在融合前专属分支 $M, S$ 上叠加模态内监督对比损失（32 维投影、温度 0.2、权重 0.1）。
- `full_anchor_intra_contrast`：在 `full_intra_contrast` 上进一步对融合前对称均值 $B=(M+S)/2$ 叠加共享分类头与 BN 统计的保底辅助交叉熵（权重 0.25）。

三组主实验与 5 个既定种子沿用同一协议与归档划分校验，110 负责 `grss07`，116（GPU 1）负责 `yrd2509new` 与 `yrd`。
