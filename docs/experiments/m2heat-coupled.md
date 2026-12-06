# MSI–SAR 耦合热传导实验

模型基于 M2Heat 的私有路径 P。两路 Stem、专属频率嵌入、热衰减、门控和前馈层来自 [M2Heat 原实现](../../vendor/M2Heat-original/m2heat.py)，来源提交和许可记录见 [模型说明](../../baselines/m2heat/README.md)。新实现使用配准 MSI–SAR patch 预测中心像元。

## 三阶段实现

1. 特征提取。取每路第一个 HCO 在空间 DCT 衰减前的特征 `X` 和逆 DCT 后的响应 `L`。按各路前 16 个潜通道的 `X−L` 均方根得到热残差能量，在 `3×3` 邻域计算两路能量的归一化相关。第三方的 DCT 实现通过 [热响应接口](../../baselines/m2heat/heat_compensation.py) 复用。
2. 特征交换。学习两个标量将相关性映射为 `[0, 0.5]` 内的交换率 `g`，初始偏置为 `−3`。在原输出门控前，只在各路前 16 个潜通道执行同位置的等量双向交换 `J = g(L_s−L_m)`。交换后的两路分别完成门控、前馈更新及第二个专属 HCO，随后平均。`g=0` 时该路径与 P 一致。
3. 分类。两层四邻接图的模态内边由该路扩散响应与残差能量构建，跨层边使用同位置的 `g`。两层的中心像元各分配 `0.5` 初始质量，做两轮模态内传播和跨层交换，合并成一个非负且和为 1 的空间权重。使用一个可学习的系数将加权汇总与原全局平均池化插值，再送入原分类头。输入标签只用于监督中心类和分类评估。

核心实现见 [模型代码](../../baselines/m2heat/coupled.py)。

## 固定队列

| 变体 | 交换依据 | 热传导内交换 | 分类读出 |
| --- | --- | --- | --- |
| `coupled_full` | 热残差能量 | 逐位置、等量双向 | 连通图复用逐位置交换率 |
| `coupled_local` | 热残差能量 | 逐位置、等量双向 | GAP |
| `coupled_global` | 热残差能量 | 整窗平均、等量双向 | GAP |
| `coupled_feature_gate` | 扩散前特征能量 | 逐位置、等量双向 | GAP |
| `coupled_add` | 热残差能量 | 逐位置、普通双向相加 | GAP |
| `coupled_geometric_readout` | 热残差能量 | 逐位置、等量双向 | 同范围的固定四邻接权重 |
| `coupled_mean_readout` | 热残差能量 | 逐位置、等量双向 | 连通图使用整窗平均交换率 |

七个变体在 YRD、YRD2509NEW、GRSS07 各跑五个既定种子，共 105 次新训练。`coupled_local` 与 `coupled_global`、`coupled_feature_gate`、`coupled_add` 的参数量相同。三个带可学习读出的变体参数量相同。P 与 M2Heat Full 使用已有结果。

每组复用 [统一协议](README.md) 与三个 [M2Heat 主实验配置](../../baselines/m2heat/README.md)，训练入口逐种子与存档 P 核对训练和测试像元。全量测试计算 OA、AA、Kappa；混类与同类窗口诊断仅统计中心 `3×3` 全标注的测试像元。额外保存窗口平移和异类 SAR 替换的分层诊断。异常、空子群与五种子完整性可从日志、状态和汇总核对。按测试 OA 选展示图沿用项目约定。

## 执行入口

```bash
python scripts/run_m2heat_ablations.py --suite coupled --batch-dir runs/m2heat_coupled/preview
python scripts/check_m2heat_redesign.py --suite coupled
CUDA_VISIBLE_DEVICES=1 python scripts/check_m2heat_redesign.py --suite coupled --device cuda:0 --profile
python scripts/train_eval_m2heat_redesign.py --config configs/m2heat_grss07_custom.yaml \
  --variant coupled_full --batch-dir runs/m2heat_coupled/single \
  --private-reference runs/m2heat_ablation/20261108_modules_116/private
```

正式批次通过 `screen` 运行 `run_m2heat_ablations.py --suite coupled --execute`。指定已核验的 `--expected-commit`、`--private-reference`、物理 `--gpu` 及实测显存对应的 `--reserve-mib`。若给同一队列分卡，可通过 `--dataset` 分派不相交的数据集清单，并为各卡指定独立批次目录。`queue_status.json` 记录任务、PID 和状态；批次结束生成 `summary.csv`、`seed_metrics.csv` 和 `summary.md`。
