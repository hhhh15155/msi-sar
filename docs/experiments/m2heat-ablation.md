# M2Heat 核心模块消融

## P 的热传导残差补偿对照（2026-11-30）

`--suite private_heat_compensation` 调度 `private_hco_local_conv` 和 `private_hco_residual_conv`。改动位于双专属 HCLayer 各自最后一个 HCO 的逆 DCT 之后、原 LayerNorm 与门控之前。设进入 DCT 的空间特征为 `X`、原逆变换结果为 `L`，前者用 `L + DWConv(X)`，后者用 `L + DWConv(X−L)`。新增 `3×3` 深度卷积无偏置、零初始化、共 1,152 个权重。双路平均与原全局平均池化分类头继续用于两组。

两组均使用三套原配置、200 epochs、训练 batch 128、测试 batch 1024 及种子 `202201–202205`，共 30 次新训练。原 P 复用 `20261108_modules_116/private`。主队列完成后用 `scripts/summarize_m2heat_ablations.py --batch-dir <新批次目录> --private-reference <旧批次目录>/private` 生成 `paired_heat_compensation.json`，逐个种子核对划分，并比较两组各自相对 P 及补偿组相对等参数对照的 OA、AA、Kappa、逐类准确率和归一化混淆矩阵。

## P 的差分融合对照（2026-11-30）

`--suite private_difference` 仅调度 `private_difference_fusion`。取两路专属 HCLayer 的 64 通道特征 `M` 和 `S`。原分类头的首个 `1×1` 投影处理 `(M+S)/2`，新增无偏置的 `1×1` 投影处理 `(M-S)/2`。两项相加进入原 BN、激活、全局平均池化和分类层。差分投影的 2,048 个权重初始化为零，原参数和随机数状态与同种子的 P 一致。

沿用三套主实验 YAML、种子 `202201–202205` 和统一训练协议，共 15 次新训练。`scripts/summarize_m2heat_ablations.py --batch-dir <新批次目录> --private-reference <旧批次目录>/private` 读取已有指标和数据划分，核对逐种子划分后生成 `paired_private.json`。报告提供 OA、AA、Kappa 配对差值、各类别平均准确率和按真实类归一化的平均混淆矩阵。原 P 复用 `20261108_modules_116/private`。

## P 的中心池化对照（2026-11-30）

`--suite private_pooling` 只训练 `private_center_pool`。在 P 的原分类头中，把全局平均池化替换为中心 `3×3` 均值与全局均值各占一半。双 Stem、双专属 HCLayer、模态平均融合及分类头其他层沿用 P，参数量相同。使用三份原主实验配置和种子 `202201–202205`，共 15 次训练，与 `20261108_modules_116/private` 中已完成的 P 按种子配对。

队列结束后可用 `scripts/compare_m2heat_pooling.py --batch-dir <新批次目录> --private-dir <旧批次目录>/private/yrd` 生成 `yrd_window_groups.json`。脚本核对两组保存的划分，在测试像素中筛选 `11×11` 完整标注的窗口，分别报告 `11×11` 同类、中心 `3×3` 同类但外围含其他类、中心 `3×3` 含多类的样本数、准确率和配对差值。已有最优种子的标注预测图可直接读取，其余种子使用各自的最后 epoch checkpoint 仅推理测试划分。

## 2026-11-09 专属路径的 Stem × HCLayer 对照

使用 `--suite private_parts`。两因素为双 Stem 和双专属 HCLayer。`private_neither` 两者都关闭，`private_stem_only` 仅用双 Stem 的前 64 通道，`private_hclayer_only` 仅用双 HCLayer，两者都开启的 P 复用 116 批次 `20261108_modules_116/private`。四格都使用逐元素平均与原分类头。关闭 Stem 时，通过固定补零把 MSI 放在前 MSI 通道、SAR 放在随后的 SAR 通道，各扩展到 64 通道。这个对齐操作无可训练参数，且在平均前保留两模态的各个原始通道。

三个新组 × 三数据集 × 五个 seeds，共 45 次训练。比较同一 HCLayer 状态下开关 Stem 的差值，以及同一 Stem 状态下开关 HCLayer 的差值。记录 OA、AA、Kappa、逐类准确率和参数量。HCLayer 对比涵盖块内的热传导更新及 FFN。

## 2026-11-08 大模块组合

使用 `--suite modules` 运行新方案。Linear Base 直接展平原始 MSI/SAR patch 后接一个线性层。`private` 保留双 Stem 和两个专属 HCLayer，逐元素平均后使用原分类头。`private_shared` 加入原拼接、共享 HCLayer 和 1×1 投影，固定等权相加。`private_fusion` 使用 CFF 和原 `cof1`，从专属路径直接进入分类头。Full 使用原结果作为外部对照。

四组各运行三套现有主实验配置及五个 seeds，共 60 次训练。`train_eval_m2heat_ablation.py --config configs/m2heat_yrd_fs50.yaml --variant private --batch-dir <批次目录>` 可单独运行其中一组。队列状态记录物理 GPU UUID，汇总 CSV 记录参数量。116 使用物理 GPU 0 与现有 `gjc` 环境，进程通过 `LD_PRELOAD=/home/wwl/.conda/envs/gjc/lib/libstdc++.so.6` 使用该环境现有 C++ 库。

## 范围与实施

2026-11-06 用户确认：不新增、不重跑 Full；保留原模型、训练/评估入口与原配置；另加三个消融。随后授权先同步代码，再在 server110 GPU0 用 screen 部署任务。正式任务为 3 变体 × 3 数据集 × 5 seeds，共 45 次训练。

实际模型见 [vendor forward](../../vendor/M2Heat-original/m2heat.py)。Stem 各输出128通道，拆成两个64通道分支：前半进入各自专属 HCLayer，后半拼接为128通道进入共享 HCLayer。专属融合输出64通道，共享输出经原1×1投影降至64通道，原 `cof1`、`cof2` 加权相加后进入原分类头。

| 变体 | 操作 |
| --- | --- |
| `wo_specific_hco` | 绕过整个 MSI/SAR 专属 HCLayer（含其中残差FFN），保留拆分后的原Stem特征，CFF与共享分支保持 |
| `wo_shared_hco` | 绕过整个共享 HCLayer，原始拼接特征直接进入原 `proj` |
| `wo_cff` | 整个CFF调用替换为专属HCLayer输出逐元素平均；三个HCLayer全部保留 |

不修改HCO/FVE/分类头内部实现，不增加动态扩散、动态融合、损失或训练策略。初始化按原完整模型顺序完成，再移除被旁路模块及其专属FVE参数，保证保留权重初始化与原模型一致，也不把无梯度废弃参数交给优化器。Full继续使用原模型与已有结果。

实现见 [ablation.py](../../baselines/m2heat/ablation.py)、[独立训练编排](../../baselines/m2heat/ablation_experiment.py)，9份配置在 [消融配置目录](../../configs/m2heat_ablation/)。对照其他参数来自原三份M2Heat主实验配置；数据、增强、种子和优化均复用公共模块，详见[统一协议](README.md)。最终 checkpoint 名称沿用 `model_best.pth`，实际保存最后 epoch；五次测试全部完成后按最高测试OA选标注图，不启动全图。

## 执行顺序与验证

1. 本地检查三变体在10/4通道（8/9类）、6/1通道（5类）及patch11/13的前反向、保留权重初始化、恒等/平均旁路等价和checkpoint重载。
2. 合成小图跑独立训练入口，核对五seeds、划分、指标及重复调用不覆盖checkpoint。
3. 审计统一协议及原入口回归；110做三变体train128/eval1024的合成GPU峰值测量，不安装依赖。
4. 通过检查后提交到本地main、推送origin/main、110快进相同提交。保留现有MSFMamba vendor未跟踪状态。
5. screen启动独立队列，记录提交、PID、GPU、日志、输出和状态；只处理消融，失败不自动重试，不删除旧结果。

## 命令

从仓库根目录执行，`PY` 指110现有 `/home/fangyan/.conda/envs/gjc/bin/python`。

```bash
# 只预览9组配置，不训练
$PY scripts/run_m2heat_ablations.py --batch-dir runs/m2heat_ablation/BATCH

# 单组5 seeds（不与同一batch中的相同任务并行启动）
$PY scripts/train_eval_m2heat_ablation.py --config configs/m2heat_ablation/wo_specific_hco_yrd_fs50.yaml --batch-dir runs/m2heat_ablation/BATCH
# 替换为wo_shared_hco或wo_cff，以及yrd2509new_fs50/grss07_custom即可切换
# 单seed调试可以增加 --seed 202201

# 合成验证，不读取真实数据
$PY -m unittest discover -s tests -p test_m2heat_ablation.py
CUDA_VISIBLE_DEVICES=0 $PY scripts/check_m2heat_ablations.py --device cuda:0 --profile --output experiment_logs/m2heat_ablation_profile.json

# 整批执行，提交/显存保留量使用实际核验值；必须在screen后台启动
$PY scripts/run_m2heat_ablations.py --batch-dir runs/m2heat_ablation/BATCH --gpu 0 --max-parallel 1 --reserve-mib RESERVATION --expected-commit COMMIT --execute

# 读取已保存的测试指标，不重评估、不训练
$PY scripts/summarize_m2heat_ablations.py --batch-dir runs/m2heat_ablation/BATCH
```

每个新批次要求独立目录，不覆盖旧批次。每组输出 `<batch>/<variant>/<dataset>/`，每个seed独立 `seed_202201/` 等目录，含 `log.txt`、`split.npz`、配置/数据/协议快照、`checkpoints/`、`metrics.json`。组级 `metrics.json` 保存五次与OA/AA/Kappa均值和总体标准差（ddof=0）；批次级 `seed_metrics.csv` 保留各次OA/AA/Kappa和各类准确率，`summary.csv`/`summary.md` 汇总完整五次组。缺失/无效组明确列出。

原 Full 主实验结果路径：`runs_fewshot/fs50/m2heat/{yrd,yrd2509new}/run_001/`、`runs_fewshot/grss07_custom/m2heat/grss07/run_001/`，只读保留，不自动混入新消融均值。

具体验证证据、screen名、提交和批次路径见本轮[部署记录](../operations/2026-11-06-m2heat-ablation.md)。
