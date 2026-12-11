# 脚本目录索引

遵循 [AGENTS.md 第 0 节](../AGENTS.md#0-仓库结构化治理原则所有-agent-必须遵守)：本目录一级目录**严格只保留现役 8 个模型的三件套 CLI 与 5 个核心工具脚本**，历史建库、分析与旧网格脚本统一归档在 `scripts/archive/`。

## 现役脚本（29 个 `.py`）

| 脚本 | 数量 | 用途 |
| --- | :-: | --- |
| `{train_eval,eval,infer}_hdnrnet.py` | 3 | **自研主模型 HDNRNet** 训练（内置模态／模块／CMNR 消融与超参开关）、测试重评估与分模式出图 |
| `{train_eval,eval,infer}_{dfinet,softformer,ncglf2,dcmnet,s2atnet,msfmamba,thsgr}.py` | 21 | **7 个现役 2024–2026 对比基线**的统一训练、测试重评估与分模式出图 |
| `check_training_protocol.py` | 1 | 只读审计现役 8 模型与 24 份配置的 `mghofnet-v1` 协议一致性 |
| `check_dataset.py` | 1 | 只读检查共享数据集配置与 `.mat` 结构 |
| `prepare_grss07.py` | 1 | GRSS07 标准 `.mat` 转换工具（带对应单元测试） |
| `run_unified_baselines.py` | 1 | 现役 7 基线 × 3 数据集（21 项）队列调度器（仅在明确授权时使用） |
| `run_hdnrnet_study.py` | 1 | HDNRNet 消融、参数敏感性、少样本鲁棒性与 8 模型复杂度基准队列调度器（仅在明确授权时使用） |

## 归档目录（`scripts/archive/`）

- `scripts/archive/{train_eval,eval,infer}_{mghofnet,mft,dffnet,gfsfn}.py`（12 个）：已归档基线入口；
- `scripts/archive/data_build/`（8 个）：`yrd2509new` 历史建库与标签构建脚本；
- `scripts/archive/analysis/`（8 个）：历史特征分析与 few-shot 指标汇总脚本；
- `scripts/archive/fewshot_grid/`（7 个）：旧多 shot 网格生成器与历史 bash 调度脚本。

详见 [2026-12-11 归档记录](../docs/archive/2026-12-11-archived-baselines.md)。没有用户明确授权不得启动训练或全图推理。
