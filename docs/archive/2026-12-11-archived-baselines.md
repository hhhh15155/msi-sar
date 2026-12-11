# 2026-12-11 暂不入主表的对比基线归档记录

按用户于 2026-12-11 的决定，将暂不放入当前论文主表的 4 个基线从现役目录移入各对应 `archive/` 子目录保存（**非删除**，且**未触碰本地或远端 `runs/`、`runs_fewshot/` 历史实验结果**），以保持现役目录仅聚焦自研主模型 `HDNRNet` 与 7 个 2024–2026 现役对比基线（`DFI-Net`、`SoftFormer`、`NCGLF2`、`DCMNet`、`S²ATNet`、`MSFMamba`、`THSGR`）。

## 归档清单与 110 统一协议历史成绩（5-seed OA%，`ddof=0`）

| 方法 | 期刊/出处 | 暂归档原因 | YRD | YRD2509NEW | GRSS07 |
| --- | --- | --- | :---: | :---: | :---: |
| `mghofnet` | IEEE GRSL（作者前期 HSI–LiDAR 方法） | 按用户要求暂归档，不入当前主表 | 91.98 ± 0.53 | 95.00 ± 0.60 | 94.12 ± 0.41 |
| `mft` | IEEE TGRS 2023 | 2023 年份偏早，主表聚焦 2024–2026 | 89.41 ± 0.55 | 92.48 ± 1.28 | 87.29 ± 0.53 |
| `dffnet` | IEEE GRSL 2025 | YRD2509NEW 跨种子方差偏大（±4.01） | 90.48 ± 0.46 | 91.83 ± 4.01 | 86.93 ± 1.20 |
| `gfsfn` | IEEE JSTARS 2025 | YRD2509NEW 跨种子方差偏大（±4.92） | 90.14 ± 0.77 | 90.90 ± 4.92 | 94.79 ± 0.32 |

> 注：统一训练流程名称 `mghofnet-v1` 及 `baselines/{protocol,data,training,prediction}.py` 公共模块保持不变，不因 `mghofnet` 模型本体归档而改名或破坏历史实验记录兼容。

## 归档存放位置

- 模型包装：`baselines/archive/{mghofnet,mft,dffnet,gfsfn}/`
- 适配层：`baselines/_hsi_adapters/archive/{mft,dffnet,gfsfn}_patch.py`
- 配置文件：`configs/archive/{mghofnet,mft,dffnet,gfsfn}_*.yaml`（31 份）、`configs/archive/fewshot_grid/`（现役 3 旧基线的 57 份非主实验多 shot 网格 YAML）、`configs/datasets/archive/`（2 份历史土地利用数据 YAML）
- 入口与辅助脚本：`scripts/archive/{train_eval,eval,infer}_{mghofnet,mft,dffnet,gfsfn}.py`（12 份）、`scripts/archive/data_build/`（8 份历史建库脚本）、`scripts/archive/analysis/`（8 份一次性分析脚本）、`scripts/archive/fewshot_grid/`（7 份旧网格生成与 bash 脚本）
- 第三方快照：`vendor/archive/{MGHOFNet,MFT,DFFNet,GFSFN}-original/`
- 历史测试：`tests/archive/{test_gfsfn,test_experiment_grid,test_grss07_configs}.py`

如需重新启用任一归档基线或历史网格，将对应文件移回原一级目录并在索引与测试名单中重新登记即可。
