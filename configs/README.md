# 配置目录索引

遵循 [AGENTS.md 第 0 节](../AGENTS.md#0-仓库结构化治理原则所有-agent-必须遵守)：本目录一级目录**严格只保留现役主实验配置**，历史网格与非现役基线全部归档在 `archive/` 子目录。

## 数据集配置（`configs/datasets/`）

- 现役仅 3 份：`yrd.yaml`、`yrd2509new.yaml`、`grss07.yaml`（唯一共享配置源，所有模型必须复用）。
- 历史归档：`configs/datasets/archive/`（`yrd2509_landuse.yaml`、`yrd2509_landuse_9c.yaml`）。

## 现役主实验配置（严格 8 模型 × 3 数据集 = 24 份）

| 模型 | 3 份主实验 YAML | 状态 |
| --- | --- | --- |
| **HDNRNet**（主模型） | `hdnrnet_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 本地合成与 `ls_spatial` 逐位等价验证通过；见 [实验说明](../docs/experiments/hdnrnet.md) |
| **DFI-Net**（JSTARS 2024） | `dfinet_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 已完成 110 统一主实验 |
| **SoftFormer**（ISPRS JPRS 2024） | `softformer_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 已完成 110 统一主实验 |
| **NCGLF2**（Information Fusion 2024） | `ncglf2_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 本地合成与上游等价验证通过、待授权正式训练 |
| **DCMNet**（TGRS 2025） | `dcmnet_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 已完成 110 统一主实验 |
| **S²ATNet**（GRSL 2025） | `s2atnet_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 已完成 110 统一主实验 |
| **MSFMamba**（TGRS 2025） | `msfmamba_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 已完成 110 统一主实验 |
| **THSGR**（TGRS 2026） | `thsgr_{yrd_fs50,yrd2509new_fs50,grss07_custom}.yaml` | 已完成 110 统一主实验 |

## 归档配置（`configs/archive/`）

- `configs/archive/{mghofnet,mft,dffnet,gfsfn}_*.yaml`（31 份）：4 个暂不入主表的归档基线配置；
- `configs/archive/fewshot_grid/`（57 份）：`dfinet`、`softformer`、`msfmamba` 的历史多 shot（`fs5..fs200`）样本量对照网格。

## 统一协议摘要（`mghofnet-v1`）

YRD 每类 50（400）、YRD2509NEW 每类 50（450）、GRSS07 custom `[674,1481,752,45,30]`（2982）；5 seeds `202201–202205`、patch `11`、`200 epochs`、train `128`／test `1024`、FP32、AdamW（lr `0.001`、wd `0.01`）+ CosineAnnealingLR（至 `1e-6`）、`pad_mode: constant`、统一同步增强、最终 checkpoint 测试、`eval.run_index: best`、`infer.save_full_map: false`。运行 `python -s scripts/check_training_protocol.py` 只读核查。
