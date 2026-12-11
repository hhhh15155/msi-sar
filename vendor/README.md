# 第三方代码快照（vendor）

本目录保存**上游第三方仓库的只读代码快照**，用于审查与适配参照，不是项目当前方法，也不代表已成功复现。

## 现役快照列表（对应 7 个现役 2024–2026 基线）

| 目录 | 对应基线 | 来源与许可证说明 |
| --- | --- | --- |
| `DFI-Net-original/` | `baselines/dfinet/` | IEEE JSTARS 2024；含上游 `LICENSE` |
| `SoftFormer-original/` | `baselines/softformer/` | ISPRS JPRS 2024（`rl1024/SoftFormer`）；含上游 `LICENSE` |
| `NCGLF2-original/` | `baselines/ncglf2/` | Information Fusion 2024（`renqi1998/NCGLF2`，commit `b4dd6032037e77a29b3896746300958a0c6e97a3`）；**Apache-2.0**；`SOURCE.json` 记录各源码文件 SHA256（已排除上游二进制权重与图片） |
| `DCMNet-original/` | `baselines/dcmnet/` | IEEE TGRS 2025（`oucailab/DCMNet`）；未见明确代码许可证 |
| `S2ATNet-original/` | `baselines/s2atnet/` | IEEE GRSL 2025（`RSIP-NJUPT/S2ATNet`，commit `020d738807e67812c5deea4e819d327c08c7993d`）；未见明确代码许可证 |
| `MSFMamba-original/` | `baselines/msfmamba/` | IEEE TGRS 2025（`oucailab/MSFMamba`） |
| `THSGR-original/` | `baselines/thsgr/` | IEEE TGRS 2026（`jqyang22/THSGR`，commit `dd2a0ef7148c05a1261c38ab94845d9ff7b879a0`）；**Apache-2.0** |

## 归档与历史移除记录

- **2026-12-11 归档至 [`vendor/archive/`](archive/)**：`MGHOFNet-original/`、`MFT-original/`、`DFFNet-original/`、`GFSFN-original/`（对应 4 个暂不入主表的归档基线，原字节完整保留，见 [归档记录](../docs/archive/2026-12-11-archived-baselines.md)）。
- **2026-12-11 移除**：`M2Heat-original/`、`VulliReliability-original/`、`DCIFNet-original/`、`AFDINet-original/`（历史存于 Git 提交）。
- **2026-11-02 删除**：`HSLiNets-original/`。

## 规则

- 只复制代码、配置、说明与 LICENSE，**不复制数据集、权重、图片、PDF**；原始代码不做语义修改。
- 公开可读不等于有复用许可；每个仓库的许可证状态以对应说明为准。
- 新 vendor 快照必须在 `baselines/README.md` 与对应基线 README 中登记来源。
