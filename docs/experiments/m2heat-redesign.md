# M2Heat 小窗口改造实验

候选使用原 P 或 Full 的配置和初始化。实验中的新算子是面向 MSI–SAR 的轻量实现，论文用于说明机制。参数、最终检查点和逐种子的测试结果都保存在独立实验目录。

## 队列

18 个方向共 53 个变体，其中包含同预算对照。每个变体跑 YRD、YRD2509NEW、GRSS07 的现有主配置及五个种子。159 个队列任务包含 750 次训练与 45 次冻结 P 的评估。P 与 Full 的历史主实验作为已有参考。Full 共享路径的拼接投影对照复用已有 `wo_shared_hco`。

| 方向 | 队列变体 | 实现 |
| --- | --- | --- |
| 同像元读出 | `anchor_center`、`anchor_duplicate`、`anchor_fixed`、`anchor_mean`、`anchor_max`、`anchor_graph` | 原分类分数加零初始化的目标位置残差。对照覆盖单窗、等计算量双居中、错读几何中心、真实偏移双窗均值与逐像元最大 CE。最后一组与 MSI 引导图组合 |
| 图传播 | `graph_sar_uniform`、`graph_sar_self`、`graph_sar_msi`、`graph_msi_uniform`、`graph_msi_sar` | 保留 HCO 的投影和门控，指定分支用两步四邻接传播。使用原图相邻像元计算权重尺度，只采样训练目标及其邻域。参照 [THSGR](https://doi.org/10.1109/TGRS.2026.3686762) |
| 单级小波 | `haar_low_private`、`haar_private`、`haar_low_full`、`haar_full` | 对低频取均值，细节组另投影三种方向子带。奇数尺寸在末端补齐，重建后裁回原尺寸。参照 [WHFNet](https://doi.org/10.1109/TGRS.2026.3662689) |
| 双向校正 | `mafi_msi_to_sar`、`mafi_sar_to_msi`、`mafi_both` | 按通道和空间顺序校正专属特征，然后平均。参照 [EG-CMFNet](https://ieeexplore.ieee.org/document/11481201/) |
| 分模态原型 | `prototype_joint`、`prototype_modal` | 冻结已有 P，每个种子只从训练集估计总体与类内方差及类别均值，再比较联合与分模态距离。参照 [PGPL](https://doi.org/10.1109/TIP.2026.3709522) 和 [PICNet](https://ieeexplore.ieee.org/document/11002550/) |
| 同址联合信息 | `interaction_add`、`interaction_same`、`interaction_shifted` | 两路减空间均值，投影为八通道，等参数相加或相乘。打乱组循环移动 SAR 交互项两个位置。保留原平均支路。参照 [MIIB](https://doi.org/10.1109/TPAMI.2026.3751756) |
| 频带卷积 | `fdconv_msi_static`、`fdconv_msi`、`fdconv_sar_static`、`fdconv_sar` | 一个 3×3 核由三块傅里叶频带重建。静态与样本条件组具有相同参数，分别替换两侧 Stem 第二个卷积。参照 [FDConv](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Frequency_Dynamic_Convolution_for_Dense_Image_Prediction_CVPR_2025_paper.html) |
| 方向共享 | `rotation_msi` | 四个旋转方向共享 MSI 第二个卷积的权重。参照 [RoSENet](https://ieeexplore.ieee.org/document/10967546/) |
| 分组光谱 | `spectral_global`、`spectral_shuffled`、`spectral_group` | 对照全通道加权、随机组和谱段分组。YRD 采用已核实的光学顺序，GRSS07 的分组只由训练光谱的相关性形成。参照 [GAS²-FL](https://ieeexplore.ieee.org/document/11428268/) |
| 方向细节 | `gradient_sar`、`direction_sar` | 原值与四个同宽空间描述进入 SAR Stem，比较普通梯度和轴向加对角方向差分。参照 [ACFFN](https://ieeexplore.ieee.org/document/11482211/) |
| 波段条件化 | `sensor_band_index`、`sensor_metadata` | 同一个增益预测器处理波段编号或传感器信息。YRD 使用 Sentinel-2 名义中心波长和采样分辨率，GRSS07 不推断未核实的波段顺序。方案仍按数据集分别训练。参照 [SMARTIES](https://openaccess.thecvf.com/content/ICCV2025/html/Sumbul_SMARTIES_Spectrum-Aware_Multi-Sensor_Auto-Encoder_for_Remote_Sensing_Images_ICCV_2025_paper.html) 和 [RAMEN](https://openaccess.thecvf.com/content/CVPR2026/papers/Houdre_RAMEN_Resolution-Adjustable_Multimodal_Encoder_for_Earth_Observation_CVPR_2026_paper.pdf) |
| Full 共享分支 | `shared_fcm`、`shared_fcm_ffm` | 共享路径改为空间与通道校正，可选双向 token 交互，并接回原投影。参照 [CFFormer](https://ieeexplore.ieee.org/document/10786275/) |
| 两频带融合 | `frequency_spatial`、`frequency_fixed`、`frequency_soft` | 投影结构一致，比较空间对照、固定频界和可微频界。参照 [FDMF-Net](https://ieeexplore.ieee.org/document/11206533/) |
| Full 幅相校正 | `pad_amp`、`pad_phase`、`pad_both` | 先空间融合，再做单独或联合的空间傅里叶幅相调制。参照 [PAD](https://doi.org/10.1109/TGRS.2025.3621902) |
| 掩码融合 | `masked_none`、`masked_dropout`、`masked_views` | 使用同一个融合网络，比较无掩码、特征 dropout、空间及通道 token 掩码。掩码只用于训练。参照 [MSAF](https://doi.org/10.1109/TIP.2025.3648926) |
| 相关性融合 | `fusion_concat`、`fusion_cafm` | 比较等宽拼接投影与双路相关性残差后投影。参照 [RSCNet](https://ieeexplore.ieee.org/document/11483234/) |
| 配准探针 | `alignment_ncc` | 冻结 P。在公共有效区域根据局部结构的 NCC 选择五种候选位置，用原位置、估计校正和已知位移校正检查可控错位。参照 [MIFNet](https://doi.org/10.1109/TIP.2025.3574937) |
| 模态干预 | `intervention_same`、`intervention_complementary`、`intervention_missing`、`intervention_confidence` | 比较同区域、互补区域遮挡、缺模态、跨类别 SAR 交换的置信度正则。干净测试集与扰动诊断分别保存。参照 [Intervention-Stable Fusion](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Multi-Modal_Image_Fusion_via_Intervention-Stable_Feature_Learning_CVPR_2026_paper.html) 和 [ACR](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_Adaptive_Confidence_Regularization_for_Multimodal_Failure_Detection_CVPR_2026_paper.pdf) |

## 协议

复用原三个 M2Heat YAML、共享归一化和原几何增强。正式训练使用 patch 11、200 epochs、AdamW、余弦调度、128 个标注目标每步及 1024 个测试 patch 每批。双窗组每步处理 256 个窗口，两窗几何增强一致、同步变换目标坐标。其余监督差异由各组的输入干预或置信度正则显式记录。所有正式测试均用单居中窗。冻结原型与配准组使用匹配种子的原 P checkpoint，保存其 SHA256。本批启动前按像元核对每个种子的划分和原 P 一致。

每组每数据集保留五个独立的 `seed_*` 子目录，含 `config.yaml`、`dataset_config.yaml`、`training_protocol.json`、`split.npz`、日志、checkpoint 和 `metrics.json`。边界、窗口偏移、旋转、配准和干预的附加指标保存在 `diagnostics.json`。冻结比较和子群诊断不改写旧结果。五个种子完成后按测试 OA 选择展示图，测试指标仍来自各自的测试划分。

条件化 Stem 的波长和分辨率是传感器名义参数，输入仍是当前数据集的已配准网格。 [Copernicus Sentinel-2](https://sentiwiki.copernicus.eu/web/s2-mission) · [USGS Landsat 波段](https://www.usgs.gov/faqs/what-are-band-designations-landsat-satellites)

## 命令

查看任务清单。

```bash
python scripts/run_m2heat_ablations.py --suite redesign --batch-dir runs/m2heat_redesign/preview
```

在同一环境检查张量、梯度、checkpoint 和显存。

```bash
python scripts/check_m2heat_redesign.py
CUDA_VISIBLE_DEVICES=1 python scripts/check_m2heat_redesign.py --device cuda:0 --profile
```

运行一个变体时用对应数据集配置。

```bash
python scripts/train_eval_m2heat_redesign.py --config configs/m2heat_yrd_fs50.yaml \
  --variant anchor_mean --batch-dir runs/m2heat_redesign/anchor_check \
  --private-reference runs/m2heat_ablation/20261108_modules_116/private
```

队列用 `screen` 启动现有的 `run_m2heat_ablations.py`，使用 `--suite redesign --execute`，指定实际 GPU、当前提交和原 P 结果目录。日志和状态文件位于 `--batch-dir`。汇总命令也可在队列运行中调用。

```bash
python scripts/summarize_m2heat_ablations.py --batch-dir <batch_dir>
```
