# 芦苇 (`luwei`) 跨尺度生物量反演实验 (`exp/reed-inversion`)

面向 **无人机 0.5 m → Sentinel-2 MSI + Sentinel-1 SAR 10 m** 的黄河口芦苇（*Phragmites australis*）地上生物量（AGB）反演方案。
**分类隔离**：`main` 分支及现有分类主模型 `HDNRNet`（`models/`、`baselines/`、`configs/`、`scripts/`、`tests/`、`runs/`）保持完全冻结不动；仅使用已完成 `HDNRNet` 整景分类结果（第 6 类）作为芦苇掩膜。

## 一、定型方法（`CASSL`：中心锚定跨模态自监督反演模型）

- **总体框架**：分类先验引导的无人机–卫星跨尺度生物量反演框架（*Classification-Guided UAV–Satellite Cross-Scale Biomass Inversion Framework*）
  - 阶段一 · 卫星多源分类：**`HDNRNet`**（热扩散与跨模态邻域重装配网络，已有不改）
  - 阶段二 · 卫星跨尺度反演：**`CASSL`**（*Center-Anchored Cross-Modal Self-Supervised Model*，中心锚定跨模态自监督反演模型，6.9 万参）

核心流程：

1. **数据预处理（常规清洗）**：基于 0.1 m `chm.tif` 剔除 168 个无人机航带边界观测不完整的残缺像元（`obs_frac >= 0.98`），保留 **`N = 1,017`** 个干净 10 m 标准方格均值真值（`y_mass`，均值 `509.2 ± 151.6 g/m²`）；输入统一为 `21 通道 × 5×5` 像元块（S2 10 波段 + S1 4 通道 + 7 核心物理指数）。
2. **内置预训练阶段（`CM-SSL`，12 轮）**：严格屏蔽无人机样区及外扩 50 m 范围，利用整景 `yrd2509new` 其余 **`600,551`** 个无标注湿地 `5×5` 块，执行全图跨模态掩码自监督预训练（光学重建 3×3 去斑 SAR、随机遮挡 2 个物理波段组、邻域修复中心像元）。
3. **双分支中心锚定网络微调**：
   - **`OCAB`**（光学中心锚定支路）：保留中心像元无损流 + 相对邻域对比残差（弃用 GAP）；
   - **`SMDB`**（雷达多尺度去斑支路）：融合多尺度统计去斑（中心 / 3×3 / 5×5）+ 局部卷积；
   - **`CMGF`**（跨模态门控融合模块）：按需融合双模态表征并回归 10 m 生物量。
4. **整景推理与掩膜制图**：纯卫星输入（零无人机依赖）推理全图 `1024×1024`，套用 `HDNRNet` 第 6 类芦苇掩膜输出 10 m 生物量及 25 模型分歧度不确定性 GeoTIFF（EPSG:32650）。

## 二、目录结构

| 文件 | 作用 |
| --- | --- |
| `prepare_dataset.py` | 航带完整度清洗、21 通道构造、`Spatial Block CV` 与 `Cross-Strip CV` 划分 |
| `run_ml_baselines.py` | 与 `D:\gaojianchun\biomass` 严格对齐的 4 个传统 ML 基线（`PLSR`、`SVR`、`RF`、`GPR`） |
| `train_cassl.py` | `CASSL`（含 `CM-SSL` 60 万块预训练 + 5 种子微调 + 全图数组输出）与标准 `2D-CNN` 基线定义 |
| `eval_supplement.py` | 补齐 `2D-CNN` 与 `CASSL (w/o SSL)` 的 5 种子逐样本 OOF 与指标 |
| `plot_paper_figures.py` | 统一 Style 3 学术规范绘制 `Fig1`–`Fig7` 全套发表级论文图（PNG/PDF/SVG） |
| `export_maps.py` | 结合 `HDNRNet` 芦苇掩膜导出 UTM 50N GeoTIFF 与成图预览 PNG |

## 三、对齐基线与核心结果（严格 30 m 缓冲空间分块 CV，干净 `N = 1,017`）

传统 ML 严格对齐 `biomass` 论文主表（`Table 4.4`：`PLSR`、`SVR`、`RF`、`GPR`，相同 21 维输入与 `nRMSE = RMSE / mean(y)` 口径）；深度学习对比基线仅保留标准 **`2D-CNN`**（5 种子 `[202201..202205]` 集成）：

| 类别 | 模型 | `Spatial Block CV` (`R²` / RMSE / MAE / nRMSE / `r`) | `Cross-Strip CV` (`R²` / RMSE / nRMSE) |
| --- | --- | :---: | :---: |
| 传统 ML（对齐 `biomass`） | `SVR` | `0.5434` / `102.46` / `79.71` / `0.201` / `0.7385` | `0.4996` / `107.26` / `0.211` |
| 传统 ML（对齐 `biomass`） | `PLSR` | `0.6145` / `94.14` / `73.53` / `0.185` / `0.7892` | `0.5685` / `99.60` / `0.196` |
| 传统 ML（对齐 `biomass`） | `GPR` | `0.6146` / `94.14` / `71.37` / `0.185` / `0.7844` | `0.5200` / `105.06` / `0.206` |
| 传统 ML（对齐 `biomass`） | `RF` | `0.6228` / `93.13` / `74.03` / `0.183` / `0.7931` | `0.5436` / `102.44` / `0.201` |
| 深度学习基线 | `2D-CNN` | `0.6376` / `91.28` / `72.30` / `0.179` / `0.8029` | `0.5616` / `100.40` / `0.197` |
| **本文方法** | **`CASSL`** | **`0.6971` / `83.45` / `67.24` / `0.164` / `0.8360`** | **`0.6317` / `92.02` / `0.181`** |

- **自监督预训练消融**：`CASSL (w/o SSL)` 为 `Spatial Block CV R² = 0.6303 / RMSE = 92.19`、`Cross-Strip CV R² = 0.5691 / RMSE = 99.54`；引入 `CM-SSL` 全图预训练后分别净提升 **`+0.0668 R²`** 与 **`+0.0626 R²`**。
- **跨尺度桥接必要性对照（37 同期地面样方直连卫星 10 m，`LOOCV`）**：`PLSR R² = -0.1586 / RMSE = 308.10`、`SVR -0.0509 / 293.43`、`GPR -0.1846 / 311.54`、`RF +0.0593 / 277.62`；经无人机 0.5 m → 10 m 桥接后 `CASSL` 达到 **`R² = 0.6971 / RMSE = 83.45`**（较最优直连 `RF` 提升 **`+0.6378 R²`**）。
- **整景芦苇制图统计**（`HDNRNet == 6`，`208,795` 像元 ≈ `20.88 km²`）：**0.0% 负值**，均值 `500.4 g/m²`，中位数 `562.5 g/m²`，5%–95% 区间 `139.3 ~ 644.9 g/m²`，总干重生物量 **`10.45 kt`**，模型不确定性中位数 `37.2 g/m²`。
- **全套发表级论文图（统一 Style 3，300 DPI PNG + 矢量 PDF/SVG）**：由 `plot_paper_figures.py` 生成至 `tmp/reed_inversion_exp/figures/`（`Fig1`–`Fig7`）。

## 四、运行顺序

```bash
# 1. 构建干净 10 m 数据包（需本地 chm.tif）
python -s experiments/reed_inversion/prepare_dataset.py

# 2. 运行与 biomass 对齐的 4 项传统 ML 基线 (PLSR, SVR, RF, GPR)
python -s experiments/reed_inversion/run_ml_baselines.py

# 3. 全图 60 万块 CM-SSL 预训练 + CASSL 5 种子微调与全图推理 (GPU)
CUDA_VISIBLE_DEVICES=0 python -u -s experiments/reed_inversion/train_cassl.py

# 4. 套用 HDNRNet 芦苇掩膜导出 EPSG:32650 GeoTIFF 与成图 PNG
python -s experiments/reed_inversion/export_maps.py
```
