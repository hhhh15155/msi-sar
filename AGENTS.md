# MSI–SAR 项目协作说明

本文件适用于本项目根目录及其子目录。与当前用户明确指令冲突时，以用户指令为准；子目录存在更具体的 `AGENTS.md` 时，同时遵守其适用范围内的约定。

**新增 baseline 的必读入口（适用于所有 agent，包括子 agent）**：遇到“引入／增加／集成／适配 baseline、将 HSI–LiDAR 方法迁入 MSI–SAR、对齐新模型配置”等实现任务，必须先读取并执行项目 skill [msi-sar-baseline-adaptation](.agents/skills/msi-sar-baseline-adaptation/SKILL.md) 和 [模型适配规则](docs/models/baseline-adaptation.md)。即使运行环境不支持 skill 自动发现，也必须按上述相对路径读取，不得只复制 vendor 源码后宣称集成完成。仅文献／源码审查仍遵守只读边界，不因本规则自动实施或训练。

## 0. 仓库结构化治理原则（所有 Agent 必须遵守）

为防止代码、配置、脚本与临时产物再次堆积变乱，所有 agent 在本仓库工作时必须具备**强结构化与最小作用域意识**：

1. **现役核心范围锚定（Active Scope Lock）**
   - **自研主模型（仅 1 个）**：`HDNRNet`（`models/hdnrnet.py`、`models/hdnrnet_runner.py`）
   - **现役对比基线（7 个，全 2024–2026）**：`dfinet`、`softformer`、`ncglf2`、`dcmnet`、`s2atnet`、`msfmamba`、`thsgr`
   - **目标数据集（仅 3 个）**：`yrd`（MSI 10 + SAR 4，8 类）、`yrd2509new`（MSI 10 + SAR 4，9 类）、`grss07`（MSI 6 + SAR 1，5 类）
   - 未经用户明确指令，不得把范围外的候选模型、历史变体或非主实验网格塞回现役一级目录。
2. **一级目录纯粹性（Strict Active Layout）**
   - `models/`：只保留自研主模型核心代码与编排入口；
   - `baselines/` 与 `vendor/` 一级目录：严格只保留现役对比基线，且二者保持一一对应；
   - `configs/` 一级目录：严格只保留 `现役模型 × 3 目标数据集` 的主实验 YAML（当前 8 × 3 = 24 份）；`configs/datasets/` 一级目录只保留 3 份目标数据集 YAML；
   - `scripts/` 一级目录：严格只保留现役模型的 `{train_eval,eval,infer}_<model>.py` 与核心审计／数据校验／队列工具；
   - `tests/` 一级目录：严格只保留现役模型与公共协议回归测试；
   - 仓库根目录：只留 `README.md`、`AGENTS.md`、`requirements*.txt` 等顶层必要文件，禁止散落临时脚本、日志、说明或调试输出。
3. **三态生命周期管理（Active / Archive / Remove）**
   - **主模型消融优先开关化**：验证模块或对照变体时，优先在主模型内通过配置开关（如 `HDNRNet` 的 `fusion_mode`）实现，**禁止每试一个想法就新建并行模型文件、脚本和配置目录**；
   - **暂不入主表但有参考价值 → 统一归档**：旧基线、历史 few-shot 网格、一次性建库／分析脚本与历史测试统一迁入各对应 `archive/` 子目录（`baselines/archive/`、`configs/archive/`、`configs/datasets/archive/`、`scripts/archive/`、`vendor/archive/`、`tests/archive/`），并在 `docs/archive/` 登记清单，绝不与现役文件混放；
   - **确认废弃 → 联动彻底清理**：删除模型或变体前必须先全仓扫描依赖（跨基线 import、runner、配置、入口脚本、vendor、测试与索引文档），联动清理干净，不留悬空引用或孤儿文件；
   - **数据与结果红线**：任何代码清理或归档操作都**不得擅自删除 `data/` 原始数据／标注，或本地／远端 `runs/`、`runs_fewshot/` 实验结果**；临时排查产物仅放 `tmp/` 且用完即清。
4. **改动收尾闭环（Mandatory Post-Change Hygiene）**
   - 每次增、删、归档模型、配置或脚本后，必须同步更新 `AGENTS.md` 与对应 `README.md` 索引，并运行 `python -s scripts/check_training_protocol.py` 及核心 `pytest` 回归测试，确保仓库始终保持干净、对称、可直接交接。

## 1. 本地与远端位置

| 项目 | 位置／说明 |
| --- | --- |
| 本地工作目录 | `D:\gaojianchun\msi-sar`（Windows，PowerShell） |
| server110 | 内网 `ssh server110`（口述 `sever110`），Tailscale `ssh server110-tailscale`；用户 `fangyan`；目录 `/ssd/gaojianchun/msi-sar` |
| server116 | 内网 `ssh server116`，Tailscale `ssh server116-tailscale`；用户 `wwl`；目录 `/data/gjc/msi-sar` |
| server110 Python | `/home/fangyan/.conda/envs/gjc/bin/python`；RTX 3090，物理 GPU 0 |
| server116 Python | `/home/wwl/.conda/envs/gjc/bin/python`；两张 V100，后续优先核实物理 GPU 1 的资源 |
| Git origin | `https://github.com/hhhh15155/msi-sar.git` |
| 双服务器当前说明 | `docs/operations/2026-10-17-dual-server-setup.md` |

SSH 地址、端口和密钥由本机 `~/.ssh/config` 管理。不要将私钥、口令或访问令牌写入项目文件、日志或提交；不要从仓库复制 SSH 凭据。

执行远端命令时显式进入项目目录，例如：

```powershell
ssh server110 'cd /ssd/gaojianchun/msi-sar && pwd && git status --short && git rev-parse HEAD'
```

server116 对应 `ssh server116 'cd /data/gjc/msi-sar && pwd && git status --short && git rev-parse HEAD'`。不要把 `ssd/...` 或 `data/...` 当成上述绝对路径。SSH 连通验证不等于当前聊天已切换为远端工作区；每次操作都要明确执行所在机器和路径。

内网不可达或本机通过 Tailscale 连接时，改用 `ssh server110-tailscale` 或 `ssh server116-tailscale`。每台服务器的两个别名登录同一台主机。server116 的 Tailscale 别名在反向转发端口 `7897` 被占用时仍可继续登录。

## 2. 两端版本与同步

- 用户于 2026-10-17 明确指定：本次版本统一以 Windows 本地工作目录为准，包含其未提交的模型、配置和脚本改动。
- 此后的默认流程为：本地开发并提交 → 推送 GitHub `origin/main` → server110、server116 快进更新到相同提交。两台服务器都是运行副本；除非用户改变约定，不在服务器独立维护另一套源码。远端直连 GitHub 不稳定时可通过 SSH 传递已推送提交的 Git bundle，仍须核对三端 HEAD。
- 本地和远端仍是独立工作副本，不能只凭约定假设已经同步。远端如产生有效源码修改，先备份、比较并回收到本地，再走统一提交流程；不要静默丢弃。
- 开始任务先检查当前所在目录、分支、HEAD 和 `git status --short`。涉及同步时，分别检查两端；已有用户改动必须保留。
- 2026-10-17 的建档快照：本地分支 `main`，HEAD `1402a141ae68d61685e6a9738d99cba3e5333cdc`，有多处已修改和未跟踪文件；远端分支 `main`，HEAD `37f9a70ccbee046e6bdbe48027ec79d6475a9765`，写入本文件前工作区干净。此信息只是历史记录，执行前必须重新核实。
- 建档时只在两端写入本文件，没有同步模型、配置、数据、结果或研究报告。
- 随后的版本统一任务已明确授权将本地源码更新到 GitHub 和服务器；具体同步记录见 `docs/operations/2026-10-17-version-unification.md`。历史建档快照不代表当前状态。
- 不因用户说“连接服务器”就推断需要覆盖、拉取或同步代码。用户要求同步时，先确定方向、范围及差异，再执行；不要整目录盲目覆盖。
- 优先用 Git 管理源码、配置及说明；传输未提交文件时，应列出明确文件清单并核对目标状态。不要用删除式同步，不要覆盖目标端已有修改。
- 数据、权重、实验结果、缓存和环境目录不属于默认代码同步范围。不要擅自提交或迁移这些内容。YRD 修正时已将原 21 项结果由 110 直接复制到 116（约 1.14GB），未下载到 Windows。用户随后授权删除／覆盖110的7项异常YRD；已用116核验结果替换，其他14项保持不变。110当前21项为116已发布结果的镜像，不再是旧YRD历史副本；旧21项归档仅保留在116 `runs/archive/main_first_pass_20261017_before_yrd_pc/`。各结果仍保留原执行环境，镜像记录见110结果根目录 `mirror_record.json`。
- 用户于 2026-10-17 单独授权将当前三数据集的 6 个 `.mat` 文件传到 server116；已核对本地／110／116 SHA256。清单见 `docs/operations/2026-10-17-dual-server-data-manifest.json`。这不等于授权同步其他私人数据、旧实验结果或环境。
- 不自动执行 `git reset --hard`、`git clean`、强制推送或丢弃改动。不要停止不属于本任务的进程。

## 3. 任务与模型约束

- 任务是空间配准 MSI–SAR 地物分类：两路对应邻域 patch 输入，输出中心像素类别。
- patch 大小应可配置；具体模型需要奇数大小等限制时，应在配置或入口明确校验，不要固定为 `11×11`。
- 目标输入配置包括 MSI 6 通道＋SAR 1 通道、MSI 10 通道＋SAR 4 通道。按数据配置确定实际通道顺序、类别数和预处理，不要依靠猜测。
- 部分 SAR 通道为极化观测的派生特征，不能默认它们是独立物理观测。不要将 LiDAR 高度假设直接移植成 SAR 物理解释。
- 标注有限，但不要求 episodic few-shot 框架。现有 few-shot 命名通常表示每类固定训练样本数，应以配置和实现为准。
- 分类性能优先，避免没有验证收益的重复模块堆叠；新增机制应有明确问题、对照和消融。
- 优先采用不依赖 Mamba／SSM 的模型；可用门控，暂不优先使用“中心像素作为 Query 查询跨模态邻域”的融合方式。已有 Mamba 基线不因此删除。
- **当前主模型（2026-12-11 定型）**：自研主模型为 **HDNRNet**（`models/hdnrnet.py`、`models/hdnrnet_runner.py`，配置 `configs/hdnrnet_*.yaml`，入口 `scripts/{train_eval,eval,infer}_hdnrnet.py`，文档 `docs/experiments/hdnrnet.md`），独立封装自已验证的 `ls_spatial` 双流热扩散 + 跨模态邻域重装配（CMNR）架构，内置 `fusion_mode: spatial / global / mean` 消融开关。此前探索期各类变体，以及 `FreKFuse`、`M2Heat` 与 5 项 `optical_sar` 适配已在本地清理（历史存于 Git 提交，未删除本地或远端 `runs/`、`runs_fewshot/` 实验结果）。当前现役对比基线为 **7 个 2024–2026 统一主基线**（DFI-Net、SoftFormer、NCGLF2、DCMNet、S²ATNet、MSFMamba、THSGR，其中 `NCGLF2` 为新引入的 Information Fusion 2024 基线，已完成本地合成检查、待授权正式训练）；暂不入主表的 4 个基线（MGHOFNet、MFT、DFFNet、GFSFN）已归档至各目录 `archive/` 子目录（详见 `docs/archive/2026-12-11-archived-baselines.md`）。改模型前先核实 `models/`、`baselines/` 与对应 README。

## 4. 代码布局与实验规范

- **已完成的实验一律不重跑。** 用户于2026-10-21明确要求：在110或116任一服务器已完成的实验，不因切换服务器、统一硬件／软件环境或补“同环境对照”而再次训练；后续队列只加入未完成任务。发现结果损坏、协议错误或需另设新实验时先说明具体问题，不能擅自重跑；只有用户后续明确指定重跑的具体实验才可例外。本规则适用于当前所有模型。
- **2026-10-23 删除记录**：按用户要求，旧 V0–V8 版本线（`models/main_classification.py`、`models/fuzzy_transformer.py`、`models/v6_ablation.py`、`models/{fdmf,msaf}_patch.py`、`baselines/fuzzy_transformer/`、`scripts/main_experiment.py` 及 V 线配置生成／发布脚本）、对应 `configs/{main_first_pass,paper_candidates,yrd_per_channel,v6_ablation}/`、tests 与结果文档，以及 server110／server116 上的全部 V 线实验结果均已删除，**不保留归档**；历史只存在于 Git 提交。当前仓库没有自研主模型。
- **2026-11-02 删除记录**：按用户要求删除 HSLiNets（第三方适配）全部内容与结果，**不保留归档**——`baselines/hslinets/`、`baselines/_hsi_adapters/hslinets_patch.py` 与 `_hslinets_vendor.py`、`configs/hslinets_*.yaml`、`scripts/{train_eval,eval,infer}_hslinets.py`、`vendor/HSLiNets-original/`、tests 中相关用例，以及 110/116 对应结果；统一主实验由 13 模型×3 数据集（39 项）减为 12×3（36 项）。记录见 `docs/operations/2026-11-02-hslinets-removal.md`。
- `baselines/`：各对比方法；`models/`：项目模型；`configs/`：模型及数据配置；`scripts/`：训练、评估、推理及实验调度入口；`tests/`：已有检查；`vendor/`：第三方代码快照。
- `data/`：本地数据；`runs_fewshot/`、`runs/`、`experiment_logs/`：结果和日志。按 `.gitignore` 管理，不提交大数据或权重。
- 2026-10-23 起，旧 V 线相关文件已删除；新适配基线的专门说明在各 `baselines/<model>/README.md`。先核实当前副本的提交，再读 `README.md`、配置和实际脚本调用链。
- 公平比较应固定数据划分、随机种子、训练样本数、patch 大小、预处理、训练预算、预训练条件及选模规则；记录任何有意差异。
- 不用测试集选择 epoch 或超参数，训练结束后评估最终 checkpoint。用户于 2026-10-23 明确指定出图例外：多次运行全部完成后，按各次**测试集 OA** 最高者生成分类图（`eval.run_index: best`）；这只选择展示运行，全部种子的测试指标及均值／标准差必须保留，不得把最高一次冒充平均结果。其他改变协议的情况先说明理由，且不能把旧结果与新协议结果直接排名。
- 用户同日进一步明确：测试、仅标注样本出图、全图推理分别处理。当前默认用测试最佳运行推理全部有标注位置（包括训练位置）并出图，未标注位置为背景；出图不重新计分。测试／重评估仅使用测试划分。全图耗时较长，默认关闭，只有用户明确需要时才运行，不因“出图”自动启动全图。
- 读取配置确认数据路径和通道；数据预处理只在训练集拟合还是使用无标签全图统计，要明确记录，不能混淆。
- 记录实际入口、配置快照、代码版本及未提交改动、种子、数据划分、环境、预训练权重来源、checkpoint 和指标输出位置。推断结论与实验结果分开写。
- 不承诺未经实验验证的性能提升；不将已有模块的简单组合直接认定为充分创新。

- **2026-10-31 统一训练流程**：用户指定全部 baseline 采用 MGHOFNet 的训练与数据处理流程。新增或调整训练/配置时必须执行[项目训练 skill](.agents/skills/msi-sar-training-protocol/SKILL.md)，复用公共模块；具体参数以[当前实验协议](docs/experiments/README.md)和 `baselines/protocol.py` 为准。历史结果保留原协议，不因本次统一而重跑；本次用户明确“先不跑”。

- **2026-11-01 本轮重跑例外**：用户明确要求把统一后的脚本放在110，用screen后台并发跑主实验，并直接覆盖原结果、删除旧的不一致入口。本轮范围为13模型×三组主实验×5seeds，GPU0，最多3并发；仅授权110对应39个 `run_001` 的替换，不扩展至其他shot、116结果或其他项目。该指令取代本轮“先不跑”及禁止重跑限制；以后任务仍不自动重跑。

## 5. 远端环境与执行边界

- 2026-10-17 的只读检查确认：SSH 可连接、项目目录存在，非交互 shell 能找到 `conda`、`/opt/anaconda3/bin/python` 和 `/usr/bin/nvidia-smi`。
- 以上不代表已确认 Python 依赖、CUDA 兼容性、可用 GPU 或训练环境。README 提到 `gjc` 环境，但本次未核实它是否存在及能否运行模型。
- 上述为早期历史检查。旧 V 线实验及其结果已按用户要求于 2026-10-23 删除；当前没有获授权的远端训练任务。新的训练授权须由用户明确给出。
- 116 当前有效运行时为 Python 3.11.13、PyTorch 2.6.0+cu124、NumPy 2.0.1；PyTorch 等部分依赖来自 `~/.local`。不要默认它是完全隔离的 Conda 环境，也不要擅自设置 `PYTHONNOUSERSITE=1`（实测将缺少 `typing_extensions`）。本轮未安装、升级或删除环境依赖。
- 训练入口以具体 `scripts/train_eval_<model>.py` 与对应 `configs/*.yaml` 为准；旧 `scripts/main_experiment.py` 调度器已随 V 线删除。GPU 选择通过 `CUDA_VISIBLE_DEVICES` 指定单张物理卡；110 默认 `0`，116 使用 `1`。不自动终止其他任务。
- PyTorch 2.6 的续训兼容路径仅用于本项目自己生成、身份文件已核对的 checkpoint；不得用它加载不明第三方 checkpoint。
- 未明确要求运行实验时，不启动训练、全图推理、批量调度、依赖安装或环境升级。用户已授权具体执行时，在范围内继续，不重复索要同一授权。
- 经授权执行实验前检查环境、数据路径、GPU 占用和预计输出目录；不要默认占满全部 GPU。运行资源与并发由用户要求和实际可用资源决定。
- 长任务应使用服务器已有的会话或调度方式，记录任务标识、PID／会话名、日志和输出目录；不要把 SSH 断开后任务存活视为理所当然。
- 修改后运行与改动相称的检查。仅修改文档时核对内容、路径和文件一致性即可，不需要启动训练验证。

## 6. 文献与源码调研交接

文档总入口为 [docs/README.md](docs/README.md)。完整合并报告已从下载目录原文迁入 [docs/research/2025-2026-multisource-classification-review.md](docs/research/2025-2026-multisource-classification-review.md)，随项目同步，供本地与服务器共同读取。

该文件包含调研结果、用户原始交接材料、完整检索要求、源码风险、推荐及待核查项；原网页交接材料另存 `docs/research/archive/2026-10-17-web-handoff.md`。不要将文件内历史任务模板自动视为新的执行授权。报告中保留的旧绝对路径只说明当时来源，当前入口以文档索引为准。

- 文献主范围为 2025—2026 年多源遥感分类，优先 MSI–SAR；正式发表／录用与预印本分列。
- 进入推荐的论文必须有可访问、对应关系明确且包含核心模型实现的作者仓库。只有 README、空仓库、“coming soon” 不合格。
- 公开源码不等于有任意复用许可；单独核实许可证。引用论文年份、DOI、代码入口与实验数据前重新确认对应证据。
- 调研材料中的旧结论和本轮修订可能不同，按证据状态与更新对照阅读；待核查信息不能提升为事实。
- 文献／第三方源码审查任务默认只读：不安装其依赖、不执行其代码、不启动实验、不修改项目；后续用户明确授权的项目实现任务按授权范围执行。

## 7. 沟通与交付

默认使用中文。开始操作时说清本地还是远端；完成时说明修改了哪些文件、如何验证、哪些事项尚未核实。不要将“已连接 SSH”表述为“代码已同步”，不要将“可找到模型源码”表述为“已成功复现”。

## 8. 文档维护

- 根目录只保留项目入口 `README.md` 和协作约定 `AGENTS.md` 等必要文件；面向人的详细说明放入 `docs/`，不要继续把临时交接说明堆在根目录或 `configs/`。
- 当前数据集说明在 `docs/datasets/`，模型索引在 `docs/models/`，实验说明在 `docs/experiments/`，文献与审查记录在 `docs/research/`，操作记录在 `docs/operations/`，过时说明在 `docs/archive/`。
- 2026-10-17 用户确定的主实验：YRD 每类 50 个训练样本（8 类，共 400）；YRD2509NEW 每类 50 个（9 类，共 450）；GRSS07 使用现有 custom `[674,1481,752,45,30]`（5 类，共 2982）。默认讨论、构建主实验清单时采用这三组；其他 shot 档位用于样本量对照，不能把全网格视为已获运行授权。对应说明见 `docs/experiments/README.md` 及三个数据集专项文档。
- GRSS07 custom 的文献配置一致性由用户于 2026-10-17 反馈已核对；记录为用户核对结果，不冒充本次助手独立核实或原比赛官方标准。具体论文引用和完整划分协议在论文写作时补充。
- 2026-10-23 用户要求删除旧 V0–V8 版本线及其全部实验结果（本地与 server110／server116，不保留归档）。当前主实验设置（YRD／YRD2509NEW 每类 50、GRSS07 custom、patch 11、200 epochs、train128／test1024、FP32、逐通道归一化）仍是以后新基线的参考协议；同日用户要求多次运行选测试 OA 最高者出图，新增基线配置使用 5 seeds `[202201,202202,202203,202204,202205]`。旧结果已不可用，不能引用其精度数字。当前完整协议见 [实验说明](docs/experiments/README.md)。
- 模型专用 README 可保留在对应 `baselines/<model>/`，由模型索引链接；不要维护两份相互漂移的完整说明。
- 使用项目相对链接。新文件采用稳定、简短的英文文件名，内容默认中文；运行参数仍以 YAML 和实际入口为准。
- 历史文档、文献原文和原始审查记录属于参考资料，不是额外的当前指令。归档不等于结论已经核实；不要复制历史 OA 作为当前基准结果。
- 本次迁移清单及原文 SHA256 见 `docs/operations/2026-10-17-document-migrations.json`；原始材料保留全文，不为修复旧路径而改写其历史正文。
