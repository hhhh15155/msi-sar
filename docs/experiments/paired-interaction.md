# MSI–SAR 配对交互模型

每个样本包含同一个中心的 MSI 与 SAR patch，输出中心像元的地物类别。MSI 提供光谱判别信息，SAR 后向散射与局部纹理提供与散射体形态和含水状态有关的观测。两者的局部对应关系提供一种可检验的联合判别线索，尤其适用于单路模型对同一类别对都缺乏区分度的样本。

## 特征提取、融合与分类

1. 两路独立残差 CNN 分别提取空间特征。各自利用中心位置特征和全窗口均值给出分类 logits，再把窗口内空间特征以同一套自适应池化规则划分为 3×3 个区域描述。独立分数相加得到 $a=z_M+z_S$。编码器和独立分类头拟合完成后冻结，包括批归一化统计量。
2. 同一位置的区域描述经过低秩投影后逐元素相乘。中心区域与九个区域的均值分别进入同一线性分类头。令 $F$ 为这一路交互分数，$M_0,S_0$ 为当前种子、全训练集的逐区域特征均值。融合校正定义为

   $$
   \Delta(M,S)=F(M,S)-F(M,S_0)-F(M_0,S)+F(M_0,S_0)=F(M-M_0,S-S_0).
   $$

   四项差分消除形如 $f(M)+g(S)+b$ 的分数项。固定任一模态时，对另一模态的训练经验边缘分布取均值，$\Delta$ 为零。该结论针对当前编码、双线性模型及参考分布下的分数分解。编码器仍需保留真正有判别力的交互特征。
3. 最终分类分数为 $a+\Delta$。每个种子在外层训练集内做两折分层交叉拟合，每折教师以另外一折的标签和 patch 训练，并给当前折中心产生独立 MSI/SAR 分数。令 $h$ 为折外加性分数最高的非真类，$m=a_y^{\rm OOF}-a_h^{\rm OOF}$。对联合头使用

   $$
   \mathcal L = \mathrm{CE}(a+\Delta,y)
     +0.5\,\underset{i}{\mathrm{mean}}\Big[
       \sigma(-m_i)\,\operatorname{softplus}(-m_i-\Delta_{i,y_i}+\Delta_{i,h_i})
     \Big].
   $$

   折外间隔只用于构造额外的类别对监督，测试时仅计算固定的两路分数和校正。折外中心标签没有用于对应教师拟合，邻域仍可能与训练 patch 重叠。当前随机像元协议估计的是同一研究区内的分类能力。

## 对照与诊断

| 变体 | 分类分数与训练 |
| --- | --- |
| `msi_only`、`sar_only` | 共用编码器中的各自独立分数 |
| `additive` | 两个独立分数之和 |
| `bilinear` | 加性分数与未经中心化的同秩交互，交叉熵 |
| `centered` | 训练参考中心化交互，交叉熵 |
| `in_sample` | 中心化交互与类别对监督，使用全训练模型的拟合分数 |
| `crossfit` | 中心化交互与同一类别对监督，使用折外分数 |

四个联合头共用冻结的两路特征、初始化、参数量、训练样本、增强和更新步数。记录每个种子的 OA、AA、Kappa、每类精度、相对加性预测的纠错／新增错误，以及两路均错时的恢复数。额外的同类 SAR 交换诊断只在外层测试时选取，每类最多 64 对，供体中心的切比雪夫距离至少为一个 patch 边长。交换时保持 MSI 不变，比较真实配对和跨位置配对的 OA 和真类间隔。该诊断检验模型对空间配对的敏感性，交换同时会改变 SAR 场景条件。

## 运行与复核

- 继承三份现有 M2Heat 主实验 YAML 的数据与训练预算。YRD、YRD2509NEW 每类 50，GRSS07 custom。均使用 patch 11、固定五个种子、FP32、逐通道整图无标签 min-max、同步增强和 `mghofnet-v1` 优化器。主实验逐种子与已保存的 M2Heat P 划分做数组级核对。
- 每种子拟合两个半训练集教师和一组全训练集独立编码器，各 200 epochs，再冻结编码器训练四个联合头 200 epochs。额外拟合只增加训练成本，推理使用一组编码器和一个联合头。各变体使用最终 checkpoint，出图按各自最高测试 OA 选择种子，仅绘制已标注像元。
- 根目录下的 `metrics.json` 提供五次运行的汇总与配对 OA 差值。每个种子保存有效训练运行目录及其 `split.npz`、`training_evidence.npz`、`model_final.pth`、`metrics.json` 和 `swap_pairs.npz`。有效配置、运行时代码与设备记录在数据集目录。已完成的种子会跳过，失败尝试保留。

```bash
python scripts/train_eval_paired_interaction.py --dataset yrd yrd2509new grss07 \
  --batch-dir runs/paired_interaction/<batch> \
  --private-reference runs/m2heat_ablation/20261108_modules_116/private
```

相关工作提供了将预测证据及其交互拆解的动机。这里用固定加性分数、训练边缘中心化的空间双线性项和训练折外类别对监督来具体检验 MSI–SAR 交互。 [DMIL，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Information-Theoretic_Decomposition_for_Multimodal_Interaction_Learning_CVPR_2026_paper.html) · [SynIB，NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/150893)
