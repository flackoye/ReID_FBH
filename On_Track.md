下面给你一套以“完成一篇结构完整、实验充分、代码可公开的论文”为目标的设计方案。核心原则是：

> 只解决“局部遮挡导致骑手/车体特征可靠性不一致”这一件事；不同时加入多模态、域适应、开放世界和轨迹建模。

---

# 一、整体思路

## 1.1 暂定题目

中文：

> 面向局部遮挡的双实体可靠性感知摩托车重识别方法

英文：

> Dual-Entity Reliability-Aware Matching for Occluded Motorcycle Re-Identification

方法名可以暂定为：

> DERM：Dual-Entity Reliability Matching

名字后续可以改，目前只用于组织代码和实验。

## 1.2 问题定义

摩托车 ReID 的目标并不是单一物体，而是由两个视觉实体组成：

- 骑手：头盔、服饰、背包等；
- 车体：颜色、车型、车轮、车身结构等。

MoRe也把一个摩托车身份定义为 motorbike 与 motorcyclist 的组合。[MoRe论文](https://openaccess.thecvf.com/content/WACV2021/html/Figueiredo_MoRe_A_Large-Scale_Motorcycle_Re-Identification_Dataset_WACV_2021_paper.html)

在真实监控中，两类实体经常具有不同的可见性：

```text
情况 A：骑手清晰，车体被护栏遮挡
情况 B：车体清晰，骑手被车辆遮挡
情况 C：骑手和车体均部分可见
情况 D：完整目标
```

已有全局—局部模型通常提取多个局部特征后直接拼接或等权计算相似度。当某一局部区域被遮挡时，污染特征仍会参与匹配。

论文只解决这个问题：

> 如何根据一张摩托车图像中骑手与车体区域的可靠程度，动态决定两类局部特征对最终匹配的贡献？

## 1.3 核心假设

论文需要验证三个假设：

- H1：摩托车 ReID 模型对骑手和车体特征的依赖程度不同。
- H2：遮挡其中一个实体会显著降低普通全局—局部模型的性能。
- H3：如果只利用 query 与 gallery 共同可靠的实体特征，可以降低局部遮挡带来的性能损失。

注意：先用诊断实验验证 H1、H2，再实现方法。不能先写模型，然后倒推问题。

## 1.4 整体框架

```text
输入摩托车图像
        ↓
DeiT/ViT Transformer Backbone
        ↓
Patch Tokens + CLS Token
        │
        ├── CLS Token ───────────→ 全局特征 fg
        │
        ├── 骑手实体聚合 ────────→ 骑手特征 fr
        │                         └→ 骑手可靠性 wr
        │
        └── 车体实体聚合 ────────→ 车体特征 fv
                                  └→ 车体可靠性 wv
        ↓
可靠性感知相似度
        ↓
跨摄像头检索排序
```

TransReID 可以作为代码底座。它已经提供 ViT/DeiT 强基线、JPM、SIE、ID loss 和 Triplet loss，而且官方代码公开。[TransReID论文](https://openaccess.thecvf.com/content/ICCV2021/html/He_TransReID_Transformer-Based_Object_Re-Identification_ICCV_2021_paper.html)；[官方代码](https://github.com/damo-cv/TransReID)

## 1.5 相似度设计

对于 query \(q\) 和 gallery 图像 \(g\)，分别得到：

- 全局特征 \(f_g\)；
- 骑手特征 \(f_r\)；
- 车体特征 \(f_v\)；
- 骑手可靠性 \(w_r\)；
- 车体可靠性 \(w_v\)。

最终相似度可以定义为：

\[
S(q,g)=S_g(q,g)
+\alpha\sqrt{w_r^q w_r^g}S_r(q,g)
+\beta\sqrt{w_v^q w_v^g}S_v(q,g)
\]

这样只有 query 与 gallery 中对应实体都可靠时，该实体才产生较大贡献。

例如：

```text
query 骑手可靠、gallery 骑手被遮挡
→ 骑手相似度权重较低

query 和 gallery 的车体都清晰
→ 车体相似度成为主要证据
```

这比简单拼接所有特征更符合问题定义。

---

# 二、创新点及可能使用的方法

必须承认：可见性感知并不是全新的概念。

VPM 已在局部行人 ReID 中通过自监督学习区域可见性，只比较两张图像共同可见的区域；PAT、PVPM 等也研究过行人局部发现和可见性匹配。[VPM论文](https://openaccess.thecvf.com/content_CVPR_2019/html/Sun_Perceive_Where_to_Focus_Learning_Visibility-Aware_Part-Level_Features_for_Partial_CVPR_2019_paper.html)；[PAT论文](https://openaccess.thecvf.com/content/CVPR2021/html/Li_Diverse_Part_Discovery_Occluded_Person_Re-Identification_With_Part-Aware_Transformer_CVPR_2021_paper.html)

所以不能把“可见性加权”本身声称为首创。你的创新应当落在摩托车复合结构上。

## 2.1 创新点一：骑手—车体双实体建模

现有行人遮挡方法通常基于人体部件或水平条带；你的方法针对的是两个性质不同的实体：

- 骑手属于非刚性人体，外观受姿态和服饰影响；
- 车体相对刚性，外观受视角和车型影响；
- 两者在遮挡时的可靠性变化不同。

### 最小可行版本

直接将 patch token 分成上、下两个区域：

```text
上部区域 → 骑手实体
下部区域 → 车体实体
```

区域内部使用平均池化或注意力池化。

优点：

- 实现简单；
- 容易调试；
- 实验解释清楚。

缺点：

- 裁剪和视角变化会导致上下边界不准确。

### 推荐版本

使用两个可学习的实体查询 token：

```text
Rider Query   → 从全部 patch 中聚合骑手相关信息
Vehicle Query → 从全部 patch 中聚合车体相关信息
```

可使用一次轻量 Cross-Attention：

\[
A_e=\operatorname{softmax}
\left(\frac{q_eK^\top}{\sqrt d}\right)
\]

\[
f_e=A_eV
\]

其中 \(e\in\{rider,vehicle\}\)。

为了防止两个查询学到相同区域，可以增加：

- 空间软先验：骑手 query 初期偏向上部，车体 query 偏向下部；
- 注意力差异损失：鼓励两张注意力图有所区别；
- 不要求像素级分割标注。

## 2.2 创新点二：实体级可靠性预测

为骑手和车体分别预测可靠性：

\[
w_e=\sigma(\operatorname{MLP}(f_e))
\]

可靠性头只需要两层 MLP：

```python
Linear(dim, dim // 4)
ReLU
Linear(dim // 4, 1)
Sigmoid
```

但仅靠 ReID 损失，可靠性分数容易全部趋近于 1，因此需要遮挡监督。

## 2.3 创新点三：实体感知的结构化遮挡训练

普通 Random Erasing 不知道被遮挡的是骑手还是车体。你可以增加三类可控增强：

- Rider Occlusion：主要遮挡图像上部；
- Vehicle Occlusion：主要遮挡图像下部；
- Random Occlusion：随机位置遮挡。

对于训练时人为生成的遮挡，可以得到弱可靠性标签：

```text
未遮挡实体      → 可靠性目标接近 1
轻度遮挡实体    → 可靠性目标较高
重度遮挡实体    → 可靠性目标较低
```

例如，根据实体区域被遮挡的比例生成：

\[
y_e=1-\operatorname{OcclusionRatio}_e
\]

可靠性损失：

\[
L_{rel}=\sum_e \operatorname{SmoothL1}(w_e,y_e)
\]

这不需要人工遮挡标注。

## 2.4 损失函数

第一版只保留：

\[
L=L_{id}+L_{tri}+\lambda_{rel}L_{rel}
\]

如果使用可学习实体 token，再增加一个很轻的差异约束：

\[
L=L_{id}+L_{tri}
+\lambda_{rel}L_{rel}
+\lambda_{div}L_{div}
\]

其中：

- \(L_{id}\)：身份分类交叉熵；
- \(L_{tri}\)：Triplet loss；
- \(L_{rel}\)：可靠性监督；
- \(L_{div}\)：避免骑手与车体注意力完全重合。

不要在第一版加入：

- CLIP；
- 知识蒸馏；
- 域对齐；
- 对比学习新损失；
- 生成式描述；
- 大模型。

## 2.5 三档实现方案

### 保底版本

- 固定上下两个区域；
- 区域平均池化；
- MLP 可靠性；
- 结构化遮挡；
- 可靠性加权匹配。

这一版足以完成整个研究流程。

### 推荐版本

- 两个可学习实体 query；
- 软空间先验；
- 可靠性预测；
- 结构化遮挡监督；
- query-gallery 共同可靠区域匹配。

这是最适合作为论文主方法的版本。

### 扩展版本

只有推荐版本稳定后再考虑：

- 使用现成分割模型生成骑手/车体伪掩码；
- 用伪掩码指导实体 query；
- 或使用视觉语言 prompt 提供弱语义先验。

扩展版本不属于论文完成的必要条件。

---

# 三、做研究的路线

## 阶段0：冻结研究边界

先写一页研究约束：

### 研究问题

局部遮挡下的骑手—车体可靠性不一致。

### 研究对象

摩托车/二轮车图像 ReID。

### 不研究

- 检测；
- 轨迹；
- 开放世界；
- 多模态；
- 域适应；
- 身份变化；
- 换车换人；
- 夜间红外。

研究过程中除非得到明确证据，否则不能扩大范围。

## 阶段1：搭建可复现基线

### 数据

第一阶段只使用 MoRe：

- 按官方训练集、query、gallery 协议组织；
- 检查 identity、camera ID；
- 检查同摄像头样本是否被正确排除；
- 固定数据划分和随机种子。

第二数据集等主方法稳定后再决定使用 BPReID 或 MUDD。

### 基线顺序

1. MoRe 官方 ResNet50 baseline；
2. DeiT-Small/ViT global baseline；
3. TransReID；
4. TransReID＋JPM。

不要求立刻全部跑完。先保证一个 CNN 和一个 Transformer 基线可信。

### 基线完成标准

- 训练能够稳定收敛；
- 测试脚本独立可运行；
- Rank-1、Rank-5、mAP 正确；
- 配置、日志、权重完整；
- 两次训练结果接近；
- 能输出 Top-K 检索图。

## 阶段2：验证问题是否真实存在

这一阶段不设计新模型，只破坏输入。

### 诊断实验

对测试 query 生成：

- 上部遮挡；
- 下部遮挡；
- 中间遮挡；
- 随机遮挡；
- 10%、20%、30%、40% 不同遮挡比例。

记录：

| 模型 | 标准 | 骑手遮挡 | 车体遮挡 | 随机遮挡 |
|---|---:|---:|---:|---:|
| ResNet50 | | | | |
| ViT baseline | | | | |
| TransReID/JPM | | | | |

分析：

- 性能是否随遮挡比例单调下降；
- 骑手遮挡和车体遮挡的影响是否不同；
- JPM 是否真的比全局模型稳健；
- 错误案例主要来自哪个区域。

### 继续研究的条件

至少观察到：

- 明显的遮挡性能下降；
- 骑手和车体遮挡表现存在差异；
- 固定融合仍会受损；
- Top-K 错误能够被视觉解释。

如果这些现象不成立，应停止当前方法设计，而不是强行编故事。

## 阶段3：实现保底版本

只加入：

- 固定两区域特征；
- 等权融合；
- 可靠性头；
- 结构化遮挡；
- 可靠性加权相似度。

必须依次实验：

```text
Global
Global + Two Entities
Global + Two Entities + Reliability
Global + Two Entities + Reliability + Structured Occlusion
```

每加入一个组件，形成一次独立提交和一个配置文件。

## 阶段4：升级为推荐版本

保底版本有效后，再把固定区域换成可学习实体 query。

对比：

| 实体提取方式 | 标准mAP | 遮挡mAP | 参数量 |
|---|---:|---:|---:|
| 固定上下分区 | | | |
| JPM局部特征 | | | |
| 可学习实体Query | | | |
| Query＋空间先验 | | | |

如果可学习 query 没有稳定提升，就保留固定分区，论文定位成轻量、无需额外标注的方法。

## 阶段5：完整实验设计

### 主要对比

建议控制在：

- ResNet50 strong baseline；
- ViT/DeiT baseline；
- TransReID；
- TransReID＋JPM；
- 一个可见性感知方法的可复现版本；
- 你的方法。

### 消融实验

必须包括：

1. 全局特征；
2. 全局＋骑手特征；
3. 全局＋车体特征；
4. 全局＋双实体等权融合；
5. 动态可靠性融合；
6. 动态融合＋结构化遮挡；
7. 固定区域与可学习 query；
8. 不同 \(\lambda_{rel}\)；
9. 不同遮挡强度；
10. 是否使用可靠性加权匹配。

### 分组实验

报告：

- 无遮挡；
- 轻度遮挡；
- 中度遮挡；
- 重度遮挡；
- 骑手区域遮挡；
- 车体区域遮挡。

除 Rank-1、mAP 外，增加：

\[
\Delta mAP
=mAP_{clean}-mAP_{occluded}
\]

它表示模型在遮挡下损失了多少性能。你的目标不只是提高干净数据 mAP，还要减小 \(\Delta mAP\)。

### 复杂度

报告：

- 参数量；
- FLOPs；
- 单张推理时间；
- gallery 特征维度；
- 可靠性模块额外开销。

### 重复性

重要实验运行3个随机种子，报告：

\[
mean \pm std
\]

资源有限时，先对完整模型和主要基线做3次，其余超参数实验可以单次。

## 阶段6：定性分析

准备四类图：

1. 基线在遮挡下的错误检索；
2. 你的方法纠正的案例；
3. 骑手、车体注意力图；
4. 不同遮挡下的可靠性权重变化。

理想结果：

```text
无遮挡：
骑手权重 0.88，车体权重 0.91

骑手遮挡：
骑手权重 0.25，车体权重 0.89

车体遮挡：
骑手权重 0.84，车体权重 0.31
```

还必须展示失败案例，说明：

- 极重遮挡下所有证据都不足；
- 两辆车及骑手均高度相似；
- 裁剪严重错误；
- 实体 query 定位不准确。

## 阶段7：第二数据集

第二数据集的目的不是追求大量结果，而是证明方法不是只适配 MoRe。

优先级：

1. BPReID：城市骑行人车组合，任务更接近；
2. MUDD：极端泥污、运动模糊和遮挡，可用于鲁棒性验证。

如果协议差异太大或数据难获取，可以只完成 MoRe，但论文中必须诚实说明单数据集限制。

## 阶段8：论文写作结构

### Introduction

四段即可：

1. 摩托车 ReID 的应用与遮挡问题；
2. 摩托车由骑手与车体组成，两类证据可靠性不同；
3. 现有固定融合会让受污染的局部特征参与匹配；
4. 提出双实体可靠性感知方法并概述结果。

### Related Work

只写三节：

- Motorcycle/Bike ReID；
- Occluded and Partial ReID；
- Transformer-based ReID。

### Method

- 问题定义；
- Transformer 基线；
- 双实体特征提取；
- 可靠性预测；
- 结构化遮挡；
- 训练损失；
- 可靠性感知匹配。

### Experiments

- 数据集和协议；
- 实现细节；
- 主要对比；
- 遮挡评测；
- 消融；
- 可视化；
- 复杂度；
- 失败案例。

### Conclusion

克制地总结，只声称：

- 方法能识别不同实体特征的可靠性；
- 在遮挡条件下减少性能下降；
- 不需要额外人工遮挡标注。

## 阶段9：开源代码

建议仓库结构：

```text
motorcycle-reid/
├── configs/
│   ├── baseline_deit.yaml
│   ├── transreid_jpm.yaml
│   ├── derm_fixed.yaml
│   └── derm_query.yaml
├── datasets/
│   ├── more.py
│   └── occlusion_protocol.py
├── modeling/
│   ├── backbone/
│   ├── entity_pooling.py
│   ├── reliability_head.py
│   └── derm.py
├── losses/
│   └── reliability_loss.py
├── transforms/
│   └── entity_occlusion.py
├── engine/
├── tools/
│   ├── train.py
│   ├── test.py
│   ├── generate_occluded_queries.py
│   └── visualize_retrieval.py
├── tests/
├── README.md
├── requirements.txt
└── LICENSE
```

每张表格中的设置都应有对应配置文件和运行命令。

---

# 四、研究过程中需要补充的学习路径

学习应当和研究阶段同步，不需要学完全部内容才开始。

## 4.1 第一层：PyTorch实验基础

需要掌握：

- Tensor shape；
- Dataset、DataLoader；
- 数据增强；
- `model.train()`与`model.eval()`；
- `forward`；
- loss反向传播；
- optimizer与scheduler；
- AMP混合精度；
- checkpoint保存与恢复；
- 随机种子；
- GPU显存排查。

完成标准：

> 能独立修改一个模型模块、打印中间张量、保存权重并运行测试。

## 4.2 第二层：ReID基础

需要理解：

- identity、camera ID；
- train/query/gallery；
- CMC、Rank-1、Rank-5；
- mAP；
- 同摄像头同身份排除；
- PK Sampler；
- ID loss；
- Triplet loss；
- hard positive、hard negative；
- BNNeck；
- cosine distance与Euclidean distance。

完成标准：

> 能解释一次测试中某张 query 的 AP 是如何计算的，以及为什么 Rank-1 和 mAP 可能变化不一致。

## 4.3 第三层：ViT与TransReID

重点学习：

- patch embedding；
- patch token；
- CLS token；
- positional embedding；
- self-attention；
- multi-head attention；
- Transformer Encoder；
- DeiT-Small与ViT-Base；
- patch token与原图区域的对应；
- JPM的shift、shuffle与group；
- SIE如何加入camera/view信息。

完成标准：

> 给定输入尺寸和patch size，能计算token数量；能找到TransReID代码中CLS token、patch token和JPM输出的位置。

## 4.4 第四层：遮挡与局部匹配

重点阅读顺序：

1. VPM：为什么只比较共同可见区域；
2. PVPM：如何预测局部可见性；
3. PAT：如何用Transformer发现局部；
4. TransReID：通用Transformer局部特征；
5. 再回到你自己的双实体设计。

阅读时每篇论文只回答：

- 它解决什么问题？
- 它如何定义part？
- 是否需要姿态或分割模型？
- 如何获得visibility？
- 训练和测试如何匹配？
- 哪部分可以复现？
- 哪部分不适合摩托车？

## 4.5 第五层：实验设计

需要学习：

- 控制变量；
- 消融实验；
- 随机种子；
- 数据泄漏；
- 超参数公平性；
- 训练预算一致；
- 均值和标准差；
- 失败案例分析；
- 不能只报告最好一次结果；
- 不能根据测试集反复选择超参数。

完成标准：

> 每个实验开始前，能够写出“假设—唯一改变量—评价指标—预期现象”。

建议维护实验表：

| ID | 假设 | 改动 | Seed | Rank-1 | mAP | 遮挡mAP | 结论 |
|---|---|---|---:|---:|---:|---:|---|
| E001 | 基线复现 | 无 | 1 | | | | |
| E002 | 局部特征有效 | 双区域 | 1 | | | | |
| E003 | 动态权重有效 | Reliability | 1 | | | | |

## 4.6 第六层：论文写作

按这个顺序写：

1. 实验设置；
2. 方法；
3. 实验结果；
4. Related Work；
5. Introduction；
6. Abstract；
7. Title。

不要先花大量时间写引言。没有实验结果时，论文故事很容易不断变化。

---

# 五、建议时间表

| 周期 | 任务 | 交付物 |
|---|---|---|
| 第1–2周 | PyTorch/ReID基础、整理MoRe | 数据加载和评测脚本 |
| 第3–4周 | 复现CNN与Transformer基线 | 基线日志、权重、Top-K |
| 第5周 | 遮挡诊断实验 | 问题分析表和可视化 |
| 第6–7周 | 固定双实体保底版本 | 可运行模块与初步消融 |
| 第8–9周 | 可靠性与结构化遮挡 | 完整方法 |
| 第10周 | 可学习实体query | 推荐版本对比 |
| 第11–12周 | 主要对比、消融、重复实验 | 完整实验表 |
| 第13周 | 第二数据集或复杂度实验 | 泛化/效率结果 |
| 第14周 | 可视化和错误分析 | 论文图 |
| 第15–16周 | 写作、整理代码 | 初稿与开源仓库 |

# 六、止损与降级方案

为了保证完成，提前定义降级路线。

- 可学习实体 query 不稳定：退回固定上下区域。
- 可靠性头权重全部接近1：增强遮挡监督，检查标签和损失权重。
- 标准场景性能下降：标准场景使用普通融合，仅在检测到低可靠性时动态融合。
- 总体mAP提升很小：重点报告中重度遮挡分组及性能下降幅度。
- 第二数据集无法获取：保留MoRe主实验，增加更完整的遮挡协议和多随机种子。
- Transformer训练资源不足：使用DeiT-Small或较小输入尺寸，不更换研究问题。
- 最终方法没有提升：保留诊断实验，重新检查问题假设，不通过堆叠其他模块“抢救”。

最终应把论文控制为：

> 一个基线、一个核心模块、一个辅助训练策略、一套遮挡协议、完整的消融与分析。

这个规模既能让你学会跑实验和设计实验，也最有可能真正完成一篇可投稿、可公开代码的论文。