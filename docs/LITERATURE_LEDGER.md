# ReID_FBH 文献台账

> 最后更新：2026-08-27
> 原则：记录真实覆盖范围；`metadata/abstract/targeted/complete` 不得混写。

## 1. 覆盖等级

- `metadata`：题名、作者、年份、标识符等元数据。
- `abstract`：已读摘要，只能使用摘要支持高层描述。
- `targeted`：已读与当前任务相关的指定章节、图表或公式。
- `complete`：已覆盖正文主要章节、相关附录、图表和补充材料。

## 2. 核心文献

| ID | 文献 | 标识符 | 当前覆盖 | 与项目的关系 | 下一次阅读触发 |
|---|---|---|---|---|---|
| P001 | MoRe: A Large-Scale Motorcycle Re-Identification Dataset | DOI `10.1109/WACV48630.2021.00408`；OpenAlex `W3119064778` | complete（本地 PDF 正文；评测页已重点核验） | 数据定义、训练/评测协议、strong baseline、distractor 与 domain shift | T006 核对协议 v2；T007 对照结果 |
| P002 | TransReID: Transformer-Based Object Re-Identification | DOI `10.1109/ICCV48922.2021.01476` | targeted（框架图、方法主干、实现/环境、JPM/SIE 高层作用） | 候选代码基座与 Transformer ReID baseline | T006 阅读 dataset/model/evaluator 对应源码；进入 JPM 前再读局部方法 |
| P003 | An Image is Worth 16x16 Words | arXiv `2010.11929` | targeted：Abstract、Figure 1、§3.1（2026-08-27） | T005 的 patch/CLS/position/encoder 基础定义，已迁移到 shape 实验和源码映射 | 不扩展全文；预训练权重的工程意义在 T006 按需核对 |
| P004 | Bike-Person Re-Identification: A Benchmark and a Comprehensive Evaluation | DOI `10.1109/ACCESS.2018.2872804`；OpenAlex `W2894295420` | metadata | BPReID 定义与后续第二数据集候选 | G7 决定加入 BPReID 时 complete/targeted |
| P005 | Two-wheeler rider re-identification that combines attention mechanism and local feature fusion（AMLFF-Net） | DOI `10.1117/12.3035376`；OpenAlex `W4400828093` | abstract | 直接创新性近邻：摘要包含 global/local branches、attention、local fusion，并在 BPReID/MoRe 实验 | T009 必须尽可能获取全文并形成方法矩阵 |
| P006 | MNASreID: Grasshopper Optimization Based Neural Architecture Search for Motorcycle Re-Identification | DOI `10.1007/s11760-024-03711-2`；预印本 DOI `10.21203/rs.3.rs-3214105/v1` | abstract | 摩托车 ReID 近期方法；主要是 NAS，不直接等同可靠性，但属于必须比较的同领域工作 | T009 targeted，重点数据协议、baseline 与结果 |
| P007 | Rider Re-identification Based on Pyramid Attention | DOI `10.1007/978-3-031-18907-4_7`；OpenAlex `W4312891288` | metadata | 二轮骑手 ReID 的 attention/local 直接近邻 | T009 获取摘要/全文并比较 part 定义 |
| P008 | Perceive Where to Focus: Learning Visibility-Aware Part-Level Features for Partial Person Re-Identification（VPM） | CVPR 2019 | metadata/high-level known，尚未正式覆盖 | 共同可见 part 匹配的重要先例 | T009 targeted/complete，重点 visibility 与 matching |
| P009 | Diverse Part Discovery: Occluded Person Re-Identification with Part-Aware Transformer（PAT） | DOI `10.1109/CVPR46437.2021.00292`；OpenAlex `W3175823695` | metadata/high-level known | Transformer part discovery 的重要先例 | T009 targeted，重点 part token 与监督 |
| P010 | Quality-Aware Part Models for Occluded Person Re-Identification | DOI `10.1109/TMM.2022.3156282`；OpenAlex `W4225706465` | metadata | 与质量/可靠性加权高度相关，可能构成方法冲突 | T009 优先 targeted/complete |

## 3. 已确认的文献约束

当前不能把以下内容单独称为创新：

- 全局与局部双分支；
- attention 提取局部特征；
- 普通局部特征融合；
- visibility/quality-aware part matching 的一般思想；
- Transformer 用于 ReID。

当前仍待验证的潜在差异：

- 摩托车复合目标上的区域/实体可靠性不一致；
- query 与 gallery 的共同可靠证据匹配；
- 不依赖人工遮挡标注的结构化可靠性监督；
- 在 MoRe 受控遮挡协议上的专门分析。

这些只是待检验差异，不能在 T009 前升级为论文贡献。

## 4. 2026-08-21 窄范围检索记录

数据库：OpenAlex Works API。

检索方式：`filter=title.search:...`，使用官方分页脚本，访问日期 2026-08-21。
目的：发现摩托车/二轮骑手 ReID 的直接题名近邻，不作为穷尽性综述。

| 查询 | 时间范围 | OpenAlex 返回数 | 主要相关结果 |
|---|---:|---:|---|
| `motorcycle re-identification` | 2021-01-01 起 | 4 | MoRe、MNASreID、2025 tracking framework |
| `bike person re-identification` | 2018-01-01 起 | 1 | BPReID |
| `two-wheeler re-identification` | 2018-01-01 起 | 1 | AMLFF-Net |
| `rider re-identification` | 2018-01-01 起 | 2 | AMLFF-Net、Pyramid Attention |
| `motorbike re-identification` | 2018-01-01 起 | 0 | 无结果 |

覆盖缺口：

- 题名不含上述关键词但正文相关的论文；
- 中文及其他语言论文；
- 未被 OpenAlex 收录或元数据不完整的工作；
- 2025–2026 新论文的索引延迟；
- 公众号汇编中的对话式/多模态 ReID 与本课题的间接关系。

T009 必须补充至少一组跨字段检索（题名+摘要/关键词）和引用链检查，再做创新性结论。

## 5. 论文笔记纪律

每次增加文献必须记录：

- 标识符和一手链接；
- 检索来源与日期；
- 覆盖等级；
- 它回答本项目哪个决策；
- 论文事实与我们的解释；
- 尚未获得或未读的部分。

单篇笔记使用 `docs/templates/PAPER_NOTE.md`。只有影响研究边界、方法或实验的结论才汇总回本台账。
