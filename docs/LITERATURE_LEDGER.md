# ReID_FBH 文献台账

> 最后更新：2026-08-28
> 原则：分别记录 AI 证据覆盖与用户学习覆盖；`metadata/abstract/targeted/complete` 不得混写。

## 1. 覆盖等级

- `metadata`：题名、作者、年份、标识符等元数据。
- `abstract`：已读摘要，只能使用摘要支持高层描述。
- `targeted`：已读与当前任务相关的指定章节、图表或公式。
- `complete`：已覆盖正文主要章节、相关附录、图表和补充材料。

## 2. 核心文献

“用户未读”表示该文献不能算作用户学习成果；“AI abstract/metadata”也只能支持相应覆盖等级内的陈述。

| ID | 文献 | 标识符 | AI 证据覆盖 | 用户学习覆盖 | 与项目的关系 | 下一次阅读触发 |
|---|---|---|---|---|---|---|
| P001 | MoRe: A Large-Scale Motorcycle Re-Identification Dataset | DOI `10.1109/WACV48630.2021.00408`；OpenAlex `W3119064778` | complete（本地 PDF 正文；评测页重点核验） | complete（用户已读正文并完成 T001/T004 协议问答） | 数据定义、训练/评测协议、strong baseline、distractor 与 domain shift | T007 对照结果时按需回看实验表 |
| P002 | TransReID: Transformer-Based Object Re-Identification | DOI `10.1109/ICCV48922.2021.01476` | targeted（框架图、方法主干、实现/环境、JPM/SIE 高层作用） | targeted（框架图、主干数据流、JPM/SIE 高层作用；未完整阅读） | 候选代码基座与 Transformer ReID baseline | T006 按接口读源码；进入 JPM 前再读局部方法 |
| P003 | An Image is Worth 16x16 Words | arXiv `2010.11929` | targeted：Abstract、Figure 1、§3.1（2026-08-27） | targeted：Abstract、Figure 1、§3.1，并完成 T005 迁移问答 | T005 的 patch/CLS/position/encoder 基础定义 | 当前不扩展全文 |
| P004 | Bike-Person Re-Identification: A Benchmark and a Comprehensive Evaluation | DOI `10.1109/ACCESS.2018.2872804`；OpenAlex `W2894295420` | metadata | 未读 | BPReID 定义与后续第二数据集候选 | G7 决定加入 BPReID 时再升级覆盖 |
| P005 | Two-wheeler rider re-identification that combines attention mechanism and local feature fusion（AMLFF-Net） | DOI `10.1117/12.3035376`；OpenAlex `W4400828093` | abstract | 未读 | 直接创新性近邻预警：摘要涉及 global/local branches、attention、local fusion，并声称在 BPReID/MoRe 实验 | T009 尽可能获取全文并决定是否列入用户关键阅读 |
| P006 | MNASreID: Grasshopper Optimization Based Neural Architecture Search for Motorcycle Re-Identification | DOI `10.1007/s11760-024-03711-2`；预印本 DOI `10.21203/rs.3.rs-3214105/v1` | abstract | 未读 | 摩托车 ReID 近期方法；NAS 路线，不直接等同可靠性 | T009 targeted，重点数据协议、baseline 与结果 |
| P007 | Rider Re-identification Based on Pyramid Attention | DOI `10.1007/978-3-031-18907-4_7`；OpenAlex `W4312891288` | metadata | 未读 | 二轮骑手 ReID 的 attention/local 直接近邻预警 | T009 获取摘要/全文并比较 part 定义 |
| P008 | Perceive Where to Focus: Learning Visibility-Aware Part-Level Features for Partial Person Re-Identification（VPM） | CVPR 2019 | metadata；高层作用尚待正文核验 | 未读 | 共同可见 part 匹配的重要先例 | T009 targeted/complete，重点 visibility 与 matching |
| P009 | Diverse Part Discovery: Occluded Person Re-Identification with Part-Aware Transformer（PAT） | DOI `10.1109/CVPR46437.2021.00292`；OpenAlex `W3175823695` | metadata；高层作用尚待正文核验 | 未读 | Transformer part discovery 的重要先例 | T009 targeted，重点 part token 与监督 |
| P010 | Quality-Aware Part Models for Occluded Person Re-Identification | DOI `10.1109/TMM.2022.3156282`；OpenAlex `W4225706465` | metadata | 未读 | 与质量/可靠性加权高度相关的潜在方法冲突 | T009 优先 targeted/complete，并决定是否列入用户关键阅读 |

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

### 3.1 当前碰撞预警

- AMLFF-Net 的摘要级证据已经表明“global/local branches + attention + local fusion”不能单独作为创新；用户尚未阅读，正文结构与本项目的精确差异未知。
- Quality-Aware Part Models、VPM、PAT 当前只有元数据或待核验的高层认识，足以触发风险预警，不足以支持方法冲突结论。
- 当前没有证据证明候选问题被原样解决，也没有证据支持“尚无人研究”。完整判断仍属于 T009。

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
- AI 证据覆盖与用户学习覆盖；
- 它回答本项目哪个决策；
- 论文事实与我们的解释；
- 尚未获得或未读的部分。

单篇笔记使用 `docs/templates/PAPER_NOTE.md`。只有影响研究边界、方法或实验的结论才汇总回本台账。
