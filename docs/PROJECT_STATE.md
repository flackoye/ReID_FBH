# ReID_FBH 项目状态

> 状态日期：2026-09-02
> 当前分支：`main`
> 正式 baseline 运行 commit：`b6e6b63c8996b5bfddd8abbcbca5758e9084f593`
> 当前研究闸门：G2 证据通过；T008 等待最终轻量证据提交后关闭

本文件只记录当前事实和近期队列。研究原则见 `RESEARCH_CHARTER.md`，工作方式见 `RESEARCH_WORKFLOW.md`。

## 1. 已确认决策

- 目标是完成可复现论文和开源代码，同时学习完整科研实验过程。
- MoRe 为第一数据集，BPReID 后置；当前不扩展多模态、域适应、轨迹或开放世界。
- 第一主 baseline 固定为 TransReID 的 DeiT-Small global；JPM、SIE、re-ranking 和候选创新模块均未启用。
- T007 已产生可信 clean baseline；T008 只改变测试输入进行受控遮挡诊断，不训练新模型。
- T008 按预注册使用 E001 seed-42、epoch-80 checkpoint，不因 E003 official 数字更高而挑权重。
- DERM、双实体 token 和可靠性方法仍是候选，必须先通过 G2 现象诊断和 G3 创新性闸门。
- 用户负责 Git commit/push；数据、权重、原始日志和服务器凭据不进入 Git。

## 2. 已完成任务

### T001～T005

- T001：MoRe 文件、身份、split 与 distractor 审计通过，commit `eeacced`。
- T002：TransReID 调用链、上游来源与旧环境审计通过，commit `5a1c2df`。
- T003：本地 Python 3.10 / PyTorch 2.6.0+cu124 / RTX 3050 CUDA 环境通过，commit `00977e8`。
- T004：MoRe A→B per-pair 协议 v1 通过，commit `b670985`；其 train-derived dev 遗留由 T006 v2 关闭。
- T005：最小 ViT token/attention 学习与源码映射通过，commit `59d81d0`。

### T006：MoRe + TransReID baseline 就绪闸门

状态：通过，commit `b7a9778`，关闭 G0。

已确认：

- 上游 vendor、MIT 许可证、兼容补丁、最小依赖和官方 DeiT-Small 权重可复现；
- `MORE-A2B-PERPAIR-v2` 将官方 train 确定性划分为 1,529 train IDs / 384 dev IDs，official test 1,914 IDs 保持隔离；
- MoRe Dataset/DataLoader、train PID relabel、PK sampler 与 metadata 对齐通过；
- 同-pair evaluator 的多正样本 AP、per-pair、query-weighted 和 pair-macro 聚合通过手算与负向测试；
- S001 在本地完成真实 batch forward/loss/backward/optimizer/eval，smoke 指标不进入论文结果。

### T007：首个可信 DeiT-Small global baseline

状态：通过；正式训练与评测来自 clean `main` commit `b6e6b63c8996b5bfddd8abbcbca5758e9084f593`。紧凑证据见 `reports/t007_baseline.json`。

工程检查：

- T007-A 建立冻结配置、训练/恢复/独立评测入口和不可覆盖报告，commit `7359e39`；
- S002 本地 2P2K overfit/resume 通过，commit `7d52820`；首次 RNG 恢复失败被保留，修复未改变实验合同；
- S003 在 AutoDL 单卡 RTX 4090D 24GB 上以 16P4K/batch-64、AMP 完成显存、吞吐和精确恢复检查，commit `a11495b`；smoke 不进入论文结果。

正式实验：

- E001/E002/E003 固定 seed 42/43/44，同一配方训练 120 epochs；每个 seed 14,651 次真实 optimizer update，训练指标均有限；
- full-dev 选择规则为 query-weighted mAP 最高、并列取更早 epoch；分别选中 epoch 80/70/90；
- 每个选中 checkpoint 两次独立 full-dev 评测逐值一致；
- 三个 checkpoint 与配置先冻结，再各运行一次 official test；official 结果没有回流调参；
- E001/E002/E003 checkpoint SHA256 分别为 `f73093f...f2362`、`645957e...33111`、`2416594...746a`；本地接收后逐一复验一致；
- 正式训练峰值 allocated 显存为 `2222.4 MiB`；记录到的训练、周期 dev、重复 dev 和 official 特征提取合计下界约 `1.061 GPUh / 1.995 元`，不含启动、模型构建、checkpoint I/O、上传、空闲和平台计费开销。

三 seed full-dev：

| 聚合 | Rank-1 mean ± sample std | mAP mean ± sample std |
|---|---:|---:|
| query-weighted | 95.709% ± 0.746% | 96.423% ± 0.479% |
| pair-macro | 96.691% ± 0.924% | 97.057% ± 0.391% |

三 seed official test：

| 聚合 | Rank-1 mean ± sample std | mAP mean ± sample std |
|---|---:|---:|
| query-weighted | 87.556% ± 0.508% | 89.496% ± 0.417% |
| pair-macro | 90.239% ± 0.367% | 91.659% ± 0.437% |

证据边界：

- 结果支持“冻结 global baseline 可正常收敛、可检索未见身份且跨 seed 稳定”；
- pair05 在 official test 中样本最多且三 seed mAP 最低，是后续分析线索，不足以单独解释原因为遮挡；
- 结果不证明遮挡现象、区域可靠性、候选方法、多模态方向或创新性成立。

## 3. 当前任务

T008-A 的预注册和 T008-B 的遮挡视觉核验已经完成；T008-C 已产生 clean-worktree D001：

- 研究问题是 query-only、matched-area 的上部/下部/随机位置遮挡敏感性；
- 固定使用 E001 seed-42、epoch-80 checkpoint，不训练、不微调、不重新挑选 seed；
- 遮挡定义、三档强度、统计量和 H1 判定标准均在查看结果前冻结；
- 遮挡器自动检查与六个 pair 的用户视觉核验均通过；
- E001 clean dev 精确复现，738 个 query、679 个 clean gallery 完成全部九个遮挡条件；
- 三档 upper-minus-lower mAP gap 分别为 `0.030631 / 0.074787 / 0.184823`，95% 配对区间均排除 0，pair 同向数为 `4/6、4/6、5/6`；
- 独立从 per-query CSV 复算核心均值和 12 组 bootstrap 区间均与报告逐值一致，预注册机器判定为 `supports_H1`；
- clean D001 来自 commit `64b7a797f9730ddd74533589a492236513cea618`，记录 `git dirty=false`；其全部指标与保留的提交前运行逐字段一致，per-query CSV 的 SHA256 也一致；
- 轻量审计、紧凑报告及 aggregate/per-pair SVG 已进入 `reports/t008/dev/`；G2 仍需冻结后的 official 验证；
- D002 首次 clean gate 在运行任何遮挡条件前停止：本机 Rank-1 与 4090D E001 完全一致，mAP 高 `0.0000369061`；T007 原独立入口在同一 RTX 3050 上逐位复现该本机值，排除了 D002 遮挡入口错误；
- 执行修订保留 4090D 值为论文 baseline，并把两条独立入口复现的 RTX 3050 clean 值冻结为本机 D002 门槛；H1、checkpoint、九个条件和统计规则均未改变；
- 修订后的 D002 来自 clean commit `604d49d2b255715ef440a2ad2ebbb873c41d5ede`，完成 3,659 official query、3,450 clean gallery 及九个遮挡条件；
- official 三档 upper-minus-lower mAP gap 为 `0.038300 / 0.114334 / 0.245804`，95% 配对区间均排除 0，pair 同向数为 `5/6、5/6、6/6`；
- dev 与 official 在三档强度下均呈 `upper > random > lower` 的降幅顺序，且每个位置随遮挡强度单调恶化；T008 按预注册规则支持 H1；
- 任务合同和验收标准见 `docs/tasks/T008.md`。

## 4. 近期任务队列

### T008：受控遮挡现象诊断

状态：结果完成；G2 证据通过，等待 T008 最终轻量证据提交。

使用 E001 同一权重，只改变测试输入。最低实验面包括 clean、upper、lower、random，以及至少三个遮挡强度；同一 query/gallery、权重和 evaluator 下报告绝对性能与相对 clean 降幅，并保存遮挡样例做语义检查。

产出只能是对 H1 的“支持、部分支持、不支持或证据不足”，不能提前实现可靠性模块。

### T009：直接近邻与方法 Go / No-Go

状态：未发布。

由 T008 的实际现象决定检索和定向阅读范围，至少覆盖 MoRe strong baseline、BPReID、TransReID、AMLFF-Net、MNASreID、Pyramid Attention Rider ReID、VPM、PAT 和 quality/visibility-aware part 方法。

### T010 以后

只有 T009 通过后才定义；不得提前把候选方法实现当作既定路线。

## 5. 当前能力与证据状态

| 项目 | 状态 | 说明 |
|---|---|---|
| 数据与协议 | 已验证 | PID、pair、query/gallery、dev/test 隔离和 v2 manifest 可解释、可重建 |
| CUDA 与基座 | 已验证 | 本地 debug 与服务器 batch-64 正式链路均通过 |
| 训练/恢复 | 已验证 | overfit、完整训练、checkpoint、RNG/optimizer/scheduler/scaler 恢复证据完整 |
| 指标实现 | 已验证 | 人工样例、负向测试、真实 per-pair 与两种聚合一致 |
| baseline | 1 个可信基线 | DeiT-Small global，三个 seed 的 dev/official 结果已冻结 |
| 遮挡现象证据 | dev + official 支持 | D001/D002 均满足预注册 H1 标准；人工水平带与单 E001 checkpoint 边界保留 |
| 方法证据 | 0 | 不允许声称候选方法有效 |
| 创新性判断 | 初步高风险 | AMLFF-Net 等仅构成碰撞预警，完整矩阵留待 T009 |
| 多模态 | 未激活 | 不在当前主线 |

## 6. 下一次状态更新条件

T008-E 当前步骤：

1. 审查 official 轻量报告、两张图与 T008 结论；
2. 确认原始 D001/D002 CSV、summary、freeze 和失败备份继续由 `outputs/` 忽略；
3. 将 T008 结果文档与报告作为独立提交；
4. 提交后关闭 T008/G2，再发布 T009 直接近邻与创新性 Go / No-Go。
