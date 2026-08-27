# ReID_FBH 项目状态

> 状态日期：2026-08-27
> 当前分支：`main`
> 当前已提交项目 commit：`b670985`
> 当前研究闸门：G0（协议、环境与 baseline 链路尚未全部通过）

本文件只记录当前事实和近期队列。研究原则见 `RESEARCH_CHARTER.md`，工作方式见 `RESEARCH_WORKFLOW.md`。

## 1. 已确认决策

- 目标是完成可复现论文和开源代码，同时学习科研实验过程。
- 研究问题保持聚焦，不主动扩展多模态、域适应、轨迹或开放世界。
- MoRe 为第一数据集，BPReID 后置。
- TransReID 为候选基座，第一主 baseline 为 DeiT-Small global。
- 本地 4GB GPU 只承诺 smoke/debug；完整训练根据 profiling 决定服务器。
- T005 是最后一个以基础知识为主的独立任务。
- DERM 和双实体方法被冻结为候选，必须先通过 baseline、诊断和创新性闸门。
- 用户自行 Git commit/push，AI 不代替提交。

## 2. 已完成任务

### T001：MoRe 数据审计

状态：通过，已提交 `eeacced`。

已确认：

- train：7,032 图像、1,913 IDs；
- test：7,109 图像、1,914 IDs；
- train/test PID 交集为 0；
- distractors：3,478 图像；
- 缺失文件为 0。

遗留：用户当时只能理解输出，尚不能独立解释审计脚本主要逻辑；后续通过数据 loader 任务补足，不单独返工 T001。

### T002：TransReID 架构与旧环境审计

状态：通过，已提交 `5a1c2df`。

已确认：训练入口、配置、数据、模型、processor 的总体调用链；官方代码 commit 为 `dec55046fcdfadee14e2c28e2df89305d8f7557a`；官方不包含 MoRe loader。

遗留：理解仍停留在模块级，patch/attention 的 shape 与真实源码接口由 T005/T006 补足。

### T003：独立 CUDA 环境

状态：通过，已提交 `00977e8`。

已确认：

- Conda：`E:\Anaconda\envs\reid_fbh`；
- Python 3.10.20；
- PyTorch 2.6.0+cu124；
- torchvision 0.21.0+cu124；
- RTX 3050 4GB 可运行 CUDA 运算。

重要限制：这只证明 PyTorch/CUDA 可用，不代表 TransReID 已就绪。当前环境仍缺 `timm`、`yacs`、`opencv-python`，也没有预训练权重。

### T004：MoRe A→B per-pair 协议 v1

状态：通过，已提交 `b670985`。

已确认：

- 六个 pair 分别评测；
- camA→query、camB→gallery 是显式实现选择；
- 每个 query PID 均有 gallery 匹配；
- 当前主协议不含 distractor；
- manifest 路径有效且可稳定重建。

遗留：聚合规则、train-dev 划分和 distractor 到 pair 的映射必须在 T006 形成协议 v2；T004 不能单独支撑论文主表数字。

## 3. 当前任务

### T005：从图像到 Self-Attention 的最小 ViT 实验

状态：验收通过，待用户提交。

现有文件：

- `tools/vit_token_lab.py`；
- `reports/t005_vit_token_lab.json`；
- `docs/tasks/T005.md`。

已确认：

- 用户完成 ViT 必要概念的解释、运行前预测和错误复盘；
- patch size 16 与 patch size 8 两次实验均在 `cuda:0` 成功复现；
- 单变量扰动只改变 patch size，token 数、attention shape 和显存变化符合解释；
- 用户能够区分 artificial loss、梯度连通与 ReID 性能证据；
- 已将 patch embedding、CLS、position embedding、Block/Attention 和 global CLS 输出映射到 TransReID 源码。

T006 尚未发布；待用户提交 T005 并提供 commit 后激活。

## 4. G0 阻塞清单

| ID | 阻塞 | 影响 | 计划处理 |
|---|---|---|---|
| B001 | 缺少 `timm/yacs/opencv-python` | 基座不能导入 | T006 |
| B002 | 缺少可追溯预训练权重 | baseline 不能按预训练方案启动 | T006 |
| B003 | 没有 MoRe Dataset/DataLoader 接口 | 无法训练 | T006 |
| B004 | 没有经过人工样例验证的 evaluator | 指标不可信 | T006 |
| B005 | 六 pair 聚合尚未冻结 | 不能稳定形成主结果 | T006 |
| B006 | 没有 train-derived dev split | 容易对官方 test 调参 | T006 |
| B007 | 上游代码当前位于被忽略的 `external/` | 本仓库不可独立复现 | T006 决定引入方式 |
| B008 | 没有显存/吞吐 profiling | 无法合理租服务器 | T006/T007 |

## 5. 近期任务队列

### T005：最小 ViT 学习实验

类型：L+E。

完成后必须证明：用户能够解释主要 shape，预测一次单变量变化，并指出概念在 TransReID 源码中的位置。

禁止扩展：完整 ViT、语言模型高级模块、ReID 正式训练。

### T006：MoRe + TransReID baseline 就绪闸门

类型：L+E。

计划交付：

- 记录并最小化兼容依赖；
- 确定上游代码进入本仓库的方式及许可证；
- 获取并校验 DeiT-Small 预训练权重；
- 实现 MoRe train/dev/test loader；
- 冻结 `MORE-A2B-PERPAIR-v2` 聚合；
- 用人工小样例验证 Rank-1/AP；
- 完成单批次 forward/backward/eval；
- 输出本地峰值显存与吞吐。

验收：G0 全部通过。该任务可以由 AI 完成主要代码，用户负责运行、提供日志并回答关键接口问题。

### T007：首个完整 baseline

类型：L+R。

唯一模型：DeiT-Small global。

计划交付：冻结配置、训练日志、权重、dev/test 指标、六 pair 明细、整体两种聚合、检索样例、运行环境和成本记录。

服务器决策：先根据 T006 profiling 直接选择合理显存，不在本地反复尝试完整训练。

### T008：受控遮挡诊断

类型：L+R。

使用 T007 的同一权重，只改变测试输入。比较 clean、upper、lower、random 和多个强度；检查性能趋势、pair 差异和错误检索。

产出：是否支持 H1，以及固定上下区域能否被解释为实体的初步证据。

### T009：直接近邻与方法 Go / No-Go

类型：L+R+P。

阅读范围由 T008 结果决定，形成 AMLFF-Net、Pyramid Attention、MNASreID、VPM、PAT、Quality-Aware Part 等直接矩阵。

产出必须是以下之一：

- 继续“实体可靠性”；
- 降级为“区域可靠性”；
- 引入轻量伪掩码再验证；
- 停止该方法主线并重新定义问题。

### T010 以后

只有 T009 通过后才编号和发布。不得提前把候选方法实现当作既定队列。

## 6. 当前能力与证据状态

| 项目 | 状态 | 说明 |
|---|---|---|
| 数据基本理解 | 已建立 | 能解释 PID、pair、query/gallery、distractor |
| 数据完整性 | 已验证 | 文件与身份统计完成 |
| CUDA | 已验证 | 最小矩阵运算成功 |
| 基座依赖 | 未完成 | 缺少三个必要包与权重 |
| MoRe loader | 未开始 | T006 |
| 指标实现 | 未开始 | T006 |
| dev split | 未开始 | T006 |
| baseline | 0 个 | 尚无论文实验结果 |
| 遮挡现象证据 | 0 | 尚未运行诊断 |
| 方法证据 | 0 | 不允许声称有效 |
| 创新性判断 | 初步高风险 | 已发现直接近邻，尚未完成全文矩阵 |
| 多模态 | 未激活 | 不在当前主线 |

## 7. 下一次状态更新条件

用户提交 T005 并提供 commit 后：

- 记录 T005 commit；
- 激活并发布 T006；
- 不再插入新的独立基础学习任务；
- 后续基础知识写入对应研究任务的“学习方向”。
