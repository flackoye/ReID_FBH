# ReID_FBH 项目状态

> 状态日期：2026-08-31
> 当前分支：`main`
> 当前已提交项目 commit：`a11495b`
> 当前研究闸门：G0 已通过；T007 正在执行 G1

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

重要限制：T003 当时只证明 PyTorch/CUDA 可用，不代表 TransReID 已就绪。兼容依赖、源码来源、预训练权重、数据/评测和单批次训练链路后续分别由 T006-A～D 关闭。

### T004：MoRe A→B per-pair 协议 v1

状态：通过，已提交 `b670985`。

已确认：

- 六个 pair 分别评测；
- camA→query、camB→gallery 是显式实现选择；
- 每个 query PID 均有 gallery 匹配；
- 当前主协议不含 distractor；
- manifest 路径有效且可稳定重建。

遗留：聚合规则和 train-derived dev 划分必须在 T006 形成协议 v2；T004 不能单独支撑论文主表数字。Distractor 不进入 clean v2，其 pair 映射留到后续独立压力实验。

### T005：从图像到 Self-Attention 的最小 ViT 实验

状态：通过，已提交 `59d81d0`。

已确认：

- 用户完成 ViT 必要概念的解释、运行前预测和错误复盘；
- patch size 16 与 patch size 8 两次实验均在 `cuda:0` 成功复现；
- 单变量扰动只改变 patch size，token 数、attention shape 和显存变化符合解释；
- 用户能够区分 artificial loss、梯度连通与 ReID 性能证据；
- 已将 patch embedding、CLS、position embedding、Block/Attention 和 global CLS 输出映射到 TransReID 源码。

### T006：MoRe + TransReID baseline 就绪闸门

状态：通过；T006-A、T006-B、T006-C、T006-D 证据已全部通过，已由用户提交并推送 `b7a9778`。

任务文件：`docs/tasks/T006.md`。

本任务按四个检查点顺序执行：

1. 上游来源、兼容依赖与预训练权重；
2. train-derived dev split 与 `MORE-A2B-PERPAIR-v2`；
3. MoRe loader 与人工验证 evaluator；
4. S001 单批次 forward/backward/eval 与 profiling。

T006 通过前不发布 T007，不运行完整 baseline，也不对 official test 调参。

T006-A 已验收事实：

- 上游 commit、远端和 MIT 许可证已重新核验；
- 89 个必要跟踪文件进入 `third_party/TransReID/`，排除无关展示图和大型 keypoint 文本；
- 唯一本地源码差异为 `torch._six` 到 `collections.abc.Iterable` 的兼容替换；
- 已冻结 PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124 和 yacs 0.1.8；当前项目入口不需要 `timm` 或 `opencv-python`；
- 官方 DeiT-Small 权重为 89,795,170 字节，SHA256 为 `649709d94f9fd790ea86c16f99d788e709b86a1f64315a19d887895f9948fb09`；
- 三个代表性权重张量逐值匹配，position embedding 调整为 `[1,129,384]`，没有 loader 错误行；
- DeiT-Small global 在 `cuda` 上构建并前向成功，输出有限的 `[1,384]` 特征，JPM/SIE 均关闭；
- 证据：`reports/t006_environment.json`。这证明基座初始化链路可运行，不证明模型已经完成 ReID 训练或具有检索性能。

T006-B 已验收事实：

- 官方 train 被确定性划分为 1,529 个 train IDs 和 384 个 dev IDs，official test 保持 1,914 IDs；
- 基础 seed 为 42，pair01～pair06 的实际选择 seed 为 43～48，均写入元数据；
- train/dev、dev/test、train/test PID 交集均为空，路径、重复项、相机覆盖和 gallery 正样本检查均通过；
- 30 个磁盘 manifest、元数据和报告可由官方 split 文件完整重建，named manifest SHA256 为 `9957e7d043c649f9aa21bd6608ce38f39cf330fba466edcf92cc22e29ba2d23b`；
- official query/gallery 与 T004 v1 一致；用户在 `reid_fbh` 中完成重建、磁盘 `--check` 和 18 项单元测试，全部通过；
- B006（train-derived dev split）关闭。

T006-C 已验收事实：

- 项目自有 MoRe Dataset/DataLoader、train-only PID relabel、PK sampler 和确定性 dev/official loader 已实现；
- 真实 train batch 为 `[4,3,256,128]`，2 个 PID 各 2 张，所有 metadata 与图像对齐、数值有限；
- evaluator 只在同 pair 内检索，per-pair、query-weighted 和 pair-macro 聚合已由用户手算与程序样例双重验证；
- query 加权 Rank-1/mAP 为 `2/3`、`5/6`，pair 宏平均为 `1/2`、`3/4`；
- 用户运行真实数据审计、人工 evaluator 审计和 10 项针对性测试，全部通过；official test 没有用于指标计算或调参。

T006-D 已验收事实：

- S001 在 `cuda:0` 完成真实 batch 的 DeiT-Small global forward、ID/triplet loss、backward 和一次 Adam step，关键梯度、loss 和 dev feature 全部有限；
- tiny dev 覆盖六 pair、每 pair 两个 PID，共 23 query/20 gallery，同 pair evaluator 完整运行；指标只是 smoke，不得进入论文表格；
- CUDA 峰值 allocated/reserved 为 `460.90/568.00 MiB`，Adam step 是最高点；batch 4 在本地可行，单 epoch 纯计算下界粗测约 9.09 分钟；
- T007 完整训练优先服务器，暂定至少 8 GiB、12 GiB 更稳妥，目标服务器仍须先复验 smoke；
- 用户已解释梯度、smoke 指标证据边界与本地/服务器分工；最终 34 项 T006-B/C/D 合并测试全部通过。

## 3. 当前任务

### T007：首个可信 DeiT-Small global baseline

状态：进行中；T007-A 已提交 `7359e39`，T007-B/S002 已提交 `7d52820`，T007-C/S003 已在远端 commit `a11495b` 通过，当前准备冻结正式训练运行条件。

任务文件：`docs/tasks/T007.md`。

固定范围：

- 唯一模型为 DeiT-Small global，禁用 JPM、SIE、re-ranking 和候选创新模块；
- 使用 `MORE-A2B-PERPAIR-v2`，只用 train/dev 开发，official test 仅在配置冻结后的预定里程碑运行；
- 先实现训练、精确恢复和独立评测，再做本地 S002 overfit；
- S002 通过后才核验服务器资源并运行目标 batch 的 S003；
- S003 通过后才运行 seed 42/43/44 的 E001～E003；
- 用户按零服务器经验接受指导，不要求预先会 SSH、传输、后台任务或断点恢复；付费或借用资源仍由用户最终确认。

T007 的目标是产生第一个可信 baseline 和 T008 可复用的固定权重，不验证遮挡问题或候选创新点。

T007-A 已确认：

- 冻结配置真实控制 T007 的预处理、模型、loss、optimizer 和评测边界，而不是只作说明文件；
- 项目自有训练入口支持 epoch-0 dev、每 epoch 原子 checkpoint、每 10 epoch 归档与 dev 选择；
- checkpoint 保存并恢复 model、optimizer、scheduler、AMP scaler、epoch/global step、best metric、配置/协议指纹、Git 与随机状态；
- 独立评测入口复用同-pair evaluator，official test 需要显式冻结确认；
- 44 项 T006-B/C/D + T007-A 测试通过；真实预训练模型构造为 384 维、1,529 类且 JPM/SIE/re-ranking 关闭；
- 证据：`reports/t007a_infrastructure.json`。该结果不证明 S002、完整训练收敛或 baseline 性能。

T007-B 已确认：

- 固定 2P2K 共 4 张真实 MoRe train 图像，使用确定性预处理；
- 共 60 个真实 optimizer updates，第 30 步后通过磁盘 checkpoint 重建并恢复全部训练状态；
- 末 5 步/前 5 步平均 loss 比不高于 0.5，末 5 步 ID accuracy 不低于 0.75；
- 检查 patch embedding、分类器、完整恢复和独立 checkpoint 加载；
- 结果只属于 S002 工程 smoke，不计算 dev/official 指标，不进入论文主表。

S002 首次运行在 step 30 后因 RNG state 被 `map_location=cuda` 移到 GPU 而阻塞；前 30 步 loss/accuracy 正常，但未完成恢复和后 30 步，因此不能验收。失败证据保留在 `reports/t007_s002.json`。修复仅在恢复时把 CPU/CUDA generator state 转回 CPU ByteTensor，没有改变模型、样本、loss、optimizer、步数或通过阈值。

S002 retry1 已通过，证据为 `reports/t007_s002_retry1.json`：

- 固定 2P2K batch 为 `[4, 3, 256, 128]`，60 次 optimizer update 的 loss 均有限；
- 前 5 步平均总 loss 为 `6.081030`，末 5 步为 `0.000002146`，比值为 `3.53e-7`；末 5 步平均 ID accuracy 为 `1.0`；
- patch embedding、分类器和完整模型参数均发生变化；
- 第 30 步恢复后的 model、optimizer、scheduler、AMP scaler 与 Python/CPU/CUDA RNG 状态逐项一致；
- 最终 checkpoint 的独立严格加载与 step 60 模型逐值一致；本地峰值 allocated 显存为 `720.64 MiB`；
- 该结果只关闭本地 overfit/resume smoke，不证明 full-dev、official test、batch-64 服务器可行性或方法效果。

## 4. G0 阻塞清单

| ID | 阻塞 | 影响 | 计划处理 |
|---|---|---|---|
| B001 | 已关闭：最小依赖已冻结，`torch._six` 兼容补丁通过检查 | — | T006-A 通过 |
| B002 | 已关闭：官方预训练权重来源、大小、SHA256 与加载结果完整 | — | T006-A 通过 |
| B003 | 已关闭：MoRe Dataset/DataLoader、PK sampler 与 metadata 对齐已通过真实 batch 审计 | — | T006-C 通过 |
| B004 | 已关闭：evaluator 已通过人工手算样例与负向测试 | — | T006-C 通过 |
| B005 | 已关闭：per-pair、query-weighted 与 pair-macro 聚合已冻结并验证 | — | T006-C 通过 |
| B006 | 已关闭：train-derived dev split 与协议 v2 已确定性冻结并通过用户复验 | — | T006-B 通过 |
| B007 | 已关闭：89 文件 vendor snapshot、MIT 许可证、commit 与本地补丁已记录 | — | T006-A 通过 |
| B008 | 已关闭：S001 已记录分阶段显存、单步耗时和算力建议 | — | T006-D 通过 |

## 5. 近期任务队列

### T007：首个可信 DeiT-Small global baseline

类型：L+R。

唯一模型：DeiT-Small global。

计划交付：冻结配置、训练/恢复/独立评测入口、本地与服务器 smoke、三个 seed 的完整训练、dev/official 指标、六 pair 明细、两种聚合、运行环境和成本记录。

服务器决策：AutoDL 单卡 RTX 4090D 24GB 按量实例已验证目标 batch 64、AMP、显存、吞吐和精确恢复。正式训练继续使用该实例与冻结配置；实例只在运行和回收证据时开机，不用于等待本地分析或盲目重跑。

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
| 基座来源与依赖 | 已验证 | vendor、许可证、兼容补丁、最小依赖与预训练权重已通过 T006-A |
| MoRe loader | 已验证 | T006-C：真实 train/dev batch、PK 采样、relabel 与 metadata 对齐通过 |
| 指标实现 | 已验证 | T006-C：同 pair 检索、多正样本 AP 和两种聚合通过手算与测试 |
| dev split | 已验证 | T006-B：1,529 train IDs / 384 dev IDs，确定性重建通过 |
| 单批次端到端链路 | 已验证 | T006-D：cuda forward/loss/backward/Adam step/tiny-dev eval 通过 |
| baseline | 0 个 | 尚无论文实验结果 |
| 遮挡现象证据 | 0 | 尚未运行诊断 |
| 方法证据 | 0 | 不允许声称有效 |
| 创新性判断 | 初步高风险 | AMLFF-Net 等构成碰撞预警；用户尚未阅读，全文矩阵留待 T009 |
| 多模态 | 未激活 | 不在当前主线 |

## 7. 下一次状态更新条件

T007-C/S003 已确认：

- 方案 A（身边合法可用服务器）已核实不可得，停止继续协调；
- 方案 B 已创建 AutoDL 单卡 RTX 4090D 24GB 按量实例：16 vCPU、80GB RAM、30GB 系统盘、免费50GB数据盘、Miniconda/Python 3.10/Ubuntu 22.04/CUDA 11.8，价格 `1.88元/小时`；
- 有卡模式只在 GPU 运行期间开启；无卡模式可用于迁移、读取证据和维护。实例未扩容数据盘；SSH 密码和凭据不进入仓库或聊天；
- S003 代码与 AutoDL runbook 已提交为 `a11495b`，远端以同一 clean commit 运行；
- 本地上传归档已生成：`transfer/t007/more-final-version.tar.gz`，628.74 MiB、17,691 entries、SHA256 `D5EE7B77F6F677D15AB6CFFE5889C42939C5089C85E3170170A0A4D018C99097`；该文件被 Git 忽略；
- 无卡模式只用于迁移和读取证据；该模式曾枚举宿主机12张GPU，不能作为资源核验。正常有卡模式下 `nvidia-smi -L` 与 PyTorch 均只见1张 RTX 4090D，单卡隔离检查通过；
- S003 使用 16P4K、`[64,3,256,128]`、AMP，在 18 次真实 optimizer update 中完成 step 13 磁盘恢复与 step 18 独立严格加载；所有恢复状态和 RNG 检查通过；
- 峰值 allocated/reserved 显存为 `2380.68/2664.00 MiB`，24GB 显存余量充分；15个计时 update 的综合吞吐为 `344.53 images/s`；
- 训练计算下界约为 `22.66 s/epoch`、`0.755 h/seed`、`1.42元/seed`，三 seed 约 `2.27 h/4.26元`；该估计不含启动、full-dev、checkpoint I/O、传输、失败和空闲时间，不能当最终账单；
- AMP 在 warmup 中发生3次非有限梯度重试，动态 scale 降至8192后成功完成实际更新；没有 NaN/Inf loss 或未恢复状态；
- 远端 shell 的 `OMP_NUM_THREADS` 值非法，且报告记录 detached HEAD（commit 精确但 branch 为空）。二者不推翻 S003；E001 前固定合法线程值并切回跟踪 `origin/main` 的本地 `main`，再做一次只读 preflight；
- S003 不计算 dev/official 指标且不能进入论文表格。下一步是冻结 E001～E003 正式运行与回收流程，不启动候选创新模块。
- T007-D 正式运行护栏已准备：E001/E002/E003 固定 seed 42/43/44；付费训练要求 clean `main`、恰好1张可见GPU，并逐项匹配无卡 preflight 的 commit/config/protocol/weight/seed；
- 新增正式操作手册，E001 使用 `nohup` 后台完成120 epochs、同一 best checkpoint 两次独立 full-dev 复评，并在成功或失败后自动关机；不触碰 official test；
- 当前下一步是提交并推送正式运行护栏，在 AutoDL 无卡模式拉取新 commit 并只运行 E001 preflight；preflight 通过后才重新开启 GPU。
