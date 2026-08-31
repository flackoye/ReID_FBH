# T007 E001～E003 正式训练操作手册

> 适用阶段：T007-D 与 T007-E。本文只运行冻结的 DeiT-Small global baseline；禁止启用 JPM、SIE、re-ranking、候选创新模块或 official test。

## 1. 固定实验合同

| 实验 | seed | 模型与配置 | 开发集选择规则 |
|---|---:|---|---|
| E001 | 42 | `configs/more/deit_small_global_baseline.yml` | full-dev query-weighted mAP 最高；并列取更早 epoch |
| E002 | 43 | 同一配方，只改变 seed | 同上 |
| E003 | 44 | 同一配方，只改变 seed | 同上 |

三个实验必须保留全部结果。E001 的 dev 曲线不得用于修改 E002/E003 配方；三个 seed 与 checkpoint 选择均冻结后，才能进入 official-test 里程碑。

## 2. 无卡模式预检

首次只准备 E001。在 AutoDL 无卡模式中执行：

```bash
cd /root/autodl-tmp/ReID_FBH
git status --short
git switch main
git pull --ff-only origin main
git log -1 --oneline

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/reid_fbh
export OMP_NUM_THREADS=1

python tools/preflight_t007_formal.py --experiment-id E001
cat outputs/t007/E001/preflight.json
```

硬性要求：

- `git status --short` 无输出；
- 分支为 `main`，commit 与刚刚从 `origin/main` 拉取的 commit 一致；
- E001 seed 为42；
- 数据、协议、配置和权重哈希通过；
- 剩余磁盘不少于15 GiB；
- preflight 明确记录未开始训练、未计算 dev/official 指标。

预检报告位于被 Git 忽略的 E001 输出目录。正式训练器会再次核对 experiment ID、seed、commit、配置、协议和权重；任一变化都会拒绝付费运行。

## 3. E001 有卡运行前核验

从控制台关掉无卡模式，再正常有卡开机。SSH 登录后执行：

```bash
cd /root/autodl-tmp/ReID_FBH
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/reid_fbh
export OMP_NUM_THREADS=1

nvidia-smi -L
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0))"
git branch --show-current
git log -1 --oneline
git status --short
```

必须看到：PyTorch `2.6.0+cu124`、compiled CUDA `12.4`、恰好1张 RTX 4090D、分支 `main`、与无卡 preflight 相同的 clean commit。

## 4. 后台训练、两次独立 dev 复评与自动关机

E001 的输出目录已由 preflight 创建。执行下面整段命令：

```bash
nohup bash -lc '
set -euo pipefail
trap "/usr/bin/shutdown" EXIT
cd /root/autodl-tmp/ReID_FBH
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/reid_fbh
export OMP_NUM_THREADS=1

python tools/train_more_baseline.py \
  --experiment-id E001 \
  --seed 42 \
  --output-dir outputs/t007/E001

python tools/evaluate_more_checkpoint.py \
  --checkpoint outputs/t007/E001/best.pt \
  --seed 42 \
  --split dev \
  --output outputs/t007/E001/dev_repeat1.json

python tools/evaluate_more_checkpoint.py \
  --checkpoint outputs/t007/E001/best.pt \
  --seed 42 \
  --split dev \
  --output outputs/t007/E001/dev_repeat2.json
' > outputs/t007/E001/console.log 2>&1 < /dev/null &

echo $! > outputs/t007/E001/nohup.pid
cat outputs/t007/E001/nohup.pid
```

这条命令具有以下行为：

- SSH 断开不会终止任务；
- 训练成功后依次独立评测同一 `best.pt` 两次；
- 任一阶段成功或失败，shell 退出时都会调用 AutoDL 的 `/usr/bin/shutdown` 关机；
- 不运行 official test；
- 控制台输出进入 `outputs/t007/E001/console.log`。

查看进度：

```bash
tail -f outputs/t007/E001/console.log
```

退出 `tail` 使用 `Ctrl+C`，不会停止后台训练。禁止使用 `kill -9`、删除输出或在同一目录再次启动第二个 E001。

## 5. 中断与失败

若平台或网络中断，先保留：

- `last.pt`；
- `events.jsonl`；
- `summary.json`；
- `failure.json`（若存在）；
- `console.log`。

不要直接重跑原命令。只有在确认 checkpoint、commit、配置和协议仍一致后，才使用显式 `--resume outputs/t007/E001/last.pt` 恢复。恢复仍必须在同一 clean commit 上执行；若代码 commit 已变化，该正式运行不能接续。

## 6. E001 回收与验收

实例自动关机后，可用无卡模式读取：

```bash
cd /root/autodl-tmp/ReID_FBH
cat outputs/t007/E001/summary.json
tail -n 80 outputs/t007/E001/console.log
sha256sum outputs/t007/E001/best.pt
ls -lh outputs/t007/E001
```

E001 暂定有效必须同时满足：

- 120 epochs 完成，无未处理异常或 NaN/Inf；
- 训练后的 best full-dev query-weighted mAP 高于 epoch 0；
- 两次独立 dev 报告的完整指标逐值一致；
- 六个 pair、query-weighted 和 pair macro 均存在；
- checkpoint、日志、配置快照、commit 和哈希可追溯。

完成 E001 审查前不启动 E002/E003。审查 E001 只用于发现运行有效性问题，不允许根据结果调配方或挑 seed。

## 7. 后续 seed 与 official-test 闸门

E002/E003 分别固定 seed 43/44，使用独立输出目录与各自 preflight。运行方式与 E001 相同，但每次由 AI 根据上一运行的完整证据给出精确命令，避免手工替换遗漏。

三个 seed 均完成、best checkpoint 冻结且独立 dev 复评确定后，才发布 official-test 命令。任何 official-test 结果都不得回流修改配置或 checkpoint 选择。
