# T007 AutoDL 迁移与 S003 操作手册

> 适用检查点：T007-C/S003。本文只用于服务器工程 smoke，不授权运行 E001～E003 或 official test。

## 1. 已冻结资源

- 平台：AutoDL；
- GPU：单卡 RTX 4090D 24GB；
- CPU/内存：16 vCPU / 80GB；
- 磁盘：30GB 系统盘 + 免费 50GB 数据盘；
- 镜像：Miniconda conda3、Python 3.10、Ubuntu 22.04、基础 CUDA 11.8；
- 计费：按量 `1.88 元/小时`；
- 项目运行时：Python 3.10、PyTorch `2.6.0+cu124`、torchvision `0.21.0+cu124`、yacs `0.1.8`。

基础镜像的 CUDA 11.8 不替代项目运行时。PyTorch cu124 wheel 自带所需运行库；服务器 NVIDIA 驱动负责兼容。当前项目没有要用系统 Toolkit 编译的自定义 CUDA 扩展。

## 2. 计费边界

- 编写代码、压缩本地数据时实例保持关机；
- clone、上传、解压和安装优先使用无卡模式；
- 只有环境与文件检查通过后才正常开 GPU；
- S003 结束立即关机，不能让空闲 GPU 等待分析；
- 只能点“关机”，不能点“释放实例”；关机会释放 GPU，但保留实例数据，释放实例会删除数据；
- 不扩容数据盘，不购买包日/包周，不开放额外端口。

## 3. 本地上传前准备

在 Windows PowerShell 的项目根目录执行：

```powershell
New-Item -ItemType Directory -Force .\transfer\t007
tar -czf .\transfer\t007\more-final-version.tar.gz -C .\MoRe "MoRe - Final Version"
Get-FileHash .\transfer\t007\more-final-version.tar.gz -Algorithm SHA256
Get-FileHash .\weights\deit_small_distilled_patch16_224-649709d9.pth -Algorithm SHA256
```

预训练权重的预期 SHA256：

```text
649709d94f9fd790ea86c16f99d788e709b86a1f64315a19d887895f9948fb09
```

`transfer/`、数据和权重不进入 Git。

当前已生成的上传归档为 `628.74 MiB`、17,691 个 tar entries，SHA256：

```text
D5EE7B77F6F677D15AB6CFFE5889C42939C5089C85E3170170A0A4D018C99097
```

## 4. 无卡模式配置

从 AutoDL 控制台复制 SSH 登录指令。不要把密码、私钥或 token 写入仓库或聊天。首次连接只在主机名和端口与控制台一致时接受主机指纹。

远端目标目录固定为：

```text
/root/autodl-tmp/ReID_FBH
```

在远端无卡终端执行：

```bash
cd /root/autodl-tmp
git clone https://github.com/flackoye/ReID_FBH.git
cd ReID_FBH
git status --short
git log -1 --oneline
```

正式上传命令需要把 `<PORT>` 和 `<HOST>` 替换为 AutoDL 控制台 SSH 指令中的端口与主机名，在本地 PowerShell 执行：

```powershell
scp -P <PORT> .\transfer\t007\more-final-version.tar.gz root@<HOST>:/root/autodl-tmp/
scp -P <PORT> .\weights\deit_small_distilled_patch16_224-649709d9.pth root@<HOST>:/root/autodl-tmp/
```

上传后在远端执行：

```bash
cd /root/autodl-tmp/ReID_FBH
mkdir -p MoRe weights
tar -xzf /root/autodl-tmp/more-final-version.tar.gz -C MoRe
mv /root/autodl-tmp/deit_small_distilled_patch16_224-649709d9.pth weights/
source /root/miniconda3/etc/profile.d/conda.sh
conda create -p /root/autodl-tmp/envs/reid_fbh python=3.10 -y
conda activate /root/autodl-tmp/envs/reid_fbh
python -m pip install --no-cache-dir -r requirements/t006-runtime.txt
python tools/build_more_protocol_v2.py --check
python tools/audit_t006_environment.py --device cpu --output outputs/t007/S003/preflight_cpu.json
git status --short
```

预期 `git status --short` 为空；`outputs/`、`weights/`、`MoRe/` 均被忽略。若不为空，停止，不开 GPU。

## 5. 正常 GPU 模式核验

退出无卡模式并关机，再从控制台正常开机。若原 GPU 暂无库存，等待或迁移到同规格 4090D；不得静默换成更小显存或更改 batch。

SSH 登录后执行：

```bash
cd /root/autodl-tmp/ReID_FBH
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/reid_fbh
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
git status --short
```

必须看到 PyTorch `2.6.0+cu124`、compiled CUDA `12.4`、CUDA available 为 `True`、单卡 4090D，且 Git worktree 干净。

## 6. S003

S003 固定执行：3 次 warmup update、10 次计时 update、磁盘 checkpoint 重建恢复、5 次恢复后 update。每个 batch 必须为 16P4K 共64张图。它不运行 full-dev 或 official test。

运行前只需能够回答：

1. 16P4K 对应多少张图，`images` 的预期 shape 是什么？
2. 3 次 warmup 加10次计时后 checkpoint 的 `global_step` 应是多少；恢复后再更新5次最终是多少？
3. 为什么 S003 推算的费用只是训练计算下界，不能当最终账单？

不要求用户编写训练器或记忆命令；答案用于确认即将付费执行的操作和证据边界。

在 `tmux` 中执行：

```bash
tmux new -s s003
cd /root/autodl-tmp/ReID_FBH
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/reid_fbh
export OMP_NUM_THREADS=1
python tools/run_t007_server_smoke.py
```

需要离开而不中止任务时按 `Ctrl+B`，松开后按 `D`。重新进入：

```bash
tmux attach -t s003
```

出现 `status: pass` 后立即从控制台关机，不释放实例。若出现 OOM、non-finite、`fail` 或 `blocked`，保留日志并关机，不连续盲跑。

## 7. 回收证据

在本地 PowerShell 下载紧凑报告；端口和主机使用控制台值：

```powershell
scp -P <PORT> root@<HOST>:/root/autodl-tmp/ReID_FBH/reports/t007_s003.json .\reports\
```

原始日志和 checkpoint 留在被 Git 忽略的远端目录，报告记录其 SHA256。S003 通过后由 AI 审查显存、吞吐、AMP、恢复和训练成本下界，再决定是否冻结 E001～E003 的服务器配置。
