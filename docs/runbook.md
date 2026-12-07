# RoboTwin + OpenVLA-OFT/SF/GeoForesight 实验执行手册

> 面向接手实验的同学。本文合并当前代码协议、环境/数据准备、训练与验证命令、已有结果和排错记录。
>
> **当前正式协议：第三人称单视角 + 14 维 proprio；v4/v5 的 future loss 系数为 0.25。**
>
> 当前代码已有本地提交，但尚未 push。新协议已通过静态检查和 10 个单元测试；由于 GPU 随后被回收，`proprio=True + future=0.25` 的真实 GPU 复验尚未完成。旧的无 proprio、future=0.5 smoke 只能证明工程链路可运行，不能当作新协议正式结果。

---

## 0. 先确认实验定义

### 0.1 六任务

- `beat_block_hammer`
- `click_alarmclock`
- `lift_pot`
- `place_fan`
- `place_phone_stand`
- `stack_bowls_two`

每个任务单独训练、单独保存 checkpoint、分别评测，不训练一个六任务混合 checkpoint。

### 0.2 数据与训练协议

- 每任务使用官方 50 条 clean demos，不把 randomized demos 用于训练。
- 第三人称单视角 + 语言指令 + 14 维 proprio，不使用 wrist 图像。
- 25 步、14 维 action chunk。
- 默认 global batch 8：4 卡 × 每卡 batch 1 × 梯度累积 2。
- 正式目标约 100k steps。

**GPU 数量不同时必须调整并行配置：** 保持 `NPROC × BATCH_SIZE × GRAD_ACCUM = 8`。每卡 batch 1 时，1/2/4/8 卡分别使用梯度累积 8/4/2/1，并同步修改 `NPROC`。`prepare_v4_cache.sh` 默认按 GPU 0–3 做 4 shard，卡数不同也需要修改 shard 数和循环，不能直接照搬。
- Easy/clean 与 Hard/randomized 是两种评测设置，不是两套训练数据混合。

论文依据：[JEPA-VLA 第 4.2 节](https://arxiv.org/html/2602.11832v1#S4.SS2)明确写到 RoboTwin2.0 使用官方 50 clean trajectories、batch size 8、约 100k steps。单视角有明确依据；proprio 按当前实验决定开启。

### 0.3 四个方法的差异

| 方法 | current-frame SF | future 分支 | loss 权重 |
|---|---|---|---|
| OFT | 关闭 | 关闭 | 仅 action L1；align 系数 0 |
| 原版 SF | 在线开启 | 关闭 | action + `0.5 × align` |
| v4 | 默认关闭 | `single`，只监督 `t+8` | action + `0.25 × future` |
| v5 | 默认关闭 | `step`，监督 `t+1...t+8` | action + `0.25 × future` |

v4/v5 均使用单视角 16 个 action-conditioned future tokens、VLA 第 24 层、`8×8` 缓存网格、残差目标和 change weighting。

**对照实验必须保持数据、步数、global batch、相机、proprio 和 action chunk 一致。**

### 0.4 当前 50 demos 的实际划分

当前训练器没有原生 val split 时，会把最后 8 条留作 validation：

```text
50 demos = 42 条训练 + 8 条 validation
```

因此“每任务 50 clean”是数据来源协议，**当前 smoke 并非 50 条全部用于梯度训练**。如果正式实验要求 50 条全部训练，需要先确定独立 validation 来源，再修改划分策略；不要无意识地按 42 条完成正式对比。

---

## 1. 代码、硬件与存储

### 1.1 获取完整代码

当前相关提交：

```text
主项目：4671aa3 feat: add RoboTwin OpenVLA training pipeline
RoboTwin：a07dff4 feat: align RoboTwin OFT deployment protocol
```

两个提交都只在本地，**其他机器不能仅凭公开仓库 checkout 到这些内容**。需要交付：

- 完整的 `geoforesight/` 工作目录，包含 `robotwin/third_party/RoboTwin` 及其 `.git`；或
- 主项目与 RoboTwin 各自的 bundle/patch。

主项目路径：

```bash
export ROOT=/root/rivermind-data
export PROJECT=$ROOT/geoforesight/robotwin
export ENV=$ROOT/envs/robotwin-oft
export PY=$ENV/bin/python
cd "$PROJECT"
```

当前脚本把 `ROOT` 固定为 `/root/rivermind-data`。如需迁移路径，必须统一修改脚本，不能只移动一部分文件。

目录说明：

```text
robotwin/
├── third_party/RoboTwin       # 官方 stable_2.0 + 本地部署适配
├── src/openvla_sf             # 训练、RLDS、VGGT、GeoHead、测试
├── scripts                    # 环境、数据、缓存、训练、评测入口
├── configs                    # 六任务协议与单任务配置
├── docs                       # 协议和迁移说明
├── data                       # RLDS、VGGT 缓存，不入 Git
├── runs                       # checkpoint，不入 Git
├── logs                       # 日志，不入 Git
└── checkpoints                # 下载权重，不入 Git
```

### 1.2 已验证硬件环境

- 4×NVIDIA L20，sm_89，每卡约 46GB；不是原先预期的 L40。
- PyTorch 2.2.0 + CUDA 12.1。
- 编译容器内存上限为 16GB，因此 CUDA 扩展必须低并发编译。
- 训练时四卡各约 37GB 显存，能放入当前 46GB L20。

### 1.3 存储规划

参考实测：

- OpenVLA-7B：约 15GB。
- VGGT：约 4.7GB。
- 六任务 RLDS：约 2.43GB。
- RoboTwin assets 解压后：约 16GB。
- `beat_block_hammer` 单视角 VGGT 缓存：约 714MB、50 episodes、5682 frames。
- 每个 merged run：实测约 19GB。

估算：

```text
六任务单方法 merged：约 114GB
六任务四方法 merged：约 456GB
```

**不要无计划保留全部 merged 权重。** 当前磁盘剩余约 101GB，不足以保存六任务单方法的全部 merged run。正式实验前必须确定“保留组件、按需 merged、评测后清理”的策略。

---

## 2. 网络、代理与 WandB

所有下载、缓存、日志和模型写入都保留在 `/root/rivermind-data`。

如果服务器访问 Hugging Face、GitHub 或 WandB 受限，可使用本地 Mihomo。先由负责人提供可用的 `config.yaml`，不要把订阅 URL、API key 或代理配置提交到 Git。

```bash
cd "$ROOT/clash"
./mihomo -d . > "$ROOT/logs/mihomo.log" 2>&1 &

export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=127.0.0.1,localhost
```

WandB：

```bash
export HOME="$ROOT/home"
export WANDB_DIR="$PROJECT/logs/wandb"
export WANDB_CONFIG_DIR="$ROOT/config/wandb"
export WANDB_CACHE_DIR="$ROOT/cache/wandb"
export WANDB_ENTITY=sacara
export WANDB_API_KEY=<向负责人获取，不要写入文档或 Git>

mkdir -p "$WANDB_DIR" "$WANDB_CONFIG_DIR" "$WANDB_CACHE_DIR"
"$PY" -m wandb login --relogin "$WANDB_API_KEY"
```

WandB 直连曾返回 403，使用代理后认证成功。若遇到 403，先检查网络，不要直接改成 offline。

---

## 3. 环境准备

### 3.1 创建 OpenVLA-OFT 环境

确认 `conda` 可用；当前机器为 `/opt/conda/bin/conda`。

```bash
cd "$PROJECT"
export CONDA=/opt/conda/bin/conda
bash scripts/prepare_oft_env.sh
```

该脚本创建 Python 3.10 环境并安装 PyTorch、OpenVLA-OFT 和 RLDS 依赖。

它还需要本地 flash-attn wheel：

```text
/root/rivermind-data/cache/wheels/
flash_attn-2.5.5+cu122torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

如果迁移到新机器，必须提供与该文件名完全匹配的 wheel，不要随意换成不兼容版本。

### 3.2 安装仿真运行时和 assets

```bash
cd "$PROJECT"
export CONDA=/opt/conda/bin/conda
export MAX_JOBS=1
bash scripts/prepare_robotwin_runtime.sh
```

该脚本完成：

- RoboTwin Python requirements。
- PyTorch3D stable。
- cuRobo v0.7.8。
- 独立 CUDA 12.1 工具链。
- `warp-lang==1.12.0`、`setuptools==69.5.1`。
- RoboTwin assets 下载与解压。

**不要只用 PyPI 的 `nvidia-cuda-nvcc-cu12==12.1.105`：** 当前实测该 wheel 只有 `ptxas`，没有完整 `nvcc`。脚本使用 Conda 安装完整工具链，并固定：

```text
cuda-nvcc=12.1.105
cuda-cudart-dev=12.1.105
cuda-cudart=12.1.105
cuda-version=12.1
```

assets 使用 `hf-mirror.com + aria2c` 多连接断点续传。官方 CDN 曾停滞，切换后恢复。

### 3.3 环境自检

```bash
export PYTHONPATH="$PROJECT/third_party/RoboTwin:$PROJECT/third_party/RoboTwin/script"
export LD_LIBRARY_PATH="$ROOT/envs/cuda-12.1/lib:${LD_LIBRARY_PATH:-}"

"$PY" -m pip check
"$PY" - <<'PY'
import torch
import sapien
import curobo
import pytorch3d
import eval_policy
from curobo.curobolib import (
    geom_cu,
    kinematics_fused_cu,
    lbfgs_step_cu,
    line_search_cu,
    tensor_step_cu,
)
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
print('SAPIEN/cuRobo/PyTorch3D/eval_policy imports: OK')
PY
```

注意先 `import torch`，再加载 cuRobo 原生扩展；否则可能出现 `libc10.so: cannot open shared object file`。

单元测试：

```bash
cd "$PROJECT/src/openvla_sf"
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 "$PY" \
  -m unittest discover -s geoforesight/tests -p 'test_*.py' -v
```

预期：`Ran 10 tests` 和 `OK`。

渲染与 cuRobo 是不同检查。模块导入成功不代表 Vulkan 可用。

---

## 4. 模型权重准备

需要两个本地基座：

```text
$ROOT/models/openvla-7b
$ROOT/models/vggt/model.pt
$ROOT/models/vggt_model.pt -> vggt/model.pt
```

如果尚未下载：

```bash
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT=https://hf-mirror.com

"$PY" - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
root = Path('/root/rivermind-data')
snapshot_download('openvla/openvla-7b', local_dir=root / 'models/openvla-7b')
snapshot_download(
    'facebook/VGGT-1B',
    local_dir=root / 'models/vggt',
    allow_patterns=['model.pt'],
)
link = root / 'models/vggt_model.pt'
if not link.exists():
    link.symlink_to(Path('vggt/model.pt'))
PY
```

检查：

```bash
ls -lh "$ROOT/models/openvla-7b/config.json"
ls -lh "$ROOT/models/vggt_model.pt"
```

当前没有采用社区 `s1ghhh` 三视角 OFT checkpoint 作为 baseline。正式 OFT baseline 从上述 `openvla-7b` 按本协议自行训练。

---

## 5. 数据集准备

### 5.1 下载六任务 RLDS

```bash
cd "$PROJECT"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT=https://hf-mirror.com
"$PY" scripts/download_robotwin_data.py
```

数据源：`jellyho/robotwin2_rlds`，只下载六任务，不下载完整 50 任务集合。

确认：

```bash
ls "$PROJECT/data/rlds"
```

应包含六个 `robotwin_<task>` 目录。每任务 50 episodes，当前合计约 2.43GB。数据转换已处理：

- `joint_action -> action`
- 逐轨迹语言指令
- `joint_state` 14 维 proprio
- 第三人称 `image`
- cache episode/frame/crop metadata

### 5.2 OFT 和原版 SF 不需要离线缓存

OFT 可直接训练；原版 SF 在 forward 中在线运行 current-frame VGGT 对齐，不读取 v4/v5 的 future cache。

### 5.3 v4/v5 必须先提取 VGGT 缓存

先做 1 episode 小缓存：

```bash
cd "$PROJECT"
DATASET_NAME=robotwin_beat_block_hammer \
MAX_EPISODES=1 GPU_ID=0 VGGT_BATCH_SIZE=4 \
bash scripts/prepare_v4_cache.sh
```

预期特征形状：

```text
F: [T, 1, 8, 8, 2048]
P: [T, 1, 8, 8, 3]
```

小缓存只用于 reader 验证，不能直接用于正式训练。

再做完整缓存：

```bash
cd "$PROJECT"
DATASET_NAME=robotwin_beat_block_hammer \
VGGT_BATCH_SIZE=4 \
bash scripts/prepare_v4_cache.sh
```

脚本使用四卡 shard，生成：

```text
data/vggt_cache/robotwin_beat_block_hammer/index.json
data/vggt_cache/robotwin_beat_block_hammer/rlds_index.json
data/vggt_cache/robotwin_beat_block_hammer/robotwin_beat_block_hammer__traj_0000...
```

当前已完成 `beat_block_hammer` 全量验证：50 episodes、5682 frames、约 714MB，所有 RLDS episode key 和 cache 帧数一一匹配。**其余五任务缓存尚未提取，需要逐任务重复该命令并修改 `DATASET_NAME`。**

缓存校验：

```bash
cd "$PROJECT/src/openvla_sf"
PYTHONPATH=. "$PY" geoforesight/verify_cache.py \
  --cache_dir "$PROJECT/data/vggt_cache" --full --demo_reader
```

必须看到 `All checks passed.`。

如果正式训练报 `RLDS/cache episode mismatch`，先检查 `rlds_index.json` 的轨迹顺序和帧数，不要直接训练绕过。finalizer 已改为按 `traj_0000...0049` 数值排序。

---

## 6. 先跑 smoke，再考虑正式训练

### 6.1 通用设置

```bash
cd "$PROJECT"
export WANDB_ENTITY=sacara
export NPROC=4
export STEPS=100
export VAL_FREQ=25
export DATASET_NAME=robotwin_beat_block_hammer
```

当前训练器为 0-based：`STEPS=100` 的日志编号是 0–100，即 101 次 optimizer update。这是现有语义，不是漏跑一步。

每个 run 都应检查：

- `[train forward]` 有 action/align/future/total。
- `[train step]` 的 `gradient_norm` 全部有限且非零。
- `[validation]` 在 25/50/75/100 出现。
- 最后保存 merged model 和各组件。
- WandB 在线 run 可访问。

### 6.2 OFT

```bash
RUN_ID=oft_robotwin_beat_block_hammer_smoke100_$(date +%Y%m%d_%H%M%S) \
bash scripts/train_oft.sh
```

预期：`align=off future=off total=<action>`。

### 6.3 原版 SF

```bash
RUN_ID=sf_robotwin_beat_block_hammer_smoke100_$(date +%Y%m%d_%H%M%S) \
bash scripts/train_sf.sh
```

预期：`future=off`，并有 `align`、`align_weighted=0.5×align`。

### 6.4 v4

先确认该任务完整缓存存在，再运行：

```bash
RUN_ID=v4_robotwin_beat_block_hammer_smoke100_$(date +%Y%m%d_%H%M%S) \
bash scripts/train_v4.sh
```

预期：`align=off`，`future_weighted=0.25×future`。

### 6.5 v5

```bash
RUN_ID=v5_robotwin_beat_block_hammer_smoke100_$(date +%Y%m%d_%H%M%S) \
bash scripts/train_v5.sh
```

除总 future loss 外，还应打印 `future_k1 ... future_k8`，且 `future_weighted=0.25×future`。

---

## 7. 验证脚本与 checkpoint 检查

### 7.1 保存训练日志

如需运行验证器，先保存日志和起始时间：

```bash
RUN_ID=v4_robotwin_beat_block_hammer_smoke100_$(date +%Y%m%d_%H%M%S)
LOG="$PROJECT/logs/${RUN_ID}.log"
START="$PROJECT/logs/${RUN_ID}.start"
date +%s > "$START"
DATASET_NAME=robotwin_beat_block_hammer STEPS=100 VAL_FREQ=25 RUN_ID="$RUN_ID" \
  bash scripts/train_v4.sh 2>&1 | tee "$LOG"
```

### 7.2 latest checkpoint：v4/v5 使用 `verify_dev.py`

```bash
cd "$PROJECT/src/openvla_sf"
PYTHONPATH=. "$PY" geoforesight/verify_dev.py \
  --run_dir "$PROJECT/runs/$RUN_ID" \
  --expected_steps 100 \
  --log "$LOG" \
  --start_time "$START"
```

它检查：

- latest checkpoint、LoRA、action head、proprio projector、future tokens、GeoHead。
- merged safetensors 是否存在且足够大。
- optimizer step 数量。
- 梯度是否有限且非零。
- 最终 validation 是否执行。
- total loss 是否有限。

**不要直接把它用于 OFT 或不带 future 组件的 SF checkpoint。**

### 7.3 `verify_smoke.py` 的适用限制

`geoforesight/verify_smoke.py` 要求：

- `<run>--N-1_chkpt` 和 `<run>--N_chkpt` 两套连续 step checkpoint。
- proprio/future/GeoHead 组件。
- 对应日志。

当前四个训练脚本默认 `save_latest_checkpoint_only=True` 且 `save_freq=STEPS`，只保存 final latest，**不能直接套用这个验证器，也不能用于纯 OFT。**

### 7.4 所有方法都要做的通用检查

```bash
RUN_DIR="$PROJECT/runs/$RUN_ID"
ls -lh "$RUN_DIR/dataset_statistics.json"
ls -lh "$RUN_DIR/action_head--latest_checkpoint.pt"
ls -lh "$RUN_DIR/proprio_projector--latest_checkpoint.pt"
ls -lh "$RUN_DIR/lora_adapter/adapter_model.safetensors"
ls -lh "$RUN_DIR/model.safetensors.index.json"

grep '\[train step\]' "$LOG"
grep '\[validation\]' "$LOG"
grep '\[train forward\]' "$LOG" | tail
```

SF 另查 `align_projector--latest_checkpoint.pt`；v4/v5 另查 `future_tokens` 和 `geo_head`。

如果只需快速检查 tensor：

```bash
"$PY" - <<'PY'
import torch
from pathlib import Path
run = Path('/path/to/run')
for path in run.glob('*--latest_checkpoint.pt'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state and all(torch.isfinite(v).all() for v in state.values()), path
    print(path.name, 'finite:', len(state), 'tensors')
PY
```

---

## 8. 正式训练 stats 与 validation stats

### 8.1 checkpoint 中的归一化 stats

`dataset_statistics.json` 是动作反归一化所需统计，不是 validation loss。

当前 RoboTwin 使用 ALOHA `BOUNDS` 归一化，包含 action 和 proprio 的 min/max 等统计。训练集划分后计算并保存，部署使用：

```text
unnorm_key = robotwin_<task_name>
```

例如 `robotwin_beat_block_hammer`。该文件必须与 checkpoint 一起保留，且训练/部署 key 必须一致。

### 8.2 训练日志/WandB 指标

WandB prefix 为 `VLA Train`，主要关注：

| 指标 | 含义 |
|---|---|
| `Action Loss` | action L1 |
| `Align Loss` | 原版 SF 的 current-frame cosine loss |
| `Align Loss Weighted` | `0.5 × Align Loss` |
| `Future Loss` | v4/v5 几何 future cosine loss |
| `Future Loss Weighted` | `0.25 × Future Loss` |
| `Future Loss K1...K8` | v5 各 horizon 分项 |
| `Total Loss` | action + 对应辅助 loss |
| `Gradient Norm` | 每次 optimizer update 的梯度范数，必须有限且非零 |
| `Learning Rate` | 当前学习率 |

日志打印示例：

```text
OFT: action=... align=off future=off total=...
SF:  action=... align=... align_weighted=... future=off total=...
v4:  action=... align=off future=... future_weighted=... total=...
v5:  action=... align=off future=... future_weighted=... future_k1=... ... future_k8=... total=...
```

### 8.3 validation 指标

终端格式：

```text
[validation] step=N batches=M action_loss=...
```

WandB prefix 为 `VLA Val`。

**这里打印的 `action_loss` 是 action L1，不是 total loss。**

- v4/v5：`geo=None`，不计算 future validation loss，因此没有 future val stats。
- SF：可计算 align 相关指标并写入 WandB，但终端标题仍为 action loss；横向比较时统一看 action L1。
- validation 波动很常见，不要只根据单个 step 判断方法优劣。
- 正式选择 checkpoint 时应结合 validation 趋势与真实 rollout，不能只看 train loss。

新协议尚无 GPU 复验结果，因此目前不能提供可信的正式 loss 合理区间。先要求有限、非 NaN、总体可学习，再根据同协议多 run 判断。

---

## 9. 正式长训命令与当前限制

### 9.1 单任务长训模板

例如 OFT：

```bash
cd "$PROJECT"
export WANDB_ENTITY=sacara
export DATASET_NAME=robotwin_beat_block_hammer
export STEPS=100000
export VAL_FREQ=1000
RUN_ID=oft_${DATASET_NAME}_$(date +%Y%m%d_%H%M%S) \
  bash scripts/train_oft.sh
```

SF/v4/v5 将脚本名替换即可；v4/v5 必须先有对应任务完整缓存。`STEPS=100000` 按当前 0-based 语义会产生 100001 次 update。

### 9.2 当前不能直接视为六任务全自动正式流水线

在正式长训前必须确认：

1. **定期保存：** 当前 `save_freq=STEPS`，只在最后保存；中间崩溃没有 checkpoint。
2. **断点续训：** 当前没有完整保存/恢复 optimizer、scheduler 状态，不是严格 resume。
3. **validation 频率：** 默认 25 太密，长训需类似 1000 的设置。
4. **缓存：** 其余五任务 VGGT 缓存尚未提取。
5. **存储：** 默认每个 run 都生成约 19GB merged，必须制定清理计划。
6. **数据划分：** 当前是 42 train + 8 val，若需 50 全训须先定独立 val。
7. **调度：** 没有六任务统一运行/失败恢复脚本。
8. **WandB：** 在线日志需要可用网络与代理。

因此，现有脚本适合单任务模板和 smoke；不要未经检查直接排六任务四方法 100k。

---

## 10. 部署推理与 RoboTwin 评测

### 10.1 先做渲染检查

```bash
cd "$PROJECT/third_party/RoboTwin"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=.:script
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
"$PY" script/test_render.py
```

必须看到 `Render Well` 才能继续。看到 `Render Error` 时，正式入口不会执行任何 trial。

### 10.2 cuRobo 独立 warmup

```bash
cd "$PROJECT/third_party/RoboTwin"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=.
"$PY" - <<'PY'
import torch
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
config = MotionGenConfig.load_from_robot_config(
    '/root/rivermind-data/geoforesight/robotwin/third_party/RoboTwin/assets/embodiments/aloha-agilex/curobo_left.yml',
    None,
    num_ik_seeds=1,
    num_graph_seeds=1,
    num_trajopt_seeds=1,
    interpolation_steps=100,
)
motion_gen = MotionGen(config)
motion_gen.warmup()
print('cuRobo MotionGen CUDA warmup: OK')
PY
```

### 10.3 部署配置

当前 `eval_oft.sh` 默认：

```text
num_images_in_input=1
use_proprio=True
num_open_loop_steps=25
ACTION_DIM=14
PROPRIO_DIM=14
```

OFT/SF/v4/v5 的旧 merged checkpoint 都已验证能对真实 RLDS 图像输出有限的 `(25,14)` 动作。新协议 checkpoint 仍需重新复验，不能只改开关后使用旧的无 proprio 权重。

### 10.4 正式 Easy/Hard 评测

单任务示例：

```bash
cd "$PROJECT"
CKPT=/path/to/merged_checkpoint

# Easy，100 trials
scripts/eval_oft.sh beat_block_hammer demo_clean "$CKPT" 7 0

# Hard，100 trials
scripts/eval_oft.sh beat_block_hammer demo_randomized "$CKPT" 7 0
```

官方 `eval_policy.py` 每次默认 100 trials。若使用 seeds 7/8/9，应明确是扩展为更多 trials 还是分配 trials，报告时不要混算。

主协议是每任务 Easy 100 + Hard 100。正式跑前先少量 rollout 验证，不要在渲染未通过时批量排队。

---

## 11. 常见问题与排错

### 11.1 `nvcc` 不存在

不要继续重试同一 pip wheel。使用 `scripts/prepare_robotwin_runtime.sh` 中的 Conda CUDA 12.1 工具链。经典 Conda 求解器很慢时，使用 `--solver=libmamba`。

### 11.2 `cuda_runtime_api.h` 缺失

安装并固定 `cuda-cudart-dev=12.1.105` 和 `cuda-cudart=12.1.105`，避免自动混入 CUDA 13.3 runtime。

### 11.3 编译进程直接 `Killed`

当前曾发生 cgroup `oom_kill`，不是源码兼容性错误。16GB 容器内不要并行编译 cuRobo 和 PyTorch3D，使用：

```bash
export MAX_JOBS=1
```

串行构建后两者均已成功。

### 11.4 `pkg_resources` 缺失

使用官方固定的：

```bash
"$PY" -m pip install setuptools==69.5.1
```

### 11.5 VGGT 提取前整卡被 TensorFlow 占满

原因是 TensorFlow 默认预留 GPU 显存。`extract_rlds_vggt_cache.py` 已显式禁用 TensorFlow GPU；TensorFlow 只负责 CPU RLDS 读取，VGGT 使用 PyTorch CUDA。

### 11.6 JPEG bytes 被当成 URI

RLDS 图像是逐帧 JPEG bytes，不能整段传给 `imageio.imread`。当前 `decode_image_sequence` 已处理，不要回退该修改。

### 11.7 `RLDS/cache episode mismatch`

检查 episode 映射、帧数和 `rlds_index.json` 排序。四 shard 的插入顺序不是 RLDS 顺序，finalizer 必须按轨迹编号排序。

### 11.8 WandB 403

优先恢复代理并重新登录，不要改成 offline 来跳过正式日志要求。

### 11.9 `Render Error`

当前最可能原因是 8 卡机只分配 4 卡后，Vulkan 的宿主机全局 GPU 枚举与容器可见设备不一致：

- 容器可见 `/dev/nvidia1`–`/dev/nvidia4`。
- `/proc/driver/nvidia/gpus` 仍暴露宿主机全部 8 卡。
- NVIDIA ICD 初始化返回 `VK_ERROR_INITIALIZATION_FAILED (-3)`，随后无法取得 `vkCreateInstance`。

系统 580.119.02 和本地 550.163.01 用户态库均失败，PRIME offload 和禁用 Optimus 也无效。需要平台检查 graphics capability、热挂载与 Vulkan 配置。**这不是 checkpoint 问题，也不是成功率为 0；当前是 0 trials。不要用 CPU 渲染结果替代正式评测。**

---

## 12. 已有结果与历史记录

### 12.1 旧 RoboTwin smoke：无 proprio、future=0.5

以下只用于证明训练、梯度、checkpoint 和部署链路，**不属于当前正式协议**：

| 方法 | validation @25 | @50 | @75 | @100 | WandB |
|---|---:|---:|---:|---:|---|
| OFT | 0.641953 | 0.466582 | 0.740508 | 0.464941 | `sacara/robotwin-oft/runs/ctrubb7r` |
| 原版 SF | 1.396328 | 1.209102 | 0.594570 | 0.789258 | `sacara/robotwin-sf/runs/dtfvl1y3` |
| v4 | 0.930937 | 1.536250 | 0.961953 | 1.073750 | `sacara/robotwin-geoforesight/runs/f68moisg` |
| v5 | 1.241797 | 1.367109 | 0.785352 | 1.115117 | `sacara/robotwin-geoforesight/runs/gqmgkx51` |

四个 run 均有非零有限梯度、merged checkpoint 和真实图像 `(25,14)` 推理。首个 v4 run `ao0m03wy` 因缓存索引顺序问题在 step 0 前退出，无有效 checkpoint，不应纳入结果。

### 12.2 新协议状态

- `proprio=True`、v4/v5 `future_loss_coeff=0.25` 已统一。
- 10 个单元测试和静态部署检查通过。
- GPU 在准备新协议 smoke 前被回收，因此新协议的真实训练、validation、checkpoint 和部署复验仍待完成。

### 12.3 LIBERO 历史结果（与当前 RoboTwin 实验分开）

这些产物已按存储要求清理，仅保留结论：

- v4/v5 LIBERO smoke 的梯度、checkpoint 和 validation 已通过。
- v4 100-step validation `0.284668`；v5 `0.330176`。
- 官方 SF 小评测 20/20；官方 OpenVLA 原生路径 7/20；早期 100-step v4/v5 均为 0/20，不能据此判断方法无效。
- 原始 SF 约 7.17 秒/step，v4 离线缓存约 5.5 秒/step，SF+v4 约 9.2 秒/step。
- future=0.25 在 LIBERO 上更均衡，但 100-step 内没有稳定 validation 收益。

---

## 13. 提交前检查清单

- [ ] 单视角 + proprio 配置一致。
- [ ] v4/v5 future 权重为 0.25，SF align 权重为 0.5。
- [ ] 数据为六任务各自的 clean RLDS，未混入 randomized demos。
- [ ] v4/v5 对应任务缓存完整且 `verify_cache.py` 通过。
- [ ] 10 个单元测试通过。
- [ ] 新协议 smoke 的梯度、validation、checkpoint 和 WandB 均通过。
- [ ] `dataset_statistics.json` 与部署 `unnorm_key` 一致。
- [ ] checkpoint 中包含 proprio projector。
- [ ] `Render Well` 和 cuRobo warmup 通过后才做 rollout。
- [ ] 已明确定期保存、断点恢复和 merged 清理策略。
- [ ] 未把代理订阅、WandB key、数据、缓存或权重提交到 Git。
