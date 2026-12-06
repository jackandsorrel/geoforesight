# GeoForesight v4/v5 服务器执行手册

> 给负责跑实验的同学：目标是 **4×NVIDIA L40 48 GB**，先完成 LIBERO-Spatial 的 v4/v5 冒烟，再决定正式训练。
>
> 当前代码只做过本机语法检查和 NumPy 单元测试，**没有做过真实数据/GPU 冒烟**。请严格按本文顺序执行，不要直接排 150k 长训。

## 0. 最终要跑的两组实验

| 实验 | 核心配置 | 监督目标 | 开发期 | 正式实验 |
|---|---|---|---|---|
| v4 | `future_mode=single` | 只监督 `t+8` | 先 2 step 冒烟，再 100–500 step 观察 | 50k 开发版；150k 需确认后启动 |
| v5 | `future_mode=step` | 同时监督 `t+1 ... t+8` | 同上 | 同上 |

首轮两组均设置 `use_current_sf=False`，**不运行原 SF 当前帧在线 VGGT 对齐**。两组使用 32 个动作条件化 future tokens、最轻量线性 GeoHead、`H=8`、future loss 系数 0.5、VLA 第 24 层、`8×8` 缓存网格、残差目标和变化加权。

**v4 与 v5 除了 `--future_mode` 和 run ID 外，其他参数必须一致。**

---

## 1. 服务器与磁盘

### 1.1 硬件/系统

- GPU：4×L40 48 GB。
- Linux，建议 Ubuntu 20.04/22.04；NVIDIA 驱动 >= 535，CUDA 12.1 工具链。
- 内存建议 >= 256 GB；数据盘应使用 SSD。
- 需要访问 Hugging Face；国内服务器可使用镜像，但必须先确认数据集和权重完整。

原 SF 文档记录：每卡 batch 8 约需 74 GB 显存、batch 1 约需 30 GB。因此本文**不使用每卡 batch 8**。默认每卡 batch 2、梯度累积 8：

```text
global batch = 4 GPUs × 2 samples/GPU × 8 accumulation = 64
```

若 OOM，改为每卡 batch 1、梯度累积 16，仍保持 global batch 64。

### 1.2 磁盘估算

grid 8、双视角、int8 feature + fp16 pointmap 的理论缓存量约为：

```text
每帧 ≈ 2×8×8×2048×1 B + 2×8×8×3×2 B + 少量 scale ≈ 263 KB
每 100,000 帧 ≈ 26.3 GB（不含文件系统和小文件开销）
fp16 feature 约为 int8 的 2 倍；grid 16 约为 grid 8 的 4 倍
```

全量 LIBERO 的实际缓存大小取决于 no_noops 后的总帧数，**不要在提取前把某个固定 GB 数当成实测值**。规划时可按以下保守余量准备：

| 内容 | 建议预留（估算，不是实测） |
|---|---:|
| 代码、conda/pip 环境、基础模型 | 40–70 GB |
| 原始 + regenerated HDF5 | 40–80 GB |
| 官方 modified RLDS | 约 10 GB，另留解压/缓存余量 |
| 四套件 grid8/int8 VGGT 缓存 | 60–150 GB，最终以 `verify_cache.py` 输出为准 |
| v4/v5 checkpoint、日志、评测视频 | 60–150 GB |

**建议：单套件开发至少 250 GB 空闲；四套件正式实验至少 500 GB，1 TB 更稳妥。**使用 `save_latest_checkpoint_only=True` 控制 checkpoint 占用。

---

## 2. 代码与环境

### 2.1 获取修改版代码

需要拿到包含 `geoforesight/` 的**修改版整个 `Spatial-Forcing` 目录**，不能只复制训练脚本。检查：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
ls geoforesight/{cache_dataset.py,extract_vggt_cache.py,build_rlds_index.py,verify_cache.py}
git status --short
```

LIBERO 单独放置：

```bash
cd ~/geoforesight
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
```

### 2.2 创建 conda 环境

```bash
conda create -n sf python=3.10 -y
conda activate sf

pip3 install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  --index-url https://download.pytorch.org/whl/cu121
pip3 install robosuite==1.4.0

cd ~/geoforesight/Spatial-Forcing/openvla-SF
pip install -e .

pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation

cd ~/geoforesight/LIBERO
pip install -e .
pip install -r ~/geoforesight/Spatial-Forcing/openvla-SF/experiments/robot/libero/libero_requirements.txt
```

不要在本步骤升级 PyTorch/Transformers 来解决其他报错；先把完整报错发回。

### 2.3 环境自检

```bash
conda activate sf
python -c "import torch, transformers, peft, h5py; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())"
python -c "import flash_attn; print('flash-attn OK')"
python -c "import robosuite; print('robosuite', robosuite.__version__)"
python -c "import tensorflow as tf, tensorflow_datasets as tfds, dlimp; print('RLDS deps OK')"
nvidia-smi

cd ~/geoforesight/Spatial-Forcing/openvla-SF
python -m unittest geoforesight.tests.test_cache geoforesight.tests.test_geo_head
```

预期 PyTorch 为 2.2.0、robosuite 为 1.4.0，且 `torch.cuda.is_available()` 为 True。单元测试应显示 `Ran 5 tests` 和 `OK`，其中 GeoHead 的 v4/v5 形状、2×2 展开和反向传播必须全部通过。

### 2.4 LIBERO 非交互配置

```bash
mkdir -p ~/.libero
cat > ~/.libero/config.yaml <<'EOF'
benchmark_root: ~/geoforesight/LIBERO/libero
datasets: ~/geoforesight/LIBERO/libero/datasets
bddl_files: ~/geoforesight/LIBERO/libero/bddl_files
init_files: ~/geoforesight/LIBERO/libero/init_files
EOF

cat >> ~/.bashrc <<'EOF'
export LIBERO_CONFIG_PATH=$HOME/.libero/config.yaml
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
EOF
source ~/.bashrc
```

若 EGL 确实不可用，再尝试 `export MUJOCO_GL=osmesa`；不要在不报错时随意切换渲染后端。

---

## 3. 数据：必须分清两套存储

### 3.1 A. 官方 modified RLDS：训练输入

放在 `~/geoforesight/rlds`：

```bash
mkdir -p ~/geoforesight
git lfs install
git clone https://huggingface.co/datasets/openvla/modified_libero_rlds ~/geoforesight/rlds
```

确认至少存在：

```text
~/geoforesight/rlds/libero_spatial_no_noops/
~/geoforesight/rlds/libero_object_no_noops/
~/geoforesight/rlds/libero_goal_no_noops/
~/geoforesight/rlds/libero_10_no_noops/
```

训练参数必须是：

```text
--data_root_dir ~/geoforesight/rlds
--dataset_name libero_spatial_no_noops
```

**不要把 `data_root_dir` 指向 LIBERO HDF5 目录。**

### 3.2 B. 原始及 regenerated HDF5：VGGT 缓存来源

下载原始 LIBERO 数据：

```bash
cd ~/geoforesight/LIBERO
python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial
python benchmark_scripts/download_libero_datasets.py --datasets libero_object
python benchmark_scripts/download_libero_datasets.py --datasets libero_goal
python benchmark_scripts/download_libero_datasets.py --datasets libero_10
```

如当前 LIBERO 下载脚本参数不同，以该脚本的 `--help` 为准，不要改动数据内容。

对每个套件生成与 RLDS 对齐的 no_noops HDF5：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
for SUITE in libero_spatial libero_object libero_goal libero_10; do
  python experiments/robot/libero/regenerate_libero_dataset.py \
    --libero_task_suite "$SUITE" \
    --libero_raw_data_dir "$HOME/geoforesight/LIBERO/libero/datasets/$SUITE" \
    --libero_target_dir "$HOME/geoforesight/LIBERO/libero/datasets/${SUITE}_no_noops"
done
```

注意：目标目录已存在时，官方脚本可能询问是否覆盖。不要对已经确认可用的数据重复覆盖。

最终目录：

```text
~/geoforesight/LIBERO/libero/datasets/
├── libero_spatial/                 # 原始 HDF5，评测/重生成需要
├── libero_spatial_no_noops/        # 缓存提取使用
├── libero_object/
├── libero_object_no_noops/
├── libero_goal/
├── libero_goal_no_noops/
├── libero_10/
└── libero_10_no_noops/
```

---

## 4. 模型 checkpoint

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
mkdir -p official_ckpts hf_cache
export HF_HOME=$HOME/geoforesight/Spatial-Forcing/openvla-SF/hf_cache
```

需要：

1. OpenVLA 基座：训练命令中的 `--vla_path openvla/openvla-7b` 会自动下载；也可改成本地完整 checkpoint。
2. VGGT 教师：从 Hugging Face `facebook/VGGT-1B` 下载 `model.pt`，保存为：
   `~/geoforesight/Spatial-Forcing/openvla-SF/official_ckpts/vggt_model.pt`。
3. SF 官方 LIBERO checkpoint：用于 B1 基线评测，不作为 v4/v5 的初始化权重。

检查：

```bash
ls -lh official_ckpts/vggt_model.pt
python - <<'PY'
import torch
p = 'official_ckpts/vggt_model.pt'
x = torch.load(p, map_location='cpu')
print(type(x), len(x) if hasattr(x, '__len__') else 'n/a')
PY
```

---

## 5. 先评测官方基线，确认环境正确

先用 2 trials 冒烟：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint <SF官方spatial checkpoint路径> \
  --task_suite_name libero_spatial \
  --num_images_in_input 2 --use_proprio True --use_film False --lora_rank 32 \
  --center_crop True --num_trials_per_task 2 --seed 7
```

成功后再跑 50 trials。基线结果异常时先排查环境，不要继续训练 v4/v5。

---

## 6. VGGT 缓存：先小样本，再全量

### 6.1 单卡小样本冒烟

使用独立目录，避免污染正式缓存：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
CUDA_VISIBLE_DEVICES=0 python geoforesight/extract_vggt_cache.py \
  --libero_root ~/geoforesight/LIBERO/libero/datasets \
  --suites libero_spatial \
  --data_suffix _no_noops \
  --vggt_ckpt official_ckpts/vggt_model.pt \
  --out_dir ~/geoforesight/vggt_cache_smoke \
  --grid 8 --dtype int8 --batch_size 4 --vggt_layer -1 --rotate_180 1 \
  --max_episodes 2

python geoforesight/verify_cache.py \
  --cache_dir ~/geoforesight/vggt_cache_smoke --full --demo_reader
```

必须看到 `All checks passed.`。检查打印的 `F` 形状为 `[T,2,8,8,2048]`，并确认没有 NaN/Inf、frame mismatch 或 reader 报错。

**`--max_episodes` 只用于提取和 reader 冒烟。部分缓存不能建立完整 RLDS 索引，也不能用于训练。**

### 6.2 四卡全量提取

以下命令按 episode 对四个进程分片，每个进程绑定一张卡。日志写入 `~/geoforesight/logs/`：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
mkdir -p ~/geoforesight/logs

for GPU in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU python geoforesight/extract_vggt_cache.py \
    --libero_root ~/geoforesight/LIBERO/libero/datasets \
    --suites libero_spatial libero_object libero_goal libero_10 \
    --data_suffix _no_noops \
    --vggt_ckpt official_ckpts/vggt_model.pt \
    --out_dir ~/geoforesight/vggt_cache \
    --grid 8 --dtype int8 --batch_size 4 --vggt_layer -1 --rotate_180 1 \
    --shard $GPU --num_shards 4 \
    > "$HOME/geoforesight/logs/extract_${GPU}.log" 2>&1 &
done
wait
```

任一进程失败都要先查日志。脚本按 episode 跳过已完成项，可用相同命令续跑；不要混用不同 grid/dtype/layer/rotate 设置。

若单卡 VGGT 提取 OOM，将 `--batch_size 4` 降为 2 或 1，四个进程保持一致。

### 6.3 建立 RLDS ↔ 缓存精确索引

**只有全量提取完成后才能执行。**每个套件单独运行：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
for SUITE in libero_spatial libero_object libero_goal libero_10; do
  python geoforesight/build_rlds_index.py \
    --data_root_dir ~/geoforesight/rlds \
    --dataset_name "${SUITE}_no_noops" \
    --libero_root ~/geoforesight/LIBERO/libero/datasets \
    --suite "$SUITE" \
    --cache_dir ~/geoforesight/vggt_cache \
    --data_suffix _no_noops --split train
done
```

该步骤按完整 action + ee/gripper state 序列匹配，不猜文件顺序。出现以下任一错误都必须停止：

- `missing from the VGGT cache`：缓存不完整；
- `episode_metadata/file_path is required`：RLDS 版本不对；
- `no HDF5/cache match`：HDF5 与 RLDS 内容或版本不一致；
- `matched more than once` / `identical ... sequences`：需要人工消歧，不能跳过去训练。

成功后每个套件都有：

```text
~/geoforesight/vggt_cache/<suite>/rlds_index.json
```

### 6.4 全量校验并记录真实大小

```bash
python geoforesight/verify_cache.py \
  --cache_dir ~/geoforesight/vggt_cache --full --demo_reader \
  | tee ~/geoforesight/logs/verify_cache.log

du -sh ~/geoforesight/vggt_cache ~/geoforesight/rlds \
  ~/geoforesight/LIBERO/libero/datasets
```

确认每个套件打印 `rlds_index=True`，最后为 `All checks passed.`，并保存日志。

---

## 7. v4/v5 训练

### 7.1 共同参数

正式和开发命令均保持：

```text
H=8
M=32
align_layer_future=24
use_current_sf=False
future_loss_coeff=0.5
align_loss_coeff=0.5              # 保留但不生效；本轮不改 loss 权重
cache_grid=8
residual_target=True
change_weighting=True
轻量 GeoHead：共享线性投影 + 2×2 网格展开，无 cross-attention
双视角 + proprio + L1 action head
```

以下以 LIBERO-Spatial 为例。其他套件同时替换 `dataset_name`、`task_suite_name` 和 run ID。

### 7.2 v4：先 2 step GPU 冒烟

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
export HF_HOME=$PWD/hf_cache

torchrun --standalone --nnodes 1 --nproc-per-node 4 vla-scripts/finetune_align.py \
  --vla_path openvla/openvla-7b \
  --vggt_path official_ckpts/vggt_model.pt \
  --data_root_dir ~/geoforesight/rlds \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir ~/geoforesight/runs_smoke \
  --run_id_override v4_spatial_smoke \
  --pooling_func bilinear --vla_layers_align 24 --vggt_layers_align -1 \
  --align_loss_type cosine --align_loss_coeff 0.5 --use_current_sf False \
  --use_l1_regression True --use_diffusion False --use_film False \
  --use_vlm_norm True --use_vggt_pe True \
  --num_images_in_input 2 --use_proprio True \
  --batch_size 2 --grad_accumulation_steps 8 \
  --learning_rate 5e-4 --num_steps_before_decay 100000 \
  --max_steps 2 --save_freq 100000 \
  --save_latest_checkpoint_only True --merge_lora_during_training False \
  --image_aug True --lora_rank 32 \
  --future_mode single --num_future_tokens 32 --action_conditioned True \
  --future_horizon 8 --align_layer_future 24 --future_loss_coeff 0.5 \
  --residual_target True --change_weighting True --cache_grid 8 \
  --vggt_cache_dir ~/geoforesight/vggt_cache \
  --wandb_entity <你的wandb_entity> --wandb_project geoforesight-smoke
```

v5 冒烟：将 run ID 改为 `v5_spatial_smoke`，并将 `--future_mode single` 改为 `--future_mode step`，其余不变。

**通过标准：**

1. 四个 rank 都能完成 forward/backward 和 optimizer step；
2. 无 RLDS/cache episode mismatch、shape mismatch、NaN、CUDA OOM；
3. v4 日志有 `future_loss`，输出预测形状为 `[B,128,2048]`；
4. v5 日志有 `future_loss` 和 `future_loss_k1 ... future_loss_k8`，输出预测形状为 `[B,8,128,2048]`；
5. 不出现 `align_loss`，checkpoint 不含 `align_projector--*.pt`，确认原 SF 分支确实关闭；
6. 使用 `nvidia-smi` 记录每卡峰值附近显存，并记录 2 step 的耗时。

### 7.3 100–500 step 开发观察

将上述命令修改：

```text
--run_root_dir ~/geoforesight/runs_dev
--run_id_override v4_spatial_dev       # v5 对应改名
--max_steps 500
--save_freq 500
--save_latest_checkpoint_only True
--merge_lora_during_training True
--wandb_project geoforesight-dev
```

先跑 v4，再跑 v5。保存命令、git diff、显存与耗时。若 loss 为 NaN、缓存读取频繁报错或吞吐不可接受，先停止，不进入正式训练。

注意：原 SF 训练脚本固定 `WANDB_MODE=offline`，因此日志默认写在当前工作目录下的 `wandb/offline-run-*`，不会自动上传到网页。检查本地指标后可同步：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
wandb sync wandb/offline-run-*
```

同步成功后再保存 wandb 网页链接；不要只在命令前临时设置 `WANDB_MODE=online`，因为脚本内部会再次覆盖为 offline。

### 7.4 50k 开发版 / 150k 正式版

确认 500 step 曲线后，使用：

```text
--run_root_dir ~/geoforesight/runs
--run_id_override v4_spatial            # v5 改为 v5_spatial
--max_steps 50005                       # 正式确认后改 150005
--save_freq 10000
--save_latest_checkpoint_only True
--merge_lora_during_training True
--wandb_project geoforesight
```

其余与 §7.2 相同。不要同时启动 v4/v5 两组四卡任务。

**4×L40 的 50k/150k 墙钟时间目前没有实测。**先用 100–500 step 测得每个 optimizer step 的平均秒数，再估算：

```text
预计小时数 ≈ max_steps × 每 optimizer step 秒数 ÷ 3600
```

缓存提取时间也先根据 smoke 的实际 episodes/hour 估算，不沿用 8×A100 的旧估计。

### 7.5 Resume

latest checkpoint 路径示例：

```text
~/geoforesight/runs/v4_spatial
```

在原训练命令基础上修改：

```text
--vla_path ~/geoforesight/runs/v4_spatial
--run_root_dir ~/geoforesight/runs
--run_id_override v4_spatial
--resume True
--resume_step 50000
--max_steps 150005
```

要求该目录已有 merged model、LoRA adapter、action head、future tokens 和轻量 GeoHead；只有 `use_current_sf=True` 的运行才需要 align projector。代码会优先找 `<module>--50000_checkpoint.pt`，不存在时找 `<module>--latest_checkpoint.pt`。旧 cross-attention GeoHead 与新轻量头不兼容，不能混用 resume。

**当前 resume 是 warm restart：不保存/恢复 optimizer、scheduler 和 dataloader 位置。**不要把 resume 后的曲线当作严格不中断的同一次优化轨迹。

---

## 8. LIBERO 评测

### 8.1 合并 LoRA

若训练时 `merge_lora_during_training=True`，checkpoint 已有 merged model，可跳过。否则：

```bash
cd ~/geoforesight/Spatial-Forcing/openvla-SF
python vla-scripts/merge_lora_weights_and_save.py \
  --base_checkpoint openvla/openvla-7b \
  --lora_finetuned_checkpoint_dir ~/geoforesight/runs/v4_spatial
```

v5 替换 checkpoint 路径。

### 8.2 先 2 trials，再 50 trials

```bash
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint ~/geoforesight/runs/v4_spatial \
  --task_suite_name libero_spatial \
  --num_images_in_input 2 --use_proprio True --use_film False --lora_rank 32 \
  --center_crop True --num_trials_per_task 2 --seed 7 \
  --local_log_dir ~/geoforesight/eval_logs/v4_spatial_smoke
```

冒烟通过后：

```bash
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint ~/geoforesight/runs/v4_spatial \
  --task_suite_name libero_spatial \
  --num_images_in_input 2 --use_proprio True --use_film False --lora_rank 32 \
  --center_crop True --num_trials_per_task 50 --seed 7 \
  --local_log_dir ~/geoforesight/eval_logs/v4_spatial_seed7
```

v5 只替换 checkpoint 和日志目录。正式结果按约定跑 seed 7/8/9，报告 mean±std；不要只挑表现最好的 seed。

评测不需要以下任何参数或文件：

```text
future_mode / vggt_cache_dir / rlds_index.json / VGGT 教师 / GeoHead
```

---

## 9. 必查的一致性

| 项目 | 要求 |
|---|---|
| 数据根目录 | 训练用 `~/geoforesight/rlds`，缓存提取用 LIBERO `datasets` 根目录 |
| HDF5 后缀 | 缓存与索引都使用 `_no_noops` |
| 缓存参数 | 提取与训练均为 grid 8、VGGT 最后一层、双视角、180°旋转 |
| crop | 训练 `image_aug=True`，评测 `center_crop=True` |
| 输入 | 训练/评测均双视角、proprio、非 FiLM、LoRA rank 32 |
| 动作头 | v4/v5 都是 L1，不使用 diffusion |
| v4/v5 对照 | 除 future_mode、run ID、输出目录外，其他配置一致 |
| checkpoint | 不要误把单独 LoRA adapter 目录当作 merged model 评测 |

---

## 10. 常见报错处理

1. **OOM**：先确认无其他进程；把 batch 2/accum 8 改为 batch 1/accum 16。不要通过减小 global batch 来直接比较正式结果。
2. **缺少 `rlds_index.json`**：完整提取后运行 `build_rlds_index.py`；部分 smoke 缓存本来就不能训练。
3. **RLDS/cache length mismatch**：数据或索引错配，重新检查 RLDS 版本、no_noops HDF5 和索引，不要跳过样本。
4. **cache episode 越界**：检查是否对 dlimp 读取顺序做了额外 shuffle，或 `rlds_index.json` 是否由另一份数据生成。
5. **pred/target shape mismatch**：训练 `cache_grid` 与缓存 grid 不一致，或视角数不是 2。
6. **crop 相关 shape 错误**：保留完整 traceback；这是当前尚未经过真实 TensorFlow/PyTorch 冒烟的区域，不要自行关闭 crop 后继续正式实验。
7. **FlashAttention 自定义 mask 报错**：当前 v4/v5 不需要 `future_read_mask=False`，保持默认 True。
8. **LIBERO 首次启动 EOFError**：检查 `~/.libero/config.yaml` 和 `LIBERO_CONFIG_PATH`。
9. **评测成功率明显异常**：先检查 merged checkpoint、`center_crop`、双视角/proprio、unnorm key 与官方基线，不要先改模型代码。
10. **Hugging Face 下载失败**：可尝试 `export HF_ENDPOINT=https://hf-mirror.com`，下载后仍须校验文件完整性。

---

## 11. 每个阶段需要回传的内容

### 环境与基线

- `nvidia-smi`、关键包版本；
- 官方 SF checkpoint 的 2 trials 冒烟日志和正式评测结果。

### 缓存

- 提取命令、四个分片日志；
- `verify_cache.log`；
- 每套件 episodes、frames、实际 GB、`rlds_index=True`；
- 若索引失败，完整 traceback，不要只截最后一行。

### 训练

- v4/v5 完整命令、代码 diff、wandb 链接；
- 2 step 与 500 step 的显存、耗时、action loss、future loss；首轮不应出现 SF `align_loss`；
- v5 额外提供 `future_loss_k1 ... future_loss_k8` 曲线；
- checkpoint 目录清单。

### 评测

- 每个 seed 的完整日志、每任务成功率、平均成功率；
- 失败 rollout 的视频/日志保留，不要只回传一个平均数。
