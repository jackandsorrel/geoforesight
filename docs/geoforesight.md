# GeoForesight v4/v5：代码与数据流说明

> 当前版本：第一版可训练实现（仅完成本机静态检查与 NumPy 单元测试）
>
> 主代码：`openvla-SF/`；服务器操作见 [RUNBOOK](runbook.md)。
> 本轮只做 **v4 动作条件化** 和 **v5 逐步对齐**；v3 仅保留为后续备选。

## 1. 方法一句话

在 OpenVLA 动作训练之外增加一项**未来几何监督**，原 Spatial Forcing（SF）当前帧对齐可通过 `use_current_sf` 独立开关：

- **v4**：32 个 future tokens 放在 teacher-forced GT action chunk 之后，读取动作和场景，预测 `t+H` 的 VGGT 特征。
- **v5**：使用同一组 future tokens，由轻量 GeoHead 的 step bias 展开 `k=1..H`，逐步预测未来几何。
- 默认 `H=8`，与 action chunk 长度一致；不采样随机时间差，也不使用 Fourier 时间条件。
- **首轮 v4/v5 设置 `use_current_sf=False`，不运行原 SF 当前帧在线 VGGT 对齐**；后续需要叠加时再设为 `True`。
- GeoHead 和 future tokens 只用于训练，LIBERO 评测脚本不需要改。

默认目标为残差 `F_{t+k} - F_t`，并用 pointmap 位移生成逐 patch 变化权重，降低静止背景对损失的支配。

## 2. 原 SF 与当前实现的区别

### 原 SF

原 SF **没有离线 VGGT 特征缓存**。每个训练 step 都将当前 batch 图像送入冻结 VGGT，在线提取当前帧特征，再与 VLA 当前视觉 hidden states 对齐：

```text
RLDS 当前帧 → VLA ───────────────┐
       └────→ 在线 VGGT 当前特征 ─┴→ 当前帧 SF loss
```

### 当前实现

首轮 v4/v5 只保留离线未来特征分支，不运行上述当前帧在线分支：

```text
训练前：
regenerated no_noops HDF5 → 每帧双视角 VGGT → int8/fp16 episode 缓存

训练中：
RLDS batch → (suite, episode, t, crop) → mmap 读取 F_t、F_{t+1..t+H}
                                      ↓
VLA future-token hidden states → 轻量 GeoHead → future loss

首轮总损失 = L_action + 0.5 × L_future
```

`use_current_sf=True` 时才额外加载在线 VGGT 和 AlignProjector，并计算 `L_SF_current`，此时总损失为 `L_action + 0.5 × L_SF_current + 0.5 × L_future`。关闭时不会创建这些模块，也不会记录 `align_loss`，并非仅仅把损失系数设为零。

## 3. 训练 IO 与评测 IO

### 训练 IO：保留 RLDS，增加定位元数据

官方 modified LIBERO RLDS 仍负责图像、语言、proprio、action 和 action chunk。新增字段只用于定位缓存：

| 字段 | 含义 |
|---|---|
| `cache_suite` | LIBERO 套件名 |
| `cache_episode_index` | dlimp 稳定轨迹编号 `_traj_index` |
| `cache_t` | 当前帧在轨迹内的索引 |
| `cache_num_frames` | 轨迹长度，用于检查 RLDS/缓存是否错配 |
| `cache_crop` | 双视角随机裁剪框，用于同步变换缓存网格 |

`future_mode=off` 时不启用这些字段，保留原 SF 数据路径；v4/v5 时固定轨迹文件读取顺序，但仍保留帧级 shuffle。

### 评测 IO：不改

推理仍由 LIBERO 仿真器提供当前图像、语言和 proprio，策略输出动作。评测不读取 RLDS、不读取 VGGT 缓存、不运行 GeoHead，也不插入 future tokens。

## 4. 缓存格式与精确索引

默认缓存为双视角、每视角 `8×8`、每位置 2048 维，因此每个时间步有 `N=2×8×8=128` 个监督位置。

```text
<cache_root>/<suite>/
├── index.json
├── rlds_index.json
└── <task_name>__demo_i/
    ├── F.npy          # [T,2,8,8,2048]，默认 int8
    ├── F_scale.npy    # [T,2]，int8 逐帧逐视角反量化比例
    ├── P.npy          # [T,2,8,8,3]，fp16 pointmap
    └── meta.json      # 来源、帧数、网格、旋转和 VGGT 层等
```

- `F.npy` 通过 mmap 按帧读取，不会为单个训练样本反量化整条轨迹。
- 轨迹末尾不足 H 步时，由 `valid` mask 屏蔽越界监督。
- `P.npy` 计算当前帧到未来帧的逐 patch 位移，产生变化权重。
- 随机图像增强的 crop box 会应用到特征和权重网格，不是简单关闭图像增强。

`build_rlds_index.py` 用**完整 action + ee/gripper state 序列的 SHA256**，将 RLDS `_traj_index` 映射到 HDF5 task/demo 缓存 key；不会假设文件排序或 demo 编号一致。完整缓存与完整 RLDS 都准备好后才能构建该索引。

## 5. 代码清单

只修改 `Spatial-Forcing/openvla-SF/`；没有修改 `code/vggt/` 或其他基座仓库。

### 新增 `openvla-SF/geoforesight/`

| 文件 | 作用 |
|---|---|
| `cache_dataset.py` | 缓存写入、int8 量化/反量化、mmap、LRU、未来帧/valid/变化权重读取 |
| `extract_vggt_cache.py` | 从 regenerated no_noops HDF5 提取双视角 VGGT feature 与 pointmap；支持断点续跑和 episode 分片 |
| `build_rlds_index.py` | 建立 RLDS 轨迹编号到 HDF5/demo 缓存 key 的精确映射 |
| `data_bridge.py` | 校验 batch 元数据、构造残差目标、同步随机 crop |
| `future_tokens.py` | 32 个可学习 future tokens 与 read-mask 工具 |
| `geo_head.py` | 共享线性投影 + 固定 2×2 网格展开 + patch/step bias 的最轻量头；余弦损失 |
| `verify_cache.py` | 检查缓存帧数、形状、有限值与 reader |
| `tests/test_cache.py` | 不依赖 PyTorch 的缓存与索引单元测试 |
| `tests/test_geo_head.py` | v4/v5 形状、2×2 展开位置、逐步损失与反向传播的 PyTorch 测试 |

### 修改的 SF 文件

| 文件 | 改动 |
|---|---|
| `vla-scripts/finetune_align.py` | 新配置、future loss、GeoHead/DDP/optimizer/checkpoint/resume、逐步指标、梯度累积边界 |
| `prismatic/extern/hf/modeling_prismatic.py` | 可选 future token 插入、动作条件化位置、labels/mask 对齐；默认关闭时走原路径 |
| `prismatic/vla/datasets/datasets.py` | batch 透传 episode/frame/crop 元数据，并启用 RLDS 保序读取 |
| `prismatic/vla/datasets/rlds/dataset.py` | 添加稳定 `_traj_index/_len/timestep`；普通 SF 保留原 shuffle 行为 |
| `prismatic/vla/datasets/rlds/obs_transforms.py` | 按 dlimp stateless RNG 顺序记录 crop box |
| `prismatic/util/data_utils.py` | collator 携带缓存坐标和 crop 张量 |

## 6. v4/v5 配置对照

首轮共同配置：

```text
num_future_tokens=32
action_conditioned=True
future_horizon=8
align_layer_future=24
use_current_sf=False
future_loss_coeff=0.5
align_loss_coeff=0.5              # 保留原值，但 use_current_sf=False 时不生效
residual_target=True
change_weighting=True
cache_grid=8
num_images_in_input=2
use_l1_regression=True
use_diffusion=False
```

轻量 GeoHead 的精确数据流（以 OpenVLA `llm_dim=4096` 为例）：

```text
future hidden states                    [B,32,4096]
共享 Linear 4096→2048                  [B,32,2048]
按视角整理成两个 4×4 token 网格         [B,2,4,4,2048]
每个 token 固定展开为 2×2 patch         [B,2,8,8,2048]
加可学习 patch bias [2,8,8,2048]        [B,2,8,8,2048]
展平视角与空间维                        [B,128,2048]
```

v4 直接输出 `[B,128,2048]`；v5 为每步加入 `step_bias[k]`（形状 `[8,1,2048]`），输出 `[B,8,128,2048]`。没有 cross-attention、Transformer block 或隐藏层。

| 实验 | 唯一核心差异 | 监督位置 | 日志 |
|---|---|---|---|
| v4 | `future_mode=single` | 只预测 `t+8` | `future_loss` |
| v5 | `future_mode=step` | 预测 `t+1 ... t+8` | `future_loss`、`future_loss_k1 ... future_loss_k8` |

轻量头只保留 `single` 和 `step` 两种模式；旧 cross-attention 头及未验证的 `recurrent/koopman` 入口已移除。

`future_read_mask=False` 只对“future tokens 位于动作之前”的非动作条件模式有实际作用；v4/v5 中 future tokens 位于动作之后，因果 mask 本来就阻止动作读取它们，因此不要把 read-mask 当作当前 v4/v5 的有效消融。

## 7. Checkpoint 与日志

- future tokens 与 GeoHead 加入 optimizer，并分别用 DDP 包装。
- checkpoint 额外保存 `future_tokens--*.pt` 与 `geo_head--*.pt`。
- resume 时会加载这两个模块；按 step 命名的权重不存在时可回退到 `latest_checkpoint.pt`。**当前保存机制不包含 optimizer/scheduler 状态，也不跳过已训练数据，所以属于模型权重 warm restart，不是严格逐位续训**。
- 梯度累积时，checkpoint、validation 和停止只会在 optimizer step 后触发，避免重复保存和最后一批梯度未更新。
- v5 的逐步损失可直接画“预测距离—对齐损失”曲线。

## 8. 当前验证状态与边界

已在本机完成：

- 所有改动 Python 文件的 `py_compile`；
- 2 项 NumPy 测试：int8 roundtrip/mmap、轨迹末尾 valid mask、RLDS index 越界；
- `git diff --check`。

本机没有 PyTorch、h5py，也未安装训练环境，因此**尚未验证**：

1. `tests/test_geo_head.py` 中的 3 项 PyTorch 测试已写好但未在本机执行，须先在服务器运行；
2. 真实 LIBERO HDF5 → VGGT 提取的输出形状与数值；
3. 官方 RLDS 与 regenerated HDF5 的全量哈希匹配；
4. TensorFlow/dlimp crop RNG 与 PyTorch 网格重采样的一致性；
5. OpenVLA 前向、DDP、checkpoint/resume 的真实 GPU 冒烟；
6. v4/v5 收敛和 LIBERO 成功率。

当前实现限定为**单套件、双视角、L1 action path、`0 < H <= 8`**。服务器必须先做小规模冒烟，不能直接排正式长训。
