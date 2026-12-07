# RoboTwin / GeoForesight

本目录用于 RoboTwin 上的 OpenVLA-OFT、原版 Spatial Forcing 和 GeoForesight v4/v5，与 LIBERO 代码、数据及评测分开。主线为 OpenVLA-OFT + RoboTwin；pi0/JAX 仅保留参考。

## 目录

- `third_party/RoboTwin`：官方 RoboTwin 仓库，固定 `stable_2.0`，本地适配单独提交。
- `src/openvla_sf`：OFT/SF/v4/v5 共用的训练、RLDS、VGGT 缓存和 GeoHead 实现。
- `scripts/train_oft.sh`：纯 OFT baseline。
- `scripts/train_sf.sh`：原版在线 current-frame SF。
- `scripts/train_v4.sh`：单个 future horizon 的 GeoForesight。
- `scripts/train_v5.sh`：逐步 future horizon 的 GeoForesight。
- `scripts/prepare_v4_cache.sh`：四卡提取并校验 RLDS VGGT 缓存。
- `scripts/eval_oft.sh`：统一部署入口。
- `configs/`：六任务协议和单任务配置。
- `docs/`：实验协议与迁移说明。
- `data/`、`runs/`、`logs/`、`checkpoints/`：本地产物，均不纳入 Git。

## 当前协议

- 六任务分别训练、分别保存 checkpoint。
- 每任务 50 条 clean demos，不加入 randomized demos。
- 第三人称单视角、语言指令和 14 维 proprio，不使用 wrist 图像。
- 25 步、14 维 action chunk，默认 global batch 8。
- 原版 SF：`align_loss_coeff=0.5`。
- v4/v5：单视角 16 future tokens，`future_loss_coeff=0.25`。
- 正式训练目标约 100k steps；脚本默认 100 仅用于 smoke。

## 使用

```bash
cd /root/rivermind-data/geoforesight/robotwin
export WANDB_ENTITY=sacara

DATASET_NAME=robotwin_beat_block_hammer STEPS=100 scripts/train_oft.sh
DATASET_NAME=robotwin_beat_block_hammer STEPS=100 scripts/train_sf.sh
DATASET_NAME=robotwin_beat_block_hammer scripts/prepare_v4_cache.sh
DATASET_NAME=robotwin_beat_block_hammer STEPS=100 scripts/train_v4.sh
DATASET_NAME=robotwin_beat_block_hammer STEPS=100 scripts/train_v5.sh
```

评测：

```bash
scripts/eval_oft.sh beat_block_hammer demo_clean /path/to/merged_checkpoint 0 0
```

测试：

```bash
cd src/openvla_sf
PYTHONPATH=. /root/rivermind-data/envs/robotwin-oft/bin/python \
  -m unittest discover -s geoforesight/tests -p 'test_*.py' -v
```

## 当前限制

- 其余五任务的 VGGT 缓存尚未提取。
- 没有六任务统一调度和严格断点续训脚本；长时间训练前需要完善定期保存、optimizer/scheduler 恢复和 merged 权重清理。
- merged run 实测约 19GB，不能无计划保留六任务四方法的全部 merged 权重。
- 真实仿真 rollout 仍受多卡子集环境的 Vulkan 初始化问题阻塞。
- 本地修改可以提交，但不要 push 到远端。
