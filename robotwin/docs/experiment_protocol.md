# 第一轮 RoboTwin 主实验协议

来源：[JEPA-VLA 论文](https://arxiv.org/html/2602.11832v1) 的 RoboTwin2.0 设置。

## 六任务

- `beat_block_hammer`
- `click_alarmclock`
- `lift_pot`
- `place_fan`
- `place_phone_stand`
- `stack_bowls_two`

全部使用 `jellyho/robotwin2_rlds` 中的对应数据，总计约 2.43GB，不下载完整 50 任务集合。

## 训练

- 每个任务单独训练并保存一个 checkpoint。
- 每任务 50 条 `demo_clean`，不加入 randomized demos。
- 约 100k steps。
- batch size 8。论文没有说明 per-GPU 还是 global，本地脚本默认按 global batch 8（4 卡 × 1 × 累积 2）。
- 第三人称单视角和语言指令，使用 14 维 proprio，不使用 wrist。
- 25 步 action chunk。
- v4/v5 每视角 16 个 future tokens，`future_loss_coeff=0.25`；原版 SF 的 `align_loss_coeff=0.5`。
- OFT/v4/v5 使用相同步数、batch、相机输入和 action chunk。

## JEPA-VLA 自身设置（用于理解 baseline，不与 GeoForesight 混淆）

- 冻结 V-JEPA 2，使用最近两帧。
- 每 8 个 decoder layers 插入 gated cross-attention。
- 融合层学习率为 `1e-5` 到 `1e-4`，原 VLA 参数为 `5e-4`。
- RoboTwin baseline 在论文中是作者实现的 OpenVLA-OFT，不是原始 Spatial Forcing。
- JEPA 报告 clean/randomized 平均增益分别为 18.7% 和 8.4%，不是我们实验的结果。

## 评测

- 每任务 Easy 100 trials + Hard 100 trials。
- Easy 使用 `demo_clean`，Hard 使用 `demo_randomized`。
- 默认 seeds 7/8/9；先单 seed 做 smoke，再扩展。
- 每个任务分别评测，不把不同任务混为一个 checkpoint。

## 存储

- 只下载六任务数据，不下载完整 50 任务或 386GB 权重集合。
- 每个任务保留 latest LoRA/action/proprio/future/align 组件，不长期保留全部 merged 权重。
- merged checkpoint 只在评测前生成；评测后是否保留由存储计划决定。
- 社区 `s1ghhh` 三视角 OFT 权重仅作部署参考，**不作为 JEPA 单视角 baseline**。目标 baseline 必须从 `openvla-7b` 按本协议单视角训练，不能通过修改输入配置把三视角 checkpoint 当成单视角模型。
- 当前 merged run 实测约 19GB；如果 6 任务 × 4 方法全部保留，额外需要约 456GB，超过当前数据盘，因此禁止无计划地全部 merged。
- 缓存、日志、视频分任务存放，定期核对 `df -h /root/rivermind-data`。
