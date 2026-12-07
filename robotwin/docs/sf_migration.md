# SF / GeoForesight 迁移边界

RoboTwin 官方仓库同时包含 `policy/openvla-oft`，因此迁移时不需要从 pi0 的 JAX 模型改写成另一套模型。正确路线是：保留 OpenVLA/SF/GeoForesight 模型，复用 RoboTwin 的数据和评测协议，并以官方 `policy/openvla-oft` 作为接口参考。

## 先做 pi0 baseline

1. 用官方 `policy/pi0/eval.sh` 和单任务 checkpoint 跑通评测。
2. 固定任务、task_config、seed、相机和 action chunk 配置，保存日志与视频。
3. baseline 正常前，不开始修改 SF 模型代码。

## SF 迁移所需工作

### 数据

- 将 RoboTwin episodes 转成 OpenVLA 可读取的数据集，并保留语言、双/多视角图像、proprio 和 action。
- 明确 episode、frame、crop 等缓存坐标，不能使用 LIBERO 的 `rlds_index.json`。
- 为每个训练任务重新提取 VGGT feature/pointmap 缓存，不能直接复用 LIBERO 缓存。
- 校验 action/state 与缓存 episode 的对应关系，以及动作归一化统计。

### 模型

- 保留 OpenVLA、AlignProjector、FutureTokens、GeoHead 和训练目标。
- 按 RoboTwin 的机器人设置调整图像数量、proprio/action 维度、action chunk 和归一化。
- 以 `policy/openvla-oft` 为参考实现输入转换和 checkpoint 加载，不使用 pi0 的 `predict_action` 接口。
- 先单任务 100-step 验证 forward/backward、有限梯度和 checkpoint，再考虑长训。

### 评测

- 以官方 `policy/openvla-oft` 的 RoboTwin 部署方式为参考。
- 区分我们的 8 步 action chunk 与原始 OpenVLA 的单动作输出，不混用 open-loop 参数。
- 使用相同 initial states、seed 和 trials 比较 pi0、OpenVLA、SF 和 GeoForesight。

## 文件归属

- RoboTwin 通用下载、配置和 baseline 脚本放在本目录的 `scripts/` 与 `configs/`。
- SF 专用数据、缓存、模型和评测适配放在 `src/robotwin_sf/`，不要写回 `openvla-SF` 的 LIBERO 目录。
- 第三方官方修改只保留在 `third_party/` 的嵌套仓库中，不 push。
