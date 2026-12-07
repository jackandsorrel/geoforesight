"""Bridge between metadata-preserving RLDS batches and the VGGT cache.

Required per-sample fields:
    cache_episode_index  stable dlimp _traj_index, mapped through rlds_index.json
    cache_t              current frame index within the episode
    cache_num_frames     original episode length, used to detect index mismatches
    cache_suite          optional; otherwise the caller's suite is used
    cache_crop           optional [B,V,4] random-resized-crop boxes (y0,x0,y1,x1)
"""

import numpy as np
import torch
import torch.nn.functional as Fn


def _crop_resize_grid(x: torch.Tensor, boxes: torch.Tensor):
    """Apply per-view TF-style crop-and-resize to [B,(H,)V,G,G,D] features."""
    squeeze_step = x.dim() == 5
    if squeeze_step:
        x = x.unsqueeze(1)
    B, H, V, G, _, D = x.shape
    if boxes.shape != (B, V, 4):
        raise ValueError(f"cache_crop must be [B,V,4]={(B, V, 4)}, got {tuple(boxes.shape)}")
    maps = x.permute(0, 1, 2, 5, 3, 4).reshape(B * H * V, D, G, G)
    b = boxes[:, None].expand(B, H, V, 4).reshape(B * H * V, 4)
    axis = torch.linspace(0, 1, G, dtype=x.dtype, device=x.device)
    ys = b[:, 0:1] + axis[None] * (b[:, 2:3] - b[:, 0:1])
    xs = b[:, 1:2] + axis[None] * (b[:, 3:4] - b[:, 1:2])
    ys = ys[:, :, None].expand(-1, G, G)
    xs = xs[:, None, :].expand(-1, G, G)
    grid = torch.stack([xs * 2 - 1, ys * 2 - 1], dim=-1)
    out = Fn.grid_sample(maps, grid, mode="bilinear", padding_mode="border", align_corners=True)
    out = out.reshape(B, H, V, D, G, G).permute(0, 1, 2, 4, 5, 3)
    return out.squeeze(1) if squeeze_step else out


def targets_from_batch(cache, batch, suite: str, horizon: int, residual: bool,
                       change_weighting: bool, device):
    """Return F_t, [B,H,N,D] targets, change weights, and valid masks on device."""
    if "cache_episode_index" not in batch or "cache_t" not in batch:
        raise KeyError("batch is missing cache_episode_index/cache_t; use the metadata-preserving RLDS path")
    indices, ts = batch["cache_episode_index"], batch["cache_t"]
    suites = batch.get("cache_suite", [suite] * len(indices))
    lengths = batch.get("cache_num_frames", [None] * len(indices))
    F_t_list, F_future_list, w_list, valid_list = [], [], [], []
    for s, episode_index, t, expected_len in zip(suites, indices, ts, lengths):
        key = cache.key_from_rlds(s, int(episode_index))
        actual_len = cache.num_frames(s, key)
        if expected_len is not None and int(expected_len) != actual_len:
            raise ValueError(
                f"RLDS/cache episode mismatch for {s} index={episode_index} key={key}: "
                f"RLDS T={expected_len}, cache T={actual_len}. Rebuild rlds_index.json."
            )
        out = cache.get(s, key, int(t), horizon, change_weighting=change_weighting)
        F_t_list.append(out["F_t"])
        F_future_list.append(out["F_future"])
        w_list.append(out["w"])
        valid_list.append(out["valid"])

    def to_tensor(x, dtype=torch.float32):
        return torch.from_numpy(np.stack(x)).to(dtype=dtype, device=device)

    F_t = to_tensor(F_t_list)            # [B,V,G,G,D]
    F_future = to_tensor(F_future_list)  # [B,H,V,G,G,D]
    w = to_tensor(w_list)                # [B,H,V,G,G]
    valid = to_tensor(valid_list)
    if "cache_crop" in batch:
        boxes = torch.as_tensor(batch["cache_crop"], dtype=torch.float32, device=device)
        F_t = _crop_resize_grid(F_t, boxes)
        F_future = _crop_resize_grid(F_future, boxes)
        w = _crop_resize_grid(w.unsqueeze(-1), boxes).squeeze(-1)

    target = F_future - F_t.unsqueeze(1) if residual else F_future
    B, H, V, G, _, D = F_future.shape
    return {
        "F_t": F_t.reshape(B, V * G * G, D),
        "target": target.reshape(B, H, V * G * G, D),
        "w": w.reshape(B, H, V * G * G),
        "valid": valid,
    }
