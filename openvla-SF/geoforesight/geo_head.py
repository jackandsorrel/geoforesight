"""Minimal future-geometry projection head (GeoForesight v4/v5).

A shared linear layer projects each future token into VGGT feature space. The
32 tokens are arranged as two 4x4 token grids (one per view), and each token
covers a fixed 2x2 output patch. Learned patch biases distinguish positions;
v5 adds one learned bias per action-chunk step. No attention or transformer
blocks are used, and the whole head is discarded at inference.

Targets come from VggtCache.get(); see `cosine_align_loss` for the loss.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn


class GeoHead(nn.Module):
    def __init__(self, llm_dim: int, vggt_dim: int = 2048, grid: int = 8,
                 num_tokens: int = 32, horizon: int = 8, mode: str = "single",
                 num_views: int = 2):
        super().__init__()
        assert mode in ("single", "step"), "the minimal GeoHead supports only v4 single and v5 step"
        assert num_tokens % num_views == 0
        tokens_per_view = num_tokens // num_views
        token_grid = math.isqrt(tokens_per_view)
        assert token_grid * token_grid == tokens_per_view and grid % token_grid == 0

        self.mode, self.grid, self.horizon = mode, grid, horizon
        self.num_views, self.token_grid = num_views, token_grid
        self.vggt_dim = vggt_dim
        self.token_proj = nn.Linear(llm_dim, vggt_dim)
        self.patch_bias = nn.Parameter(torch.zeros(num_views, grid, grid, vggt_dim))
        self.step_bias = nn.Parameter(torch.zeros(horizon, 1, vggt_dim)) if mode == "step" else None

    def _expand_grid(self, h: torch.Tensor) -> torch.Tensor:
        """[B,M,D] -> [B,V*G*G,D], with each token expanded to a 2x2 patch for the default shape."""
        B = h.shape[0]
        V, tg, G, D = self.num_views, self.token_grid, self.grid, self.vggt_dim
        scale = G // tg
        h = h.reshape(B, V, tg, tg, D)
        h = h[:, :, :, None, :, None, :].expand(B, V, tg, scale, tg, scale, D)
        return h.reshape(B, V, G, G, D) + self.patch_bias.unsqueeze(0)

    def forward(self, h_tokens: torch.Tensor):
        """h_tokens: [B,M,llm_dim].

        Returns [B,V*G*G,vggt_dim] for v4 and [B,H,V*G*G,vggt_dim] for v5.
        """
        h = self._expand_grid(self.token_proj(h_tokens))
        h = h.flatten(1, 3)  # [B,V*G*G,D]
        if self.mode == "single":
            return h
        return torch.stack([h + self.step_bias[k].unsqueeze(0) for k in range(self.horizon)], dim=1)


def cosine_align_loss(pred: torch.Tensor, target: torch.Tensor,
                      w: torch.Tensor | None = None, valid: torch.Tensor | None = None,
                      return_per_step: bool = False):
    """Cosine alignment with optional per-patch weights and per-step validity mask.

    pred:   [B,(H,)N,D]   head outputs (N = V*G*G)
    target: [B,(H,)N,D]   VGGT features (or residual F_{t+k} - F_t), detached
    w:      [B,(H,)N]     change weights (optional)
    valid:  [B,H]         1.0 for valid steps (only for step-like modes)
    return_per_step: also return the batch-averaged loss at each horizon k.
    """
    if pred.shape != target.shape:
        raise ValueError(f"prediction/target shape mismatch: {pred.shape} vs {target.shape}; check cache_grid/views")
    step_like = pred.dim() == 4
    if not step_like:
        pred, target = pred.unsqueeze(1), target.unsqueeze(1)
        if w is not None:
            w = w.unsqueeze(1)
    pred_n = Fn.normalize(pred.float(), dim=-1)
    target_n = Fn.normalize(target.float(), dim=-1)
    per_patch = 1.0 - (pred_n * target_n).sum(dim=-1)  # [B,H,N]
    if w is not None:
        per_patch = per_patch * w.float()
        denom = w.float().sum(dim=-1).clamp(min=1e-6)
    else:
        denom = torch.full(per_patch.shape[:2], per_patch.shape[-1],
                           device=per_patch.device, dtype=per_patch.dtype)
    per_step = per_patch.sum(dim=-1) / denom  # [B,H]
    if valid is not None:
        valid = valid.float()
        weighted = per_step * valid
        loss = weighted.sum() / valid.sum().clamp(min=1.0)
        horizon_loss = weighted.sum(dim=0) / valid.sum(dim=0).clamp(min=1.0)
    else:
        loss = per_step.mean()
        horizon_loss = per_step.mean(dim=0)
    return (loss, horizon_loss) if return_per_step else loss
