"""Future-token utilities for GeoForesight v4/v5.

M=32 learnable tokens are appended to the VLA input sequence (after proprio,
before action queries by default; after GT action tokens when action_conditioned).
Only their hidden states at layer L are consumed by GeoHead; at inference the
tokens are removed (read-mask off) or kept (read-mask on, negligible cost).
"""

import torch
import torch.nn as nn


class FutureTokens(nn.Module):
    def __init__(self, num_tokens: int = 32, llm_dim: int = 4096):
        super().__init__()
        self.num_tokens = num_tokens
        self.tokens = nn.Parameter(torch.randn(num_tokens, llm_dim) * 0.02)

    def forward(self, batch_size: int, dtype=None, device=None) -> torch.Tensor:
        """Returns [B, M, llm_dim]."""
        t = self.tokens
        if dtype is not None:
            t = t.to(dtype)
        if device is not None:
            t = t.to(device)
        return t.unsqueeze(0).expand(batch_size, -1, -1)


def apply_future_read_mask(attention_mask: torch.Tensor, future_slice: slice,
                           action_slice: slice, allow_action_to_future: bool) -> torch.Tensor:
    """Block action queries from attending to future tokens when read-mask is off.

    attention_mask: [B, seq_len] of 1/0 (HF convention, 1 = visible).
    Returns a [B, 1, seq_len, seq_len] additive mask (0 = attend, -inf = block)
    suitable for passing as `attention_mask` to a HF decoder-only model.
    """
    B, L = attention_mask.shape
    add = torch.zeros(B, 1, L, L, dtype=torch.float32, device=attention_mask.device)
    neg_inf = torch.finfo(torch.float32).min
    causal = torch.triu(torch.full((L, L), neg_inf, device=attention_mask.device), diagonal=1)
    add = add + causal[None, None]
    if not allow_action_to_future:
        add[:, :, action_slice, future_slice] = neg_inf
    # A 4D additive mask must explicitly retain padding and causal constraints.
    pad = (1.0 - attention_mask.float()) * neg_inf
    add = add + pad[:, None, None, :]
    return add
