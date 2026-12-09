"""Causal multi-head attention with grouped-query attention and a KV cache.

- Grouped-query attention (GQA, Ainslie et al. 2023): n_kv_heads <= n_heads.
  Several query heads share one key/value head, which shrinks the KV cache
  (the main memory cost at long context) with little quality loss.
  n_kv_heads == n_heads is standard multi-head attention; 1 is multi-query.
- Uses torch scaled_dot_product_attention, which picks fused kernels
  (flash / memory-efficient) where the backend supports them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .embeddings import RotaryEmbedding


@dataclass
class LayerCache:
    k: torch.Tensor | None = None   # (B, n_kv_heads, T_past, head_dim)
    v: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.shape[-2]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, rope: RotaryEmbedding, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.rope = rope
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past = cache.length if cache is not None else 0
        q, k = self.rope(q, k, start_pos=past)
        if cache is not None:
            if cache.k is not None:
                k = torch.cat([cache.k, k], dim=2)
                v = torch.cat([cache.v, v], dim=2)
            cache.k, cache.v = k, v

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if past == 0:
            mask, causal = None, True
        elif T == 1:
            mask, causal = None, False  # one new token may attend to everything before it
        else:
            # New block of T tokens after `past` cached ones: row i sees keys <= past + i.
            S = past + T
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=past)
            causal = False
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal, dropout_p=self.dropout if self.training else 0.0
        )
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))
