"""Token embeddings and rotary position embeddings (RoPE).

RoPE (Su et al. 2021) rotates query and key vectors by an angle that grows
with position, so attention scores depend on relative distance. It adds no
parameters and extends to longer contexts more gracefully than learned
absolute positions. See documentation/decisions/0003-llm-architecture.md.
"""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(ids, self.weight)


class RotaryEmbedding(nn.Module):
    """Precomputed cos/sin tables; "rotate half" convention (GPT-NeoX / Llama)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)              # (T, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)       # (T, head_dim)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self.max_seq_len = max_seq_len

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: (B, H, T, head_dim). start_pos: position of the first token (KV cache)."""
        T = q.shape[-2]
        if start_pos + T > self.max_seq_len:
            raise ValueError(f"sequence of {start_pos + T} exceeds max_seq_len {self.max_seq_len}")
        cos = self.cos[start_pos : start_pos + T].to(q.dtype)
        sin = self.sin[start_pos : start_pos + T].to(q.dtype)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin
