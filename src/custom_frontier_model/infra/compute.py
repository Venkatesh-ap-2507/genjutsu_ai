"""Back-of-envelope compute and memory estimates for decoder transformers.

Formulas (Kaplan et al. 2020; Hoffmann et al. 2022):
  training FLOPs  ~= 6 * N * D            (N params, D tokens)
  + attention     ~= 6 * 2 * L * T * d * D (score and value matmuls, causal not halved)
  compute-optimal D ~= 20 * N              (Chinchilla)
Memory for full training with AdamW in mixed precision ~= 16 bytes per param
(fp32 weights 4 + grads 4 + Adam moments 8), plus activations.
These are estimates; real runs must be measured.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


def transformer_params(
    vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int, ffn_hidden: int, tied: bool = True
) -> int:
    head_dim = d_model // n_heads
    attn = d_model * d_model * 2 + 2 * d_model * n_kv_heads * head_dim  # q, o, k, v
    ffn = 3 * d_model * ffn_hidden                                       # SwiGLU: gate, up, down
    norms = 2 * d_model
    emb = vocab_size * d_model * (1 if tied else 2)
    return n_layers * (attn + ffn + norms) + emb + d_model


@dataclass
class ComputeEstimate:
    params: int
    tokens: float
    train_flops: float
    weights_gib_bf16: float
    train_state_gib: float      # weights + grads + AdamW states, no activations
    activation_gib: float       # per micro-batch, with no activation checkpointing
    hours: float | None         # at the given sustained throughput

    def as_dict(self) -> dict:
        return asdict(self)


def estimate_training(
    params: int,
    tokens: float,
    n_layers: int,
    d_model: int,
    seq_len: int,
    micro_batch: int,
    sustained_tflops: float | None = None,
) -> ComputeEstimate:
    flops = 6 * params * tokens + 12 * n_layers * seq_len * d_model * tokens
    # ~34 * T * d bytes per layer per sequence in bf16 (Korthikanti et al. 2022, no recompute,
    # attention scores fused away by flash/SDPA kernels).
    activations = 34 * seq_len * d_model * n_layers * micro_batch
    return ComputeEstimate(
        params=params,
        tokens=tokens,
        train_flops=flops,
        weights_gib_bf16=params * 2 / 2**30,
        train_state_gib=params * 16 / 2**30,
        activation_gib=activations / 2**30,
        hours=flops / (sustained_tflops * 1e12) / 3600 if sustained_tflops else None,
    )
