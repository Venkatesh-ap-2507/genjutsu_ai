# 0003: Decoder-only transformer design

Date: 07/12/2026. Status: accepted.

## Decision
Pre-norm decoder-only transformer with RMSNorm, RoPE, grouped-query attention, SwiGLU feed-forward, no biases, tied embeddings, KV cache, and an `inputs_embeds` entry point for multimodal tokens.

## Why these, and not alternatives
| Choice | Alternative | Reason |
|---|---|---|
| Decoder-only | Encoder-decoder (T5) | One stack for generation, tool calls and multimodal input; the dominant, best-studied design. |
| RoPE | Learned absolute, ALiBi | Relative, parameter-free, compatible with long-context extension methods. |
| GQA (n_kv_heads configurable) | Full MHA | Smaller KV cache for long contexts and video; MHA and MQA remain available by config. |
| SwiGLU | GELU MLP | Better quality per parameter in published ablations (Shazeer 2020). |
| RMSNorm pre-norm | LayerNorm post-norm | Stable without careful warmup; cheaper. |
| Tied embeddings | Separate output matrix | At 4096 vocab and 256 width, saves 1M of 6.5M parameters. |
| Mixture-of-experts | | Deferred: adds routing complexity; dense is the right baseline first. |

## Verified by tests
Causality (future tokens cannot change earlier outputs), KV-cache outputs equal full recompute for MHA, GQA and MQA, RoPE scores depend only on relative position, parameter count matches the analytic formula, a single batch can be overfitted, generation is deterministic at temperature 0.
