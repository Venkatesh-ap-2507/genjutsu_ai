# 0001: Build strategy, scope and honesty rules

Date: 07/12/2026. Status: accepted.

## Context
The goal is our own multimodal model for facial intelligence, not a wrapper around an existing LLM API. Hardware is one Apple M5 laptop (16 GB, no CUDA). Frontier models need about 10^25 FLOPs; this machine sustains about 4 x 10^12 FLOPs per second in training.

## Decision
1. Build every core component ourselves in PyTorch (tokenizer, transformer, ViT, projector, heads, training stack) and train prototypes from scratch locally.
2. Grow capability in stages with measurable exit tests (see ARCHITECTURE.md, roadmap). No stage is "done" on a demo alone.
3. For real capability, plan continued pretraining or distillation from openly licensed bases (Apache-2.0 class) on rented GPUs, in Phase 10, and label those weights as derived, not from scratch.
4. Third-party pretrained models may be used as baselines and as independent judges in evaluation, always listed in the provenance table.
5. Never report a metric that was not measured by our scripts, and keep every result reproducible (checkpoint hash, data hash, settings).
6. Never describe a prototype as frontier-scale.

## Consequences
Early models will be weak at language. That is expected; the value of Phases 3 to 8 is a correct, tested, understood stack that scales when compute is available.
