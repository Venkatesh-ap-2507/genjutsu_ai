# 0004: Training stack on Apple M5 now, CUDA later

Date: 07/12/2026. Status: accepted.

## Measured facts
Apple M5, 16 GB unified memory (11.8 GiB usable by MPS), no CUDA. bf16 matmul peak 12.4 TFLOPS. Tiny model training: 30k tokens/s eager, about 83k tokens/s with `torch.compile` (about 3.7 TFLOPS sustained, measured over 400 steps with validation time excluded).

## Decision
- Plain PyTorch training loop (no Lightning / Accelerate yet): fewer moving parts, everything inspectable, exact resume tested.
- bf16 autocast on GPU; fp32 master weights in AdamW.
- `torch.compile` on by default (3x measured speed-up).
- Local file-based tracking (config.json, environment.json, metrics.jsonl per run) instead of a tracking service; results committed to `experiments/`.
- Device-agnostic code (cuda > mps > cpu). Distributed training (DDP, then FSDP) added when moving to rented GPUs in Phase 10.
- Estimate compute and memory (`scripts/estimate_compute.py`) before every run larger than the tiny config.

## Consequences
Local work is capped at about 100M parameters. The scale-up path is a configuration change plus a DDP/FSDP wrapper, not a rewrite.
