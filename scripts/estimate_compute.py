"""Estimate params, FLOPs, memory and wall-clock time before training anything.

Usage:
  ../.venv/bin/python scripts/estimate_compute.py --config configs/llm/tiny.yaml --tokens 3e7 --tflops 2.0
  ../.venv/bin/python scripts/estimate_compute.py --table      # standard size ladder
"""

import argparse
import json

import yaml

from custom_frontier_model.infra import estimate_training, transformer_params
from custom_frontier_model.llm_core import ModelConfig

# (name, vocab, d_model, layers, heads, kv_heads, seq_len): illustrative sizes.
LADDER = [
    ("tiny (this repo)", 4096, 256, 6, 8, 4, 256),
    ("small (this repo)", 4096, 512, 8, 8, 4, 512),
    ("~100M (GPT-2 small class)", 32000, 768, 12, 12, 4, 1024),
    ("~0.8B", 32000, 2048, 16, 16, 8, 2048),
    ("~6B", 32000, 4096, 32, 32, 8, 4096),
    ("~55B", 32000, 8192, 80, 64, 8, 8192),
]


def row(name, vocab, d, L, H, KV, T, tokens=None, tflops=None, micro=8):
    ffn = ModelConfig(vocab_size=vocab, d_model=d).ffn_hidden
    n = transformer_params(vocab, d, L, H, KV, ffn)
    D = tokens if tokens else 20 * n
    e = estimate_training(n, D, L, d, T, micro, tflops)
    return {
        "model": name, "params_M": round(n / 1e6, 1), "tokens_B": round(D / 1e9, 3), "flops": f"{e.train_flops:.2e}",
        "train_state_GiB": round(e.train_state_gib, 2), "activations_GiB_per_microbatch": round(e.activation_gib, 2),
        "hours_at_tflops": round(e.hours, 2) if e.hours else None,
    }


p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--config")
p.add_argument("--tokens", type=float, help="training tokens (default: 20 x params, Chinchilla)")
p.add_argument("--tflops", type=float, help="sustained TFLOPS you actually measured")
p.add_argument("--table", action="store_true")
args = p.parse_args()

if args.table or not args.config:
    for r in LADDER:
        print(json.dumps(row(*r, tflops=args.tflops)))
else:
    cfg = yaml.safe_load(open(args.config))
    m, t = cfg["model"], cfg["train"]
    vocab = cfg["data"]["vocab_size"]
    print(json.dumps(row(args.config, vocab, m["d_model"], m["n_layers"], m["n_heads"], m["n_kv_heads"],
                         t["seq_len"], args.tokens, args.tflops, t["batch_size"]), indent=2))
