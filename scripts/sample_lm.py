"""Generate text from a checkpoint.

Usage: ../.venv/bin/python scripts/sample_lm.py runs/tiny/best.pt --prompt "Once upon a time" [--n 3]
"""

import argparse
from pathlib import Path

import torch

from custom_frontier_model.evaluation import load_model
from custom_frontier_model.infra import pick_device
from custom_frontier_model.llm_core import BPETokenizer

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("checkpoint")
p.add_argument("--data", default="data/text/tinystories")
p.add_argument("--prompt", default="Once upon a time")
p.add_argument("--n", type=int, default=3)
p.add_argument("--max-new-tokens", type=int, default=120)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top-k", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

device = pick_device()
model, _ = load_model(args.checkpoint, device)
tok = BPETokenizer.load(Path(args.data) / "tokenizer.json")
gen = torch.Generator().manual_seed(args.seed)
ids = torch.tensor([tok.encode(args.prompt)], device=device)
budget = min(args.max_new_tokens, model.cfg.max_seq_len - ids.shape[1])
for i in range(args.n):
    out = model.generate(ids, budget, args.temperature, args.top_k, eos_id=tok.eos_id, generator=gen)
    print(f"--- sample {i + 1}\n{tok.decode(out[0].tolist())}\n")
