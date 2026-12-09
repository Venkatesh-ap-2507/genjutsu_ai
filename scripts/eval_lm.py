"""Evaluate one or more checkpoints on the same held-out data; append results.

Usage: ../.venv/bin/python scripts/eval_lm.py runs/tiny/best.pt [more.pt ...] --data data/text/tinystories
Results are appended to experiments/lm_eval_results.jsonl so versions can be compared.
"""

import argparse
import json
import time
from pathlib import Path

from custom_frontier_model.evaluation import evaluate_checkpoint
from custom_frontier_model.infra import pick_device
from custom_frontier_model.training import load_dataset_card

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("checkpoints", nargs="+")
p.add_argument("--data", default="data/text/tinystories")
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--max-batches", type=int)
p.add_argument("--out", default="experiments/lm_eval_results.jsonl")
args = p.parse_args()

card = load_dataset_card(args.data)
device = pick_device()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
for ck in args.checkpoints:
    r = evaluate_checkpoint(ck, Path(args.data) / "val.bin", card["splits"]["val"]["bytes_per_token"], device,
                            args.batch_size, max_batches=args.max_batches)
    r["evaluated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    r["dataset"] = card["name"]
    print(json.dumps(r))
    with open(args.out, "a") as f:
        f.write(json.dumps(r) + "\n")
