"""Phase 1: record this machine's hardware and PyTorch support.

Usage: ../.venv/bin/python scripts/inspect_hardware.py [--out experiments/hardware.json]
"""

import argparse
import json
from pathlib import Path

from custom_frontier_model.infra import inspect_hardware

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--out", type=Path, default=Path("experiments/hardware.json"))
p.add_argument("--no-benchmark", action="store_true")
args = p.parse_args()
info = inspect_hardware(benchmark=not args.no_benchmark)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
