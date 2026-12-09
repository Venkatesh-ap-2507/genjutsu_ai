"""Train our decoder LM from a YAML config.

Usage: ../.venv/bin/python scripts/train_lm.py --config configs/llm/tiny.yaml [--run-name NAME] [--max-steps N]
Re-running with the same run name resumes from runs/<name>/latest.pt.
"""

import argparse
import json
from pathlib import Path

import yaml

from custom_frontier_model.infra import estimate_training, inspect_hardware, transformer_params
from custom_frontier_model.llm_core import ModelConfig
from custom_frontier_model.training import TokenDataset, Trainer, TrainConfig, load_dataset_card

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--config", required=True)
p.add_argument("--run-name")
p.add_argument("--max-steps", type=int, help="stop early (the schedule still uses the config's max_steps)")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))
data_dir = Path(cfg["data"]["dir"])
if not (data_dir / "dataset_card.json").is_file():
    raise SystemExit(f"{data_dir} is not prepared. Run scripts/prepare_tinystories.py (see the config's header comment).")
card = load_dataset_card(data_dir)
mcfg = ModelConfig(vocab_size=card["vocab_size"], **cfg["model"])
tcfg = TrainConfig(**cfg["train"])
if tcfg.seq_len > mcfg.max_seq_len:
    raise SystemExit("train.seq_len must be <= model.max_seq_len")

run_dir = Path("runs") / (args.run_name or Path(args.config).stem)
env = inspect_hardware(benchmark=False)
n = transformer_params(mcfg.vocab_size, mcfg.d_model, mcfg.n_layers, mcfg.n_heads, mcfg.n_kv_heads, mcfg.ffn_hidden)
est = estimate_training(n, tcfg.max_steps * tcfg.tokens_per_step, mcfg.n_layers, mcfg.d_model, tcfg.seq_len, tcfg.batch_size)
print(json.dumps({"run_dir": str(run_dir), "device": env["device"], "params": n,
                  "train_tokens": tcfg.max_steps * tcfg.tokens_per_step,
                  "epochs_over_train_split": round(tcfg.max_steps * tcfg.tokens_per_step / card["splits"]["train"]["tokens"], 2),
                  "train_flops": f"{est.train_flops:.2e}", "train_state_gib": round(est.train_state_gib, 3)}, indent=2))

train = TokenDataset(data_dir / "train.bin", mcfg.vocab_size, tcfg.seq_len)
val = TokenDataset(data_dir / "val.bin", mcfg.vocab_size, tcfg.seq_len)
trainer = Trainer(mcfg, tcfg, train, val, run_dir, environment=env,
                  extra_config={"data": cfg["data"], "dataset_card": card, "config_file": args.config})
if trainer.step:
    print(f"resuming from step {trainer.step}")
print(json.dumps(trainer.train(args.max_steps)))
