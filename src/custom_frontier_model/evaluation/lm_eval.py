"""Independent language-model evaluation, comparable across checkpoints.

Bits per byte (BPB) is the headline metric: loss normalised by the UTF-8
bytes of the evaluated text, so models with different tokenizers can be
compared. Every result records the checkpoint hash, eval-file hash and
settings, so numbers can be reproduced.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch

from ..llm_core import DecoderLM, ModelConfig
from ..training.checkpoint import load_checkpoint
from ..training.data import TokenDataset
from ..training.trainer import autocast_context


def file_sha256(path: str | Path, limit_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        remaining = limit_bytes
        while chunk := f.read(1 << 20 if remaining is None else min(1 << 20, remaining)):
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
                if remaining <= 0:
                    break
    return h.hexdigest()


def load_model(checkpoint: str | Path, device: str) -> tuple[DecoderLM, dict[str, Any]]:
    ck = load_checkpoint(checkpoint)
    model = DecoderLM(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint: str | Path,
    val_bin: str | Path,
    bytes_per_token: float,
    device: str,
    batch_size: int = 16,
    seq_len: int | None = None,
    max_batches: int | None = None,
    dtype: str = "float32",
) -> dict[str, Any]:
    model, ck = load_model(checkpoint, device)
    T = seq_len or model.cfg.max_seq_len
    data = TokenDataset(val_bin, model.cfg.vocab_size, T)
    total_loss, total_tokens = 0.0, 0
    for x, y in data.sequential_batches(batch_size, device, max_batches):
        with autocast_context(device, dtype):
            _, loss = model(x, y)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    mean = total_loss / total_tokens
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint)[:16],
        "step": ck.get("step"),
        "params": model.num_params(),
        "eval_file": str(val_bin),
        "eval_file_sha256": file_sha256(val_bin)[:16],
        "eval_tokens": total_tokens,
        "seq_len": T,
        "loss": round(mean, 4),
        "perplexity": round(math.exp(mean), 3),
        "bits_per_byte": round(mean / math.log(2) / bytes_per_token, 4),
        "dtype": dtype,
    }
