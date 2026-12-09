"""Checkpoints that can resume a run exactly (model, optimizer, step, RNG)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, **state: Any) -> None:
    """Atomic write: save to a temp file, then rename, so a crash never leaves
    a half-written checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    # weights_only=False: our checkpoints hold plain dicts, numbers and RNG
    # states. Only load checkpoints you created.
    return torch.load(path, map_location=map_location, weights_only=False)
