"""Token datasets stored as flat uint16/uint32 binary files (memory-mapped).

A prepared dataset folder holds train.bin, val.bin, tokenizer.json and
dataset_card.json (source, licence, checksums, token counts). Training
reads random windows from the memmap, so datasets larger than RAM work.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def dtype_for_vocab(vocab_size: int) -> np.dtype:
    return np.dtype(np.uint16) if vocab_size <= 2**16 else np.dtype(np.uint32)


def write_tokens(path: str | Path, ids: list[int] | np.ndarray, vocab_size: int) -> int:
    arr = np.asarray(ids, dtype=dtype_for_vocab(vocab_size))
    if arr.size and int(arr.max()) >= vocab_size:
        raise ValueError("token id outside vocabulary")
    arr.tofile(path)
    return int(arr.size)


class TokenWriter:
    """Append token ids to a binary file in chunks, so huge corpora never sit
    in memory as Python lists. Use as a context manager."""

    def __init__(self, path: str | Path, vocab_size: int, flush_every: int = 1 << 22):
        self.path, self.vocab_size = Path(path), vocab_size
        self.dtype = dtype_for_vocab(vocab_size)
        self.flush_every = flush_every
        self.count = 0
        self._buf: list[int] = []
        self._f = None

    def __enter__(self) -> "TokenWriter":
        self._f = open(self.path, "wb")
        return self

    def write(self, ids: list[int]) -> None:
        self._buf.extend(ids)
        if len(self._buf) >= self.flush_every:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        arr = np.asarray(self._buf, dtype=np.int64)
        if int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
            raise ValueError("token id outside vocabulary")
        arr.astype(self.dtype).tofile(self._f)
        self.count += arr.size
        self._buf.clear()

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self._flush()
        finally:
            self._f.close()


class TokenDataset:
    def __init__(self, path: str | Path, vocab_size: int, seq_len: int):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=dtype_for_vocab(vocab_size), mode="r")
        self.seq_len = seq_len
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{path} has {len(self.data)} tokens, need more than seq_len + 1 = {seq_len + 1}")

    def __len__(self) -> int:
        return len(self.data)

    def batch(self, batch_size: int, generator: torch.Generator, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Random windows: x = tokens[i : i+T], y = tokens[i+1 : i+T+1]."""
        hi = len(self.data) - self.seq_len - 1
        starts = torch.randint(0, hi + 1, (batch_size,), generator=generator).tolist()
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def sequential_batches(self, batch_size: int, device: str = "cpu", max_batches: int | None = None):
        """Deterministic non-overlapping windows over the whole file, for evaluation."""
        T = self.seq_len
        n_windows = (len(self.data) - 1) // T
        done = 0
        for b in range(0, n_windows, batch_size):
            idx = range(b, min(b + batch_size, n_windows))
            x = np.stack([self.data[i * T : i * T + T] for i in idx]).astype(np.int64)
            y = np.stack([self.data[i * T + 1 : i * T + T + 1] for i in idx]).astype(np.int64)
            yield torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            done += 1
            if max_batches is not None and done >= max_batches:
                return


def load_dataset_card(folder: str | Path) -> dict:
    return json.loads((Path(folder) / "dataset_card.json").read_text())
