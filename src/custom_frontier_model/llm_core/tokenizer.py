"""Byte-level BPE tokenizer, trained by us.

Design (see documentation/decisions/0002-tokenizer.md):
- Base vocabulary is the 256 byte values, so any UTF-8 text encodes with no
  unknown tokens.
- Text is first split into chunks (words, numbers, punctuation, whitespace)
  with a GPT-2 style pattern, so merges never cross word boundaries.
- Merges are learned by repeatedly fusing the most frequent adjacent pair,
  with incremental pair counts so training scales to millions of words.
- Special tokens sit after the merges. Some are reserved now for the
  multimodal model (image and structured-output markers) so the ids stay
  stable when those phases arrive.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

# Words (with leading space), numbers in groups of up to 3 digits, punctuation
# runs, and whitespace. Non-ASCII letters fall into the punctuation class,
# which is still lossless because everything is bytes underneath.
SPLIT_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?\d{1,3}| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+"""
)

SPECIAL_TOKENS = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|image_start|>",   # reserved: vision tokens (phase 5)
    "<|image_end|>",
    "<|tool_call|>",     # reserved: math engine calls (phase 6)
    "<|tool_result|>",
    "<|json|>",          # reserved: structured output
)


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None, special_tokens: Iterable[str] = SPECIAL_TOKENS):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_tokens = {tok: base + i for i, tok in enumerate(special_tokens)}
        self.special_ids = {i: tok for tok, i in self.special_tokens.items()}
        self._special_re = (
            re.compile("(" + "|".join(re.escape(t) for t in self.special_tokens) + ")") if self.special_tokens else None
        )
        self._cache: dict[str, list[int]] = {}

    # ---- properties
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    # ---- training
    @classmethod
    def train(
        cls, texts: Iterable[str], vocab_size: int, special_tokens: Iterable[str] = SPECIAL_TOKENS, min_frequency: int = 2
    ) -> BPETokenizer:
        special_tokens = tuple(special_tokens)
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")

        chunk_counts: Counter[str] = Counter()
        for text in texts:
            chunk_counts.update(SPLIT_PATTERN.findall(text))
        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts: Counter[tuple[int, int]] = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[wi]
                where[p].add(wi)

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_counts:
                break
            pair, count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
            if count < min_frequency:
                break
            new_id = 256 + step
            merges.append(pair)
            for wi in list(where.pop(pair, ())):
                old = words[wi]
                new = _merge(old, pair, new_id)
                if new == old:
                    continue
                f = freqs[wi]
                for p in zip(old, old[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                for p in zip(new, new[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                words[wi] = new
            pair_counts.pop(pair, None)
        return cls(merges, special_tokens)

    # ---- encode / decode
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            ids = _merge(ids, best, self.ranks[best])
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, allow_special: bool = False) -> list[int]:
        """Encode text. Special-token strings are only recognised if allow_special,
        so user text can never inject control tokens by accident."""
        out = [self.bos_id] if add_bos else []
        parts = self._special_re.split(text) if (allow_special and self._special_re) else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_tokens:
                out.append(self.special_tokens[part])
                continue
            for chunk in SPLIT_PATTERN.findall(part):
                out.extend(self._encode_chunk(chunk))
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        pieces: list[str] = []
        for i in ids:
            i = int(i)
            if i in self.special_ids:
                if not skip_special:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                    pieces.append(self.special_ids[i])
                continue
            if i not in self.vocab:
                raise ValueError(f"unknown token id {i}")
            buf.extend(self.vocab[i])
        pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    # ---- persistence
    def save(self, path: str | Path) -> None:
        data = {
            "type": "byte_bpe",
            "version": 1,
            "pattern": SPLIT_PATTERN.pattern,
            "merges": self.merges,
            "special_tokens": list(self.special_tokens),
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "byte_bpe" or data.get("pattern") != SPLIT_PATTERN.pattern:
            raise ValueError(f"{path} is not a compatible byte_bpe tokenizer")
        return cls([tuple(m) for m in data["merges"]], data["special_tokens"])
