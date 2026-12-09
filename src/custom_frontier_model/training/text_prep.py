"""Streaming text preparation: split documents, dedupe against a held-out set,
encode to token files without loading the corpus into memory."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..llm_core import BPETokenizer
from .data import TokenWriter

SEPARATOR = "<|endoftext|>"


def iter_documents(path: str | Path, separator: str = SEPARATOR) -> Iterator[str]:
    """Yield stripped, non-empty documents from a text file, reading line by line."""
    parts: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            while separator in line:
                before, line = line.split(separator, 1)
                parts.append(before)
                doc = "".join(parts).strip()
                parts = []
                if doc:
                    yield doc
            parts.append(line)
    doc = "".join(parts).strip()
    if doc:
        yield doc


def doc_key(doc: str) -> str:
    """Hash of whitespace-normalised text, for exact-duplicate detection."""
    return hashlib.sha1(" ".join(doc.split()).encode("utf-8")).hexdigest()


def encode_documents(
    docs: Iterable[str], tok: BPETokenizer, out: str | Path, exclude: set[str] | None = None, progress_every: int = 0
) -> dict[str, int]:
    """Encode documents (each followed by <|eos|>) into out. Documents whose
    key is in `exclude` are skipped. Returns counts for the dataset card."""
    stats = {"documents": 0, "skipped_duplicates": 0, "bytes": 0, "tokens": 0}
    with TokenWriter(out, tok.vocab_size) as w:
        for doc in docs:
            if exclude and doc_key(doc) in exclude:
                stats["skipped_duplicates"] += 1
                continue
            w.write(tok.encode(doc, add_eos=True))
            stats["documents"] += 1
            stats["bytes"] += len(doc.encode("utf-8"))
            if progress_every and stats["documents"] % progress_every == 0:
                print(f"  {stats['documents']:,} documents", flush=True)
    stats["tokens"] = w.count
    return stats
