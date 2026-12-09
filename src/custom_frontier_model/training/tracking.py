"""Minimal local experiment tracking: one folder per run.

runs/<name>/config.json      full resolved config
runs/<name>/environment.json hardware + library versions
runs/<name>/metrics.jsonl    one JSON object per logged step
Plain files, so results stay reproducible and diffable without a service.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class RunLogger:
    def __init__(self, run_dir: str | Path, config: dict[str, Any], environment: dict[str, Any], resume: bool = False):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if not resume:
            (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
            (self.dir / "environment.json").write_text(json.dumps(environment, indent=2, default=str))
        self._metrics = open(self.dir / "metrics.jsonl", "a", encoding="utf-8")
        self._t0 = time.time()

    def log(self, step: int, **values: Any) -> None:
        rec = {"step": step, "time_s": round(time.time() - self._t0, 2), **values}
        self._metrics.write(json.dumps(rec, default=float) + "\n")
        self._metrics.flush()

    def close(self) -> None:
        self._metrics.close()


def read_metrics(run_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
