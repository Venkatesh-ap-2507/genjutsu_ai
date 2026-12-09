"""Language-model training loop.

Features: AdamW with decoupled weight decay on matrices only, linear warmup +
cosine decay, gradient accumulation, gradient clipping, bf16 autocast on
CUDA/MPS, fixed-seed validation, exact resume (model, optimizer, step, data
RNG), atomic checkpoints, JSONL metrics.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ..llm_core import DecoderLM, ModelConfig
from .checkpoint import load_checkpoint, save_checkpoint
from .data import TokenDataset
from .schedule import cosine_with_warmup
from .tracking import RunLogger


@dataclass
class TrainConfig:
    batch_size: int = 16
    seq_len: int = 256
    grad_accum: int = 1
    max_steps: int = 1000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    log_interval: int = 10
    ckpt_interval: int = 500
    device: str = "auto"
    dtype: str = "bfloat16"     # autocast dtype on GPU; float32 disables autocast
    seed: int = 1337
    compile: bool = False

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.seq_len * self.grad_accum


def configure_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Weight decay on 2D+ tensors (matmuls, embeddings); none on norms."""
    decay, no_decay = [], []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8)


def autocast_context(device: str, dtype: str):
    if dtype == "float32" or device == "cpu":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=getattr(torch, dtype))


@torch.no_grad()
def evaluate_loss(model: DecoderLM, data: TokenDataset, cfg: TrainConfig, device: str) -> float:
    """Mean loss on a fixed set of validation windows (same windows every call)."""
    model.eval()
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = data.batch(cfg.batch_size, gen, device)
        with autocast_context(device, cfg.dtype):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


class Trainer:
    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        train_data: TokenDataset,
        val_data: TokenDataset,
        run_dir: str | Path,
        environment: dict[str, Any] | None = None,
        extra_config: dict[str, Any] | None = None,
    ):
        from ..infra import pick_device

        self.mcfg, self.tcfg = model_cfg, train_cfg
        self.device = pick_device(train_cfg.device)
        self.train_data, self.val_data = train_data, val_data
        self.run_dir = Path(run_dir)
        torch.manual_seed(train_cfg.seed)
        self.model = DecoderLM(model_cfg).to(self.device)
        self.optimizer = configure_optimizer(self.model, train_cfg)
        self.data_gen = torch.Generator().manual_seed(train_cfg.seed)
        self.step = 0
        self.best_val = math.inf

        resume = (self.run_dir / "latest.pt").is_file()
        if resume:
            self._load(self.run_dir / "latest.pt")
        self.forward_model = torch.compile(self.model) if train_cfg.compile else self.model
        config = {"model": model_cfg.to_dict(), "train": asdict(train_cfg), **(extra_config or {})}
        self.logger = RunLogger(self.run_dir, config, environment or {}, resume=resume)

    def _state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "best_val": self.best_val,
            "model_config": self.mcfg.to_dict(),
            "train_config": asdict(self.tcfg),
            "data_rng": self.data_gen.get_state(),
            "torch_rng": torch.get_rng_state(),
        }

    def _load(self, path: Path) -> None:
        ck = load_checkpoint(path, map_location="cpu")
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.step, self.best_val = ck["step"], ck["best_val"]
        self.data_gen.set_state(ck["data_rng"])
        torch.set_rng_state(ck["torch_rng"])

    def save(self, name: str) -> None:
        save_checkpoint(self.run_dir / name, **self._state())

    def train(self, max_steps: int | None = None) -> dict[str, float]:
        """Train until cfg.max_steps (or max_steps, for partial runs). Returns final metrics."""
        cfg, model = self.tcfg, self.model
        stop = min(cfg.max_steps, max_steps if max_steps is not None else cfg.max_steps)
        model.train()
        last: dict[str, float] = {}
        t_last, tokens_since = time.perf_counter(), 0
        while self.step < stop:
            lr = cosine_with_warmup(self.step, cfg.lr, cfg.min_lr, cfg.warmup_steps, cfg.max_steps)
            for g in self.optimizer.param_groups:
                g["lr"] = lr

            total = 0.0
            for _ in range(cfg.grad_accum):
                x, y = self.train_data.batch(cfg.batch_size, self.data_gen, self.device)
                with autocast_context(self.device, cfg.dtype):
                    _, loss = self.forward_model(x, y)
                (loss / cfg.grad_accum).backward()
                total += loss.item() / cfg.grad_accum
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
            tokens_since += cfg.tokens_per_step

            if not math.isfinite(total):
                self.logger.log(self.step, event="non_finite_loss", loss=total)
                raise FloatingPointError(f"loss became {total} at step {self.step}")

            if self.step % cfg.log_interval == 0 or self.step == stop:
                dt = time.perf_counter() - t_last
                last = {"loss": total, "lr": lr, "grad_norm": grad_norm, "tokens_per_s": tokens_since / dt}
                self.logger.log(self.step, **last)
                t_last, tokens_since = time.perf_counter(), 0

            # Validation and checkpointing are not training: pause the throughput
            # clock while they run so tokens_per_s measures training only.
            paused = time.perf_counter()
            if self.step % cfg.eval_interval == 0 or self.step == stop:
                val = evaluate_loss(model, self.val_data, cfg, self.device)
                last["val_loss"] = val
                self.logger.log(self.step, val_loss=val, val_ppl=math.exp(min(val, 50)))
                if val < self.best_val:
                    self.best_val = val
                    self.save("best.pt")

            if self.step % cfg.ckpt_interval == 0 or self.step == stop:
                self.save("latest.pt")
            t_last += time.perf_counter() - paused
        return last
