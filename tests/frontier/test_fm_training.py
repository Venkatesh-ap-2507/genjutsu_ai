import numpy as np
import pytest
import torch

from custom_frontier_model.infra import estimate_training, transformer_params
from custom_frontier_model.llm_core import ModelConfig
from custom_frontier_model.training import (
    TokenDataset, Trainer, TrainConfig, cosine_with_warmup, read_metrics, write_tokens,
)


def test_schedule_shape():
    lrs = [cosine_with_warmup(s, 1.0, 0.1, 10, 100) for s in range(120)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[55] < lrs[20] and lrs[99] == pytest.approx(0.1, abs=1e-3) and lrs[110] == 0.1


def test_dataset_windows_are_shifted_by_one(tmp_path):
    write_tokens(tmp_path / "a.bin", np.arange(1000) % 50, vocab_size=50)
    ds = TokenDataset(tmp_path / "a.bin", 50, seq_len=8)
    x, y = ds.batch(4, torch.Generator().manual_seed(0))
    assert x.shape == (4, 8)
    torch.testing.assert_close(x[:, 1:], y[:, :-1])
    seq = list(ds.sequential_batches(10))
    assert sum(b[0].shape[0] for b in seq) == 999 // 8
    with pytest.raises(ValueError):
        write_tokens(tmp_path / "b.bin", [60], vocab_size=50)


def _setup(tmp_path):
    rng = np.random.default_rng(0)
    # learnable data: a repeating pattern with noise
    pattern = np.tile(np.arange(20), 400)
    noisy = np.where(rng.random(pattern.size) < 0.05, rng.integers(0, 20, pattern.size), pattern)
    write_tokens(tmp_path / "train.bin", noisy, 20)
    write_tokens(tmp_path / "val.bin", pattern[:2000], 20)
    mcfg = ModelConfig(vocab_size=20, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
    tcfg = TrainConfig(batch_size=8, seq_len=32, max_steps=60, lr=3e-3, min_lr=3e-4, warmup_steps=5,
                       eval_interval=20, eval_batches=4, log_interval=10, ckpt_interval=20, device="cpu", seed=3)
    tr = TokenDataset(tmp_path / "train.bin", 20, 32)
    va = TokenDataset(tmp_path / "val.bin", 20, 32)
    return mcfg, tcfg, tr, va


def test_training_learns_and_logs(tmp_path):
    mcfg, tcfg, tr, va = _setup(tmp_path)
    out = Trainer(mcfg, tcfg, tr, va, tmp_path / "run").train()
    assert out["val_loss"] < 1.0   # uniform guess would be ln(20) = 3.0
    m = read_metrics(tmp_path / "run")
    assert any("val_loss" in r for r in m) and (tmp_path / "run" / "best.pt").is_file()


def test_resume_is_exact(tmp_path):
    mcfg, tcfg, tr, va = _setup(tmp_path)
    straight = Trainer(mcfg, tcfg, tr, va, tmp_path / "a")
    straight.train()

    first = Trainer(mcfg, tcfg, tr, va, tmp_path / "b")
    first.train(max_steps=20)                      # stops and saves latest.pt at step 20
    resumed = Trainer(mcfg, tcfg, tr, va, tmp_path / "b")
    assert resumed.step == 20
    resumed.train()
    for (n, p), (_, q) in zip(straight.model.state_dict().items(), resumed.model.state_dict().items()):
        torch.testing.assert_close(p, q, msg=n)


def test_compute_estimate_matches_6nd():
    n = transformer_params(4096, 256, 4, 8, 4, 704)
    e = estimate_training(n, 1e8, n_layers=4, d_model=256, seq_len=256, micro_batch=16, sustained_tflops=1.0)
    assert e.train_flops == pytest.approx(6 * n * 1e8 + 12 * 4 * 256 * 256 * 1e8)
    assert e.hours == pytest.approx(e.train_flops / 1e12 / 3600)
    assert e.train_state_gib == pytest.approx(n * 16 / 2**30)


def test_throughput_excludes_eval_and_checkpoint_time(tmp_path, monkeypatch):
    import time

    import custom_frontier_model.training.trainer as trainer_mod

    mcfg, tcfg, tr, va = _setup(tmp_path)
    tcfg.max_steps, tcfg.log_interval, tcfg.eval_interval = 40, 10, 10
    real_eval = trainer_mod.evaluate_loss

    def slow_eval(*a, **k):
        time.sleep(0.5)                       # far longer than 10 tiny training steps
        return real_eval(*a, **k)

    monkeypatch.setattr(trainer_mod, "evaluate_loss", slow_eval)
    t = Trainer(mcfg, tcfg, tr, va, tmp_path / "run")
    start = time.perf_counter()
    t.train()
    wall = time.perf_counter() - start
    rates = [r["tokens_per_s"] for r in read_metrics(tmp_path / "run") if "tokens_per_s" in r]
    naive = 40 * tcfg.tokens_per_step / wall  # what the old code would report, roughly
    # windows after the first must not be dragged down by the 0.5 s evals
    assert min(rates[1:]) > 3 * naive
