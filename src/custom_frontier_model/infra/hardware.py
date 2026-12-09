"""Inspect the local machine so training plans start from facts, not guesses."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def pick_device(preferred: str = "auto") -> str:
    """cuda > mps > cpu, unless a device is named explicitly."""
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def measure_matmul_tflops(device: str, dtype_name: str = "bfloat16", n: int = 4096, repeats: int = 10) -> float | None:
    """Peak dense matmul throughput. Real training reaches a fraction of this."""
    import torch

    dtype = getattr(torch, dtype_name)
    try:
        a = torch.randn(n, n, device=device, dtype=dtype)
        sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)
        a @ a
        sync()
        t = time.perf_counter()
        for _ in range(repeats):
            a @ a
        sync()
        return 2 * n**3 * repeats / (time.perf_counter() - t) / 1e12
    except (RuntimeError, TypeError):
        return None


def inspect_hardware(benchmark: bool = True) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cpu_cores": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mps_available": torch.backends.mps.is_available(),
    }
    mem = _sysctl("hw.memsize")
    if mem:
        info["ram_gib"] = round(int(mem) / 2**30, 1)
    total, _, free = shutil.disk_usage("/")
    info["disk_total_gib"], info["disk_free_gib"] = round(total / 2**30), round(free / 2**30)

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["gpu_memory_gib"] = round(p.total_memory / 2**30, 1)
        info["gpu_count"] = torch.cuda.device_count()
    elif torch.backends.mps.is_available():
        info["gpu"] = (_sysctl("machdep.cpu.brand_string") or "Apple silicon") + " GPU (unified memory)"
        info["gpu_memory_gib"] = round(torch.mps.recommended_max_memory() / 2**30, 1)
        info["gpu_count"] = 1
    device = pick_device()
    info["device"] = device
    if benchmark and device != "cpu":
        for dt in ("float32", "bfloat16"):
            v = measure_matmul_tflops(device, dt)
            info[f"matmul_tflops_{dt}"] = round(v, 2) if v else None
    return info
