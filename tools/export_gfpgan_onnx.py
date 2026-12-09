"""One-time conversion: official GFPGAN v1.4 PyTorch weights -> ONNX.

The pipeline runs GFPGAN with onnxruntime, so torch is only needed here.
Setup (once):
    ../.venv/bin/pip install torch onnx
    ../.venv/bin/pip install --no-deps gfpgan==1.3.8   # model code only; basicsr is not needed
    curl -L -o models/GFPGANv1.4.pth \\
        https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth
Run:
    ../.venv/bin/python tools/export_gfpgan_onnx.py

basicsr (a GFPGAN dependency that no longer imports with current torchvision)
is replaced by two tiny stand-ins. The model code only uses it for a class
registry and for weight initialisation, which is overwritten when the
checkpoint loads.

Licence: GFPGAN is Apache 2.0, but its StyleGAN2 parts are under the NVIDIA
Source Code License (research or evaluation use only).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PTH_SHA256 = "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gfpgan_class():
    """Import GFPGANv1Clean without running gfpgan/__init__ (which needs basicsr)."""

    class _Registry:
        def register(self, *args, **kwargs):
            return lambda obj: obj

    stubs = {
        "basicsr": types.ModuleType("basicsr"),
        "basicsr.utils": types.ModuleType("basicsr.utils"),
        "basicsr.utils.registry": types.ModuleType("basicsr.utils.registry"),
        "basicsr.archs": types.ModuleType("basicsr.archs"),
        "basicsr.archs.arch_util": types.ModuleType("basicsr.archs.arch_util"),
    }
    stubs["basicsr.utils.registry"].ARCH_REGISTRY = _Registry()
    stubs["basicsr.archs.arch_util"].default_init_weights = lambda *a, **k: None
    for name, mod in stubs.items():
        sys.modules.setdefault(name, mod)

    spec = importlib.util.find_spec("gfpgan")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("gfpgan is not installed: pip install --no-deps gfpgan==1.3.8")
    archs = Path(list(spec.submodule_search_locations)[0]) / "archs"
    pkg = types.ModuleType("_gfpgan_archs")
    pkg.__path__ = [str(archs)]
    sys.modules["_gfpgan_archs"] = pkg
    return importlib.import_module("_gfpgan_archs.gfpganv1_clean_arch").GFPGANv1Clean


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", type=Path, default=ROOT / "models" / "GFPGANv1.4.pth")
    p.add_argument("--output", type=Path, default=ROOT / "models" / "gfpgan_1.4.onnx")
    args = p.parse_args()

    if sha256(args.weights) != PTH_SHA256:
        raise SystemExit(f"{args.weights} does not match the official GFPGAN v1.4 checksum")

    GFPGANv1Clean = load_gfpgan_class()
    net = GFPGANv1Clean(
        out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
        fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True, narrow=1, sft_half=True,
    )
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["params_ema" if "params_ema" in ckpt else "params"], strict=True)
    net.eval()

    class Export(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            # Fixed noise buffers so the output is deterministic.
            return self.inner(x, return_rgb=False, randomize_noise=False)[0]

    model = Export(net).eval()
    dummy = torch.rand(1, 3, 512, 512) * 2 - 1
    with torch.no_grad():
        expected = model(dummy).numpy()
    torch.onnx.export(
        model, (dummy,), str(args.output), input_names=["input"], output_names=["output"],
        opset_version=17, dynamo=False,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": dummy.numpy()})[0]
    diff = float(np.abs(got - expected).max())
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.0f} MB), max diff vs torch {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("ONNX output does not match torch; do not use this file")


if __name__ == "__main__":
    main()
