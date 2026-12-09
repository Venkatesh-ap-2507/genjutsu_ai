"""Processing options for a face-swap job, and their translation into the pipeline's command line.

The "quality" preset is the configuration measured best on the reference footage (08/12/2026):
HyperSwap 1b with pixel boost (up to 768 px swap), no GFPGAN restorer (it invents texture and lowers identity),
fine-detail matching capped at 1.5x, the actor's own mouth kept for exact lip-sync.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .media import InputError

MASK_KINDS = ("shirt", "beard", "skin", "hair", "earring")


@dataclass
class SwapOptions:
    preset: str = "quality"              # quality | fast
    target_seconds: float | None = None  # time where the person to replace shows the largest face
    remove_beard: bool = True            # reference is clean-shaven: remove the actor's beard
    remove_earrings: bool = True
    keep_mouth: bool = True              # the actor's own lips and inner mouth (exact lip-sync)
    match_appearance: bool = False       # shirt colour, hair colour, skin tone from the reference
    swap_hard_poses: bool = True         # also swap fast turns (the supervisor still reverts broken faces)
    execution: str = "cpu"               # cpu | coreml
    masks_dir: str | None = None         # folder with tracked masks (shirt/, beard/, ...) for this video
    max_frames: int | None = None        # quick tests

    @classmethod
    def from_dict(cls, data: dict | None) -> "SwapOptions":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise InputError(f"unknown option(s): {', '.join(unknown)}")
        opts = cls(**data)
        if opts.preset not in ("quality", "fast"):
            raise InputError("preset must be 'quality' or 'fast'")
        if opts.execution not in ("cpu", "coreml"):
            raise InputError("execution must be 'cpu' or 'coreml'")
        if opts.target_seconds is not None and opts.target_seconds < 0:
            raise InputError("target_seconds must be 0 or more")
        if opts.max_frames is not None and opts.max_frames < 1:
            raise InputError("max_frames must be at least 1")
        return opts

    def as_dict(self) -> dict:
        return asdict(self)


def resolve_masks_dir(masks_dir: str | None, project_root: Path) -> Path | None:
    """Mask folders must live inside the project's outputs/ folder (no arbitrary server paths)."""
    if not masks_dir:
        return None
    root = (project_root / "outputs").resolve()
    p = (project_root / masks_dir).resolve() if not Path(masks_dir).is_absolute() else Path(masks_dir).resolve()
    if root not in p.parents and p != root:
        raise InputError("masks_dir must be a folder inside the project's outputs/")
    if not p.is_dir():
        raise InputError(f"masks_dir {masks_dir!r} does not exist")
    return p


def build_cli_args(opts: SwapOptions, reference: Path, video: Path, output: Path, qc_report: Path,
                   project_root: Path) -> list[str]:
    args = ["--source", str(reference), "--target", str(video), "--output", str(output),
            "--qc-report", str(qc_report), "--generator", "hyperswap", "--swap-backend", "hybrid",
            "--face-mapping", "--execution", opts.execution]
    if opts.preset == "quality":
        args += ["--pixel-boost", "auto", "--no-restore", "--detail-max-gain", "1.5", "--photo-detail", "0"]
    if opts.target_seconds is not None:
        args += ["--target-frame", str(opts.target_seconds)]
    if opts.remove_beard:
        args.append("--shave")
    if opts.keep_mouth:
        args.append("--keep-mouth")
    if opts.remove_earrings:
        args.append("--remove-earrings")
    if opts.swap_hard_poses:
        args.append("--swap-hard-poses")
    if opts.match_appearance:
        args.append("--match-appearance")
    masks = resolve_masks_dir(opts.masks_dir, project_root)
    if masks is not None:
        for kind in MASK_KINDS:
            if (masks / kind).is_dir():
                args += [f"--{kind}-masks", str(masks / kind)]
    if opts.max_frames:
        args += ["--max-frames", str(opts.max_frames)]
    return args
