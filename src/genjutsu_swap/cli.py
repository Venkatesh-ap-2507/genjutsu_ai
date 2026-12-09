"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .pipeline import build_pipeline


def main() -> None:
    p = argparse.ArgumentParser(description="Reference-based video face swap")
    p.add_argument("--source", type=Path, required=True, help="reference face image")
    p.add_argument("--target", type=Path, required=True, help="input video")
    p.add_argument("--output", type=Path, required=True, help="output video (.mp4)")
    p.add_argument("--config", type=Path, default=None, help="default: configs/default.yaml in the project")
    p.add_argument("--target-face", type=Path, default=None,
                   help="image of the person in the video to replace; only that person is swapped")
    p.add_argument("--target-frame", type=float, default=None,
                   help="or: seconds into the video where the person to replace has the largest face")
    p.add_argument("--match-appearance", action="store_true",
                   help="also recolour the shirt and grey the hair to match the reference (needs the SegFormer model)")
    p.add_argument("--face-mapping", action="store_true",
                   help="map every swapped face as facial objects (2D/3D), supervise it, revert broken swaps, "
                        "measure expression preservation, and drive hair/skin edits from the map")
    p.add_argument("--qc-report", type=Path, default=None, help="write per-face maths-engine checks (JSON)")
    p.add_argument("--swap-backend", choices=["inswapper", "mesh", "hybrid"], default=None,
                   help="mesh = model-free swap: the reference photo's own pixels warped onto the face by "
                        "landmark geometry (sharp, follows the actor's expression; no swap network, no GFPGAN); "
                        "hybrid = inswapper, then the photo's own fine detail added on top by the same maths")
    p.add_argument("--generator", choices=["inswapper", "hyperswap"], default=None,
                   help="swap network: inswapper (128 px) or hyperswap (HyperSwap 1b, 256 px, sharper)")
    p.add_argument("--shirt-masks", type=Path, default=None,
                   help="folder of per-frame shirt masks from tools/track_masks.py (SAM 2); implies --match-appearance")
    p.add_argument("--swap-hard-poses", action="store_true",
                   help="also swap faces whose landmarks fail the maths check (fast turns, motion blur), without the "
                        "landmark-based steps; the face-map supervisor still reverts broken results")
    p.add_argument("--pixel-boost", default=None,
                   help="hyperswap: swap at k x 256 px (1, 2, 3 or auto by face size); sharp detail without a restorer")
    p.add_argument("--detail-max-gain", type=float, default=None,
                   help="cap for the fine-detail band matching (1.5 keeps a boosted face close to the footage)")
    p.add_argument("--execution", choices=["cpu", "coreml"], default=None,
                   help="ONNX execution provider for the swap model and restorer (coreml = Apple GPU / Neural Engine)")
    p.add_argument("--photo-detail", type=float, default=None,
                   help="strength of the reference photo's skin detail added after the swap (0 = off)")
    p.add_argument("--no-restore", action="store_true", help="turn the GFPGAN face restorer off")
    p.add_argument("--no-detail-match", action="store_true", help="turn the fine-detail band matching off")
    p.add_argument("--remove-earrings", action="store_true",
                   help="remove small earrings next to each swapped face (the reference wears none)")
    p.add_argument("--earring-masks", type=Path, default=None,
                   help="folder of per-frame earring masks (tools/track_masks.py) for shots without landmarks; "
                        "the earring is filled from the surrounding skin")
    p.add_argument("--hair-masks", type=Path, default=None,
                   help="folder of per-frame masks of the swapped person's hair (tools/track_masks.py) for shots with "
                        "no face map (turned away, fast turns): his hair gets the reference colour there too")
    p.add_argument("--skin-masks", type=Path, default=None,
                   help="folder of tracked masks of the person's own visible skin (ear, neck): the colour a beard seen "
                        "from behind (--beard-masks) is turned into")
    p.add_argument("--beard-masks", type=Path, default=None,
                   help="folder of per-frame masks (tools/track_masks.py) of beard seen where no face is "
                        "detected, e.g. from behind; the beard there is reduced without landmarks")
    p.add_argument("--shave", action="store_true",
                   help="hybrid backend: remove the actor's beard (for a clean-shaven reference)")
    p.add_argument("--keep-mouth", action="store_true",
                   help="hybrid backend: keep the actor's own lips and inner mouth so open-mouth expressions survive")
    p.add_argument("--max-frames", type=int, default=None, help="stop after this many frames (quick tests)")
    args = p.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    config_path = args.config or project_root / "configs" / "default.yaml"
    config = load_config(config_path)
    if args.match_appearance:
        config.setdefault("appearance", {})["enabled"] = True
    if args.shirt_masks:
        config.setdefault("appearance", {}).update(enabled=True, shirt_mask_dir=str(args.shirt_masks.resolve()))
    if args.beard_masks:
        config.setdefault("appearance", {}).update(enabled=True, beard_mask_dir=str(args.beard_masks.resolve()))
    if args.skin_masks:
        config.setdefault("appearance", {})["skin_mask_dir"] = str(args.skin_masks.resolve())
    if args.pixel_boost is not None:
        config.setdefault("swap", {})["pixel_boost"] = args.pixel_boost if args.pixel_boost == "auto" else int(args.pixel_boost)
    if args.photo_detail is not None:
        config.setdefault("swap", {}).setdefault("detail", {})["strength"] = args.photo_detail
    if args.detail_max_gain is not None:
        config.setdefault("blending", {})["detail_max_gain"] = args.detail_max_gain
    if args.execution:
        prov = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if args.execution == "coreml" else ["CPUExecutionProvider"]
        config.setdefault("swap", {})["providers"] = prov
        config.setdefault("restoration", {})["providers"] = prov
    if args.no_restore:
        config.setdefault("restoration", {})["enabled"] = False
    if args.no_detail_match:
        config.setdefault("blending", {})["detail_match"] = False
    if args.earring_masks:
        config.setdefault("appearance", {})["earring_mask_dir"] = str(args.earring_masks.resolve())
    if args.hair_masks:
        config.setdefault("appearance", {})["hair_mask_dir"] = str(args.hair_masks.resolve())
    if args.keep_mouth:
        config.setdefault("swap", {})["keep_mouth"] = True
    if args.shave:
        config.setdefault("swap", {}).setdefault("shave", {})["enabled"] = True
    if args.face_mapping:
        config.setdefault("face_mapping", {})["enabled"] = True
    if args.swap_backend:
        config.setdefault("swap", {})["backend"] = args.swap_backend
    if args.generator:
        config.setdefault("swap", {})["generator"] = args.generator
    pipeline = build_pipeline(config, project_root)
    pipeline.remove_earrings = bool(args.remove_earrings or config.get("swap", {}).get("remove_earrings", False))
    pipeline.swap_hard_poses = bool(args.swap_hard_poses or config.get("swap", {}).get("hard_poses", False))
    target_image = None
    if args.target_face is not None or args.target_frame is not None:
        import cv2

        if args.target_face is not None:
            target_image = cv2.imread(str(args.target_face))
        else:
            cap = cv2.VideoCapture(str(args.target))
            cap.set(cv2.CAP_PROP_POS_MSEC, args.target_frame * 1000)
            ok, target_image = cap.read()
            cap.release()
            target_image = target_image if ok else None
        if target_image is None:
            sys.exit("could not read the target face image/frame")
        pipeline.faces = "match"

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            print(f"\r  frame {done}/{total or '?'}", end="", file=sys.stderr, flush=True)

    summary = pipeline.run(args.source, args.target, args.output, args.max_frames, progress, target_image)
    print(file=sys.stderr)
    if args.qc_report:
        args.qc_report.parent.mkdir(parents=True, exist_ok=True)
        args.qc_report.write_text(json.dumps({"summary": summary.as_dict(), "faces": summary.qc,
                                              "face_maps": summary.face_map_records}, indent=1))
    print(json.dumps(summary.as_dict(), indent=2))


if __name__ == "__main__":
    main()
