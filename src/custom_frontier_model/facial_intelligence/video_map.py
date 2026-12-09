"""Map facial objects across video frames: tracking, temporal checks, overlay video.

One face is followed through the clip: chosen by a target embedding when given (e.g. the
person being swapped), otherwise the largest face in the first frame, then by box overlap.
Every mapped frame is supervised (supervisory_model.checks) with the previous frame as context.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..supervisory_model.checks import supervise
from . import render
from .mapper import FaceObjectMapper


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def map_video(mapper: FaceObjectMapper, video: str | Path, out_dir: str | Path, every: int = 1,
              max_frames: int | None = None, choose: Callable | None = None,
              progress: Callable[[int, int], None] | None = None) -> dict:
    """choose(frame, faces) -> index of the face to follow in this frame, or None. Default: tracking by IoU."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer, prev_map, prev_box, prev_i = None, None, None, -10**9
    stats = {"frames": 0, "frames_mapped": 0, "frames_supervision_failed": 0, "checks_failed": {}}
    jitter, depth = [], []
    jl = open(out_dir / "frames.jsonl", "w")
    i = -1
    while True:
        ok, frame = cap.read()
        i += 1
        if not ok or (max_frames is not None and i >= max_frames):
            break
        stats["frames"] += 1
        if i % every:
            continue
        faces = mapper.landmarker.detect(frame)
        k = None
        if faces:
            if choose is not None:
                k = choose(frame, faces)
            elif prev_box is not None:
                ious = [_iou(prev_box, f.bbox) for f in faces]
                k = int(np.argmax(ious)) if max(ious) > 0.2 else None
            else:
                k = 0
        vis = frame
        if k is not None:
            probs = mapper.segmenter(frame) if mapper.segmenter is not None else None
            fm = mapper.map_face(frame, faces[k], k, probs)
            sup = supervise(fm, prev_map if prev_map is not None and i - prev_i <= every else None)
            stats["frames_mapped"] += 1
            if not sup["passed"]:
                stats["frames_supervision_failed"] += 1
                for c in sup["checks"]:
                    if not c["passed"]:
                        stats["checks_failed"][c["check"]] = stats["checks_failed"].get(c["check"], 0) + 1
            for c in sup["checks"]:
                if c["check"] == "temporal_nonrigid_change_mm" and c["value"] is not None:
                    jitter.append(c["value"])
                if c["check"] == "temporal_depth_change_mm" and c["value"] is not None:
                    depth.append(c["value"])
            rec = {"frame": i, "time_s": round(i / fps, 3), **fm.to_json(include_points=False), "supervision": sup}
            jl.write(json.dumps(rec) + "\n")
            vis = render.overlay(frame, fm, labels=False)
            cv2.putText(vis, f"supervision {sup['score']:.2f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 255, 0) if sup["passed"] else (0, 0, 255), 3, cv2.LINE_AA)
            prev_map, prev_box, prev_i = fm, faces[k].bbox, i
        else:
            prev_map, prev_box = None, None
            jl.write(json.dumps({"frame": i, "time_s": round(i / fps, 3), "face": None}) + "\n")
        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / "overlay_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (w, h))
        writer.write(vis)
        if progress:
            progress(i + 1, total)
    jl.close()
    cap.release()
    if writer is not None:
        writer.release()
    stats["temporal_nonrigid_change_mm"] = {"mean": round(float(np.mean(jitter)), 3), "p95": round(float(np.percentile(jitter, 95)), 3)} if jitter else None
    stats["temporal_depth_change_mm"] = {"mean": round(float(np.mean(depth)), 3), "p95": round(float(np.percentile(depth, 95)), 3)} if depth else None
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=1))
    return stats
