"""Follow faces from frame to frame so each one gets its own smoother."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import Face
from .smoothing import LandmarkSmoother


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two x1, y1, x2, y2 boxes, 0 to 1."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / area) if area > 0 else 0.0


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    smoother: LandmarkSmoother
    missing: int = 0
    hits: int = field(default=0)


class FaceTracker:
    """Greedy IoU matching. A face that jumps (scene cut, new person) gets a
    new track, so smoothing never drags landmarks across a cut."""

    def __init__(self, smoothing: float = 0.6, min_iou: float = 0.3, max_missing: int = 5):
        self.smoothing = smoothing
        self.min_iou = min_iou
        self.max_missing = max_missing
        self.tracks: list[Track] = []
        self._next_id = 0

    def reset(self) -> None:
        self.tracks = []

    def update(self, faces: list[Face]) -> list[tuple[int, np.ndarray]]:
        """Return (track_id, smoothed landmarks) for each face, in input order."""
        pairs = sorted(
            ((iou(t.bbox, f.bbox), ti, fi) for ti, t in enumerate(self.tracks) for fi, f in enumerate(faces)),
            reverse=True,
        )
        track_for_face: dict[int, Track] = {}
        used_tracks: set[int] = set()
        for overlap, ti, fi in pairs:
            if overlap < self.min_iou:
                break
            if ti in used_tracks or fi in track_for_face:
                continue
            used_tracks.add(ti)
            track_for_face[fi] = self.tracks[ti]

        for ti, t in enumerate(self.tracks):
            if ti not in used_tracks:
                t.missing += 1
        self.tracks = [t for t in self.tracks if t.missing <= self.max_missing]

        out = []
        for fi, f in enumerate(faces):
            t = track_for_face.get(fi)
            if t is None:
                t = Track(self._next_id, f.bbox.copy(), LandmarkSmoother(self.smoothing))
                self._next_id += 1
                self.tracks.append(t)
            t.bbox, t.missing = f.bbox.copy(), 0
            t.hits += 1
            out.append((t.track_id, t.smoother.update(f.landmarks)))
        return out
