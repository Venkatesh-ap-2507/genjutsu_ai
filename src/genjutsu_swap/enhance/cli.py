"""Sharpen a face-swapped video with measured maths (see restore.py).

  python -m genjutsu_swap.enhance.cli --input "EP 1 FACE SWAPED  2.mp4" --reference Character.png \
      --original "2 2.mp4" --output "outputs/EP1 enhanced.mp4"
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from ..blending.sharpness import face_regions, match_detail, upper_face_crop
from ..types import Face
from ..video import finalize_with_ffmpeg, write_video
from .restore import SpectralRestorer, TransferCurve, detail_from_original, measure_transfer


def _gray_small(f):
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (54, 96), interpolation=cv2.INTER_AREA).astype(np.float32)


def find_offset(original: Path, edited: Path, probe: int = 40) -> int:
    """Frame index in `edited` where `original` starts (best match of the first `probe` frames)."""
    def frames(p):
        c, out = cv2.VideoCapture(str(p)), []
        while True:
            ok, f = c.read()
            if not ok:
                return np.array(out)
            out.append(_gray_small(f))
    a, b = frames(original)[:probe], frames(edited)
    scores = [np.abs(b[o:o + len(a)] - a).mean() for o in range(len(b) - len(a) + 1)]
    return int(np.argmin(scores))


class Enhancer:
    def __init__(self, models_dir: Path, reference: np.ndarray, restorer: SpectralRestorer, boost: float = 1.2,
                 match_threshold: float = 0.3):
        from custom_frontier_model.facial_intelligence.landmarks import FaceLandmarker

        from ..embedding import ArcFaceEmbedder
        from ..swap.mesh_warp import MeshWarpSwapper

        self.restorer, self.boost, self.match_threshold = restorer, boost, match_threshold
        self.lm = FaceLandmarker(models_dir)
        self.embedder = ArcFaceEmbedder(models_dir=models_dir)
        rf = self.lm.detect(reference)[0]                      # largest face: the close-up panel
        self.ref_vec = self.embedder.embed(reference, Face(bbox=rf.bbox, landmarks=rf.kps5, score=rf.score))
        self.mesh = MeshWarpSwapper()
        self.mesh.set_reference(reference, rf.lm68)
        self.photo_upper = upper_face_crop(reference, rf.kps5, rf.bbox)
        self.stats = {"frames": 0, "frames_with_original_detail": 0, "character_faces": 0, "other_faces": 0}

    def frame(self, f: np.ndarray, original: np.ndarray | None = None) -> np.ndarray:
        self.stats["frames"] += 1
        out = self.restorer.apply(f)
        if original is not None:
            out, frac = detail_from_original(out, original)
            if frac > 0.05:
                self.stats["frames_with_original_detail"] += 1
        for face in self.lm.detect(f):
            fw = float(face.bbox[2] - face.bbox[0])
            if fw < 60:
                continue
            ff = Face(bbox=face.bbox, landmarks=face.kps5, score=face.score)
            vec = self.embedder.embed(f, ff)
            sim = float(np.dot(vec, self.ref_vec) / (np.linalg.norm(vec) * np.linalg.norm(self.ref_vec) + 1e-9))
            if sim < self.match_threshold:
                self.stats["other_faces"] += 1
                continue
            self.stats["character_faces"] += 1
            out = self.mesh.add_detail(out, face.lm68)
            measure, apply = face_regions(out.shape[:2], face.kps5, face.bbox)
            out, _ = match_detail(out, out, measure, apply, fw, reference=self.photo_upper,
                                  target_scale=self.boost, rng=np.random.default_rng(len(self.stats)))
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True, help="character photo (largest face is used)")
    p.add_argument("--original", type=Path, help="original camera footage of a part of the input")
    p.add_argument("--curve", type=Path, help="saved transfer curve JSON (instead of measuring)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--boost", type=float, default=1.2, help="1.0 = camera sharpness, 1.2 = extra crisp")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[3] / "models")
    a = p.parse_args()

    offset = None
    if a.curve:
        d = json.loads(a.curve.read_text())
        curve = TransferCurve(np.array(d["freqs"]), np.array(d["amplitude"]))
        offset = d.get("offset_frames")
    else:
        if not a.original:
            sys.exit("give --original (to measure the blur) or --curve")
        offset = find_offset(a.original, a.input)
        co, ce = cv2.VideoCapture(str(a.original)), cv2.VideoCapture(str(a.input))
        ce.set(cv2.CAP_PROP_POS_FRAMES, offset)
        pairs_o, pairs_e = [], []
        for i in range(int(co.get(cv2.CAP_PROP_FRAME_COUNT))):
            ok1, o = co.read()
            ok2, e = ce.read()
            if not (ok1 and ok2):
                break
            if i < 40 or i % 10 == 0:
                pairs_o.append(o)
                pairs_e.append(e)
        curve = measure_transfer(pairs_o, pairs_e)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.with_suffix(".curve.json").write_text(json.dumps(
            {"freqs": curve.freqs.tolist(), "amplitude": curve.amplitude.tolist(), "offset_frames": offset}, indent=1))
    print(f"original starts at input frame {offset}", file=sys.stderr)

    ref = cv2.imread(str(a.reference))
    restorer = SpectralRestorer(curve, boost=a.boost)
    enh = Enhancer(a.models, ref, restorer, boost=a.boost)
    cap = cv2.VideoCapture(str(a.input))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(round(a.start * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    orig = cv2.VideoCapture(str(a.original)) if a.original else None
    n_orig = int(orig.get(cv2.CAP_PROP_FRAME_COUNT)) if orig else 0
    if orig is not None and offset is not None and first > offset:
        orig.set(cv2.CAP_PROP_POS_FRAMES, first - offset)
    t0 = time.time()

    def frames():
        i = first
        while True:
            if a.max_frames is not None and i - first >= a.max_frames:
                return
            ok, f = cap.read()
            if not ok:
                return
            o = None
            if orig is not None and offset is not None and offset <= i < offset + n_orig:
                ok2, o = orig.read()
                o = o if ok2 else None
            yield enh.frame(f, o)
            i += 1
            if (i - first) % 25 == 0:
                print(f"\r  frame {i - first}/{(a.max_frames or total - first)}", end="", file=sys.stderr, flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "video.mp4"
        write_video(raw, frames(), fps)
        if first == 0 and a.max_frames is None:
            finalize_with_ffmpeg(raw, a.input, a.output)
        else:
            finalize_with_ffmpeg(raw, raw, a.output)
    enh.stats["seconds"] = round(time.time() - t0, 1)
    print(file=sys.stderr)
    print(json.dumps(enh.stats, indent=2))


if __name__ == "__main__":
    main()
