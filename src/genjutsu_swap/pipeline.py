"""Runs the seven steps end to end on a video.

Per frame:
  1. detect faces                          (ScrfdDetector)
  2. track + smooth landmarks per face     (FaceTracker)
  3. swap with the reference identity      (InSwapper, aligned crop)
  4. check identity of the result          (ArcFace on the swapped crop,
                                            before paste-back)
  5. orchestrator decides accept / retry / keep original
  6. paste back with a feathered mask      (blending)
  7. optional GFPGAN restoration of faces large enough to look soft
With faces="match", only faces whose ArcFace embedding matches a chosen person
are swapped (cosine similarity computed by our maths engine). Every accepted
swap is first checked by the maths engine: how well the landmarks fit the
ArcFace template, and head pose (PnP). Faces whose landmarks are clearly
broken (template-fit RMSE too high, impossible pitch, upside down) are left
untouched instead of being pasted in the wrong place. An optional appearance
step then recolours the shirt and greys the hair (appearance/).
Then the frames are written and ffmpeg encodes H.264 with the original audio.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .blending import paste_back
from .embedding import cosine_similarity, reference_embedding
from .imaging import arcface_window, check_bgr_image
from .orchestrator import Action, Orchestrator, RuleBasedPolicy
from .temporal import FaceTracker
from .types import Face, FrameReport
from custom_frontier_model.mathematical_engine import call_tool

# Landmark sources tried in order. A retry falls back to the raw detector
# landmarks in case smoothing lagged behind fast head movement.
ATTEMPTS = ("smoothed", "raw")


def remove_earring(out: np.ndarray, bbox, lm68: np.ndarray | None = None, return_mask: bool = False):
    """Remove a small earring (stud or hoop) on the visible ear lobe: the reference man wears none.

    Where: the visible ear is on the side away from the nose. Measured on this footage, the lobe sits at jaw point
    14 (or 2 when the face turns the other way) moved 0.05 x face width outwards; a window of 0.1 x face width
    (at least 12 px) around it is searched. Without 68 landmarks nothing is done.
    What: compact blobs with L* more than 25 above the local median (kernel 0.08 x face width, at least 15 px), plus
    pixels next to them that are yellower (b* + 4, gold) or 12 lighter or darker (hoop edges) than the median.
    The mask is grown by 2 px and filled from the surrounding skin (Telea inpainting).
    """
    import cv2

    none = (out, None) if return_mask else out
    if lm68 is None:
        return none
    h, w = out.shape[:2]
    lm = np.asarray(lm68, np.float32)[:, :2]
    fw = float(max(1.0, bbox[2] - bbox[0]))
    nose_dx = lm[30, 0] - lm[[0, 16], 0].mean()
    j, sign = (14, 1.0) if nose_dx < 0 else (2, -1.0)
    cx, cy = lm[j, 0] + sign * 0.05 * fw, lm[j, 1]
    r = max(12.0, 0.1 * fw)
    pad = max(15.0, 0.08 * fw)
    zx0, zx1 = int(max(0, cx - r - pad)), int(min(w, cx + r + pad))
    zy0, zy1 = int(max(0, cy - r - pad)), int(min(h, cy + r + pad))
    if zx1 - zx0 < 8 or zy1 - zy0 < 8:
        return none
    crop = out[zy0:zy1, zx0:zx1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    km = min(255, max(15, int(0.08 * fw) | 1))
    med = cv2.medianBlur(lab, km).astype(np.int16)
    dev = lab.astype(np.int16) - med
    yy, xx = np.mgrid[zy0:zy1, zx0:zx1]
    window = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    bright = (dev[..., 0] > 25) & window
    near_px = (dev[..., 2] > 4) | (np.abs(dev[..., 0]) > 12)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=8)
    keep = np.zeros(bright.shape, bool)
    max_area = (0.06 * fw) ** 2 + 20
    for i in range(1, n):
        if 2 <= stats[i, cv2.CC_STAT_AREA] <= max_area:
            keep |= cc == i
    if not keep.any():
        return none
    kg = max(3, int(0.06 * fw) | 1)
    near = cv2.dilate(keep.astype(np.uint8), np.ones((kg, kg), np.uint8)).astype(bool)
    mask = (keep | (near_px & near & window)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    filled = cv2.inpaint(crop, mask, max(3.0, 0.02 * fw), cv2.INPAINT_TELEA)
    res = out.copy()
    res[zy0:zy1, zx0:zx1] = np.where(mask[..., None] > 0, filled, crop)
    if return_mask:
        full = np.zeros((h, w), np.uint8)
        full[zy0:zy1, zx0:zx1] = mask
        return res, full
    return res


def keep_original_mouth(frame: np.ndarray, out: np.ndarray, lm68: np.ndarray, grow: float = 0.025,
                        feather: float = 0.015, max_sharpen: float = 0.8) -> np.ndarray:
    """Put the actor's own lips and inner mouth (68-point landmarks 48..59) back into the swapped face.

    Swap networks tend to close an open mouth (crying, shouting, speech), which loses the expression.
    The mouth carries expression and speech rather than identity, so it is taken from the original
    frame: the outer-lip polygon grown by grow x face width, feathered by feather x face width.
    The original mouth is often softer (motion blur, no restoration) than the restored face around it.
    Its fine detail (unsharp mask, sigma 0.01 x face width) is raised by the ratio of the surrounding
    swapped face's detail to the mouth's own, up to 1 + max_sharpen (0.8: more draws streaks on
    motion-blurred teeth), so it does not look blurred.
    """
    import cv2

    face_w = float(np.linalg.norm(lm68[16, :2] - lm68[0, :2]))
    m = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(lm68[48:60, :2]).astype(np.int32)], 1)
    k = max(3, int(grow * face_w) | 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mouth = frame
    if max_sharpen > 0:
        x, y, bw, bh = cv2.boundingRect(m)
        pad = max(4, int(0.08 * face_w))
        y0, y1, x0, x1 = max(0, y - pad), min(frame.shape[0], y + bh + pad), max(0, x - pad), min(frame.shape[1], x + bw + pad)
        sig = max(0.8, 0.01 * face_w)
        o = frame[y0:y1, x0:x1].astype(np.float32)
        s_ = out[y0:y1, x0:x1].astype(np.float32)
        hp_o = o - cv2.GaussianBlur(o, (0, 0), sig)
        hp_s = s_ - cv2.GaussianBlur(s_, (0, 0), sig)
        inner, ring = m[y0:y1, x0:x1] > 0, m[y0:y1, x0:x1] == 0
        ratio = float(hp_s[ring].std() / max(hp_o[inner].std(), 1e-3)) if inner.any() and ring.any() else 1.0
        amount = float(np.clip(ratio - 1.0, 0.0, max_sharpen))
        if amount > 0:
            mouth = frame.copy()
            mouth[y0:y1, x0:x1] = np.clip(o + amount * hp_o, 0, 255).astype(np.uint8)
    mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, feather * face_w))[..., None]
    return np.clip(mouth * mf + out * (1 - mf), 0, 255).astype(np.uint8)


def far_side_beard_mask(probs: np.ndarray, lm68: np.ndarray, region: np.ndarray, reach: float = 0.3,
                        below_chin: float = 0.08) -> np.ndarray:
    """Face / beard pixels of the lower face that the landmark-based shave region does not reach.

    In a turned head the far-side jaw landmarks lie inside the visible silhouette, so a strip of the far
    cheek, chin and moustache keeps the actor's beard. Face parsing (probs, classes face 11 and hair 2)
    gives the real silhouette: inside a box from the nose tip to below_chin x face width under the chin,
    reach x face width beyond the jaw on either side, the face/hair pixels connected to the shaved region,
    minus the lips and the nose, weighted by 1 - region so the shave's soft edge is completed, never
    done twice. Returns a 0..1 mask.
    """
    import cv2

    h, w = region.shape
    fw = float(np.linalg.norm(lm68[16, :2] - lm68[0, :2]))
    jaw = lm68[:17, :2]
    y0 = int(max(0, lm68[33, 1]))
    y1 = int(min(h, jaw[:, 1].max() + below_chin * fw))
    x0 = int(max(0, jaw[:, 0].min() - reach * fw))
    x1 = int(min(w, jaw[:, 0].max() + reach * fw))
    if y1 - y0 < 4 or x1 - x0 < 4:
        return np.zeros((h, w), np.float32)
    person = np.zeros((h, w), np.uint8)
    person[y0:y1, x0:x1] = ((probs[11] + probs[2])[y0:y1, x0:x1] > 0.5)
    k = max(3, int(0.02 * fw) | 1)
    seed = cv2.dilate((region > 0.3).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    n, lab = cv2.connectedComponents(person)
    keep = np.isin(lab, np.unique(lab[seed & (person > 0)]))
    keep &= person > 0
    cut = np.zeros((h, w), np.uint8)
    cv2.fillPoly(cut, [np.round(lm68[48:60, :2]).astype(np.int32)], 1)
    cv2.fillConvexPoly(cut, cv2.convexHull(np.round(lm68[[27, 31, 32, 33, 34, 35]][:, :2]).astype(np.int32)), 1)
    cut = cv2.dilate(cut, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    m = keep & ~cut & ~(region > 0.95)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.008 * fw))
    # Fade out towards the box's bottom and sides, so no straight cut line appears on the neck.
    fade = max(2.0, 0.08 * fw)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    taper = np.clip((y1 - yy) / fade, 0, 1) * np.clip((xx - x0) / fade, 0, 1) * np.clip((x1 - xx) / fade, 0, 1)
    return m * taper * (1.0 - np.clip(region, 0, 1))   # exactly what the shave's soft edge left undone


def keep_original_hair(frame: np.ndarray, out: np.ndarray, hair_prob: np.ndarray, lm68: np.ndarray,
                       above_brows: float = 0.03) -> np.ndarray:
    """Put back the actor's hair where it falls over the forehead (a lock, a fringe).

    The swap and the face restorer paint over a lock of hair lying on the forehead and garble it. Hair is
    not swapped anywhere else, so the original hair pixels are kept: where face parsing of the original
    frame says hair (hair_prob > 0.5), above the eyebrows (above_brows x face width over their top), within
    the face's width. Feathered by 2 px.
    """
    import cv2

    fw = float(np.linalg.norm(lm68[16, :2] - lm68[0, :2]))
    h, w = frame.shape[:2]
    y1 = int(np.clip(lm68[17:27, 1].min() - above_brows * fw, 0, h))
    x0 = int(np.clip(lm68[:27, 0].min(), 0, w))
    x1 = int(np.clip(lm68[:27, 0].max(), 0, w))
    if y1 <= 0 or x1 - x0 < 4:
        return out
    m = np.zeros((h, w), np.float32)
    m[:y1, x0:x1] = hair_prob[:y1, x0:x1] > 0.5
    m = cv2.GaussianBlur(m, (0, 0), 2.0)[..., None]
    return np.clip(frame * m + out * (1 - m), 0, 255).astype(np.uint8)


def keep_hair_in_box(frame: np.ndarray, out: np.ndarray, hair_prob: np.ndarray, bbox, grow: float = 0.15) -> np.ndarray:
    """Put back the original hair (face parsing class 2, prob > 0.5) inside a face box grown by grow x its
    width: hair falling in front of a face swapped without landmarks (and the person's own hair, which is
    never swapped). A beard is not parsed as hair, so it does not come back. Feathered by 2 px."""
    import cv2

    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    g = grow * (x1 - x0)
    xa, ya, xb, yb = int(max(0, x0 - g)), int(max(0, y0 - g)), int(min(w, x1 + g)), int(min(h, y1 + g))
    m = np.zeros((h, w), np.float32)
    m[ya:yb, xa:xb] = hair_prob[ya:yb, xa:xb] > 0.5
    m = cv2.GaussianBlur(m, (0, 0), 2.0)[..., None]
    return np.clip(frame * m + out * (1 - m), 0, 255).astype(np.uint8)


@dataclass
class RunSummary:
    frames: int = 0
    frames_with_faces: int = 0
    faces_swapped: int = 0
    faces_kept_original: int = 0
    faces_restored: int = 0
    faces_photo_detail: int = 0
    faces_shaved: int = 0
    shot_cuts: int = 0
    faces_far_side_shaved: int = 0
    faces_hard_pose: int = 0
    earrings_removed: int = 0
    faces_detail_matched: int = 0
    detail_gains: list = field(default_factory=list)
    retries: int = 0
    similarities: list[float] = field(default_factory=list)
    seconds: float = 0.0
    audio_copied: bool = False
    faces_skipped_not_target: int = 0
    faces_rejected_qc: int = 0
    faces_reverted_by_supervisor: int = 0
    face_map_records: list[dict] = field(default_factory=list)
    match_similarities: list[float] = field(default_factory=list)
    qc: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        sims = self.similarities
        return {
            "frames": self.frames,
            "frames_with_faces": self.frames_with_faces,
            "faces_swapped": self.faces_swapped,
            "faces_kept_original": self.faces_kept_original,
            "faces_restored": self.faces_restored,
            "faces_photo_detail": self.faces_photo_detail,
            "faces_shaved": self.faces_shaved,
            "shot_cuts": self.shot_cuts,
            "faces_far_side_shaved": self.faces_far_side_shaved,
            "faces_hard_pose": self.faces_hard_pose,
            "earrings_removed": self.earrings_removed,
            "faces_detail_matched": self.faces_detail_matched,
            "detail_band_gain_mean": (np.round(np.mean(self.detail_gains, 0), 3).tolist()
                                      if self.detail_gains else None),
            "retries": self.retries,
            "identity_similarity_mean": round(float(np.mean(sims)), 3) if sims else None,
            "identity_similarity_min": round(float(np.min(sims)), 3) if sims else None,
            "seconds": round(self.seconds, 1),
            "fps_processed": round(self.frames / self.seconds, 2) if self.seconds else None,
            "audio_copied": self.audio_copied,
            "faces_skipped_not_target": self.faces_skipped_not_target,
            "faces_rejected_by_math_qc": self.faces_rejected_qc,
            "target_match_similarity_min": round(min(self.match_similarities), 3) if self.match_similarities else None,
            **({"math_qc": qc_summary(self.qc)} if self.qc else {}),
            **({"faces_reverted_by_supervisor": self.faces_reverted_by_supervisor,
                "face_map_supervision": face_map_summary(self.face_map_records)} if self.face_map_records else {}),
        }


def face_map_summary(records: list[dict]) -> dict[str, Any]:
    kept = [r for r in records if not r.get("reverted")]
    def stat(key):
        v = [r[key] for r in kept if r.get(key) is not None]
        return {"mean": round(float(np.mean(v)), 3), "p95": round(float(np.percentile(v, 95)), 3)} if v else None
    fails: dict[str, int] = {}
    for r in records:
        for c in r.get("failed_checks", []):
            fails[c] = fails.get(c, 0) + 1
    return {
        "faces_mapped": len(records),
        "supervision_score_mean": round(float(np.mean([r["supervision_score"] for r in records])), 3),
        "failed_checks": fails,
        "expression_preservation": {
            "whole_face_shape_change_mm": stat("shape_change_mm"),
            "mouth_opening_change_mm": stat("mouth_opening_change_mm"),
            "eye_shape_change_mm": stat("eye_shape_change_mm"),
            "note": "original frame vs swapped frame, per-object maths-engine comparison; small = expression kept",
        },
    }


def qc_summary(records: list[dict]) -> dict[str, Any]:
    kept = [r for r in records if not r.get("rejected")]
    yaw = [r["yaw_deg"] for r in kept if r.get("yaw_deg") is not None]
    rmse = [r["template_fit_rmse"] for r in kept] or [float("nan")]
    reproj = [r["pose_reprojection_px"] for r in kept if r.get("pose_reprojection_px") is not None]
    return {
        "faces_checked": len(records),
        "faces_rejected": len(records) - len(kept),
        "yaw_deg_range": [round(min(yaw), 1), round(max(yaw), 1)] if yaw else None,
        "faces_beyond_45deg_yaw": sum(abs(y) > 45 for y in yaw),
        "template_fit_rmse_mean": round(float(np.mean(rmse)), 3),
        "template_fit_rmse_max": round(float(np.max(rmse)), 3),
        "pose_reprojection_px_mean": round(float(np.mean(reproj)), 2) if reproj else None,
    }


class VideoFaceSwapPipeline:
    def __init__(
        self,
        detector: Any,
        embedder: Any,
        swapper: Any,
        orchestrator: Orchestrator,
        tracker: FaceTracker,
        faces: str = "all",
        check_identity: bool = True,
        blend_method: str = "feather",
        restorer: Any = None,
        restore_min_face_size: int = 128,
        match_threshold: float = 0.4,
        keep_threshold: float = 0.2,
        math_qc: bool = True,
        max_template_rmse: float = 13.0,
        max_abs_pitch_deg: float = 90.0,
        max_abs_roll_deg: float = 100.0,
        appearance: Any = None,
        face_mapper: Any = None,
        mesh_swapper: Any = None,
        landmarker: Any = None,
        detail_swapper: Any = None,
        detail_options: dict | None = None,
        detail_match: bool = False,
        detail_max_gain: float = 3.0,
        mesh_smoothing: float = 0.5,
    ):
        if faces not in ("all", "largest", "match"):
            raise ValueError("faces must be 'all', 'largest' or 'match'")
        self.target_embedding: np.ndarray | None = None  # who to replace, for faces="match"
        self.match_threshold = match_threshold
        self.keep_threshold = keep_threshold  # a track already matched stays matched above this
        self.target_tracks: set[int] = set()
        self.math_qc = math_qc
        self.max_template_rmse = max_template_rmse
        self.max_abs_pitch_deg = max_abs_pitch_deg
        self.max_abs_roll_deg = max_abs_roll_deg
        self.appearance = appearance
        self.face_mapper = face_mapper          # facial object mapping + supervision of every swapped face
        self._prev_maps: dict[int, Any] = {}
        self._swapped_faces: list[Face] = []
        self.detector = detector
        self.embedder = embedder
        self.swapper = swapper
        self.orchestrator = orchestrator
        self.tracker = tracker
        self.faces = faces
        self.check_identity = check_identity
        self.blend_method = blend_method
        self.restorer = restorer
        self.restore_min_face_size = restore_min_face_size
        self.summary = RunSummary()
        # Model-free swap (swap/mesh_warp.py): the reference photo's pixels moved by landmark geometry.
        self.mesh_swapper = mesh_swapper
        self.landmarker = landmarker            # 68 3D landmarks per face, used only to measure geometry
        self.mesh_smoothing = mesh_smoothing    # EMA on the 68 landmarks per track, against texture shimmer
        self._lm_cache: tuple[int, list] = (-1, [])
        self._lm_prev: dict[int, np.ndarray] = {}
        self._cut_hist = None
        self.cut_threshold = 0.3
        self._face_region = None
        self._shaved = []
        self._hard_pose_boxes = []
        self.swap_hard_poses = False
        self.remove_earrings = False
        # Hybrid: after the network swap, add the reference photo's own fine detail (mesh_warp.add_detail).
        self.detail_swapper = detail_swapper
        self.detail_options = detail_options or {}
        # Raise the swapped face's detail bands to the original footage's measured sharpness (blending/sharpness.py).
        self.detail_match = detail_match
        self.detail_max_gain = detail_max_gain
        self._rng = np.random.default_rng(0)
        self.detail_target_photo = True
        self.shave_options: dict | None = None    # hybrid only: beard removal (mesh_warp.shave) when set
        self.keep_mouth = False                   # hybrid only: actor's own lips and inner mouth (expression)
        self._photo_upper: tuple[np.ndarray, float] | None = None

    def process_frame(self, index: int, frame: np.ndarray, source: np.ndarray) -> np.ndarray:
        check_bgr_image(frame)
        s = self.summary
        s.frames += 1

        self._swapped_faces = []
        self._face_region = None     # shaved lower face(s) of this frame: never part of the shirt
        self._shaved = []            # (68 landmarks, shave region) per shaved face
        self._hard_pose_boxes = []   # boxes of faces swapped without usable 68 landmarks
        if self._is_shot_cut(frame):
            # New shot: never smooth landmarks across a cut (the face can sit in the same place in both shots).
            self.tracker.reset()
            self._lm_prev = {}
            s.shot_cuts += 1
        out = self._process_faces(index, frame, source)
        probs, maps = None, None
        if self.face_mapper is not None and self._swapped_faces:
            if self.appearance is not None:
                probs = self.appearance.probabilities(out)
            out, maps = self._map_and_supervise(index, frame, out, probs)
        if probs is not None and (self._shaved or self._hard_pose_boxes):
            if self._shaved:
                out = self._shave_far_side(out, probs)
            hair = self.appearance.probabilities(frame)[2]      # the original frame's hair (class 2)
            for lm, _ in self._shaved:
                out = keep_original_hair(frame, out, hair, lm)
            for box in self._hard_pose_boxes:                    # hair in front of / around a hard-pose face
                out = keep_hair_in_box(frame, out, hair, box)
        if self._face_region is not None and self._shaved:
            # Close the small holes between the shave's band and the far-side strip (else the skin lightening
            # skips them and they read as dark spots).
            import cv2

            fw = max(float(np.linalg.norm(lm[16, :2] - lm[0, :2])) for lm, _ in self._shaved)
            k = max(3, int(0.06 * fw) | 1)
            closed = cv2.morphologyEx((self._face_region > 0.3).astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
            self._face_region = np.maximum(self._face_region, closed)
        if self.appearance is not None:
            out = self.appearance.apply(out, self._swapped_faces, probs=probs, face_maps=maps, index=index,
                                        exclude=self._face_region)
        return out

    def _shave_far_side(self, out: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Shave the far-side strip of each shaved face that its landmarks miss (see far_side_beard_mask)."""
        import cv2

        from .swap.mesh_warp import reduce_beard_in_mask

        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        for lm, region in self._shaved:
            m = far_side_beard_mask(probs, lm, region)
            if m.max() < 0.5 or (region > 0.5).sum() < 200:
                continue
            fw = float(np.linalg.norm(lm[16, :2] - lm[0, :2]))
            target = np.median(lab[region > 0.5], axis=0)     # the shaved skin right next to the strip
            out = reduce_beard_in_mask(out, m, hair=0.95, lift=0.9, color=0.7, scale_px=max(2.0, 0.012 * fw),
                                       target_lab=target, bright_hair=0.5)
            self._face_region = m if self._face_region is None else np.maximum(self._face_region, m)
            self.summary.faces_far_side_shaved += 1
        return out

    def _is_shot_cut(self, frame: np.ndarray) -> bool:
        """Hue/saturation histogram distance to the previous frame (Bhattacharyya). Cuts score ~0.5, motion < 0.1."""
        import cv2

        hsv = cv2.cvtColor(cv2.resize(frame, (96, 160)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        prev, self._cut_hist = self._cut_hist, hist
        return bool(prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > self.cut_threshold)

    HARD_CHECKS = ("landmark_template_fit_rmse", "mesh_fold_overs", "nose_tip_is_nearest_point_mm")

    def _map_and_supervise(self, index: int, frame: np.ndarray, out: np.ndarray, probs):
        """Map the swapped faces as facial objects, supervise them, compare them with the original frame.

        A swapped face whose map fails a hard check (not a well-formed face) is reverted to the original pixels.
        """
        import cv2

        from custom_frontier_model.spatial_intelligence.compare import compare_maps
        from custom_frontier_model.supervisory_model.checks import supervise

        fmapper = self.face_mapper
        orig_lms = fmapper.landmarker.detect(frame)
        swap_lms = fmapper.landmarker.detect(out)
        maps = []

        def match(lms, box):
            best, bi = 0.0, None
            for f in lms:
                x0, y0 = max(f.bbox[0], box[0]), max(f.bbox[1], box[1])
                x1, y1 = min(f.bbox[2], box[2]), min(f.bbox[3], box[3])
                inter = max(0, x1 - x0) * max(0, y1 - y0)
                union = (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
                if union > 0 and inter / union > best:
                    best, bi = inter / union, f
            return bi if best > 0.3 else None

        for k, sf in enumerate(self._swapped_faces):
            sl, ol = match(swap_lms, sf.bbox), match(orig_lms, sf.bbox)
            rec = {"frame": index}
            if sl is None:
                rec.update(supervision_score=0.0, failed_checks=["no_face_detected_after_swap"], reverted=True)
            else:
                fm = fmapper.map_face(out, sl, k, probs)
                sup = supervise(fm, self._prev_maps.get(k))
                failed = [c["check"] for c in sup["checks"] if not c["passed"]]
                rec.update(supervision_score=sup["score"], failed_checks=failed,
                           reverted=any(c in self.HARD_CHECKS for c in failed))
                if not rec["reverted"]:
                    maps.append(fm)
                    self._prev_maps[k] = fm
                    if ol is not None:
                        cmp = compare_maps(fmapper.map_face(frame, ol, k, None), fm, "original", "swapped")
                        objs = {o["object"]: o for o in cmp["objects_most_different_first"]}
                        rels = {r["relation"]: r for r in cmp["relations_largest_relative_change_first"]}
                        eyes = [objs[n]["shape_difference_rmse_mm"] for n in ("right_eye", "left_eye") if n in objs]
                        rec.update(shape_change_mm=cmp["whole_face"]["shape_difference_rmse_mm"],
                                   mouth_opening_change_mm=abs(rels["mouth_opening"]["difference"]) if "mouth_opening" in rels else None,
                                   eye_shape_change_mm=float(np.mean(eyes)) if eyes else None)
            if rec["reverted"]:
                src = ol if ol is not None else None
                pts = src.lm68[:, :2] if src is not None else np.array(
                    [[sf.bbox[0], sf.bbox[1]], [sf.bbox[2], sf.bbox[1]], [sf.bbox[2], sf.bbox[3]], [sf.bbox[0], sf.bbox[3]]])
                mask = np.zeros(frame.shape[:2], np.uint8)
                hull = cv2.convexHull(np.round(pts).astype(np.int32))
                w = int(max(4, 0.08 * (sf.bbox[2] - sf.bbox[0])))
                cv2.fillConvexPoly(mask, hull, 1)
                mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((w, w), np.uint8)).astype(np.float32), (0, 0), w / 2)[..., None]
                out = (frame * mask + out * (1 - mask)).astype(np.uint8)
                self.summary.faces_reverted_by_supervisor += 1
            self.summary.face_map_records.append(rec)
        return out, maps

    def _process_faces(self, index: int, frame: np.ndarray, source: np.ndarray) -> np.ndarray:
        s = self.summary
        faces = self.detector.detect(frame)
        if self.faces == "largest" and faces:
            faces = [max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))]
        if not faces:
            action = self.orchestrator.review(FrameReport(index=index, faces_found=0))
            if action is Action.RESET_TRACKING:
                self.tracker.reset()
            self.tracker.update([])
            return frame
        s.frames_with_faces += 1

        out = frame
        for face, (track_id, smoothed) in zip(faces, self.tracker.update(faces)):
            if self.faces == "match" and not self._is_target(frame, face, track_id):
                s.faces_skipped_not_target += 1
                continue
            out = self._swap_one(index, out, face, track_id, smoothed, source)
        return out

    def _is_target(self, frame: np.ndarray, face: Face, track_id: int) -> bool:
        if self.target_embedding is None:
            raise ValueError('faces="match" needs a target embedding (set_target)')
        vec = self.embedder.embed(frame, face)
        r = call_tool("vector_ops", {"op": "cosine_similarity", "a": vec.tolist(), "b": self.target_embedding.tolist()})
        sim = r["result"]
        hit = sim >= self.match_threshold or (track_id in self.target_tracks and sim >= self.keep_threshold)
        if hit:
            self.target_tracks.add(track_id)
            self.summary.match_similarities.append(sim)
        else:
            self.target_tracks.discard(track_id)
        return hit

    def set_target(self, image: np.ndarray) -> float:
        """Use the largest face in image as the person to replace. Returns its detector score."""
        faces = self.detector.detect(image)
        if not faces:
            raise ValueError("no face found in the target image/frame")
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        self.target_embedding = self.embedder.embed(image, face)
        return float(face.score)

    def _qc(self, index: int, frame: np.ndarray, landmarks: np.ndarray, track_id: int) -> dict:
        """Maths-engine check of the landmarks before swapping. Sets rec["rejected"] for broken ones."""
        h, w = frame.shape[:2]
        lm = np.asarray(landmarks, dtype=float).tolist()
        fit = call_tool("fit_similarity_transform", {"src": lm, "template": "arcface_112"})
        pose = call_tool("estimate_head_pose", {"landmarks_2d": lm, "camera": {"image_size": [w, h]}})
        rec = {"frame": index, "track": track_id,
               "template_fit_rmse": fit.get("residuals", {}).get("rmse"), "template_fit_scale": fit.get("scale")}
        if "error" not in pose:
            rec.update(yaw_deg=pose["yaw_deg"], pitch_deg=pose["pitch_deg"], roll_deg=pose["roll_deg"],
                       pose_reprojection_px=pose["reprojection"]["rmse_px"])
        reasons = []
        if rec["template_fit_rmse"] is None or rec["template_fit_rmse"] > self.max_template_rmse:
            reasons.append("landmarks do not fit a face template")
        if abs(rec.get("pitch_deg", 0.0)) > self.max_abs_pitch_deg:
            reasons.append("impossible head pitch")
        if abs(rec.get("roll_deg", 0.0)) > self.max_abs_roll_deg:
            reasons.append("face upside down")
        rec["rejected"] = bool(reasons)
        if reasons:
            rec["reasons"] = reasons
        self.summary.qc.append(rec)
        return rec

    def _swap_one(
        self, index: int, frame: np.ndarray, face: Face, track_id: int, smoothed: np.ndarray, source: np.ndarray
    ) -> np.ndarray:
        s = self.summary
        rec = self._qc(index, frame, smoothed, track_id) if self.math_qc else None
        hard_pose = False
        if rec is not None and rec["rejected"]:
            s.faces_rejected_qc += 1
            if not self.swap_hard_poses:
                return frame
            # A fast turn / motion blur breaks the landmarks, not the face: swap anyway (identity already
            # matched), but skip every step that needs the 68 landmarks; the face-map supervisor still reverts
            # a result that is not a well-formed face.
            hard_pose = True
            rec["hard_pose"] = True
        if self.mesh_swapper is not None:
            return self._mesh_swap(index, frame, face, track_id, source, rec)
        for attempt, kind in enumerate(ATTEMPTS):
            landmarks = smoothed if kind == "smoothed" else face.landmarks
            target = Face(bbox=face.bbox, landmarks=landmarks, score=face.score)
            crop, matrix = self.swapper.swap_crop(frame, target, source)

            similarity = None
            if self.check_identity:
                vec = self.embedder.embed_aligned(arcface_window(crop))
                similarity = cosine_similarity(vec, source)

            report = FrameReport(
                index=index, faces_found=1, track_id=track_id, identity_similarity=similarity, retries=attempt
            )
            report.notes.append(f"landmarks={kind}")
            action = self.orchestrator.review(report)

            if action is Action.ACCEPT:
                s.faces_swapped += 1
                if similarity is not None:
                    s.similarities.append(similarity)
                if rec is not None:
                    rec["identity_similarity"] = None if similarity is None else round(float(similarity), 4)
                self._swapped_faces.append(Face(bbox=face.bbox, landmarks=landmarks, score=face.score))
                out = paste_back(frame, crop, matrix, method=self.blend_method)
                if self.restorer is not None and face.bbox[2] - face.bbox[0] >= self.restore_min_face_size:
                    out = self.restorer.restore(out, landmarks, blend_method=self.blend_method)
                    s.faces_restored += 1
                shaved_region = None
                lm = None
                if hard_pose:
                    s.faces_hard_pose += 1
                    self._hard_pose_boxes.append(face.bbox)
                elif self.detail_swapper is not None:
                    lm = self._landmarks68(index, frame, face, track_id)
                    if lm is not None:
                        if self.keep_mouth:
                            out = keep_original_mouth(frame, out, lm)
                        if self.shave_options is not None:
                            # Clean-shaven reference: remove the actor's beard first, then add the photo's own
                            # skin texture on top, so the shaved area is real skin detail, not smooth.
                            out, region = self.detail_swapper.shave(out, lm, **self.shave_options)
                            shaved_region = region
                            self._shaved.append((lm, region))
                            self._face_region = region if self._face_region is None else np.maximum(self._face_region, region)
                            s.faces_shaved += 1
                        out = self.detail_swapper.add_detail(out, lm, **self.detail_options)
                        s.faces_photo_detail += 1
                if self.detail_match:
                    from .blending.sharpness import face_regions, match_detail

                    measure, apply = face_regions(frame.shape[:2], landmarks, face.bbox)
                    if shaved_region is not None:
                        # Do not amplify what is left of the beard (also at the shaved area's soft edge, the
                        # jawline): the shaved area keeps the photo's texture.
                        import cv2

                        bw = float(face.bbox[2] - face.bbox[0])
                        k = max(3, int(0.06 * bw) | 1)
                        grown = cv2.dilate((shaved_region > 0.2).astype(np.uint8), np.ones((k, k), np.uint8))
                        grown = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), max(1.0, 0.02 * bw))
                        apply = apply * (1.0 - 0.85 * grown)
                    fwid = float(face.bbox[2] - face.bbox[0])
                    # Small (wide-shot) faces are already as sharp as the frame after the swap: amplifying their
                    # detail over-sharpens them, so the gain cap falls to 1 below 150 px of face width.
                    gain = 1.0 + (self.detail_max_gain - 1.0) * float(np.clip((fwid - 150.0) / 250.0, 0.0, 1.0))
                    out, rep = match_detail(frame, out, measure, apply, fwid,
                                            max_gain=gain, rng=self._rng,
                                            reference=self._photo_upper)
                    if "band_gains" in rep:
                        s.faces_detail_matched += 1
                        s.detail_gains.append(rep["band_gains"])
                if self.remove_earrings:
                    out, em = remove_earring(out, face.bbox, lm, return_mask=True)
                    if em is not None:
                        s.earrings_removed += 1
                return out
            if action is Action.RETRY and attempt + 1 < len(ATTEMPTS):
                s.retries += 1
                continue
            if action is Action.RESET_TRACKING:
                self.tracker.reset()
            break

        s.faces_kept_original += 1
        return frame

    def _landmarks68(self, index: int, frame: np.ndarray, face: Face, track_id: int) -> np.ndarray | None:
        """68 3D landmarks of this face (best box overlap), smoothed per track."""
        if self._lm_cache[0] != index:
            self._lm_cache = (index, self.landmarker.detect(frame))
        best, best_iou = None, 0.3
        for f in self._lm_cache[1]:
            a, b = f.bbox, face.bbox
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            iou = ix / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix + 1e-9)
            if iou > best_iou:
                best, best_iou = f, iou
        if best is None:
            return None
        lm = best.lm68.astype(float)
        prev = self._lm_prev.get(track_id)
        width = float(face.bbox[2] - face.bbox[0])
        if prev is not None and np.abs(lm[:, :2] - prev[:, :2]).mean() < 0.08 * width:  # same shot: smooth
            lm = self.mesh_smoothing * prev + (1 - self.mesh_smoothing) * lm
        self._lm_prev[track_id] = lm
        return lm

    def _mesh_swap(self, index: int, frame: np.ndarray, face: Face, track_id: int, source: np.ndarray,
                   rec: dict | None) -> np.ndarray:
        s = self.summary
        lm = self._landmarks68(index, frame, face, track_id)
        if lm is None:
            s.faces_kept_original += 1
            return frame
        out, _ = self.mesh_swapper.swap(frame, lm)
        s.faces_swapped += 1
        if self.check_identity:
            sim = cosine_similarity(self.embedder.embed(out, face), source)
            s.similarities.append(sim)
            if rec is not None:
                rec["identity_similarity"] = round(float(sim), 4)
        self._swapped_faces.append(face)
        return out

    def run(
        self,
        source_image: Path,
        target_video: Path,
        output_video: Path,
        max_frames: int | None = None,
        progress: Callable[[int, int], None] | None = None,
        target_image: np.ndarray | None = None,
    ) -> RunSummary:
        import cv2

        from .video import finalize_with_ffmpeg, read_frames, write_video

        ref = cv2.imread(str(source_image))
        if ref is None:
            raise FileNotFoundError(f"cannot read reference image: {source_image}")
        source = reference_embedding(ref, self.detector, self.embedder)

        frames, fps, count = read_frames(target_video)
        total = min(count, max_frames) if max_frames else count
        self.summary = RunSummary()
        self.target_tracks = set()
        self._prev_maps = {}
        if target_image is not None:
            self.set_target(target_image)
        if self.appearance is not None:
            self.appearance.set_reference(ref)
            self.appearance._prev, self.appearance._prev_small = {}, None
        if self.detail_match and self.detail_target_photo:
            from .blending.sharpness import upper_face_crop

            ref_det = self.detector.detect(ref)
            if ref_det:
                rf = max(ref_det, key=lambda f: f.bbox[2] - f.bbox[0])
                self._photo_upper = upper_face_crop(ref, rf.landmarks, rf.bbox)
        geo = self.mesh_swapper or self.detail_swapper
        if geo is not None:
            ref_faces = self.landmarker.detect(ref)
            if not ref_faces:
                raise ValueError("no face found in the reference image")
            geo.set_reference(ref, max(ref_faces, key=lambda f: f.bbox[2] - f.bbox[0]).lm68)  # the close-up
            self._lm_prev, self._lm_cache, self._cut_hist = {}, (-1, []), None
        start = time.time()

        def processed():
            for i, frame in enumerate(frames):
                if max_frames is not None and i >= max_frames:
                    break
                yield self.process_frame(i, frame, source)
                if progress:
                    progress(i + 1, total)

        output_video = Path(output_video)
        output_video.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "video_only.mp4"
            if write_video(raw, processed(), fps) == 0:
                raise ValueError(f"no frames read from {target_video}")
            self.summary.audio_copied = finalize_with_ffmpeg(raw, Path(target_video), output_video)
            if not self.summary.audio_copied:
                raw.replace(output_video)  # no ffmpeg: keep the OpenCV mp4v file, no audio
        self.summary.seconds = time.time() - start
        return self.summary


def build_pipeline(config: dict[str, Any], project_root: Path) -> VideoFaceSwapPipeline:
    """Create the models and pipeline from a config dict (see configs/default.yaml)."""
    from .detection import ScrfdDetector
    from .embedding import ArcFaceEmbedder
    from .swap import InSwapper

    models_dir = Path(config.get("models_dir", "models"))
    if not models_dir.is_absolute():
        models_dir = project_root / models_dir

    dc, sc, tc = config.get("detection", {}), config.get("swap", {}), config.get("temporal", {})
    bc, oc = config.get("blending", {}), config.get("orchestrator", {})
    rc = config.get("restoration", {})
    ac = config.get("appearance", {})
    ctx_id = dc.get("ctx_id", -1)
    blend_method = bc.get("method", "feather")

    detector = ScrfdDetector(
        models_dir=models_dir,
        min_confidence=dc.get("min_confidence", 0.5),
        det_size=tuple(dc.get("det_size", (640, 640))),
        model_pack=dc.get("model_pack", "buffalo_l"),
        ctx_id=ctx_id,
    )
    embedder = ArcFaceEmbedder(models_dir=models_dir, model_pack=dc.get("model_pack", "buffalo_l"), ctx_id=ctx_id)
    mesh_swapper = landmarker = detail_swapper = None
    backend = sc.get("backend", "inswapper")
    if backend == "hybrid":
        # Network swap for shape and expression, then the photo's own fine detail on top (model-free maths).
        from custom_frontier_model.facial_intelligence.landmarks import FaceLandmarker

        from .swap.mesh_warp import MeshWarpSwapper

        detail_swapper = MeshWarpSwapper(**sc.get("mesh", {}))
        landmarker = FaceLandmarker(models_dir, pack=dc.get("model_pack", "buffalo_l"),
                                    det_size=tuple(dc.get("det_size", (640, 640))))
    if backend == "mesh":
        # Model-free: no swap network and no GFPGAN; the photo's own pixels are already sharp.
        from custom_frontier_model.facial_intelligence.landmarks import FaceLandmarker

        from .swap.mesh_warp import MeshWarpSwapper

        mc = sc.get("mesh", {})
        mesh_swapper = MeshWarpSwapper(**mc)
        landmarker = FaceLandmarker(models_dir, pack=dc.get("model_pack", "buffalo_l"),
                                    det_size=tuple(dc.get("det_size", (640, 640))))
        swapper = None
    elif sc.get("generator", "inswapper") == "hyperswap":
        from .swap.hyperswap import HyperSwapper

        swapper = HyperSwapper(models_dir=models_dir, blend_method=blend_method, providers=sc.get("providers"),
                               pixel_boost=sc.get("pixel_boost", 1), max_boost=int(sc.get("max_boost", 3)))
    else:
        swapper = InSwapper(models_dir=models_dir, blend_method=blend_method)
    restorer = None
    if rc.get("enabled", False) and mesh_swapper is None:
        from .restoration import GfpganRestorer

        restorer = GfpganRestorer(
            models_dir=models_dir,
            model_file=rc.get("model_file", "gfpgan_1.4.onnx"),
            weight=rc.get("weight", 0.8),
            providers=rc.get("providers"),
        )
    face_mapper = None
    if config.get("face_mapping", {}).get("enabled", False):
        from custom_frontier_model.facial_intelligence.mapper import FaceObjectMapper

        face_mapper = FaceObjectMapper(models_dir, use_segmentation=False)  # reuses the appearance segmentation
    appearance = None
    if ac.get("enabled", False):
        from .appearance import AppearanceEditor

        appearance = AppearanceEditor(
            models_dir=models_dir, model_dir=ac.get("model_dir", "segformer_b2_clothes"),
            shirt=ac.get("shirt", True), hair=ac.get("hair", True),
            hair_amount=ac.get("hair_amount", 0.35), temple_amount=ac.get("temple_amount", 0.75),
            brightness_gain=ac.get("shirt_brightness_gain", 1.6),
            saturation_scale=ac.get("shirt_saturation_scale", 1.0),
            skin_gain=ac.get("skin_gain", 1.0),
            shirt_mask_dir=ac.get("shirt_mask_dir"),
            beard_mask_dir=ac.get("beard_mask_dir"),
            skin_mask_dir=ac.get("skin_mask_dir"),
        )
        appearance.hair_brown = float(ac.get("hair_brown", 0.0))
        if ac.get("hair_mask_dir"):
            appearance.hair_mask_dir = Path(ac["hair_mask_dir"])
        if ac.get("earring_mask_dir"):
            appearance.earring_mask_dir = Path(ac["earring_mask_dir"])
    policy = RuleBasedPolicy(
        min_identity_similarity=oc.get("min_identity_similarity", 0.35),
        max_retries=oc.get("max_retries", len(ATTEMPTS) - 1),
    )
    pipe = VideoFaceSwapPipeline(
        detector=detector,
        embedder=embedder,
        swapper=swapper,
        orchestrator=Orchestrator(policy),
        tracker=FaceTracker(
            smoothing=tc.get("landmark_smoothing", 0.6),
            min_iou=tc.get("min_iou", 0.3),
            max_missing=tc.get("max_missing_frames", 5),
        ),
        faces=sc.get("faces", "all"),
        check_identity=oc.get("check_identity", True),
        blend_method=blend_method,
        restorer=restorer,
        restore_min_face_size=rc.get("min_face_size", 128),
        match_threshold=sc.get("match_threshold", 0.4),
        keep_threshold=sc.get("keep_threshold", 0.2),
        math_qc=oc.get("math_qc", True),
        max_template_rmse=oc.get("max_template_rmse", 13.0),
        max_abs_pitch_deg=oc.get("max_abs_pitch_deg", 90.0),
        max_abs_roll_deg=oc.get("max_abs_roll_deg", 100.0),
        appearance=appearance,
        face_mapper=face_mapper,
        mesh_swapper=mesh_swapper,
        landmarker=landmarker,
        detail_swapper=detail_swapper,
        detail_options=sc.get("detail", {}),
        detail_match=bc.get("detail_match", False),
        detail_max_gain=bc.get("detail_max_gain", 3.0),
    )
    pipe.detail_target_photo = bc.get("detail_target_photo", True)
    pipe.keep_mouth = bool(sc.get("keep_mouth", False))
    shave = dict(sc.get("shave", {}))
    if shave.pop("enabled", False):
        pipe.shave_options = shave
    return pipe
