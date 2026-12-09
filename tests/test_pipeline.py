from pathlib import Path

import numpy as np
import pytest

from genjutsu_swap.imaging import aligned_crop, arcface_window
from genjutsu_swap.orchestrator import Orchestrator, RuleBasedPolicy
from genjutsu_swap.pipeline import VideoFaceSwapPipeline
from genjutsu_swap.temporal import FaceTracker
from genjutsu_swap.types import Face

LM = np.array([[100, 110], [140, 110], [120, 130], [104, 150], [136, 150]], float)


def test_arcface_window_equals_112_alignment():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    img = np.ascontiguousarray(np.repeat(np.repeat(img[::8, ::8], 8, 0), 8, 1))  # smooth-ish blocks
    a = arcface_window(aligned_crop(img, LM, 128)).astype(int)
    b = aligned_crop(img, LM, 112).astype(int)
    assert np.abs(a - b).mean() < 1.0


class Det:
    def __init__(self, per_frame):
        self.per_frame, self.i = per_frame, 0

    def detect(self, frame):
        faces = self.per_frame[min(self.i, len(self.per_frame) - 1)]
        self.i += 1
        return faces


class Emb:
    """Returns a queue of similarity-controlling vectors."""

    def __init__(self, sims):
        self.sims = list(sims)

    def embed_aligned(self, crop):
        s = self.sims.pop(0)
        return np.array([s, np.sqrt(1 - s * s)])


class Swap:
    def __init__(self):
        self.calls = []

    def swap_crop(self, frame, target, source):
        self.calls.append(target.landmarks.copy())
        return np.full((128, 128, 3), 255, np.uint8), np.array([[1, 0, -56.0], [0, 1, -66.0]])


def make(det, sims, faces="all"):
    return VideoFaceSwapPipeline(
        detector=det, embedder=Emb(sims), swapper=Swap(),
        orchestrator=Orchestrator(RuleBasedPolicy(0.35, max_retries=1)),
        tracker=FaceTracker(smoothing=0.6), faces=faces,
    )


SOURCE = np.array([1.0, 0.0])
FRAME = np.zeros((300, 300, 3), np.uint8)


def f(x=0.0, size=60):
    return Face(bbox=np.array([90 + x, 90, 90 + x + size, 90 + size]), landmarks=LM + [x, 0], score=0.9)


def test_good_swap_is_pasted():
    p = make(Det([[f()]]), [0.8])
    out = p.process_frame(0, FRAME, SOURCE)
    assert out[120, 120].mean() > 100
    assert p.summary.faces_swapped == 1 and p.summary.similarities == pytest.approx([0.8])


def test_weak_swap_retries_with_raw_landmarks_then_accepts():
    det = Det([[f()], [f(x=20)]])
    p = make(det, [0.9, 0.1, 0.7])
    p.process_frame(0, FRAME, SOURCE)
    p.process_frame(1, FRAME, SOURCE)
    calls = p.swapper.calls
    assert len(calls) == 3
    assert not np.allclose(calls[1], LM + [20, 0])   # first try: smoothed, lags behind
    np.testing.assert_allclose(calls[2], LM + [20, 0])  # retry: raw landmarks
    assert p.summary.retries == 1 and p.summary.faces_swapped == 2


def test_failed_retry_keeps_original_frame():
    p = make(Det([[f()]]), [0.1, 0.1])
    out = p.process_frame(0, FRAME, SOURCE)
    np.testing.assert_array_equal(out, FRAME)
    assert p.summary.faces_kept_original == 1 and p.summary.faces_swapped == 0


def test_no_faces_passes_frame_through():
    p = make(Det([[]]), [])
    np.testing.assert_array_equal(p.process_frame(0, FRAME, SOURCE), FRAME)
    assert p.summary.frames == 1 and p.summary.frames_with_faces == 0


def test_largest_only():
    p = make(Det([[f(size=40), f(x=100, size=80)]]), [0.9], faces="largest")
    p.process_frame(0, FRAME, SOURCE)
    assert len(p.swapper.calls) == 1
    np.testing.assert_allclose(p.swapper.calls[0], LM + [100, 0])


def test_restores_only_big_accepted_faces():
    class Rest:
        def __init__(self):
            self.calls = 0

        def restore(self, frame, landmarks, blend_method="feather"):
            self.calls += 1
            return frame

    rest = Rest()
    p = make(Det([[f(size=200), f(x=150, size=60)]]), [0.9, 0.9])
    p.restorer, p.restore_min_face_size = rest, 128
    p.process_frame(0, FRAME, SOURCE)
    assert rest.calls == 1 and p.summary.faces_restored == 1

    p = make(Det([[f(size=200)]]), [0.1, 0.1])     # rejected swap: nothing to restore
    p.restorer = rest
    p.process_frame(0, FRAME, SOURCE)
    assert rest.calls == 1


def test_bad_faces_option():
    with pytest.raises(ValueError):
        make(Det([[]]), [], faces="some")


MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.skipif(
    not ((MODELS / "buffalo_l").is_dir() and (MODELS / "inswapper_128.onnx").is_file()),
    reason="model weights not downloaded",
)
def test_end_to_end_short_video(tmp_path):
    import shutil

    import cv2
    from insightface.data import get_image

    from genjutsu_swap.config import load_config
    from genjutsu_swap.pipeline import build_pipeline
    from genjutsu_swap.video import read_frames

    img = get_image("t1")
    src_video = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(src_video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 448))
    for i in range(8):  # slow pan across the photo
        w.write(cv2.resize(img[:, i * 20 : i * 20 + 1000], (640, 448)))
    w.release()
    ref = tmp_path / "ref.png"
    cv2.imwrite(str(ref), get_image("Tom_Hanks_54745"))

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.yaml")
    config["restoration"]["enabled"] = (MODELS / "gfpgan_1.4.onnx").is_file()
    p = build_pipeline(config, root)
    out = tmp_path / "out.mp4"
    s = p.run(ref, src_video, out).as_dict()

    assert s["frames"] == 8 and s["faces_swapped"] > 0
    assert s["identity_similarity_mean"] > 0.6
    frames, _, _ = read_frames(out)
    assert sum(1 for _ in frames) == 8
    assert s["audio_copied"] == (shutil.which("ffmpeg") is not None)


class IdEmb(Emb):
    """embed() returns the 'man' vector for faces left of x=150, the 'woman' vector otherwise."""

    def embed(self, frame, face):
        return np.array([1.0, 0.0]) if face.bbox[0] < 150 else np.array([0.0, 1.0])


def test_match_mode_swaps_only_the_target_person():
    man, woman = f(0), f(120)
    p = VideoFaceSwapPipeline(
        detector=Det([[man, woman]]), embedder=IdEmb([0.9] * 4), swapper=Swap(),
        orchestrator=Orchestrator(RuleBasedPolicy(0.35, max_retries=1)), tracker=FaceTracker(), faces="match",
    )
    p.target_embedding = np.array([1.0, 0.0])
    p.process_frame(0, FRAME.copy(), SOURCE)
    assert p.summary.faces_swapped == 1 and p.summary.faces_skipped_not_target == 1
    assert len(p.swapper.calls) == 1 and p.swapper.calls[0][0, 0] < 150


def test_math_qc_rejects_broken_landmarks():
    broken = Face(bbox=np.array([90, 90, 150, 150.0]), landmarks=LM[::-1].copy(), score=0.9)  # mouth above eyes
    p = make(Det([[broken]]), [0.9])
    out = p.process_frame(0, FRAME.copy(), SOURCE)
    assert p.summary.faces_rejected_qc == 1 and p.summary.faces_swapped == 0
    assert (out == FRAME).all() and p.summary.qc[0]["rejected"]


def test_math_qc_records_accepted_faces():
    p = make(Det([[f()]]), [0.9])
    p.process_frame(0, FRAME.copy(), SOURCE)
    rec = p.summary.qc[0]
    assert not rec["rejected"] and rec["identity_similarity"] == pytest.approx(0.9)
    assert rec["template_fit_rmse"] < 13


class _FakeMapper:
    """Face mapper stand-in: one detected face per frame with the given 68 landmarks."""

    def __init__(self, lm):
        from custom_frontier_model.facial_intelligence.landmarks import FaceLandmarks
        from custom_frontier_model.facial_intelligence.mapper import FaceMap
        from custom_frontier_model.spatial_intelligence.head_frame import head_frame
        from custom_frontier_model.spatial_intelligence.relations import compute_relations

        self.lm = lm
        self.face = FaceLandmarks(bbox=np.array([90, 90, 150, 150.0]), score=0.9, kps5=LM, lm68=lm, lm106=None,
                                  pose_insightface=None)
        self.landmarker = self

        def map_face(image, face, index=0, probs=None):
            fr = head_frame(face.lm68)
            fm = FaceMap(index, (300, 300), {"score": 0.9, "bbox_px": [90, 90, 150, 150]}, {}, {}, lm68=face.lm68, frame=fr)
            fm.relations = compute_relations(fr.to_head(face.lm68), {})
            return fm

        self.map_face = map_face

    def detect(self, image):
        return [self.face]


def _fixture_lm_in_box():
    lm = np.load(Path(__file__).parent / "frontier" / "data" / "face_lm68_3d.npy")
    lo, hi = lm[:, :2].min(0), lm[:, :2].max(0)
    out = lm.copy()
    out[:, :2] = 95 + (lm[:, :2] - lo) / (hi - lo) * 50
    out[:, 2] = lm[:, 2] * 50 / (hi - lo).max()
    return out


def test_supervisor_keeps_good_swap_and_records_expression():
    p = make(Det([[f()]]), [0.9])
    p.face_mapper = _FakeMapper(_fixture_lm_in_box())
    out = p.process_frame(0, FRAME.copy(), SOURCE)
    rec = p.summary.face_map_records[0]
    assert not rec["reverted"] and rec["shape_change_mm"] == pytest.approx(0, abs=1e-6)
    assert out.max() == 255                                   # the (white) swap stays


def test_supervisor_reverts_swap_that_is_not_a_face():
    bad = _fixture_lm_in_box()
    bad[36:42] = bad[48:54]                                   # eyes collapsed onto the mouth
    p = make(Det([[f()]]), [0.9])
    p.face_mapper = _FakeMapper(bad)
    out = p.process_frame(0, FRAME.copy(), SOURCE)
    assert p.summary.faces_reverted_by_supervisor == 1 and p.summary.face_map_records[0]["reverted"]
    assert out[120, 120].max() == 0                           # original (black) pixels restored in the face
