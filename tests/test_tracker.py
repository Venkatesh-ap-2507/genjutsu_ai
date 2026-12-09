import numpy as np

from genjutsu_swap.temporal import FaceTracker, iou
from genjutsu_swap.types import Face


def face(x, y, size=50, lm_shift=0.0):
    lm = np.array([[x + 15, y + 20], [x + 35, y + 20], [x + 25, y + 30], [x + 18, y + 40], [x + 32, y + 40]], float)
    return Face(bbox=np.array([x, y, x + size, y + size], float), landmarks=lm + lm_shift, score=0.9)


def test_iou():
    a = np.array([0, 0, 10, 10.0])
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30.0])) == 0.0
    assert iou(a, np.array([5, 0, 15, 10.0])) == 1 / 3


def test_keeps_ids_and_smooths_per_face():
    t = FaceTracker(smoothing=0.5)
    ids1 = [tid for tid, _ in t.update([face(0, 0), face(200, 0)])]
    out = t.update([face(202, 0, lm_shift=10), face(2, 0)])  # order swapped, small moves
    assert [tid for tid, _ in out] == [ids1[1], ids1[0]]
    # landmarks moved (+12, +10): 2 px box shift plus the +10 offset; smoothing halves it
    np.testing.assert_allclose(out[0][1] - face(200, 0).landmarks, np.tile([6.0, 5.0], (5, 1)))


def test_jump_starts_new_track_without_dragging_landmarks():
    t = FaceTracker(smoothing=0.9)
    (first, _), = t.update([face(0, 0)])
    (second, lm), = t.update([face(400, 300)])
    assert second != first
    np.testing.assert_allclose(lm, face(400, 300).landmarks)


def test_drops_tracks_after_max_missing():
    t = FaceTracker(max_missing=1)
    t.update([face(0, 0)])
    t.update([])
    assert len(t.tracks) == 1
    t.update([])
    assert t.tracks == []
