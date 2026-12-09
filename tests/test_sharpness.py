import cv2
import numpy as np

from genjutsu_swap.blending.sharpness import face_regions, match_detail


def _fine(img, sel):
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    return float((L - cv2.GaussianBlur(L, (0, 0), 1.0))[sel].std())


def _setup():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(60, 200, (400, 400, 3)).astype(np.uint8), (0, 0), 0.7)
    soft = cv2.GaussianBlur(base, (0, 0), 1.8)
    kps = np.array([[160, 170], [240, 170], [200, 220], [170, 270], [230, 270]], float)
    bbox = np.array([110, 100, 290, 320], float)
    measure, apply = face_regions(base.shape[:2], kps, bbox)
    return base, soft, measure, apply


def test_detail_match_restores_fine_detail_towards_original():
    base, soft, measure, apply = _setup()
    out, rep = match_detail(base, soft, measure, apply, 180.0, grain=False)
    assert rep["band_gains"][0] > 1.0
    assert _fine(soft, measure) < _fine(out, measure) <= _fine(base, measure) * 1.05


def test_detail_match_never_softens_and_leaves_outside_untouched():
    base, soft, measure, apply = _setup()
    out, rep = match_detail(soft, base, measure, apply, 180.0, grain=False)   # already sharper than target
    assert all(g == 1.0 for g in rep["band_gains"])
    outside = apply < 0.01
    assert np.array_equal(out[outside], base[outside])
