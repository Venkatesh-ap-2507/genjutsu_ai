import cv2
import numpy as np

from genjutsu_swap.appearance.editor import brown_hair
from genjutsu_swap.pipeline import remove_earring


def _face_lm(fw=200.0, x0=200.0, y0=200.0):
    # A rough 68-point layout: jaw 0..16 on a U, nose tip 30 left of centre (face turned left).
    lm = np.zeros((68, 2), np.float32)
    for j in range(17):
        t = j / 16.0
        lm[j] = [x0 + t * fw, y0 + 0.5 * fw + 0.45 * fw * np.sin(np.pi * t)]
    lm[30] = [x0 + 0.3 * fw, y0 + 0.55 * fw]
    return lm


def test_remove_earring_fills_bright_stud_next_to_lobe():
    img = np.full((800, 800, 3), (120, 140, 175), np.uint8)       # skin
    lm = _face_lm()
    fw = 200.0
    cx, cy = int(lm[14, 0] + 0.05 * fw), int(lm[14, 1])
    img[cy - 3:cy + 4, cx - 3:cx + 4] = (250, 250, 250)            # stud
    out, mask = remove_earring(img, (200, 200, 400, 500), lm, return_mask=True)
    assert mask is not None and mask[cy, cx] > 0
    assert abs(int(out[cy, cx, 0]) - 120) < 15                     # filled with skin
    far = (slice(50, 100), slice(50, 100))
    assert np.array_equal(out[far], img[far])                      # nothing else changes


def test_remove_earring_needs_landmarks():
    img = np.full((300, 300, 3), 128, np.uint8)
    assert remove_earring(img, (50, 50, 150, 150), None) is img


def test_brown_hair_warms_black_hair_and_keeps_grey():
    img = np.full((20, 20, 3), 30, np.uint8)                       # black hair
    mask = np.ones((20, 20), np.float32)
    grey = np.zeros((20, 20), np.float32)
    grey[:, 10:] = 1.0                                             # grey side stays
    out = brown_hair(img, mask, grey, 0.7)
    b, g, r = out[5, 2].astype(int)
    assert r > b                                                   # warm
    assert np.array_equal(out[:, 15], img[:, 15])


def test_pixel_boost_reassembles_interleaved_swaps():
    from genjutsu_swap.swap.hyperswap import HyperSwapper
    from genjutsu_swap.types import Face

    class Echo:  # identity "model": returns its input and a full mask, so the boost must rebuild the crop
        def run(self, names, feeds):
            return feeds["target"], np.ones((1, 1, 256, 256), np.float32)

    lm = np.array([[300, 300], [400, 300], [350, 360], [310, 420], [390, 420]], np.float32)
    face = Face(bbox=np.array([250, 230, 450, 480], np.float32), landmarks=lm, score=1.0)
    rng = np.random.default_rng(0)
    frame = (rng.random((700, 700, 3)) * 255).astype(np.uint8)
    for k in (1, 3):
        hs = HyperSwapper(_session=Echo(), pixel_boost=k, use_model_mask=False)
        crop, m = hs.swap_crop(frame, face, np.ones(512))
        assert crop.shape == (256 * k, 256 * k, 3)
        ref = cv2.warpAffine(frame, m, (256 * k, 256 * k), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_LINEAR)
        assert np.abs(crop.astype(int) - ref.astype(int)).max() <= 1
    auto = HyperSwapper(_session=Echo(), pixel_boost="auto")
    assert auto.boost_factor(face) == 1
    big = Face(bbox=np.array([0, 0, 700, 700], np.float32), landmarks=lm, score=1.0)
    assert auto.boost_factor(big) == 3
