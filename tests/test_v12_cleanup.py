"""Shot-cut reset, far-side beard, original hair lock, mouth sharpening and shirt edge growth."""
from types import SimpleNamespace

import cv2
import numpy as np

from genjutsu_swap.appearance.editor import grow_shirt_edge
from genjutsu_swap.pipeline import (VideoFaceSwapPipeline, far_side_beard_mask, keep_hair_in_box, keep_original_hair,
                                    keep_original_mouth)
from tests.test_shave_mouth import _face_landmarks


def test_shot_cut_detected_only_on_a_cut():
    state = SimpleNamespace(_cut_hist=None, cut_threshold=0.3)
    yy, xx = np.mgrid[0:340, 0:200]
    scene = np.stack([60 + xx % 50, 100 + yy % 60, 160 + (xx + yy) % 70], -1).astype(np.uint8)
    warm = scene[:320, :180]
    moved = scene[6:326, 4:184]                # the camera moved a little
    cool = np.ascontiguousarray(warm[..., ::-1])   # another shot: other colours
    cut = VideoFaceSwapPipeline._is_shot_cut
    assert cut(state, warm) is False          # first frame: nothing to compare
    assert cut(state, moved) is False         # same shot, small change
    assert cut(state, cool) is True           # different shot


def test_far_side_mask_reaches_past_the_jaw_landmarks():
    h, w = 420, 400
    lm = _face_landmarks()
    region = np.zeros((h, w), np.float32)
    cv2.fillPoly(region, [np.round(lm[list(range(1, 16)) + [35, 34, 33, 32, 31], :2]).astype(np.int32)], 1.0)
    probs = np.zeros((18, h, w), np.float32)
    probs[11, 150:340, 60:340] = 1.0           # the visible face is wider than the landmark jaw
    probs[11, 150:340, 380:400] = 1.0          # someone else's face, not connected
    m = far_side_beard_mask(probs, lm, region)
    assert m[260, 70] > 0.5                    # outside the jaw points, on the face: included
    assert m[260, 390] < 0.05                  # not connected to this face: excluded
    assert m[int(lm[57, 1]) - 3, int(lm[57, 0])] < 0.05   # lips: excluded
    inner = cv2.erode((region > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert (m[inner] < 0.05).all()             # the landmark region itself is not done twice


def test_keep_original_hair_restores_a_lock_above_the_brows_only():
    lm = _face_landmarks()
    frame = np.full((420, 400, 3), 150, np.uint8)
    out = np.full((420, 400, 3), 90, np.uint8)
    hair = np.zeros((420, 400), np.float32)
    hair[100:200, 150:250] = 1.0               # a lock over the forehead, down past the brows
    res = keep_original_hair(frame, out, hair, lm)
    assert res[110, 200, 0] == 150             # above the brows: original hair
    assert res[190, 200, 0] == 90              # below the brows: swapped face stays
    assert res[110, 50, 0] == 90               # outside the face width: untouched


def test_kept_mouth_is_sharpened_to_the_face_detail():
    rng = np.random.default_rng(2)
    lm = _face_landmarks()
    blocks = rng.integers(60, 200, (420 // 6 + 1, 400 // 6 + 1, 1)).astype(np.uint8)
    sharp = np.repeat(np.repeat(np.repeat(blocks, 6, 0), 6, 1), 3, 2)[:420, :400].copy()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 1.5)
    plain = keep_original_mouth(blurred, sharp, lm, max_sharpen=0.0)
    boosted = keep_original_mouth(blurred, sharp, lm, max_sharpen=1.5)
    y, x = int(lm[57, 1]) - 3, int(lm[57, 0])
    patch = (slice(y - 5, y + 5), slice(x - 15, x + 15))
    hp = lambda im: cv2.Laplacian(im.astype(np.float32), cv2.CV_32F)[patch].std()
    assert hp(boosted) > 1.3 * hp(plain)
    assert np.array_equal(boosted[5:40, 5:40], sharp[5:40, 5:40])   # far from the mouth: untouched


def test_shirt_edge_grows_into_fabric_not_skin():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = (90, 40, 50)                      # dark purple shirt
    img[:, :40] = (120, 150, 200)              # warm skin on the left
    mask = np.zeros((100, 100), np.float32)
    mask[:, 44:] = 1.0                         # tracked mask stops 4 px short of the skin
    grown = grow_shirt_edge(img, mask)
    assert grown[50, 41] == 1.0                # fringe of fabric: now in the mask
    assert grown[50, 38] == 0.0                # skin: never


def test_beard_to_skin_moves_to_skin_colour_and_keeps_shading():
    from genjutsu_swap.swap.mesh_warp import beard_to_skin

    rng = np.random.default_rng(3)
    img = np.full((200, 200, 3), (60, 55, 60), np.uint8)               # greyish beard
    ramp = np.linspace(-15, 15, 200)[None, :, None]                     # light falling across the cheek
    img = np.clip(img + ramp + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    mask = np.zeros((200, 200), np.float32)
    mask[40:160, 40:160] = 1.0
    skin = np.array([110.0, 140.0, 138.0])                              # warm skin (OpenCV LAB)
    out = beard_to_skin(img, mask, skin)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)[60:140, 60:140]
    assert abs(lab[..., 0].mean() - skin[0]) < 6                        # brightness of his skin
    assert abs(lab[..., 2].mean() - skin[2]) < 4                        # warm, not grey
    assert lab[:, -10:, 0].mean() - lab[:, :10, 0].mean() > 3           # part of the light gradient is kept (shading=0.6)
    assert np.array_equal(out[:20], img[:20])                           # outside: untouched


def test_keep_hair_in_box_only_inside_the_grown_box():
    frame = np.full((300, 300, 3), 200, np.uint8)
    out = np.full((300, 300, 3), 50, np.uint8)
    hair = np.zeros((300, 300), np.float32)
    hair[:, :] = 1.0
    res = keep_hair_in_box(frame, out, hair, np.array([100, 100, 200, 200]))
    assert res[150, 150, 0] == 200 and res[95, 95, 0] == 200            # inside the box (grown 15%)
    assert res[20, 20, 0] == 50                                         # far outside: swapped image stays
