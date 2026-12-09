"""Shirt recolouring and hair greying (pure functions; no segmentation model needed)."""

import cv2
import numpy as np
import pytest

from genjutsu_swap.appearance.editor import (FACE, UPPER_CLOTHES, _drop_small_blobs, grey_hair, recolor_shirt,
                                             shirt_mask)

RED_HSV = (251.5, 222.0, 186.0)  # reference shirt, measured; hue on a 0..255 wheel


def hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV_FULL).astype(int)


def maroon(h=40, w=40, v=90):
    return cv2.cvtColor(np.full((h, w, 3), (8, 80, v), np.uint8), cv2.COLOR_HSV2BGR_FULL)


def test_recolor_changes_only_masked_pixels_and_keeps_shading():
    img = np.concatenate([maroon(v=60), maroon(v=110)], axis=1)
    mask = np.zeros(img.shape[:2], np.float32)
    mask[:, :60] = 1
    out = recolor_shirt(img, mask, RED_HSV)
    assert (out[:, 60:] == img[:, 60:]).all()
    o = hsv(out)
    hue = o[5, 5, 0]
    assert hue >= 245 or hue <= 3                                      # red
    assert o[5, 5, 2] < o[5, 50, 2]                                    # darker fold stays darker


def test_grey_hair_desaturates_inside_mask_only():
    hair = cv2.cvtColor(np.full((30, 30, 3), (10, 120, 50), np.uint8), cv2.COLOR_HSV2BGR_FULL)
    mask = np.zeros((30, 30), np.float32)
    mask[:, :15] = 1
    out = grey_hair(hair, mask, np.full((30, 30), 0.8, np.float32))
    assert hsv(out)[5, 5, 1] < hsv(hair)[5, 5, 1] and hsv(out)[5, 5, 2] > hsv(hair)[5, 5, 2]
    assert (out[:, 20:] == hair[:, 20:]).all()


def test_small_blobs_are_dropped():
    m = np.zeros((200, 200), np.float32)
    m[20:150, 20:150] = 1      # shirt
    m[180:185, 180:185] = 1    # a painted nail
    out = _drop_small_blobs(m, min_px=100)
    assert out[100, 100] == 1 and out[182, 182] == 0


def test_shirt_mask_excludes_gown_and_skin_coloured_pixels():
    h, w = 120, 120
    img = maroon(h, w)
    img[:, 80:] = cv2.cvtColor(np.full((h, 40, 3), (150, 70, 110), np.uint8), cv2.COLOR_HSV2BGR_FULL)  # gown
    img[:40, :40] = cv2.cvtColor(np.full((40, 40, 3), (12, 120, 150), np.uint8), cv2.COLOR_HSV2BGR_FULL)  # face skin
    img[80:, :30] = img[0, 0]                                         # a hand mislabelled as clothes
    p = np.zeros((18, h, w), np.float32)
    p[UPPER_CLOTHES] = 1
    p[UPPER_CLOTHES, :40, :40] = 0
    p[FACE, :40, :40] = 1
    m = shirt_mask(p, img)
    assert m[60, 60] > 0.9            # shirt
    assert m[60, 100] == 0            # gown
    assert m[20, 20] == 0             # face
    assert m[100, 10] < 0.1           # skin-coloured pixels labelled clothes


def test_cloth_inlier_rejects_differently_coloured_attached_patch():
    from genjutsu_swap.appearance.editor import _cloth_inlier

    img = maroon(200, 200)
    img[90:110, 190:200] = cv2.cvtColor(np.full((20, 10, 3), (190, 90, 170), np.uint8), cv2.COLOR_HSV2BGR_FULL)  # lavender
    m = np.ones((200, 200), np.float32)                  # the patch is attached to the shirt region
    g = _cloth_inlier(img, m)
    assert g[50, 50] == 1.0 and g[100, 196] == 0.0


def test_hair_greying_is_stronger_at_the_temples_in_3d():
    import types
    from pathlib import Path

    from custom_frontier_model.spatial_intelligence.head_frame import head_frame
    from genjutsu_swap.appearance.editor import AppearanceEditor

    lm = np.load(Path(__file__).parent / "frontier" / "data" / "face_lm68_3d.npy")
    fm = types.SimpleNamespace(frame=head_frame(lm))
    mask = np.zeros((600, 1600), bool)
    top = (int(lm[27, 0]), int(lm[27, 1] - 1.6 * (lm[45, 0] - lm[36, 0])))
    side = (int(lm[0, 0] + 5), int(lm[19, 1]))
    mask[top[1], top[0]] = mask[side[1], side[0]] = True
    ed = types.SimpleNamespace(hair_amount=0.15, temple_amount=0.65)
    a = AppearanceEditor._temple_amount_3d(ed, fm, mask)
    assert a[top[1], top[0]] == pytest.approx(0.15, abs=0.05)
    assert a[side[1], side[0]] > 0.4
