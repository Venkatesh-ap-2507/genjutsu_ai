import cv2
import numpy as np

from genjutsu_swap.appearance.editor import AppearanceEditor
from genjutsu_swap.pipeline import keep_original_mouth
from genjutsu_swap.swap.mesh_warp import MeshWarpSwapper


def _face_landmarks(cx=200.0, cy=200.0, s=1.0):
    """A plausible frontal 68-point layout (x, y, z) around (cx, cy)."""
    pts = [[cx + 95 * s * np.cos(np.pi * (1 - k / 16)), cy + 10 * s + 110 * s * abs(np.sin(np.pi * k / 16))]
           for k in range(17)]
    for k in range(5):
        pts.append([cx - 70 * s + 12 * s * k, cy - 60 * s])          # right brow 17..21
    for k in range(5):
        pts.append([cx + 22 * s + 12 * s * k, cy - 60 * s])          # left brow 22..26
    for k in range(4):
        pts.append([cx, cy - 40 * s + 15 * s * k])                   # nose bridge 27..30
    for k in range(5):
        pts.append([cx - 20 * s + 10 * s * k, cy + 25 * s])          # nose base 31..35
    for side in (-1, 1):                                             # eyes 36..47
        ex = cx + side * 40 * s
        pts += [[ex - 15 * s, cy - 35 * s], [ex - 7 * s, cy - 41 * s], [ex + 7 * s, cy - 41 * s],
                [ex + 15 * s, cy - 35 * s], [ex + 7 * s, cy - 30 * s], [ex - 7 * s, cy - 30 * s]]
    for k in range(7):                                               # outer upper lip 48..54
        pts.append([cx - 30 * s + 10 * s * k, cy + 55 * s - 6 * s * np.sin(np.pi * k / 6)])
    for k in range(5):                                               # outer lower lip 55..59
        pts.append([cx + 20 * s - 10 * s * k, cy + 55 * s + 12 * s * np.sin(np.pi * (k + 1) / 6)])
    for k in range(5):
        pts.append([cx - 20 * s + 10 * s * k, cy + 55 * s])          # inner upper 60..64
    for k in range(3):
        pts.append([cx + 10 * s - 10 * s * k, cy + 58 * s])          # inner lower 65..67
    lm = np.array(pts, float)
    return np.hstack([lm, np.zeros((68, 1))])


def _skin(h=420, w=400, value=(120, 150, 190)):
    rng = np.random.default_rng(0)
    img = np.empty((h, w, 3), np.float32)
    img[:] = value
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_shave_removes_dark_stubble_but_keeps_the_rest():
    lm = _face_landmarks()
    ref = _skin()
    mw = MeshWarpSwapper()
    mw.set_reference(ref, lm)
    frame = _skin()
    rng = np.random.default_rng(1)
    beard = np.zeros(frame.shape[:2], bool)
    cv2.fillPoly(beard.view(np.uint8), [np.round(lm[3:14, :2]).astype(np.int32)], 1)
    beard &= np.arange(frame.shape[0])[:, None] > 240               # chin area only
    hairs = beard & (rng.random(beard.shape) < 0.35)
    frame[hairs] = (40, 45, 50)
    out, mask = mw.shave(frame, lm)
    before = frame[beard].astype(float).mean()
    after = out[beard].astype(float).mean()
    clean = _skin()[beard].astype(float).mean()
    assert after > before + 0.6 * (clean - before)                  # most of the darkness is gone
    assert mask.max() > 0.5
    forehead = (slice(120, 135), slice(170, 230))
    assert np.abs(out[forehead].astype(int) - frame[forehead].astype(int)).max() == 0


def test_keep_original_mouth_restores_only_the_mouth():
    lm = _face_landmarks()
    frame = np.full((420, 400, 3), 50, np.uint8)
    swapped = np.full((420, 400, 3), 200, np.uint8)
    out = keep_original_mouth(frame, swapped, lm)
    mouth = (int(lm[51, 1]) + 3, int(lm[62, 0]))
    assert out[mouth][0] < 70
    assert out[100, 200][0] == 200 and out[400, 10][0] == 200


def test_tracked_shirt_mask_is_read_and_resized(tmp_path):
    ed = object.__new__(AppearanceEditor)
    ed.shirt_mask_dir = tmp_path
    m = np.zeros((40, 20), np.uint8)
    m[10:30, 5:15] = 255
    cv2.imwrite(str(tmp_path / "000007.png"), m)
    got = ed.tracked_shirt_mask(7, (80, 40))
    assert got.shape == (80, 40) and got.max() == 1.0 and got[0, 0] == 0.0
    assert ed.tracked_shirt_mask(8, (80, 40)) is None


def test_reduce_beard_in_mask_lightens_hairs_and_skips_outside():
    from genjutsu_swap.swap.mesh_warp import reduce_beard_in_mask

    frame = _skin(200, 200)
    rng = np.random.default_rng(2)
    mask = np.zeros((200, 200), np.float32)
    mask[50:150, 50:150] = 1.0
    hairs = (rng.random((200, 200)) < 0.3) & (mask > 0)
    frame[hairs] = (40, 45, 50)
    out = reduce_beard_in_mask(frame, mask)
    inner = (slice(70, 130), slice(70, 130))
    assert out[inner].astype(float).mean() > frame[inner].astype(float).mean() + 10
    assert np.array_equal(out[:20], frame[:20])
