from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from genjutsu_swap.detection import ScrfdDetector

KPS = np.array([[30, 40], [60, 40], [45, 55], [35, 70], [55, 70]], dtype=np.float32)


class FakeApp:
    def __init__(self, faces):
        self.faces = faces

    def get(self, image):
        return self.faces


def raw(score, kps=KPS):
    return SimpleNamespace(bbox=np.array([10, 20, 80, 90], np.float32), kps=kps, det_score=np.float32(score))


def test_converts_filters_and_sorts():
    det = ScrfdDetector(min_confidence=0.5, _app=FakeApp([raw(0.6), raw(0.3), raw(0.9), raw(0.8, kps=None)]))
    faces = det.detect(np.zeros((100, 100, 3), np.uint8))

    assert [round(f.score, 2) for f in faces] == [0.9, 0.6]
    assert faces[0].bbox.shape == (4,) and faces[0].landmarks.shape == (5, 2)
    assert faces[0].landmarks.dtype == np.float64


@pytest.mark.parametrize("bad", [np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32)])
def test_rejects_bad_images(bad):
    with pytest.raises(ValueError):
        ScrfdDetector(_app=FakeApp([])).detect(bad)


MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.skipif(not (MODELS / "buffalo_l").is_dir(), reason="buffalo_l weights not downloaded")
def test_real_model_on_sample_image():
    from insightface.data import get_image

    img = get_image("t1")  # insightface sample group photo
    faces = ScrfdDetector(models_dir=MODELS).detect(img)

    assert len(faces) >= 5
    h, w = img.shape[:2]
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        assert 0 <= x1 < x2 <= w + 1 and 0 <= y1 < y2 <= h + 1
        # landmarks sit inside their face box, eyes above mouth
        assert np.all((f.landmarks[:, 0] >= x1 - 5) & (f.landmarks[:, 0] <= x2 + 5))
        assert f.landmarks[:2, 1].mean() < f.landmarks[3:, 1].mean()
