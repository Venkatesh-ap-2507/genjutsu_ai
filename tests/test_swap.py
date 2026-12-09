from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from genjutsu_swap.alignment import ARCFACE_TEMPLATE_112
from genjutsu_swap.blending import paste_back
from genjutsu_swap.imaging import arcface_template
from genjutsu_swap.swap import InSwapper
from genjutsu_swap.types import Face


def test_template_sizes_match_insightface():
    np.testing.assert_allclose(arcface_template(224), ARCFACE_TEMPLATE_112 * 2)
    np.testing.assert_allclose(arcface_template(128), ARCFACE_TEMPLATE_112 + [8, 0])
    with pytest.raises(ValueError):
        arcface_template(100)


class FakeSession:
    def __init__(self):
        self.feeds = None

    def run(self, outputs, feeds):
        self.feeds = feeds
        return [np.full((1, 3, 128, 128), 0.5, np.float32)]


def fake_model(dim=8):
    return SimpleNamespace(
        input_size=(128, 128), emap=np.eye(dim), session=FakeSession(),
        input_names=["target", "source"], output_names=["out"],
    )


def target_face():
    # Face centred in a 256x256 frame, roughly 2x the template size.
    return Face(bbox=np.array([40, 40, 216, 216.0]), landmarks=arcface_template(128) * 1.5 + 30, score=0.9)


def test_swap_crop_feeds_model_correctly():
    m = fake_model()
    crop, matrix = InSwapper(_model=m).swap_crop(np.zeros((256, 256, 3), np.uint8), target_face(), np.arange(1, 9.0))
    assert crop.shape == (128, 128, 3) and crop.dtype == np.uint8 and matrix.shape == (2, 3)
    blob, latent = m.session.feeds["target"], m.session.feeds["source"]
    assert blob.shape == (1, 3, 128, 128) and latent.dtype == np.float32
    assert np.linalg.norm(latent) == pytest.approx(1.0, abs=1e-6)


def test_swap_rejects_bad_embedding():
    sw = InSwapper(_model=fake_model(dim=8))
    img = np.zeros((256, 256, 3), np.uint8)
    for bad in (np.zeros(8), np.ones(5)):
        with pytest.raises(ValueError):
            sw.swap_crop(img, target_face(), bad)


def test_paste_back_changes_face_only():
    frame = np.zeros((256, 256, 3), np.uint8)
    sw = InSwapper(_model=fake_model())
    out = sw.swap(frame, target_face(), np.ones(8))
    assert out.shape == frame.shape
    assert out[128, 128].mean() > 100      # face centre replaced by the grey render
    assert out[2, 2].sum() == 0            # far corner untouched


def test_paste_back_face_outside_frame_is_noop():
    frame = np.full((50, 50, 3), 7, np.uint8)
    far_away = np.array([[1, 0, 10_000.0], [0, 1, 10_000.0]])
    np.testing.assert_array_equal(paste_back(frame, np.zeros((128, 128, 3), np.uint8), far_away), frame)


def test_unknown_blend_method():
    with pytest.raises(ValueError):
        paste_back(np.zeros((10, 10, 3), np.uint8), np.zeros((128, 128, 3), np.uint8), np.eye(2, 3), method="x")


MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.skipif(
    not ((MODELS / "buffalo_l").is_dir() and (MODELS / "inswapper_128.onnx").is_file()),
    reason="model weights not downloaded",
)
def test_real_swap_changes_identity():
    from insightface.data import get_image

    from genjutsu_swap.detection import ScrfdDetector
    from genjutsu_swap.embedding import ArcFaceEmbedder, cosine_similarity, reference_embedding

    det, emb, sw = ScrfdDetector(models_dir=MODELS), ArcFaceEmbedder(models_dir=MODELS), InSwapper(models_dir=MODELS)
    img = get_image("t1")
    faces = det.detect(img)
    originals = [emb.embed(img, f).copy() for f in faces]
    src = reference_embedding(get_image("Tom_Hanks_54745"), det, emb)

    out = img
    for f in faces:
        out = sw.swap(out, f, src)

    swapped = det.detect(out)
    assert len(swapped) == len(faces)
    for f in swapped:
        v = emb.embed(out, f)
        assert cosine_similarity(v, src) > 0.6
        assert max(cosine_similarity(v, o) for o in originals) < 0.4
