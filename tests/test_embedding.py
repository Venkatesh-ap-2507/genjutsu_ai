from pathlib import Path

import numpy as np
import pytest

from genjutsu_swap.alignment import ARCFACE_TEMPLATE_112
from genjutsu_swap.embedding import ArcFaceEmbedder, cosine_similarity, reference_embedding
from genjutsu_swap.types import Face


class FakeModel:
    input_size = (112, 112)

    def __init__(self, out=None):
        self.out = out
        self.crops = []

    def get_feat(self, crop):
        self.crops.append(crop)
        return np.array([[3.0, 4.0]]) if self.out is None else self.out


def face(landmarks=ARCFACE_TEMPLATE_112, bbox=(0, 0, 112, 112)):
    return Face(bbox=np.array(bbox, float), landmarks=np.array(landmarks, float), score=0.9)


def test_normalises_and_stores_embedding():
    m = FakeModel()
    f = face()
    vec = ArcFaceEmbedder(_model=m).embed(np.zeros((112, 112, 3), np.uint8), f)
    np.testing.assert_allclose(vec, [0.6, 0.8])
    assert f.embedding is vec and m.crops[0].shape == (112, 112, 3)


def test_rejects_zero_embedding_and_bad_landmarks():
    img = np.zeros((112, 112, 3), np.uint8)
    with pytest.raises(ValueError):
        ArcFaceEmbedder(_model=FakeModel(out=np.zeros(4))).embed(img, face())
    with pytest.raises(ValueError):
        ArcFaceEmbedder(_model=FakeModel()).embed(img, face(landmarks=np.zeros((3, 2))))


def test_reference_uses_largest_face_and_needs_one():
    small, big = face(bbox=(0, 0, 10, 10)), face(bbox=(0, 0, 50, 50))

    class Det:
        def __init__(self, faces):
            self.faces = faces

        def detect(self, image):
            return self.faces

    emb = ArcFaceEmbedder(_model=FakeModel())
    img = np.zeros((112, 112, 3), np.uint8)
    reference_embedding(img, Det([small, big]), emb)
    assert big.embedding is not None and small.embedding is None
    with pytest.raises(ValueError):
        reference_embedding(img, Det([]), emb)


def test_reference_retries_tight_crop_with_border():
    class OnlyFindsInBigImages:
        def __init__(self):
            self.sizes = []

        def detect(self, image):
            self.sizes.append(image.shape[:2])
            return [face()] if image.shape[0] > 112 else []

    det = OnlyFindsInBigImages()
    reference_embedding(np.zeros((112, 112, 3), np.uint8), det, ArcFaceEmbedder(_model=FakeModel()))
    assert det.sizes == [(112, 112), (224, 224)]


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "models" / "buffalo_l").is_dir(),
    reason="buffalo_l weights not downloaded",
)
def test_real_tight_headshot_reference():
    from insightface.data import get_image

    from genjutsu_swap.detection import ScrfdDetector

    models = Path(__file__).resolve().parents[1] / "models"
    vec = reference_embedding(
        get_image("Tom_Hanks_54745"),  # 112x112 crop, face fills the frame
        ScrfdDetector(models_dir=models),
        ArcFaceEmbedder(models_dir=models),
    )
    assert vec.shape == (512,)


def test_cosine_similarity():
    assert cosine_similarity(np.array([1.0, 0]), np.array([0, 2.0])) == pytest.approx(0)
    assert cosine_similarity(np.array([1.0, 1]), np.array([2.0, 2])) == pytest.approx(1)


MODELS = Path(__file__).resolve().parents[1] / "models"
needs_weights = pytest.mark.skipif(not (MODELS / "buffalo_l").is_dir(), reason="buffalo_l weights not downloaded")


@needs_weights
def test_crop_matches_insightface_alignment():
    from insightface.data import get_image
    from insightface.utils.face_align import norm_crop

    from genjutsu_swap.detection import ScrfdDetector
    from genjutsu_swap.imaging import aligned_crop

    img = get_image("t1")
    for f in ScrfdDetector(models_dir=MODELS).detect(img):
        ours = aligned_crop(img, f.landmarks).astype(int)
        theirs = norm_crop(img, f.landmarks.astype(np.float32)).astype(int)
        assert np.abs(ours - theirs).mean() < 1.0


@needs_weights
def test_real_model_separates_identities():
    import cv2
    from insightface.data import get_image

    from genjutsu_swap.detection import ScrfdDetector

    img = get_image("t1")
    det, emb = ScrfdDetector(models_dir=MODELS), ArcFaceEmbedder(models_dir=MODELS)
    faces = det.detect(img)
    vecs = [emb.embed(img, f) for f in faces]
    assert all(v.shape == (512,) for v in vecs)

    # Different people in the photo should not look alike.
    cross = [cosine_similarity(a, b) for i, a in enumerate(vecs) for b in vecs[i + 1 :]]
    assert max(cross) < 0.3

    # The same photo, mirrored and resized, should still match each person.
    changed = cv2.resize(cv2.flip(img, 1), None, fx=0.7, fy=0.7)
    for v_new in (emb.embed(changed, f) for f in det.detect(changed)):
        assert max(cosine_similarity(v_new, v) for v in vecs) > 0.6
