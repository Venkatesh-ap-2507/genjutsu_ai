from pathlib import Path

import numpy as np
import pytest

from genjutsu_swap.restoration import FFHQ_TEMPLATE_512, GfpganRestorer


class Identity:
    """Returns the input unchanged, like a perfect no-op restorer."""

    def __init__(self):
        self.inputs = []

    def run(self, outputs, feeds):
        self.inputs.append(feeds["input"])
        return [feeds["input"]]


class Const:
    def run(self, outputs, feeds):
        return [np.ones_like(feeds["input"])]  # +1 = white


def test_preprocessing_round_trip_is_lossless():
    rng = np.random.default_rng(1)
    crop = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    sess = Identity()
    out = GfpganRestorer(weight=1.0, _session=sess).restore_crop(crop)
    np.testing.assert_array_equal(out, crop)
    x = sess.inputs[0]
    assert x.shape == (1, 3, 512, 512) and x.dtype == np.float32
    assert x.min() >= -1 and x.max() <= 1
    # channel 0 of the model input is red, i.e. last channel of the BGR crop
    np.testing.assert_allclose(x[0, 0], crop[:, :, 2] / 127.5 - 1, atol=1e-6)


def test_weight_mixes_restored_and_original():
    crop = np.zeros((512, 512, 3), np.uint8)
    assert GfpganRestorer(weight=1.0, _session=Const()).restore_crop(crop).min() == 255
    assert GfpganRestorer(weight=0.5, _session=Const()).restore_crop(crop).mean() == pytest.approx(128, abs=1)


def test_weight_zero_leaves_frame_untouched_and_bad_input_rejected():
    frame = np.full((600, 600, 3), 9, np.uint8)
    r = GfpganRestorer(weight=0.0, _session=Const())
    np.testing.assert_array_equal(r.restore(frame, FFHQ_TEMPLATE_512 * 0.5 + 100), frame)
    with pytest.raises(ValueError):
        GfpganRestorer(weight=1.5, _session=Const())
    with pytest.raises(ValueError):
        GfpganRestorer(_session=Const()).restore_crop(np.zeros((128, 128, 3), np.uint8))


def test_restore_only_changes_face_region():
    frame = np.zeros((1000, 1000, 3), np.uint8)
    lm = FFHQ_TEMPLATE_512 * 0.5 + 300           # 256 px face at (300, 300)
    out = GfpganRestorer(weight=1.0, _session=Const()).restore(frame, lm)
    assert out[int(lm[2, 1]), int(lm[2, 0])].min() > 200   # nose is now white
    assert out[900, 900].sum() == 0                          # far away untouched


def test_missing_model_explains_how_to_create_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_gfpgan_onnx"):
        GfpganRestorer(models_dir=tmp_path)


MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.skipif(
    not all((MODELS / p).exists() for p in ("buffalo_l", "inswapper_128.onnx", "gfpgan_1.4.onnx")),
    reason="model weights not available",
)
def test_real_restoration_sharpens_and_keeps_identity():
    import cv2
    from insightface.data import get_image

    from genjutsu_swap.detection import ScrfdDetector
    from genjutsu_swap.embedding import ArcFaceEmbedder, cosine_similarity, reference_embedding
    from genjutsu_swap.swap import InSwapper

    det, emb = ScrfdDetector(models_dir=MODELS), ArcFaceEmbedder(models_dir=MODELS)
    sw, rest = InSwapper(models_dir=MODELS), GfpganRestorer(models_dir=MODELS)
    img = get_image("t1")
    face = det.detect(img)[0]
    src = reference_embedding(get_image("Tom_Hanks_54745"), det, emb)

    swapped = sw.swap(img, face, src)
    restored = rest.restore(swapped, face.landmarks)

    x1, y1, x2, y2 = face.bbox.astype(int)
    sharp = lambda im: cv2.Laplacian(cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert sharp(restored) > 1.5 * sharp(swapped)
    assert cosine_similarity(emb.embed(restored, face), src) > 0.6
