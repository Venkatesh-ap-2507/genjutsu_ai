import cv2
import numpy as np

from genjutsu_swap.enhance.restore import SpectralRestorer, measure_transfer


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8), (256, 192), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), 0.6)


def _fine_energy(bgr):
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.mean((y - cv2.GaussianBlur(y, (0, 0), 1.5)) ** 2))


def test_measured_blur_is_partly_undone_without_moving_brightness():
    originals = [_scene(s) for s in range(3)]
    blurred = [cv2.GaussianBlur(o, (0, 0), 1.2) for o in originals]
    curve = measure_transfer(originals, blurred)
    band = (curve.freqs > 0.08) & (curve.freqs < 0.2)   # where the test scene has real signal
    assert curve.amplitude[band].min() < 0.7            # sigma 1.2 blur gives about 0.5 near 0.15 cycles/px
    out = SpectralRestorer(curve, boost=1.0).apply(blurred[0])
    assert _fine_energy(blurred[0]) < _fine_energy(out) <= _fine_energy(originals[0]) * 1.5
    assert abs(float(out.mean()) - float(blurred[0].mean())) < 1.0


def test_unblurred_input_gives_near_identity():
    originals = [_scene(s) for s in range(2)]
    curve = measure_transfer(originals, originals)
    out = SpectralRestorer(curve, boost=1.0, texture_gain=1.0).apply(originals[0])
    assert np.abs(out.astype(int) - originals[0].astype(int)).mean() < 1.5
