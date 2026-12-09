import numpy as np

from genjutsu_swap.temporal import LandmarkSmoother


def test_first_frame_passes_through_then_smooths():
    s = LandmarkSmoother(alpha=0.5)
    a, b = np.zeros((5, 2)), np.ones((5, 2))
    np.testing.assert_allclose(s.update(a), a)
    np.testing.assert_allclose(s.update(b), 0.5 * b)


def test_reset_clears_state():
    s = LandmarkSmoother(alpha=0.9)
    s.update(np.zeros((5, 2)))
    s.reset()
    np.testing.assert_allclose(s.update(np.ones((5, 2))), np.ones((5, 2)))
