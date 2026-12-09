import numpy as np
import pytest

from genjutsu_swap.alignment import ARCFACE_TEMPLATE_112, apply_transform, estimate_similarity


def test_recovers_known_transform():
    scale, angle, shift = 1.7, np.deg2rad(23.0), np.array([12.0, -5.0])
    c, s = np.cos(angle), np.sin(angle)
    dst = scale * ARCFACE_TEMPLATE_112 @ np.array([[c, -s], [s, c]]).T + shift

    t = estimate_similarity(ARCFACE_TEMPLATE_112, dst)

    assert t.scale == pytest.approx(scale, rel=1e-9)
    assert t.rotation == pytest.approx(angle, abs=1e-9)
    np.testing.assert_allclose(apply_transform(t, ARCFACE_TEMPLATE_112), dst, atol=1e-9)


def test_rejects_degenerate_points():
    with pytest.raises(ValueError):
        estimate_similarity(np.zeros((5, 2)), ARCFACE_TEMPLATE_112)
