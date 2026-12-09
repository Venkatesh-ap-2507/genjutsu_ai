"""Sharpen an already face-swapped video (EP1) with measured maths, keeping its character as is.

Measured on EP1 against the original camera footage (2 2.mp4 = EP1 31.12 s .. 47.1 s), in regions the swap
tool did not change: amplitude ratio |EP1| / |original| per radial frequency, and the coherent transfer
Re(O E*) / |O|^2. Result: low frequencies kept, 0.05..0.17 cycles/px attenuated (EP1 keeps 17..63 % of the
coherent signal), and nothing coherent above about 0.2 cycles/px: the tool worked at about 40 % resolution and
upscaled. So:

1. SpectralRestorer: a radial gain g(f) on luma, the regularised inverse of the measured amplitude ratio
   (g = boost / H(f), capped), applied in the Fourier domain. It restores the attenuated mid band. Above the
   cut-off there is no real signal to restore, only EP1's own texture, which gets a small fixed gain.
2. detail_from_original: where the original footage exists and the frame was not changed (woman, background),
   the fine band (Y - G(1.2) * Y) is taken from the original camera frame: real detail, not an estimate.
3. Face: the character's face gets the reference photo's fine detail (swap/mesh_warp.add_detail) and its
   detail bands raised to the photo's measured energy x boost (blending/sharpness.match_detail).
Chroma is never touched: only luma (Y of YCrCb) is changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TransferCurve:
    freqs: np.ndarray        # cycles / pixel, radial bin centres
    amplitude: np.ndarray    # |EP1| / |original|


def measure_transfer(original_frames, edited_frames, max_change: float = 4.0, bins: int = 50) -> TransferCurve:
    """Radial amplitude ratio of edited vs original luma, over frame pairs where little was changed."""
    po = pe = None
    for o, e in zip(original_frames, edited_frames):
        yo, ye = _y(o), _y(e)
        if np.abs(cv2.GaussianBlur(yo, (0, 0), 4) - cv2.GaussianBlur(ye, (0, 0), 4)).mean() > max_change:
            continue
        h, w = yo.shape
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        r = _radius(h, w)
        idx = np.clip((r / 0.5 * bins).astype(int), 0, bins)
        so = np.bincount(idx.ravel(), (np.abs(np.fft.rfft2((yo - yo.mean()) * win)) ** 2).ravel(), bins + 1)[:bins]
        se = np.bincount(idx.ravel(), (np.abs(np.fft.rfft2((ye - ye.mean()) * win)) ** 2).ravel(), bins + 1)[:bins]
        po = so if po is None else po + so
        pe = se if pe is None else pe + se
    if po is None:
        raise ValueError("no frame pair with an unchanged region to measure")
    freqs = (np.arange(bins) + 0.5) * 0.5 / bins
    return TransferCurve(freqs, np.sqrt(pe / np.maximum(po, 1e-9)))


def _y(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)


def _radius(h: int, w: int) -> np.ndarray:
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    return np.sqrt(fx ** 2 + fy ** 2).astype(np.float32)


class SpectralRestorer:
    """Radial Fourier gain on luma: regularised inverse of the measured transfer curve."""

    def __init__(self, curve: TransferCurve, boost: float = 1.2, max_gain: float = 2.2, cutoff: float = 0.2,
                 texture_gain: float = 1.25, pad: int = 32):
        f = curve.freqs
        g = boost / np.maximum(curve.amplitude, 1e-3)
        g = np.where(f > cutoff, texture_gain, g)          # above the cut-off: no real signal, mild texture gain
        g = np.clip(g, 1.0, max_gain)
        g[f < 0.01] = 1.0                                  # never touch overall brightness and large shapes
        k = np.ones(5) / 5                                  # smooth the curve to avoid ringing
        self.freqs, self.gain = f, np.convolve(np.pad(g, 2, mode="edge"), k, mode="valid")
        self.pad = pad
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def _gain_map(self, h: int, w: int) -> np.ndarray:
        if (h, w) not in self._cache:
            r = np.minimum(_radius(h, w), 0.5)
            self._cache[(h, w)] = np.interp(r, self.freqs, self.gain).astype(np.float32)
        return self._cache[(h, w)]

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y = cv2.copyMakeBorder(ycc[..., 0], *(self.pad,) * 4, cv2.BORDER_REFLECT)
        Y = np.fft.rfft2(y)
        y2 = np.fft.irfft2(Y * self._gain_map(*y.shape), s=y.shape)
        ycc[..., 0] = y2[self.pad:-self.pad, self.pad:-self.pad]
        return cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def detail_from_original(frame: np.ndarray, original: np.ndarray, sigma: float = 1.2,
                         max_change: float = 6.0) -> tuple[np.ndarray, float]:
    """Replace the fine luma band with the original camera frame's, where the frame was not changed.

    Unchanged = low-pass luma differs by less than max_change (feathered). Returns (frame, unchanged fraction).
    """
    yf, yo = _y(frame), _y(original)
    diff = np.abs(cv2.GaussianBlur(yf, (0, 0), 4) - cv2.GaussianBlur(yo, (0, 0), 4))
    m = np.clip((max_change - diff) / (0.5 * max_change), 0, 1)
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), 4)
    hf_o = yo - cv2.GaussianBlur(yo, (0, 0), sigma)
    hf_f = yf - cv2.GaussianBlur(yf, (0, 0), sigma)
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ycc[..., 0] = yf + m * (hf_o - hf_f)
    return cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR), float(m.mean())
