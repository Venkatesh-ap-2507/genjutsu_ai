"""Step 7: keep landmarks steady across frames to reduce jitter."""

from __future__ import annotations

import numpy as np


class LandmarkSmoother:
    """Exponential moving average over landmarks.

    alpha = 0 passes landmarks through unchanged; values closer to 1 are
    smoother but lag fast head movement.
    """

    def __init__(self, alpha: float = 0.6):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        """Call on scene cuts or when the tracked face is lost."""
        self._state = None

    def update(self, landmarks: np.ndarray) -> np.ndarray:
        landmarks = np.asarray(landmarks, dtype=np.float64)
        if self._state is None or self._state.shape != landmarks.shape:
            self._state = landmarks.copy()
        else:
            self._state = self.alpha * self._state + (1 - self.alpha) * landmarks
        return self._state.copy()
