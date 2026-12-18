"""Low-light mode, software half: brightens a frame taken with a short exposure.

In a dim room most webcams lengthen the exposure to 1/15 s or more, which
caps them at 15 FPS (or less). Low-light mode asks the camera for a 1/30 s
exposure instead (see CameraStream) and makes up for the darker picture
here, with a gain curve that lifts shadows and mid-tones but never clips
highlights. The gain follows the scene brightness slowly, so it never
flickers.
"""

from __future__ import annotations

import cv2
import numpy as np


class LowLightBoost:
    TARGET = 0.45          # mean brightness to reach (0..1)
    MAX_GAIN = 3.2          # more would mostly amplify sensor noise
    ADAPT = 0.08           # per-frame adaptation of the measured brightness

    def __init__(self):
        self.gain = 1.0
        self._mean = None
        self._lut = None
        self._lut_gain = 0.0

    def reset(self) -> None:
        self._mean = None

    @staticmethod
    def curve(gain: float) -> np.ndarray:
        """f(x) = g·x / (1 + (g-1)·x): slope g in the shadows, f(1) = 1."""
        x = np.arange(256, dtype=np.float64) / 255.0
        y = gain * x / (1.0 + (gain - 1.0) * x)
        return np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        m = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) / 255.0
        self._mean = m if self._mean is None else self._mean + self.ADAPT * (m - self._mean)
        m = min(max(self._mean, 0.02), 0.98)
        t = self.TARGET
        # gain that maps the mean brightness onto the target through f()
        g = t * (1.0 - m) / (m * (1.0 - t)) if m < t else 1.0
        self.gain = float(np.clip(g, 1.0, self.MAX_GAIN))
        if self.gain < 1.03:
            return frame
        if self._lut is None or abs(self._lut_gain - self.gain) > 0.02:
            self._lut = self.curve(self.gain)
            self._lut_gain = self.gain
        return cv2.LUT(frame, self._lut)
