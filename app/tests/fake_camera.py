"""Test-only stand-in for cv2.VideoCapture.

Used by the automated tests (there is no webcam in CI). It animates a still
photo - translation, rotation, zoom - to mimic head movement, and can
simulate the camera being unplugged or the person leaving the picture. The
application itself never uses it.
"""

from __future__ import annotations

import math
import threading
import time

import cv2
import numpy as np


class FakeCameraWorld:
    def __init__(self, image: np.ndarray, size=(1280, 720), fps=30.0):
        self.image = image
        self.size = size
        self.fps = fps
        self.unplugged = threading.Event()
        self.face_hidden = threading.Event()   # person out of the picture
        self.opened = 0
        self.t0 = time.perf_counter()
        rng = np.random.default_rng(0)
        w, h = size
        self._noise = [rng.normal(0, 2.0, (h, w, 3)).astype(np.int16) for _ in range(4)]
        self._n = 0

    def frame_at(self, t: float) -> np.ndarray:
        w, h = self.size
        ih, iw = self.image.shape[:2]
        base = min(w / iw, h / ih) * 0.9
        ang = 12.0 * math.sin(t * 1.3)
        zoom = base * (1.0 + 0.12 * math.sin(t * 0.7))
        dx = 0.12 * w * math.sin(t * 0.9)
        dy = 0.05 * h * math.cos(t * 1.1)
        m = cv2.getRotationMatrix2D((iw / 2, ih / 2), ang, zoom)
        m[0, 2] += w / 2 - iw / 2 + dx
        m[1, 2] += h / 2 - ih / 2 + dy
        if self.face_hidden.is_set():
            frame = np.full((h, w, 3), (70, 66, 62), np.uint8)
        else:
            frame = cv2.warpAffine(self.image, m, (w, h), borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(70, 66, 62))
        self._n = (self._n + 1) % len(self._noise)
        return np.clip(frame.astype(np.int16) + self._noise[self._n], 0, 255).astype(np.uint8)

    def factory(self):
        world = self

        class FakeCapture:
            def __init__(self, index=0, api=None):
                self._open = not world.unplugged.is_set() and index == 0
                if self._open:
                    world.opened += 1
                self._next = time.perf_counter()

            def isOpened(self):
                return self._open

            def set(self, prop, value):
                return True

            def get(self, prop):
                return 0.0

            def getBackendName(self):
                return "FAKE"

            def read(self):
                if not self._open or world.unplugged.is_set():
                    time.sleep(0.02)
                    return False, None
                now = time.perf_counter()
                if now < self._next:
                    time.sleep(self._next - now)
                self._next = max(self._next + 1.0 / world.fps, time.perf_counter())
                return True, world.frame_at(time.perf_counter() - world.t0)

            def release(self):
                self._open = False

        return FakeCapture
