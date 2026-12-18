"""Temporal consistency of the generated face.

The swap network sees every frame on its own, so the generated skin texture
"boils" slightly from frame to frame, and colour matching recomputed per
frame makes the face flicker in brightness and tint. Both are smoothed per
tracked face:

* The generated face lives in aligned face space, where head motion is
  already removed. Each pixel is mixed with the previous result only where
  the camera's own face crop did not change (no speech, no blink, no turn),
  so steady areas lose their shimmer and moving areas (mouth, eyes) stay
  sharp and immediate: no ghosting.
* Colour statistics are averaged over a few frames.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

MOTION_SCALE = 9.0     # grey-level change at which a pixel counts as moving (1/e)
SCENE_CUT = 28.0       # mean change that means "not the same face any more"
MAX_GAP_S = 0.3        # older history is not used


class FaceHistory:
    def __init__(self, max_tracks: int = 8):
        self._lock = threading.Lock()
        self._items: dict[int, dict] = {}
        self.max_tracks = max_tracks

    def reset(self) -> None:
        with self._lock:
            self._items.clear()

    def _entry(self, tid: int, now: float) -> dict:
        e = self._items.get(tid)
        if e is None:
            if len(self._items) >= self.max_tracks:
                oldest = min(self._items, key=lambda k: self._items[k]["t"])
                del self._items[oldest]
            e = self._items[tid] = {"t": now}
        return e

    @staticmethod
    def _grey(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if g.shape[0] > 128:
            g = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)

    def smooth_face(self, tid: int, crop: np.ndarray, source_crop: np.ndarray, key: tuple,
                    strength: float, now: Optional[float] = None) -> np.ndarray:
        """``crop``: generated face (aligned, uint8). ``source_crop``: the
        camera face in the same aligned space. ``key`` identifies the
        settings that produced the crop (size, identity...): history made
        with other settings is dropped."""
        now = time.perf_counter() if now is None else now
        grey = self._grey(source_crop)
        with self._lock:
            e = self._entry(tid, now)
            prev, prev_grey = e.get("face"), e.get("grey")
            fresh = (prev is None or e.get("key") != key or now - e["t"] > MAX_GAP_S
                     or prev.shape != crop.shape)
            e["t"], e["key"], e["grey"] = now, key, grey
            if fresh or strength <= 0.0:
                e["face"] = crop.astype(np.float32)
                return crop
            diff = np.abs(grey - prev_grey)
            if float(diff.mean()) > SCENE_CUT:
                e["face"] = crop.astype(np.float32)
                return crop
            w = (strength * np.exp(-diff / MOTION_SCALE)).astype(np.float32)
            if w.shape[0] != crop.shape[0]:
                w = cv2.resize(w, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
            w = w[:, :, None]
            out = crop.astype(np.float32) * (1.0 - w) + prev * w
            e["face"] = out
            return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def smooth_colour(self, tid: int, stats: Optional[tuple], alpha: float,
                      now: Optional[float] = None) -> Optional[tuple]:
        """Exponential average of colour statistics (tuple of arrays)."""
        if stats is None:
            return None
        now = time.perf_counter() if now is None else now
        with self._lock:
            e = self._entry(tid, now)
            prev = e.get("colour")
            if prev is None or now - e.get("colour_t", 0.0) > MAX_GAP_S:
                cur = tuple(np.asarray(s, np.float32) for s in stats)
            else:
                cur = tuple(p + alpha * (np.asarray(s, np.float32) - p) for p, s in zip(prev, stats))
            e["colour"], e["colour_t"] = cur, now
            return cur
