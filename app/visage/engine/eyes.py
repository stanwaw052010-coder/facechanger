"""Eyes that stay the reference face's own through a blink.

The generated face (motion-compensated mode) and the enhancer's detail layer
are made for one frame and used for the next few. A blink is the one change
that is faster than that: when the picture made with open eyes meets shut
ones, or the other way round, optical flow cannot turn one into the other. The
generated eyes then faded out, and for a few frames after every blink the
user's own eyes showed (or a smear with the face shield on, or the user's own
eye colour when only the enhancer's detail was missing).

People blink every few seconds and always look the same doing it. So the eyes
of the last few *different* moments are remembered per face (open, half shut,
shut), and the ones that look most like the current frame are used.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .align import arcface_template
from .flow import FLOW_RES, follow, move

STATES = 4             # different states of the eyes kept per face
MAX_AGE_S = 12.0       # ...for this long
SAME = 4.0             # eyes closer than this (grey levels) are the same state
GAIN = 1.0             # remembered eyes must fit this much better than the newest ones...
GAIN_RAMP = 2.0        # ...and take over completely this much further on
MAX_TRACKS = 8


@dataclass
class EyeRegion:
    """Both eyes in aligned face space, for one picture size."""
    part: tuple            # (rows, columns) of the region
    mask: np.ndarray       # soft mask of the eyes inside the region
    scale: int             # pixels per FLOW_RES pixel


@dataclass
class EyeState:
    patch: np.ndarray      # the region cut out of the remembered picture
    grey: np.ndarray       # the camera's aligned crop it was made for (FLOW_RES)
    look: np.ndarray       # the eyes in it, without the overall brightness
    key: tuple             # what produced the picture (identity, size...)
    t: float


@dataclass
class EyeFit:
    patch: np.ndarray      # remembered eyes, as they were
    moved: np.ndarray      # ...and moved along with the current frame
    err: np.ndarray        # mismatch that is left (FLOW_RES region)
    share: float           # 0 = the newest picture is as good, 1 = use these
    fade: float            # 1, falling to 0 when the state gets too old


def _boxes() -> tuple[tuple, np.ndarray, float]:
    eyes = arcface_template(FLOW_RES)[:2]
    d = float(eyes[1][0] - eyes[0][0])
    x0, x1, y = float(eyes[0][0]), float(eyes[1][0]), float(eyes[:, 1].mean())
    part = (slice(int(y - 0.45 * d), int(y + 0.42 * d)), slice(int(x0 - 0.6 * d), int(x1 + 0.6 * d)))
    return part, eyes, d


_regions: dict[int, Optional[EyeRegion]] = {}


def eye_region(size: int) -> Optional[EyeRegion]:
    """The region for an aligned picture of ``size`` pixels (None for sizes
    that are not a multiple of FLOW_RES)."""
    if size not in _regions:
        k = size // FLOW_RES
        if k < 1 or size % FLOW_RES:
            _regions[size] = None
        else:
            part, eyes, d = _boxes()
            fine = 4                       # drawn larger, for a smooth edge at any size
            m = np.zeros((FLOW_RES * fine,) * 2, np.float32)
            for cx, cy in eyes:
                # a little above the eye's centre: the upper lid does the moving
                cv2.ellipse(m, (int(cx * fine), int((cy - 0.03 * d) * fine)),
                            (int(0.42 * d * fine), int(0.25 * d * fine)), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), 0.05 * d * fine)
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)
            big = tuple(slice(s.start * k, s.stop * k) for s in part)
            _regions[size] = EyeRegion(big, m[big], k)
    return _regions[size]


EYES = eye_region(FLOW_RES)
_SUM = float(EYES.mask.sum())


def eye_mean(values: np.ndarray) -> float:
    """Mean over the eyes of a map given for the FLOW_RES region."""
    return float((values * EYES.mask).sum()) / _SUM


def _look(grey_soft: np.ndarray) -> np.ndarray:
    part = grey_soft[EYES.part]
    return part - eye_mean(part)


class EyeMemory:
    """The last few different states of the eyes, per tracked face."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: dict[int, list[EyeState]] = {}

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def forget(self, tid: int) -> None:
        with self._lock:
            self._items.pop(tid, None)

    def count(self, tid: int) -> int:
        with self._lock:
            return len(self._items.get(tid, ()))

    def remember(self, tid: int, picture: np.ndarray, grey: np.ndarray, grey_soft: np.ndarray,
                 key: tuple, t: float) -> None:
        """Keep the eyes of ``picture`` (aligned, square), made for the frame
        whose aligned camera crop was ``grey``: in place of the same state
        seen before, or as a new state."""
        region = eye_region(picture.shape[0])
        if region is None:
            return
        new = EyeState(picture[region.part].copy(), grey, _look(grey_soft), key, t)
        with self._lock:
            states = [s for s in self._items.pop(tid, ())
                      if s.key == key and 0.0 <= t - s.t <= MAX_AGE_S]
            if states:
                if states[-1].t == t:
                    self._items[tid] = states      # this picture is already kept
                    return
                near = [eye_mean(np.abs(new.look - s.look)) for s in states]
                i = int(np.argmin(near))
                if near[i] < SAME:
                    del states[i]
                elif len(states) >= STATES:
                    del states[0]                  # not refreshed for the longest time
            while len(self._items) >= MAX_TRACKS:
                del self._items[next(iter(self._items))]
            self._items[tid] = states + [new]      # oldest first

    def fit(self, tid: int, key: tuple, now: float, grey: np.ndarray, grey_soft: np.ndarray,
            newest_soft: np.ndarray, newest_t: float, newest_err: float,
            interp: int = cv2.INTER_LINEAR, border: int = cv2.BORDER_REPLICATE) -> Optional[EyeFit]:
        """Remembered eyes that look more like the current frame than those of
        the newest picture (whose mismatch over the eyes is ``newest_err``).

        Costs one more optical flow, and only when there is a better state:
        for a few frames per blink."""
        with self._lock:
            states = list(self._items.get(tid, ()))
        if not states:
            return None
        look = _look(grey_soft)
        best, best_d = None, eye_mean(np.abs(look - _look(newest_soft)))
        for s in states:
            if s.key != key or s.t == newest_t or now - s.t > MAX_AGE_S:
                continue
            d = eye_mean(np.abs(look - s.look))
            if d < best_d:
                best, best_d = s, d
        if best is None:
            return None
        flow, err = follow(grey, grey_soft, best.grey)
        err = err[EYES.part]
        share = min(1.0, max(0.0, (newest_err - eye_mean(err) - GAIN) / GAIN_RAMP))
        if share <= 0.0:
            return None
        moved = move(best.patch, flow[EYES.part], best.patch.shape[0] / EYES.mask.shape[0],
                     interp, border)
        fade = min(1.0, max(0.0, (MAX_AGE_S - (now - best.t)) / (0.25 * MAX_AGE_S)))
        return EyeFit(best.patch, moved, err, share, fade)
