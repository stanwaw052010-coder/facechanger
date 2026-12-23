"""Face enhancer (GFPGAN) that never holds up the live video.

GFPGAN is the heaviest network in the app: on a mid-range GPU it takes longer
than the detector, the landmarks and the swap network together. Up to 1.3.0
it ran inside the frame loop, so switching it on cost frames.

Now it runs on its own thread and the frame loop never waits for it:

* Each frame offers the newest face to the worker when the worker is idle
  ("latest frame wins") and goes on without waiting.
* The worker's result is kept as a *detail layer*: the enhanced face minus
  the face that went in, in aligned face space (head motion removed).
* Every frame, the newest detail layer is carried onto the current face.
  Expression changes since the layer was made (speech, blinks) are followed
  with optical flow between the camera's aligned face crops. Where the flow
  cannot explain the change (teeth appearing, a hand in front of the face)
  the detail fades out there instead of leaving a ghost.
* A blink is over before the next layer arrives, so the detail of the eyes is
  also remembered for the last few different states of the eyes (eyes.py).

On a fast GPU the layer is one frame old and the result is practically the
same as running GFPGAN on every frame. On a slow one the enhancement updates
less often, but the video keeps the camera's frame rate. A small governor
lowers the worker's share of the GPU when the video falls behind the camera.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .eyes import EYES, EyeMemory, eye_mean, eye_region
from .flow import FLOW_DEADZONE, FLOW_RES, flow_grey, follow, move, soft  # noqa: F401

log = logging.getLogger(__name__)

SIZE = 512             # output side, ArcFace-aligned (GFPGAN works at 512)
ERR_FLOOR = 2.5        # mismatch (grey levels) that is only camera noise: detail kept in full
ERR_SCALE = 10.0       # mismatch above the floor at which detail drops to 1/e
SCENE_CUT = 24.0       # mean mismatch that means "not the same face any more"
FULL_AGE_S = 0.4       # a layer is used at full strength up to this age...
MAX_AGE_S = 2.0        # ...and fades out until this age
FADE_IN_S = 0.25       # the enhancement of a newly found face fades in
SEEN_S = 0.5           # faces seen this recently take turns on the worker
# Bilinear resampling softens the very detail the layer carries, so motion is
# followed with cubic resampling. Measured on a synthetic talking head.
DETAIL_INTERP = cv2.INTER_CUBIC
MIN_DUTY = 0.15        # the worker always keeps at least this share of its time
GOVERN_EVERY_S = 1.5
MAX_REST_S = 10.0      # longest pause between runs (a slow CPU run can take seconds)


@dataclass
class EnhanceJob:
    tid: int
    make_input: Callable[[], tuple]  # -> (GFPGAN input: 512 FFHQ-aligned BGR uint8,
                                     #     2x3 affine FFHQ 512 -> ArcFace 512); run by the worker
    grey: np.ndarray       # camera face crop, FLOW_RES grey uint8, ArcFace-aligned
    key: tuple             # what produced the face (identity, swap size)
    t: float               # capture time of the frame


@dataclass
class _Layer:
    detail: np.ndarray     # float32 SIZE x SIZE x 3: enhanced - input, ArcFace space
    grey: np.ndarray       # uint8 FLOW_RES camera crop the layer was made from
    grey_f: np.ndarray     # the same, blurred float32 (for the mismatch test)
    key: tuple
    t: float
    born: float            # capture time of this track's first layer


def _trust(err: np.ndarray) -> np.ndarray:
    """Mismatch -> how much of the detail is kept (1 = all)."""
    return np.exp(-np.maximum(err - ERR_FLOOR, 0.0) / ERR_SCALE)


class AsyncEnhancer:
    """Runs ``run`` (GFPGAN: 512 FFHQ BGR uint8 -> restored) beside the video.

    ``threaded=False`` runs every submitted job at once in the caller's
    thread (tests and benchmarks)."""

    def __init__(self, run: Callable[[np.ndarray], np.ndarray], device: str,
                 threaded: bool = True):
        self._run: Optional[Callable] = run
        self.threaded = threaded
        self._cond = threading.Condition()
        self._job: Optional[EnhanceJob] = None
        self._busy = False
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self._layers: dict[int, _Layer] = {}
        self._eyes = EyeMemory()
        self._seen: dict[int, float] = {}
        self._done: collections.deque = collections.deque(maxlen=24)
        # On a CPU the worker competes with the frame loop for the same cores.
        self.max_duty = 1.0 if device != "cpu" else 0.35
        self.duty = self.max_duty
        self.run_ms = 0.0
        self.runs = 0
        self.error: Optional[str] = None
        self._gov_t = 0.0
        self._wake = False

    # ------------------------------------------------------------ frame side
    def wants(self, tid: int, now: float) -> bool:
        """True when the worker is free for this face. With several faces,
        the one whose detail layer is oldest goes first."""
        with self._cond:
            if self._closed or self.error or self._busy or self._job is not None:
                return False
            live = [k for k, seen in self._seen.items() if abs(now - seen) <= SEEN_S]
            if len(live) > 1:
                def age(k):
                    layer = self._layers.get(k)
                    return -1e9 if layer is None else layer.t
                return min(live, key=age) == tid
            return True

    def submit(self, job: EnhanceJob) -> None:
        if not self.threaded:
            self._process(job)
            return
        with self._cond:
            if self._closed or self.error:
                return
            self._job = job
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="enhancer", daemon=True)
                self._thread.start()
            self._cond.notify_all()

    def apply(self, tid: int, face: np.ndarray, grey: np.ndarray, key: tuple, now: float,
              strength: float) -> np.ndarray:
        """Carry the newest detail layer of ``tid`` onto ``face`` (SIZE x SIZE
        BGR uint8, ArcFace-aligned). ``grey``: the camera face crop of this
        frame (see flow_grey)."""
        with self._cond:
            self._seen[tid] = now
            for k in [k for k, seen in self._seen.items() if abs(now - seen) > 2.0]:
                del self._seen[k]
                self._layers.pop(k, None)
                self._eyes.forget(k)
            layer = self._layers.get(tid)
        if layer is None or layer.key != key or strength <= 0.0:
            return face
        age = abs(now - layer.t)
        if age > MAX_AGE_S:
            return face
        fade = 1.0 if age <= FULL_AGE_S else 1.0 - (age - FULL_AGE_S) / (MAX_AGE_S - FULL_AGE_S)
        fade *= min(1.0, max(0.0, (now - layer.born) / FADE_IN_S + 0.2))

        eyes = None
        if age > 1e-6 or not np.array_equal(grey, layer.grey):
            now_soft = soft(grey)
            flow, err = follow(grey, now_soft, layer.grey)
            if float(err.mean()) > SCENE_CUT:
                return face
            w = _trust(err) * fade
            eye_err = eye_mean(err[EYES.part])
            if eye_err > 0.5 * ERR_FLOOR:
                eyes = self._eyes.fit(tid, key, now, grey, now_soft, layer.grey_f, layer.t, eye_err,
                                      DETAIL_INTERP, cv2.BORDER_CONSTANT)
            detail = move(layer.detail, flow, SIZE / FLOW_RES, DETAIL_INTERP, cv2.BORDER_CONSTANT)
            w = cv2.resize(w * strength, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        else:
            detail, w = layer.detail, np.full((SIZE, SIZE), fade * strength, np.float32)
        w = w.astype(np.float32, copy=False)
        if eyes is None:
            return cv2.add(face, cv2.multiply(detail, cv2.merge((w, w, w))), dtype=cv2.CV_8U)
        # The newest layer shows another moment of a blink: earlier eyes instead.
        region = eye_region(SIZE)
        mine = (region.mask * eyes.share).astype(np.float32)
        w[region.part] *= 1.0 - mine
        add = cv2.multiply(detail, cv2.merge((w, w, w)))
        grow = min(1.0, max(0.0, (now - layer.born) / FADE_IN_S + 0.2))
        e = cv2.resize(_trust(eyes.err), mine.shape[::-1], interpolation=cv2.INTER_LINEAR)
        e = (e * mine * (grow * strength * eyes.fade)).astype(np.float32)
        add[region.part] += cv2.multiply(eyes.moved, cv2.merge((e, e, e)))
        return cv2.add(face, add, dtype=cv2.CV_8U)

    def rate(self, now: Optional[float] = None) -> float:
        """Enhancer updates per second (0 when idle for a while)."""
        now = time.perf_counter() if now is None else now
        with self._cond:
            done = [d for d in self._done if now - d <= 30.0]   # slow CPU runs: wide window
        if len(done) < 2:
            return 0.0
        interval = (done[-1] - done[0]) / (len(done) - 1)
        if now - done[-1] > max(2.0, 3.0 * interval):
            return 0.0
        return 1.0 / max(interval, 1e-3)

    def govern(self, fps: float, camera_fps: float, now: float) -> None:
        """Give the frame loop priority: when the video falls behind the
        camera, lower the worker's duty cycle; raise it again when there is
        room."""
        if camera_fps < 12 or fps <= 0 or now - self._gov_t < GOVERN_EVERY_S:
            return
        self._gov_t = now
        if fps < 0.85 * camera_fps and self.duty > MIN_DUTY:
            self.duty = max(MIN_DUTY, self.duty * 0.7)
            log.info("Enhancer duty lowered to %.2f (%.1f of %.1f fps)", self.duty, fps, camera_fps)
        elif fps >= 0.93 * camera_fps and self.duty < self.max_duty:
            self.duty = min(self.max_duty, self.duty * 1.25)

    def reset(self) -> None:
        """Forget all layers (new reference face, tracking reset). A resting
        worker wakes up so the new face gets its detail without delay."""
        with self._cond:
            self._layers.clear()
            self._eyes.clear()
            self._seen.clear()
            self._wake = True
            self._cond.notify_all()

    def close(self, wait: bool = False) -> None:
        """Stop the worker and drop the network, which frees its GPU memory
        once a run in progress has finished. ``wait``: block until it has
        (needed before the process exits; a CPU run can take seconds)."""
        with self._cond:
            self._closed = True
            self._job = None
            self._layers.clear()
            self._eyes.clear()
            self._cond.notify_all()
        self._run = None
        thread = self._thread
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10.0)

    # ----------------------------------------------------------- worker side
    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and self._job is None:
                    self._cond.wait(0.5)
                if self._closed:
                    return
                job, self._job = self._job, None
                self._busy = True
            t0 = time.perf_counter()
            try:
                self._process(job)
            except Exception as exc:
                log.exception("Face enhancer failed")
                with self._cond:
                    self.error = str(exc) or repr(exc)
                    self._busy = False
                return
            took = time.perf_counter() - t0
            with self._cond:
                self._busy = False
                # duty cycle: rest so the worker uses at most ``duty`` of the time
                rest = took * (1.0 / max(self.duty, MIN_DUTY) - 1.0)
                if rest > 0.002 and not self._closed:
                    self._busy = True          # resting counts as busy
                    self._wake = False
                    end = time.perf_counter() + min(rest, MAX_REST_S)
                    while not (self._closed or self._wake) and time.perf_counter() < end:
                        self._cond.wait(end - time.perf_counter())
                    self._busy = False

    def _process(self, job: EnhanceJob) -> None:
        run = self._run
        if run is None:
            return
        t0 = time.perf_counter()
        merged, back = job.make_input()
        restored = run(merged)
        diff = cv2.subtract(restored, merged, dtype=cv2.CV_32F)
        detail = cv2.warpAffine(diff, back, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        took = (time.perf_counter() - t0) * 1000.0
        with self._cond:
            if self._closed:
                return
            prev = self._layers.get(job.tid)
            born = prev.born if (prev is not None and prev.key == job.key
                                 and job.t - prev.t <= MAX_AGE_S) else job.t
            layer = _Layer(detail, job.grey, soft(job.grey), job.key, job.t, born)
            self._layers[job.tid] = layer
            self._eyes.remember(job.tid, detail, layer.grey, layer.grey_f, layer.key, layer.t)
            self._done.append(time.perf_counter())
            self.runs += 1
            self.run_ms = took if self.run_ms <= 0 else 0.8 * self.run_ms + 0.2 * took
