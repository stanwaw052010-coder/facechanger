"""Remembers whose face is being swapped.

The tracker follows a face by its place in the picture. That is enough until
somebody covers the user completely: then the only face at that place belongs
to the other person, and the swap would leave together with them.

``FaceMemory`` learns the face that is being swapped while there is no doubt
about it, and compares faces again after every moment that could have mixed two
people up: somebody came into view or left, two faces touched, the followed
face jumped or was out of view. If the remembered face turns out to be another one in the picture,
the swap goes back to it.

The network runs on the CPU in its own thread and only when there is a question
to answer, so the video never waits for it. What is remembered are a few
512-number descriptions in memory: they are never written to disk, and
``reset()`` (camera stopped) forgets them.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .detector import Face
from .networks import ArcFace
from .tracking import _iou

log = logging.getLogger(__name__)

MAX_SAMPLES = 6         # descriptions of the user's face (different poses, light)
LEARN_AFTER_S = 0.4     # the face must have been followed without doubt this long
LEARN_EVERY_S = 1.5
CHECK_EVERY_S = 0.15    # while in doubt
RECHECK_S = 1.0         # while two faces keep touching, or nobody can be recognised
PATROL_S = 5.0          # with several people in view, look again this often anyway
MAX_FACES = 4           # faces compared in one check
MIN_SIZE = 40           # pixels: smaller faces say nothing reliable
# Cosine similarity: photos of one person mostly give 0.4 and more, different
# people stay around 0.1.
SAME = 0.35             # the followed face is the remembered one
BACK = 0.30             # another face is the remembered one ...
MARGIN = 0.12           # ... if it also fits this much better than the followed one
VOTES = 2               # checks in a row that must agree before the swap moves
GAP_S = 0.5             # out of view this long: it may be somebody else now
FORGET_S = 20.0         # alone in view this long: somebody else took the seat


@dataclass
class _Watched:
    """A face sent to the network, followed until the answer arrives."""
    box: np.ndarray
    face: Optional[Face]        # the same face in the current frame


class FaceMemory:
    def __init__(self, load: Callable[[], ArcFace], threaded: bool = True):
        self._load = load
        self.threaded = threaded        # False: tests get every answer at once
        self._net: Optional[ArcFace] = None
        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self.failed = False
        self._gen = 0
        self._job: Optional[tuple] = None       # (gen, crops)
        self._busy = False
        self._answer: Optional[tuple] = None    # (gen, descriptions)
        self.checks = 0
        self.returns = 0                        # times the swap was brought back
        self._forget()

    # ------------------------------------------------------------ frame side
    def _forget(self) -> None:
        self._samples: list[np.ndarray] = []
        self._watched: list[_Watched] = []
        self._learning = False
        self._last: Optional[np.ndarray] = None     # box of the followed face
        self._count = 0
        self._seen_at = -1e9
        self._doubt = False
        self._steady_since: Optional[float] = None
        self._sent = -1e9
        self._sure_at = -1e9
        self._votes = 0
        self._unknown = 0                           # checks in a row without the user
        self._stranger_since: Optional[float] = None

    @property
    def knows_user(self) -> bool:
        return bool(self._samples)

    @property
    def in_doubt(self) -> bool:
        return self._doubt

    def reset(self) -> None:
        with self._cond:
            self._gen += 1
            self._job = self._answer = None
            self._forget()

    def close(self, wait: bool = False) -> None:
        with self._cond:
            self._closed = True
            self._job = self._answer = None
            self._forget()
            self._cond.notify_all()
        thread = self._thread
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10.0)

    def choose(self, frame: np.ndarray, faces: list[Face], main: Face, t: float) -> Face:
        """``main``: the face that continues the previous frame. Returns the face
        to swap: ``main``, or the remembered one if ``main`` is somebody else."""
        with self._cond:
            if self._closed or self.failed:
                return main
            self._follow(faces)
            if self._answer is not None:
                gen, found = self._answer
                self._answer = None
                if gen == self._gen:
                    if self._learning:
                        self._learn(found, main)
                    else:
                        main = self._judge(found, main, t)
            touching = any(_iou(main.bbox, f.bbox) > 0.02 for f in faces if f is not main)
            self._notice(faces, main, touching, t)
            crops = self._next_job(frame, faces, main, touching, t)
            if crops:
                self._sent = t
                self.checks += 1
                self._submit(crops)
            self._last, self._count, self._seen_at = main.bbox.copy(), len(faces), t
            return main

    def _follow(self, faces: list[Face]) -> None:
        """Find the watched faces in this frame (best overlap first)."""
        pairs = sorted(((_iou(w.box, f.bbox), i, j) for i, w in enumerate(self._watched)
                        for j, f in enumerate(faces)), reverse=True)
        for w in self._watched:
            w.face = None
        used = set()
        for iou, i, j in pairs:
            w = self._watched[i]
            if iou <= 0.25 or w.face is not None or j in used:
                continue
            w.face, w.box = faces[j], faces[j].bbox.copy()
            used.add(j)

    def _notice(self, faces, main: Face, touching: bool, t: float) -> None:
        """Was there a moment that could have mixed two people up?"""
        jumped = self._last is not None and _iou(self._last, main.bbox) < 0.1
        came_or_left = self._count > 0 and len(faces) != self._count
        gap = self._count > 0 and t - self._seen_at > GAP_S
        since = t - self._sure_at
        if came_or_left or jumped or gap:
            self._unknown = 0               # something changed: look closely again
            self._doubt = True
        elif (touching and since > RECHECK_S) or (len(faces) > 1 and since > PATROL_S):
            self._doubt = True
        if touching or jumped or gap or self._steady_since is None:
            self._steady_since = t

    def _next_job(self, frame, faces, main: Face, touching: bool, t: float) -> list:
        if self._busy or self._job is not None or self._answer is not None:
            return []
        if self._samples and self._doubt:
            if t - self._sent < (CHECK_EVERY_S if self._unknown < 5 else RECHECK_S):
                return []
            rest = sorted((f for f in faces if f is not main and f.size >= MIN_SIZE),
                          key=lambda f: -f.area)
            asked, self._learning = [main] + rest[:MAX_FACES - 1], False
        else:
            # Nothing is remembered yet, or another sample of a face that has
            # been followed without a doubt.
            if touching or main.size < MIN_SIZE or len(self._samples) >= MAX_SAMPLES \
                    or t - self._steady_since < LEARN_AFTER_S \
                    or (self._samples and t - self._sent < LEARN_EVERY_S):
                return []
            asked, self._learning = [main], True
        self._watched = [_Watched(f.bbox.copy(), f) for f in asked]
        return [ArcFace.align(frame, f.kps) for f in asked]

    def _learn(self, found: list, main: Face) -> None:
        # Only if this is still the followed face and nothing happened meanwhile.
        if self._watched[0].face is main and not (self._samples and self._doubt):
            self._samples.append(found[0])
            self._doubt = False

    def _judge(self, found: list, main: Face, t: float) -> Face:
        if not self._samples:
            return main
        known = np.array(self._samples)
        score = {id(w.face): float((known @ e).max())
                 for w, e in zip(self._watched, found) if w.face is not None}
        if id(main) not in score:
            return main                     # the picture changed: ask again
        best = max((w.face for w in self._watched if w.face is not None),
                   key=lambda f: score[id(f)])
        mine, top = score[id(main)], score[id(best)]
        if best is main and mine >= SAME:
            self._doubt, self._votes, self._unknown = False, 0, 0
            self._stranger_since, self._sure_at = None, t
            return main
        if best is not main and top >= BACK and top - mine >= MARGIN:
            self._stranger_since, self._unknown = None, 0
            self._votes += 1
            if self._votes >= VOTES:
                self._votes = 0
                self.returns += 1
                log.info("Swap returned to the remembered face (%.2f against %.2f)", top, mine)
                self._last = best.bbox.copy()       # moved on purpose: not a jump
                return best
            return main
        # The remembered face is not in view, or cannot be recognised right now.
        self._votes = 0
        self._unknown += 1
        if len(self._watched) > 1 or self._count > 1:
            self._stranger_since = None
        elif self._stranger_since is None:
            self._stranger_since = t
        elif t - self._stranger_since > FORGET_S:
            log.info("Somebody else is in front of the camera: learning the new face")
            self._samples, self._doubt = [], False
            self._stranger_since, self._unknown, self._steady_since = None, 0, t
        return main

    # ----------------------------------------------------------- worker side
    def _submit(self, crops: list) -> None:
        if not self.threaded:
            self._answer = (self._gen, self._describe(crops))
            return
        self._job = (self._gen, crops)
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="face-memory", daemon=True)
            self._thread.start()
        self._cond.notify_all()

    def _describe(self, crops: list) -> list:
        if self._net is None:
            self._net = self._load()
        return [self._net.embed_aligned(c) for c in crops]

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._job is None and not self._closed:
                    self._cond.wait()
                if self._closed:
                    self._net = None
                    return
                (gen, crops), self._job = self._job, None
                self._busy = True
            try:
                found = self._describe(crops)
            except Exception:
                # Without it the swap follows the place in the picture, as before.
                log.exception("Face memory stopped")
                with self._cond:
                    self.failed, self._busy = True, False
                self._net = None
                return
            with self._cond:
                self._busy = False
                if gen == self._gen and not self._closed:
                    self._answer = (gen, found)
