"""Video recording and snapshot helpers.

Recording runs on its own thread so disk I/O never stalls the live pipeline.
Frames are written at a constant frame rate that follows the wall clock
(frames are repeated or skipped as needed) so the saved video plays back at
real speed even if processing speed varies.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

DISCLOSURE_TEXT = "AI-generated face"


def draw_disclosure(img: np.ndarray) -> np.ndarray:
    """Small, unobtrusive synthetic-media label in the bottom-right corner."""
    h, w = img.shape[:2]
    scale = max(0.4, min(w, h) / 1100.0)
    thick = 1 if scale < 0.8 else 2
    (tw, th), base = cv2.getTextSize(DISCLOSURE_TEXT, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = int(8 * scale) + 4
    x1, y1 = w - tw - 2 * pad - 10, h - th - base - 2 * pad - 10
    x2, y2 = w - 10, h - 10
    roi = img[y1:y2, x1:x2]
    if roi.size:
        img[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.45, np.zeros_like(roi), 0.55, 0)
    cv2.putText(img, DISCLOSURE_TEXT, (x1 + pad, y2 - pad - base // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (235, 235, 240), thick, cv2.LINE_AA)
    return img


def timestamped(directory: Path, prefix: str, ext: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = directory / f"{prefix}_{stamp}{ext}"
    n = 1
    while path.exists():
        path = directory / f"{prefix}_{stamp}_{n}{ext}"
        n += 1
    return path


def save_image(path: Path, img: np.ndarray) -> Path:
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError("Could not encode image")
    buf.tofile(str(path))  # unicode-safe on Windows
    return path


def _ascii_safe_dir(directory: Path) -> Path | None:
    """OpenCV's VideoWriter cannot open non-ASCII paths on Windows (e.g. a user
    folder named "Łukasz"). Returns an equivalent ASCII directory, or None if
    the path is already safe."""
    s = str(directory)
    if s.isascii() or not sys.platform.startswith("win"):
        return None
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(s, buf, 1024) and buf.value.isascii():
            return Path(buf.value)
    except Exception:
        pass
    for cand in (os.environ.get("PUBLIC", ""), os.environ.get("ProgramData", ""),
                 tempfile.gettempdir()):
        if cand and cand.isascii() and os.access(cand, os.W_OK):
            d = Path(cand) / "VisageLive-recording"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return None


MIN_FREE_BYTES = 100 * 1024 * 1024    # stop recording before the disk is full


class VideoRecorder:
    def __init__(self, path: Path, size: tuple[int, int], fps: float = 30.0):
        self.path = Path(path)
        self._final_dir = self.path.parent
        safe = _ascii_safe_dir(self.path.parent)
        if safe is not None:
            self.path = safe / self.path.name
        self.size = size
        self.fps = fps
        self._q: "queue.Queue[Optional[tuple[np.ndarray, float]]]" = queue.Queue(maxsize=12)
        self._thread: Optional[threading.Thread] = None
        self.frames_written = 0
        self.dropped = 0
        self.error: Optional[str] = None
        self.started_at = 0.0
        self._writer: Optional[cv2.VideoWriter] = None

    def _open_writer(self) -> cv2.VideoWriter:
        for fourcc, ext in (("mp4v", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")):
            path = self.path.with_suffix(ext)
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), self.fps, self.size)
            if w.isOpened():
                self.path = path
                return w
            w.release()
        raise IOError("No usable video codec found (mp4v/XVID/MJPG)")

    def _disk_low(self) -> bool:
        try:
            return shutil.disk_usage(self.path.parent).free < MIN_FREE_BYTES
        except OSError:
            return False

    def start(self) -> None:
        if self._disk_low():
            raise IOError("the disk is almost full")
        self._writer = self._open_writer()
        self.started_at = time.perf_counter()
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def push(self, frame: np.ndarray, t: float) -> None:
        if self.error:
            return
        try:
            self._q.put_nowait((frame, t))
        except queue.Full:
            self.dropped += 1

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started_at if self.started_at else 0.0

    def stop(self) -> Path:
        # The encoder thread may be gone (disk full, codec failure) with the
        # queue still full: a plain put() would then block the UI for ever.
        while self._thread is not None and self._thread.is_alive():
            try:
                self._q.put(None, timeout=0.2)
                break
            except queue.Full:
                continue
        if self._thread is not None:
            self._thread.join(timeout=10)
        final = self._final_dir / self.path.name
        if self.path.parent != self._final_dir and self.path.is_file():
            try:  # written to an ASCII-safe location - move it where the user wants it
                shutil.move(str(self.path), str(final))
                self.path = final
            except Exception as exc:
                log.warning("Could not move recording to %s: %s", final, exc)
        return self.path

    def _run(self) -> None:
        written = 0
        t0 = self.started_at
        next_check = 0.0
        prev: Optional[np.ndarray] = None
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                frame, t = item
                if (frame.shape[1], frame.shape[0]) != self.size:
                    frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
                # OpenCV does not report a full disk: the file would just be
                # unreadable. Stop while there is room to finish it properly.
                if t >= next_check:
                    next_check = t + 1.0
                    if self._disk_low():
                        raise IOError("the disk is almost full. What was recorded so far is saved")
                due = int((t - t0) * self.fps) + 1
                longest = max(1, int(self.fps))
                if due - written > longest:
                    # The camera was away: hold the last picture for a second
                    # and cut the rest, instead of stretching the next frames.
                    t0 += (due - written - longest) / self.fps
                    due = written + longest
                repeats = max(due - written, 0)
                if written == 0:
                    repeats = max(repeats, 1)
                for k in range(repeats):
                    # a long pause belongs to the picture before it
                    held = prev if prev is not None and repeats > 3 and k < repeats - 1 else frame
                    self._writer.write(held)
                    written += 1
                prev = frame
        except Exception as exc:  # pragma: no cover - disk / codec failures
            self.error = str(exc)
            log.exception("Recording failed")
        finally:
            self.frames_written = written
            if self._writer is not None:
                self._writer.release()
