"""Low-latency threaded webcam capture with automatic reconnection.

The capture thread reads frames as fast as the camera delivers them and keeps
only the newest one ("latest frame wins"), so the processing thread never
works on a stale, buffered frame. If the camera disappears (USB unplugged,
grabbed by another app, driver hiccup) the stream reports ``reconnecting``
and keeps trying to reopen it with back-off until it is back.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"


@dataclass
class CameraInfo:
    index: int
    name: str

    @property
    def label(self) -> str:
        return f"{self.name}" if self.name else f"Camera {self.index}"


@dataclass
class CapturedFrame:
    frame: np.ndarray
    t: float          # time.perf_counter() when the frame arrived
    seq: int


MJPG = cv2.VideoWriter_fourcc(*"MJPG")


def fourcc_name(value: float) -> str:
    """'MJPG', 'YUY2', 'NV12'... from a CAP_PROP_FOURCC value ('' if unknown)."""
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return ""
    if n <= 0:
        return ""
    text = "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
    return text if text.isalnum() else ""


def _configure(cap: cv2.VideoCapture, api: int, width: int, height: int, fps: int) -> None:
    """Request size, frame rate and a compressed (MJPG) stream.

    The order of the calls matters, and differs per backend:

    * DirectShow (OpenCV cap_dshow.cpp) applies a new size by picking the first
      format that supports it from a fixed list in which uncompressed YUY2 comes
      before MJPG, and it forgets an earlier FOURCC request when the size
      changes. USB 2 can only carry 5-10 uncompressed 720p frames a second, so
      the frame rate goes first (every later format switch keeps it), then the
      size, and MJPG last, which switches that size to the compressed format.
    * Media Foundation picks the native format closest in size, then in frame
      rate, so MJPG 30 fps wins over YUY2 10 fps by itself. Its FOURCC property
      sets the converted output format, not the camera's, so it is left alone.
    """
    if IS_WIN and api == cv2.CAP_DSHOW:
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FOURCC, MJPG)
    elif IS_WIN and api == cv2.CAP_MSMF:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
    else:
        cap.set(cv2.CAP_PROP_FOURCC, MJPG)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _backends() -> list[int]:
    if IS_WIN:
        # DirectShow opens fast and honours MJPG + resolution requests;
        # Media Foundation is the fallback for cameras without DShow drivers.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    if IS_MAC:
        return [cv2.CAP_AVFOUNDATION]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


def _windows_camera_names() -> list[str]:
    """DirectShow device names, in the same order as CAP_DSHOW indices."""
    try:
        import comtypes
        from pygrabber.dshow_graph import FilterGraph
    except Exception as exc:
        log.info("pygrabber unavailable for camera names: %s", exc)
        return []
    initialised = False
    try:
        try:  # COM must be initialised on every thread that uses it
            comtypes.CoInitialize()
            initialised = True
        except OSError:
            pass
        graph = FilterGraph()
        names = list(graph.get_input_devices())
        del graph
        return names
    except Exception as exc:
        log.info("Could not read camera names: %s", exc)
        return []
    finally:
        if initialised:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


def _linux_cameras() -> list[CameraInfo]:
    cams = []
    base = Path("/sys/class/video4linux")
    if not base.is_dir():
        return cams
    for dev in sorted(base.glob("video*"), key=lambda p: int(p.name[5:] or 0)):
        try:
            idx_file = dev / "index"
            if idx_file.is_file() and idx_file.read_text().strip() != "0":
                continue  # metadata node of a camera that has another node
            name = (dev / "name").read_text().strip()
            cams.append(CameraInfo(int(dev.name[5:]), name))
        except Exception:
            continue
    return cams


def _probe(index: int) -> bool:
    for api in _backends()[:1]:
        cap = cv2.VideoCapture(index, api)
        ok = cap.isOpened()
        cap.release()
        if ok:
            return True
    return False


def list_cameras(max_probe: int = 6, skip: Optional[set[int]] = None) -> list[CameraInfo]:
    """Enumerate cameras. ``skip`` = indices known to be open right now."""
    skip = skip or set()
    if IS_WIN:
        names = _windows_camera_names()
        if names:
            return [CameraInfo(i, n) for i, n in enumerate(names)]
    elif not IS_MAC:
        cams = _linux_cameras()
        if cams:
            return cams
    found = []
    misses = 0
    for i in range(max_probe):
        if i in skip or _probe(i):
            found.append(CameraInfo(i, f"Camera {i}"))
            misses = 0
        else:
            misses += 1
            if misses >= 2:
                break
    return found


class CameraStream:
    STALL_SECONDS = 3.0

    def __init__(self, index: int, width: int = 1280, height: int = 720, fps: int = 30,
                 mirror: bool = True,
                 on_status: Optional[Callable[[str, str], None]] = None,
                 on_notice: Optional[Callable[[str], None]] = None):
        self.index = index
        self.req_width, self.req_height, self.req_fps = width, height, fps
        self.mirror = mirror
        self._on_status = on_status
        self._on_notice = on_notice
        self._cond = threading.Condition()
        self._latest: Optional[CapturedFrame] = None
        self._seq = 0
        self._running = False
        self._gen = 0
        self._thread: Optional[threading.Thread] = None
        self._watchdog: Optional[threading.Thread] = None
        self.status = "stopped"
        self.status_message = ""
        self.actual_size: tuple[int, int] = (0, 0)
        self.backend_name = ""
        self.format_name = ""        # camera's stream format, e.g. MJPG / YUY2 ('' = unknown)
        self.live_since = 0.0        # perf_counter() when the current connection went live
        self._api = -1
        self._last_frame_t = 0.0
        self._fps_times: list[float] = []
        self._settings_request = False
        self._settings_poll_t = 0.0
        self.low_light = False          # cap the exposure at 1/30 s (see set_low_light)
        self._exposure_request = False
        self._exposure_changed = False  # we switched the camera to manual exposure
        self.exposure_capped = False    # the camera accepted the short exposure
        self.settings_open = False   # the driver's settings window is showing

    # ---------------------------------------------------------------- public
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._spawn()
        self._watchdog = threading.Thread(target=self._watch, name="camera-watchdog", daemon=True)
        self._watchdog.start()

    def stop(self) -> None:
        self._running = False
        self._gen += 1
        with self._cond:
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._set_status("stopped", "")

    def wait_for_frame(self, last_seq: int, timeout: float = 0.5) -> Optional[CapturedFrame]:
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._running and (self._latest is None or self._latest.seq == last_seq):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            return self._latest if self._running else None

    @property
    def can_open_settings(self) -> bool:
        """The driver's own settings window (exposure, low-light compensation...)
        is available through DirectShow on Windows."""
        return IS_WIN and self._api == cv2.CAP_DSHOW and self.status == "live"

    def set_low_light(self, on: bool) -> None:
        """Low-light mode: ask the camera for a fixed 1/30 s exposure so a dim
        room no longer drops it to 15 FPS (the picture is brightened in
        software instead). Off restores automatic exposure. Applied on the
        capture thread, now if live and on every (re)connect."""
        self.low_light = bool(on)
        if self.status == "live" and (on or self._exposure_changed):
            self._exposure_request = True

    def open_settings(self) -> bool:
        """Ask the capture thread to open the camera driver's settings window."""
        if not self.can_open_settings:
            return False
        self._settings_request = True
        return True

    @property
    def fps_samples(self) -> int:
        return len(self._fps_times)

    @property
    def measured_fps(self) -> float:
        ts = self._fps_times
        if len(ts) < 2:
            return 0.0
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0

    # --------------------------------------------------------------- private
    def _set_status(self, status: str, message: str) -> None:
        if status == self.status and message == self.status_message:
            return
        self.status, self.status_message = status, message
        log.info("Camera %s: %s %s", self.index, status, message)
        if self._on_status:
            try:
                self._on_status(status, message)
            except Exception:
                log.exception("camera status callback failed")

    def _spawn(self) -> None:
        self._gen += 1
        gen = self._gen
        self._thread = threading.Thread(target=self._run, args=(gen,), name=f"camera-{gen}",
                                        daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        """Restart capture if the driver stops delivering frames without an
        error (some drivers block forever on unplug)."""
        while self._running:
            time.sleep(0.5)
            if self.status == "live" and self._last_frame_t and not self.settings_open and \
                    time.perf_counter() - self._last_frame_t > self.STALL_SECONDS:
                self._set_status("reconnecting", "Camera stopped responding - reconnecting...")
                self._last_frame_t = 0.0
                self._spawn()  # old thread exits when its read() returns

    def _open(self) -> Optional[cv2.VideoCapture]:
        for api in _backends():
            cap = cv2.VideoCapture(self.index, api)
            if not cap.isOpened():
                cap.release()
                continue
            _configure(cap, api, self.req_width, self.req_height, self.req_fps)
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    self.actual_size = (frame.shape[1], frame.shape[0])
                    try:
                        self.backend_name = cap.getBackendName()
                    except Exception:
                        self.backend_name = str(api)
                    # Media Foundation reports its converted output format here.
                    self.format_name = "" if (IS_WIN and api == cv2.CAP_MSMF) else \
                        fourcc_name(cap.get(cv2.CAP_PROP_FOURCC))
                    self._api = api
                    log.info("Camera %s opened via %s: %dx%d %s (requested %dx%d @ %d fps)",
                             self.index, self.backend_name, *self.actual_size,
                             self.format_name or "format unknown", self.req_width,
                             self.req_height, self.req_fps)
                    return cap
                time.sleep(0.05)
            cap.release()
        return None

    def _describe(self) -> str:
        w, h = self.actual_size
        fmt = f" {self.format_name}" if self.format_name else ""
        return f"{w}x{h}{fmt} via {self.backend_name}"

    def _serve_settings(self, cap: cv2.VideoCapture) -> None:
        """Runs on the capture thread, which owns the VideoCapture."""
        if self._settings_request:
            self._settings_request = False
            try:
                ok = bool(cap.set(cv2.CAP_PROP_SETTINGS, 1))
            except Exception:
                ok = False
            if not ok:
                log.info("Camera %s: the driver did not open a settings window", self.index)
                self._notify("settings_failed")
        if self._api == cv2.CAP_DSHOW:
            try:
                self.settings_open = cap.get(cv2.CAP_PROP_SETTINGS) > 0
            except Exception:
                self.settings_open = False

    def _v4l2(self) -> bool:
        return (not IS_WIN) and self._api == getattr(cv2, "CAP_V4L2", -2)

    def _apply_exposure(self, cap: cv2.VideoCapture) -> None:
        """Runs on the capture thread. Property values differ per backend:
        DirectShow / Media Foundation take log2 seconds (-5 = 1/32 s) and 0/1
        for manual/auto; V4L2 takes 100 µs units and 1 (manual) / 3 (auto)."""
        self._exposure_request = False
        v4l2 = self._v4l2()
        ok = False
        try:
            if self.low_light:
                if v4l2:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                    ok = bool(cap.set(cv2.CAP_PROP_EXPOSURE, 300))      # 30 ms
                    got = cap.get(cv2.CAP_PROP_EXPOSURE)
                    ok = ok and (got <= 0 or got <= 334)
                else:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
                    ok = bool(cap.set(cv2.CAP_PROP_EXPOSURE, -5))       # 1/32 s
                    got = cap.get(cv2.CAP_PROP_EXPOSURE)
                    # -1 means "can't read it back": trust the set() result
                    ok = ok and (got == -1 or got <= -5)
                self._exposure_changed = True
            elif self._exposure_changed:
                ok = bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if v4l2 else 1))
                self._exposure_changed = False
            else:
                return
        except Exception as exc:
            log.info("Camera %s: exposure change failed: %s", self.index, exc)
            ok = False
        self.exposure_capped = self.low_light and ok
        log.info("Camera %s: low light %s -> %s", self.index, "on" if self.low_light else "off",
                 "ok" if ok else "not supported")
        # measure the frame rate again under the new exposure
        self.live_since = time.perf_counter()
        self._fps_times = []
        if self.low_light:
            self._notify("exposure_ok" if ok else "exposure_failed")

    def _release(self, cap: cv2.VideoCapture, restore: bool = True) -> None:
        """Release the device. OpenCV's DirectShow settings window keeps a pointer
        to the device: releasing it while that window is open can crash when
        the window closes, so wait for the user to close it first."""
        if self._api == cv2.CAP_DSHOW:
            try:
                while cap.get(cv2.CAP_PROP_SETTINGS) > 0:
                    self.settings_open = True
                    time.sleep(0.1)
            except Exception:
                pass
        self.settings_open = False
        if restore and self._exposure_changed:
            # The exposure mode is stored in the camera, not in this app: left
            # on manual, the picture stays dark in every other program.
            try:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if self._v4l2() else 1)
                self._exposure_changed = False
            except Exception as exc:
                log.info("Camera %s: exposure not restored: %s", self.index, exc)
        cap.release()

    def _notify(self, kind: str) -> None:
        if self._on_notice:
            try:
                self._on_notice(kind)
            except Exception:
                log.exception("camera notice callback failed")

    def _run(self, gen: int) -> None:
        cap = None
        backoff = 0.5
        first = True
        fails = 0
        try:
            while self._running and gen == self._gen:
                if cap is None:
                    self._set_status("connecting" if first else "reconnecting",
                                     "Opening camera..." if first else
                                     "Camera disconnected - reconnecting...")
                    cap = self._open()
                    if cap is None:
                        if first:
                            self._set_status("reconnecting",
                                             "Camera unavailable - is it in use by another app? Retrying...")
                        first = False
                        end = time.perf_counter() + backoff
                        while self._running and gen == self._gen and time.perf_counter() < end:
                            time.sleep(0.05)
                        backoff = min(backoff * 1.5, 3.0)
                        continue
                    first = False
                    backoff = 0.5
                    fails = 0
                    self._last_frame_t = time.perf_counter()
                    self.live_since = self._last_frame_t
                    self._fps_times = []
                    self._set_status("live", self._describe())
                    if self.low_light:
                        self._exposure_request = True
                ok, frame = cap.read()
                if gen != self._gen:
                    break
                if not ok or frame is None or frame.size == 0:
                    fails += 1
                    if fails >= 8:
                        self._release(cap)
                        cap = None
                        self.actual_size = (0, 0)
                    else:
                        time.sleep(0.02)
                    continue
                fails = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                self._last_frame_t = now
                self._fps_times.append(now)
                if len(self._fps_times) > 30:
                    del self._fps_times[0]
                if self.status != "live":
                    self.actual_size = (frame.shape[1], frame.shape[0])
                    self.live_since = now
                    self._set_status("live", self._describe())
                if self._exposure_request:
                    self._apply_exposure(cap)
                if self._settings_request or (self._api == cv2.CAP_DSHOW and
                                              now - self._settings_poll_t > 0.3):
                    self._settings_poll_t = now
                    self._serve_settings(cap)
                with self._cond:
                    self._seq += 1
                    self._latest = CapturedFrame(frame, now, self._seq)
                    self._cond.notify_all()
        except Exception as exc:  # pragma: no cover - driver dependent
            log.exception("Capture thread crashed")
            self._set_status("reconnecting", f"Camera error: {exc}")
            if self._running and gen == self._gen:
                time.sleep(1.0)
                self._spawn()
        finally:
            if cap is not None:
                # a stalled thread that was replaced must not touch the new one's exposure
                self._release(cap, restore=not self._running or gen == self._gen)
