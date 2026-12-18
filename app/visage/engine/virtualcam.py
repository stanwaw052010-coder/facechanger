"""Virtual camera output.

Sends the processed video to a system-wide virtual webcam so streaming and
video-call apps (OBS, Discord, Zoom, Teams, Telegram, browsers...) can pick it
like any other camera.

Backends (through ``pyvirtualcam``):

* Windows - "OBS Virtual Camera", installed with OBS Studio (free). OBS does
  not need to be running. Unity Capture is used if OBS is missing.
* macOS   - OBS Virtual Camera (OBS 30+).
* Linux   - a v4l2loopback device.

Frames are handed over from the processing thread through a one-slot
"latest frame" buffer; a dedicated thread does the colour conversion and the
copy into shared memory, so a slow consumer can never stall the live
pipeline. When no fresh frames arrive (camera stopped or reconnecting) the
thread keeps the device alive with a status card instead of a frozen image.
"""

from __future__ import annotations

import importlib
import logging
import sys
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

OBS_DOWNLOAD_URL = "https://obsproject.com/download"
OBS_CLSID = r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
DEVICE_HINT = "OBS Virtual Camera"

# Names under which virtual cameras show up as *input* devices. Capturing one
# of them while we write to it would feed our own output back into itself.
_VIRTUAL_INPUT_MARKERS = ("obs virtual camera", "obs-camera", "unity video capture",
                          "dummy video device", "visage live")


def is_virtual_camera_name(name: str) -> bool:
    n = (name or "").lower()
    return any(m in n for m in _VIRTUAL_INPUT_MARKERS)


def obs_virtualcam_installed() -> Optional[bool]:
    """Whether the OBS virtual camera filter is registered (Windows only;
    ``None`` on other systems, where the check does not apply)."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, OBS_CLSID))
        return True
    except OSError:
        return False


def library_available() -> tuple[bool, str]:
    try:
        importlib.import_module("pyvirtualcam")
    except Exception as exc:  # ImportError or a broken native module
        return False, f"pyvirtualcam is not installed ({exc}). Run install.bat again."
    return True, ""


def friendly_error(raw: str) -> tuple[str, bool]:
    """Translate backend errors into advice. Returns (message, needs_obs)."""
    m = raw.lower()
    if "did you install obs" in m or "obs virtual camera device not found" in m \
            or ("obs" in m and "not installed" in m):
        return ("No virtual camera driver found. Install OBS Studio (free) - it adds the "
                "“OBS Virtual Camera” device. OBS does not need to be running.", True)
    if "could not be started" in m or "already in use" in m or "in use" in m:
        return ("The OBS Virtual Camera is busy. If “Start Virtual Camera” is on in OBS, "
                "stop it there - Visage Live will connect automatically.", False)
    if "v4l2" in m or "loopback" in m:
        return ("No v4l2loopback device. Create one with: sudo modprobe v4l2loopback "
                "devices=1 exclusive_caps=1 card_label=\"Visage Live\"", False)
    first = raw.strip().splitlines()[0] if raw.strip() else "unknown error"
    return f"Virtual camera could not start: {first}", False


def render_card(size: tuple[int, int], title: str, line: str = "") -> np.ndarray:
    """Dark status card in the app's style (no GUI toolkit needed)."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.42
    r = np.sqrt(((xx - cx) / (w * 0.55)) ** 2 + ((yy - cy) / (h * 0.55)) ** 2)
    glow = np.clip(1.0 - r, 0.0, 1.0) ** 2
    base = np.array([23, 19, 18], np.float32)            # charcoal (BGR)
    tint = np.array([120, 60, 70], np.float32)           # violet glow
    img = (base + glow[..., None] * tint * 0.55).astype(np.uint8)

    s = max(0.5, min(w, h) / 720.0)
    ring_r = int(46 * s)
    center = (int(cx), int(cy - 40 * s))
    cv2.circle(img, center, ring_r, (255, 124, 109), max(2, int(3 * s)), cv2.LINE_AA)
    cv2.circle(img, center, int(ring_r * 0.42), (250, 120, 160), -1, cv2.LINE_AA)

    def put(text, y, scale, color, thick):
        if not text:
            return
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_DUPLEX, scale, color,
                    thick, cv2.LINE_AA)

    put(title, int(cy + 52 * s), 1.05 * s, (245, 240, 238), max(1, int(2 * s)))
    put(line, int(cy + 92 * s), 0.62 * s, (175, 165, 160), 1)
    return img


class VirtualCamera:
    """Owns the virtual camera device and its sender thread."""

    KEEPALIVE_S = 0.2      # re-send the last image this often (consumers must not starve)
    STALE_S = 3.0          # no new frame for this long -> show a status card
    RETRY_S = 2.0          # reopen attempts after a failure

    def __init__(self, on_event: Callable[[str, dict], None], backend: Optional[str] = None):
        self._on_event = on_event
        self.backend = backend            # None = first that works (tests inject one)
        self.fps = 30.0
        self.default_size = (1280, 720)
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._frame_t = 0.0
        self._card: Optional[tuple[str, str]] = None
        self._enabled = False
        self._gen = 0
        self._thread: Optional[threading.Thread] = None
        self.state = "off"                # off | starting | live | error
        self.device_name = ""
        self.backend_name = ""
        self.size = (0, 0)
        self.message = ""
        self.needs_obs = False
        self.frames_sent = 0

    # ---------------------------------------------------------------- public
    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self, size: Optional[tuple[int, int]] = None, fps: float = 30.0) -> None:
        with self._cond:
            if size:
                self.default_size = (int(size[0]), int(size[1]))
            self.fps = float(fps)
            if self._enabled:
                return
            self._enabled = True
            self._gen += 1
            gen = self._gen
        self._set_state("starting", "Starting virtual camera...")
        self._thread = threading.Thread(target=self._run, args=(gen,), name="virtual-camera",
                                        daemon=True)
        self._thread.start()

    def disable(self, wait: bool = False) -> None:
        with self._cond:
            if not self._enabled:
                return
            self._enabled = False
            self._gen += 1
            self._cond.notify_all()
        t = self._thread
        if wait and t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)

    def submit(self, frame: np.ndarray) -> None:
        """Hand over the newest processed frame (BGR, not modified afterwards)."""
        if not self._enabled:
            return
        with self._cond:
            self._frame = frame
            self._frame_seq += 1
            self._frame_t = time.perf_counter()
            self._card = None
            self._cond.notify()

    def show_card(self, title: str, line: str = "") -> None:
        """Replace the picture with a status card until the next frame."""
        with self._cond:
            self._card = (title, line)
            self._frame = None
            self._cond.notify()

    # --------------------------------------------------------------- thread
    def _set_state(self, state: str, message: str = "", **extra) -> None:
        self.state, self.message = state, message
        try:
            self._on_event("vcam", dict(state=state, message=message, device=self.device_name,
                                        size=self.size, **extra))
        except Exception:
            log.exception("virtual camera event callback failed")

    def _open(self, size: tuple[int, int]):
        import pyvirtualcam
        from pyvirtualcam import PixelFormat
        cam = pyvirtualcam.Camera(width=size[0], height=size[1], fps=self.fps,
                                  fmt=PixelFormat.BGR, backend=self.backend)
        self.device_name = cam.device
        self.backend_name = cam.backend
        self.size = size
        return cam

    def _run(self, gen: int) -> None:
        cam = None
        cam_size: Optional[tuple[int, int]] = None
        last_key = None
        last_sent = 0.0
        retry_at = 0.0
        last_error = ""
        card_cache: dict = {}
        ok, why = library_available()
        if not ok:
            with self._cond:
                self._enabled = False
            self._set_state("error", why, needs_obs=False)
            return
        try:
            while True:
                with self._cond:
                    if not self._enabled or gen != self._gen:
                        break
                    now = time.perf_counter()
                    raw = (self._frame_seq, self._card)
                    if raw == last_key and cam is not None:
                        # nothing new: sleep until a frame arrives or a
                        # keep-alive re-send is due
                        wait = self.KEEPALIVE_S - (now - last_sent)
                        if wait > 0:
                            self._cond.wait(wait)
                            if not self._enabled or gen != self._gen:
                                break
                            now = time.perf_counter()
                    frame, card, frame_t = self._frame, self._card, self._frame_t
                    raw = (self._frame_seq, self._card)

                # what to show
                if card is None and (frame is None or now - frame_t > self.STALE_S):
                    card = ("Waiting for the camera...", "Visage Live")
                if card is not None:
                    size = cam_size or self.default_size
                    ck = (card, size)
                    if ck not in card_cache:
                        card_cache.clear()
                        card_cache[ck] = render_card(size, *card)
                    img = card_cache[ck]
                else:
                    img = frame

                size = (img.shape[1], img.shape[0])
                if cam is not None and cam_size != size:
                    log.info("virtual camera: resolution %s -> %s, reopening", cam_size, size)
                    self._close(cam)
                    cam = None
                if cam is None:
                    if now < retry_at:
                        time.sleep(min(0.1, retry_at - now))
                        continue
                    try:
                        cam = self._open(size)
                        cam_size = size
                        last_error = ""
                        log.info("virtual camera open: %s via %s, %dx%d @ %.0f fps",
                                 self.device_name, self.backend_name, size[0], size[1], self.fps)
                        self._set_state("live", f"{self.device_name} · {size[0]}×{size[1]}",
                                        needs_obs=False)
                    except Exception as exc:
                        raw = str(exc)
                        msg, needs_obs = friendly_error(raw)
                        self.needs_obs = needs_obs
                        retry_at = time.perf_counter() + (self.RETRY_S * 3 if needs_obs
                                                          else self.RETRY_S)
                        if raw != last_error:
                            last_error = raw
                            log.warning("virtual camera failed: %s", raw.replace("\n", " | "))
                            self._set_state("error", msg, needs_obs=needs_obs)
                        continue
                try:
                    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR) if img.ndim == 3 else \
                            cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    cam.send(np.ascontiguousarray(img))
                    self.frames_sent += 1
                    last_sent = time.perf_counter()
                    last_key = raw
                except Exception as exc:
                    log.exception("virtual camera send failed")
                    self._close(cam)
                    cam = None
                    retry_at = time.perf_counter() + self.RETRY_S
                    self._set_state("error", f"Virtual camera stopped: {exc}", needs_obs=False)
        finally:
            if cam is not None:
                self._close(cam)
            if gen == self._gen or not self._enabled:
                self.size = (0, 0)
                self._set_state("off", "")

    @staticmethod
    def _close(cam) -> None:
        try:
            cam.close()
        except Exception:
            log.exception("virtual camera close failed")
