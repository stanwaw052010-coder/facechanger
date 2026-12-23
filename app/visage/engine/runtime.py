"""Processing engine: owns the camera, the AI pipeline and the worker threads.

This module has no GUI dependency. The UI talks to it through plain method
calls and receives results through two callbacks:

* ``on_frame(FramePacket)`` - newest processed frame, ready for display
* ``on_event(kind, data)``   - status changes, errors, notices

Threads
-------
camera thread   -> grabs frames, keeps only the newest
process thread  -> detect/track every frame, swap, composite, display prep
swap thread     -> (motion-compensated mode only) runs the heavy swap network
                   asynchronously so slow hardware still tracks head motion at
                   camera rate
loader thread   -> builds ONNX sessions without freezing the preview
recorder thread -> encodes video to disk
vcam thread     -> feeds the virtual webcam (OBS Virtual Camera / v4l2loopback)
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import providers
from .. import watchdog
from .camera import CameraStream
from .lowlight import LowLightBoost
from .models import models_dir, required_ready
from .align import estimate_norm
from .eyes import EyeMemory
from .motion import aligned_grey, carry_face
from .pipeline import FaceSwapPipeline, ReferenceAnalyzer, ReferenceFace, SwapResult, SwapSettings, draw_overlay
from .recorder import VideoRecorder, draw_disclosure, save_image, timestamped
from .shield import FrameShield, blur_frame, conceal_faces, unswapped_weight
from .virtualcam import VirtualCamera

log = logging.getLogger(__name__)


@dataclass
class FrameStats:
    fps: float = 0.0
    camera_fps: float = 0.0
    process_ms: float = 0.0       # capture -> processed (pipeline latency)
    detect_ms: float = 0.0
    swap_ms: float = 0.0
    composite_ms: float = 0.0
    faces: int = 0
    swapping: bool = False
    shielded: bool = False        # picture hidden by the face shield
    frame_size: tuple = (0, 0)
    enhance_rate: float = 0.0     # face enhancer updates per second (0 = off)
    enhance_ms: float = 0.0       # time of one enhancer run


@dataclass
class FramePacket:
    seq: int
    t_capture: float
    main: np.ndarray                    # display-ready BGRA (swapped or original)
    original: Optional[np.ndarray]      # display-ready BGRA original (split view)
    stats: FrameStats = field(default_factory=FrameStats)


class _Ema:
    def __init__(self, alpha=0.15):
        self.alpha, self.value = alpha, None

    def __call__(self, x):
        self.value = x if self.value is None else self.value + self.alpha * (x - self.value)
        return self.value


class ProcessingEngine:
    def __init__(self, on_frame: Callable[[FramePacket], None],
                 on_event: Callable[[str, dict], None], models_root: Optional[Path] = None):
        self._on_frame = on_frame
        self._on_event = on_event
        self.models_root = models_root or models_dir()
        self.settings = SwapSettings()
        self.pipeline: Optional[FaceSwapPipeline] = None
        self.pipeline_state = "unloaded"
        self.device = "cpu"
        self._loader_gen = 0
        self.reference: Optional[ReferenceFace] = None
        self._analyzer: Optional[ReferenceAnalyzer] = None
        self._analyzer_lock = threading.Lock()

        self.camera: Optional[CameraStream] = None
        self.camera_index = -1
        self._running = False
        self._run_gen = 0
        self._proc_thread: Optional[threading.Thread] = None
        self._retired: list[threading.Thread] = []   # stopped, maybe still finishing a frame

        self.view_mode = "swapped"
        self.display_size = (1280, 720)
        self.add_disclosure = True

        self._last_out: Optional[np.ndarray] = None
        self._last_orig: Optional[np.ndarray] = None
        self._out_lock = threading.Lock()
        self.recorder: Optional[VideoRecorder] = None
        self._rec_lock = threading.Lock()

        # motion-compensated mode
        self._async_cond = threading.Condition()
        self._async_job = None
        self._async_results: dict[int, SwapResult] = {}
        self._async_thread: Optional[threading.Thread] = None
        self._async_busy_ms = _Ema(0.2)
        self._async_eyes = EyeMemory()   # through blinks (eyes.py)
        self._async_last: Optional[SwapResult] = None

        # Failures in a row, per thread: in motion-compensated mode the video
        # thread keeps succeeding while the swap network fails beside it.
        self._error_streaks = {"frame": 0, "swap": 0}
        self._last_error_t = 0.0
        self._camera_checked = 0.0

        self._shield = FrameShield()
        self.low_light = False
        self._boost = LowLightBoost()
        self.vcam = VirtualCamera(lambda kind, data: self._emit(kind, **data))
        self.vcam_mirror = False   # send the mirrored picture to the virtual camera

    # ----------------------------------------------------------------- events
    def _emit(self, kind: str, **data) -> None:
        try:
            self._on_event(kind, data)
        except Exception:
            log.exception("event callback failed")

    # ---------------------------------------------------------------- models
    def load_pipeline(self, device: str) -> None:
        """Build ONNX sessions for ``device`` on a background thread."""
        self._loader_gen += 1
        gen = self._loader_gen
        self.pipeline_state = "loading"
        self._emit("pipeline", state="loading", device=device, message="Loading AI models...")

        def work():
            if not required_ready(self.models_root):
                self.pipeline_state = "missing"
                self._emit("pipeline", state="missing", device=device,
                           message="Required models are not installed")
                return
            try:
                pipe = FaceSwapPipeline(device, self.models_root)
                pipe.warmup(self.settings.det_size)
                if self.settings.enhance:
                    try:
                        pipe.ensure_enhancer()
                    except Exception:  # optional: reported once when frames need it
                        log.exception("GFPGAN failed to load on %s", device)
            except Exception as exc:
                log.exception("Pipeline load failed on %s", device)
                if gen != self._loader_gen:
                    return
                if device != "cpu":
                    self._emit("notice", message=f"{providers.probe_device(device).label} failed to "
                               f"load ({exc}). Falling back to CPU.")
                    self.load_pipeline("cpu")
                else:
                    self.pipeline_state = "error"
                    self._emit("pipeline", state="error", device=device, message=str(exc))
                return
            if gen != self._loader_gen:
                return
            pipe.set_source(self.reference)
            old = self.pipeline
            self.pipeline = pipe
            self.device = device
            self.pipeline_state = "ready"
            self._error_streaks = {"frame": 0, "swap": 0}
            with self._async_cond:
                self._async_results.clear()
                self._async_eyes.clear()
            self._emit("pipeline", state="ready", device=device, swapper=pipe.swapper_file,
                       message=f"Models loaded in {pipe.load_seconds:.1f}s")
            if old is not None:
                old.close(wait=True)   # loader thread: waiting freezes nothing
            del old

        threading.Thread(target=work, name="model-loader", daemon=True).start()

    def unload_pipeline(self) -> None:
        self._loader_gen += 1
        old, self.pipeline = self.pipeline, None
        self.pipeline_state = "unloaded"
        if old is not None:
            old.close()

    # ------------------------------------------------------------- reference
    def analyze_reference(self, path: str,
                          callback: Callable[[Optional[list], Optional[str], Optional[np.ndarray]], None]) -> None:
        """Detect faces in an image file. ``callback(faces, error, image)``
        is invoked from a worker thread."""

        def work():
            try:
                with self._analyzer_lock:
                    if self._analyzer is None:
                        self._analyzer = ReferenceAnalyzer(self.models_root)
                img = ReferenceAnalyzer.load_image(path)
                faces = self._analyzer.analyze(img, path)
                callback(faces, None, img)
            except Exception as exc:
                log.exception("Reference analysis failed")
                callback(None, str(exc), None)

        threading.Thread(target=work, name="reference-analyzer", daemon=True).start()

    def set_reference(self, ref: Optional[ReferenceFace]) -> None:
        self.reference = ref
        pipe = self.pipeline
        if pipe is not None:
            pipe.set_source(ref)
        with self._async_cond:
            self._async_results.clear()
            self._async_eyes.clear()
            self._async_last = None

    # ---------------------------------------------------------------- camera
    def start(self, camera_index: int, width: int, height: int, mirror: bool = True) -> None:
        self.stop()
        self.camera_index = camera_index
        self.camera = CameraStream(camera_index, width, height, 30, mirror,
                                   on_status=lambda s, m: self._emit("camera", status=s, message=m),
                                   on_notice=lambda what: self._emit("camera_notice", what=what))
        self.camera.set_low_light(self.low_light)
        self.camera.start()
        self._shield.reset()
        self._boost.reset()
        self.vcam.default_size = (int(width), int(height))
        self._running = True
        self._run_gen += 1
        gen = self._run_gen
        with self._async_cond:
            self._async_job = None
            self._async_results.clear()
            self._async_eyes.clear()
        self._proc_thread = threading.Thread(target=self._process_loop, args=(gen,),
                                             name="processing", daemon=True)
        self._proc_thread.start()
        self._async_thread = threading.Thread(target=self._async_loop, args=(gen,),
                                              name="async-swap", daemon=True)
        self._async_thread.start()

    def stop(self, wait: bool = False, timeout: float = 3.0) -> None:
        """Stop capture. Worker threads finish their current frame on their
        own (a slow CPU swap must not freeze the UI); ``wait`` joins them."""
        if self.recorder is not None:
            self.stop_recording()
        self._running = False
        self._run_gen += 1
        with self._async_cond:
            self._async_cond.notify_all()
        if self.camera is not None:
            self.camera.stop()  # releases the device so it can be reopened
        # Remember stopped workers: shutdown() must still wait for them even if
        # the camera was stopped earlier (a CPU swap can outlive stop()).
        self._retired = [t for t in self._retired + [self._proc_thread, self._async_thread]
                         if t is not None and t.is_alive()]
        if wait:
            for t in self._retired:
                if t is not threading.current_thread():
                    t.join(timeout=timeout)
            self._retired = [t for t in self._retired if t.is_alive()]
        self._proc_thread = self._async_thread = None
        self.camera = None
        if self.pipeline is not None:
            self.pipeline.reset_tracking()
        if self.vcam.enabled:
            self.vcam.show_card(*self.PAUSED_CARD)

    @property
    def running(self) -> bool:
        return self._running

    def set_mirror(self, mirror: bool) -> None:
        if self.camera is not None:
            self.camera.mirror = mirror

    def set_low_light(self, on: bool) -> None:
        """Short camera exposure (keeps 30 FPS in a dim room) + software
        brightening. See lowlight.py."""
        self.low_light = bool(on)
        self._boost.reset()
        if self.camera is not None:
            self.camera.set_low_light(on)

    # The camera driver's own settings window (DirectShow, Windows): exposure,
    # low-light compensation, power-line frequency...
    @property
    def camera_settings_available(self) -> bool:
        cam = self.camera
        return cam is not None and cam.can_open_settings

    @property
    def camera_settings_open(self) -> bool:
        cam = self.camera
        return cam is not None and cam.settings_open

    def open_camera_settings(self) -> bool:
        cam = self.camera
        return cam is not None and cam.open_settings()

    # -------------------------------------------------------------- settings
    def update_settings(self, **kw) -> None:
        old = self.settings
        self.settings = old.with_(**kw)
        changed = [f"{k} {getattr(old, k)!r}->{v!r}" for k, v in kw.items()
                   if getattr(old, k, v) != v]
        if changed:
            log.info("Settings: %s", ", ".join(changed))
        if kw.get("enhance") and self.pipeline is not None:
            self.pipeline.enhancer_ready()  # loads it in the background

    def set_view(self, mode: str, width: int, height: int) -> None:
        self.view_mode = mode
        self.display_size = (max(16, int(width)), max(16, int(height)))

    # ------------------------------------------------------------- outputs
    def screenshot(self, directory: Path) -> Path:
        with self._out_lock:
            img = None if self._last_out is None else self._last_out.copy()
        if img is None:
            raise RuntimeError("Start the camera first")
        if self.add_disclosure and self._last_swapped:
            draw_disclosure(img)
        return save_image(timestamped(Path(directory), "VisageLive", ".png"), img)

    def start_recording(self, directory: Path) -> Path:
        with self._out_lock:
            ref = self._last_out
        if ref is None:
            raise RuntimeError("Start the camera first")
        h, w = ref.shape[:2]
        fps = 30.0
        if self.camera is not None and self.camera.measured_fps > 5:
            fps = float(round(min(self.camera.measured_fps, 60.0)))
        rec = VideoRecorder(timestamped(Path(directory), "VisageLive", ".mp4"), (w, h), fps)
        rec.start()
        with self._rec_lock:
            self.recorder = rec
        self._emit("recording", state="started", path=str(rec.path))
        return rec.path

    def stop_recording(self) -> Optional[Path]:
        with self._rec_lock:
            rec, self.recorder = self.recorder, None
        if rec is None:
            return None
        path = rec.stop()
        if rec.error:
            self._emit("recording", state="error", path=str(path), message=rec.error)
        else:
            self._emit("recording", state="stopped", path=str(path),
                       seconds=rec.frames_written / rec.fps)
        return path

    # -------------------------------------------------------- virtual camera
    PAUSED_CARD = ("Camera paused", "Press Start Camera in Visage Live")

    def enable_virtual_camera(self, size: tuple[int, int]) -> None:
        if self.camera is not None and self.camera.actual_size[0] > 0:
            size = self.camera.actual_size
        self.vcam.enable(size, 30.0)
        if not self._running:
            self.vcam.show_card(*self.PAUSED_CARD)

    def disable_virtual_camera(self) -> None:
        self.vcam.disable()

    def shutdown(self) -> None:
        # Let an in-flight swap finish (a CPU swap can take a few seconds):
        # tearing ONNX sessions down under a running inference is unsafe.
        self.stop(wait=True, timeout=10.0)
        self.vcam.disable(wait=True)
        self._loader_gen += 1
        if self.pipeline is not None:
            self.pipeline.close(wait=True)

    # ------------------------------------------------------- processing loop
    _last_swapped = False
    SLOW_CAMERA_FPS = 20.0

    def _check_camera_speed(self, cam: CameraStream, now: float) -> None:
        """Once per connection: tell the user when the webcam itself delivers
        too few frames (no FPS can be gained after it)."""
        since = cam.live_since
        if not since or since == self._camera_checked or now - since < 5.0 \
                or cam.status != "live" or cam.fps_samples < 15:
            return
        self._camera_checked = since
        fps = cam.measured_fps
        if fps <= 0 or fps >= min(self.SLOW_CAMERA_FPS, cam.req_fps * 0.7):
            return
        log.warning("Camera delivers %.1f fps (%s)", fps, cam.status_message)
        self._emit("camera_slow", fps=fps, format=cam.format_name, size=cam.actual_size,
                   settings=cam.can_open_settings, low_light=cam.low_light)

    def _process_loop(self, gen: int) -> None:
        cam = self.camera
        try:
            self._process_frames(gen, cam)
        finally:
            watchdog.stop("processing")

    def _process_frames(self, gen: int, cam) -> None:
        last_seq = -1
        out_times: collections.deque = collections.deque(maxlen=60)
        lat = _Ema(0.1)
        det_e, swap_e, comp_e = _Ema(0.1), _Ema(0.1), _Ema(0.1)
        while self._running and gen == self._run_gen:
            watchdog.beat("processing")
            pkt = cam.wait_for_frame(last_seq, timeout=0.25)
            if pkt is None or gen != self._run_gen:
                continue
            last_seq = pkt.seq
            frame = pkt.frame
            if self.low_light:
                frame = self._boost(frame)
            s = self.settings
            pipe = self.pipeline
            stats = FrameStats(frame_size=(frame.shape[1], frame.shape[0]))
            swapping = (s.swap_enabled and pipe is not None and pipe.has_source
                        and self.pipeline_state == "ready")
            out = frame
            if swapping:
                try:
                    if s.async_swap:
                        out, info = self._process_async(pipe, frame, s, pkt.t)
                    else:
                        out, info = pipe.process(frame, s, pkt.t)
                    stats.faces = info["faces"]
                    stats.detect_ms = det_e(info["detect_ms"])
                    stats.swap_ms = swap_e(info["swap_ms"])
                    stats.composite_ms = comp_e(max(0.0, info["composite_ms"]))
                    self._error_streaks["frame"] = 0
                except Exception as exc:
                    out = frame
                    swapping = False
                    self._handle_error(exc)
            elif s.show_overlay and pipe is not None and self.pipeline_state == "ready":
                try:
                    faces = pipe.analyze(frame, s, pkt.t)
                    out = frame.copy()
                    draw_overlay(out, faces)
                    stats.faces = len(faces)
                except Exception as exc:
                    self._handle_error(exc)
            now = time.perf_counter()
            if s.face_shield and s.swap_enabled and self.reference is not None:
                # The user wants a swapped face: if it cannot be shown right now
                # (models loading, no face found, processing error) hide the
                # picture instead of revealing the real face.
                want = (not swapping) or stats.faces == 0
                level = self._shield.update(want, now)
                if level > 0.0:
                    out = blur_frame(out, level)
                stats.shielded = want
            else:
                self._shield.reset()
            out_times.append(now)
            self._check_camera_speed(cam, now)
            stats.swapping = swapping
            stats.process_ms = lat((now - pkt.t) * 1000.0)
            stats.fps = (len(out_times) - 1) / (out_times[-1] - out_times[0]) \
                if len(out_times) > 1 and out_times[-1] > out_times[0] else 0.0
            stats.camera_fps = cam.measured_fps
            ae = pipe.async_enhancer if (pipe is not None and swapping and s.enhance) else None
            if ae is not None:
                # the enhancer yields when the video falls behind the camera
                ae.govern(stats.fps, stats.camera_fps, now)
                stats.enhance_rate = ae.rate(now)
                stats.enhance_ms = ae.run_ms
            self._last_swapped = swapping

            with self._out_lock:
                self._last_out = out
                self._last_orig = frame
            with self._rec_lock:
                rec = self.recorder
            if rec is not None and rec.error:
                self.stop_recording()      # disk full or codec failure: tell the user now
            elif rec is not None:
                rec_frame = out.copy() if (self.add_disclosure and swapping) else out
                if self.add_disclosure and swapping:
                    draw_disclosure(rec_frame)
                rec.push(rec_frame, now)

            if gen != self._run_gen:
                break  # stopped while this frame was processed
            if self.vcam.enabled:
                self._send_virtual(out, cam.mirror, swapping)
            try:
                self._on_frame(self._make_packet(pkt, out, frame, stats))
            except Exception:
                log.exception("frame callback failed")

    def _send_virtual(self, out: np.ndarray, mirrored: bool, swapping: bool) -> None:
        # Viewers should see the true (non-mirrored) picture, like in video
        # calls: the preview is mirrored for the user's comfort only.
        vframe = cv2.flip(out, 1) if (mirrored and not self.vcam_mirror) else out
        if self.add_disclosure and swapping:
            if vframe is out:
                vframe = out.copy()
            draw_disclosure(vframe)
        self.vcam.submit(vframe)

    def _fit(self, img: np.ndarray) -> np.ndarray:
        """Resize to the preview size and convert to 4-channel BGRA, which is
        Qt's native 32-bit format: the GUI thread can blit it without any
        per-paint conversion."""
        dw, dh = self.display_size
        h, w = img.shape[:2]
        scale = min(dw / w, dh / h)
        tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        if (tw, th) != (w, h):
            interp = cv2.INTER_AREA if scale < 0.75 else cv2.INTER_LINEAR
            img = cv2.resize(img, (tw, th), interpolation=interp)
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    def _make_packet(self, pkt, out, frame, stats) -> FramePacket:
        mode = self.view_mode
        if mode == "original":
            return FramePacket(pkt.seq, pkt.t, self._fit(frame), None, stats)
        main = self._fit(out)
        orig = self._fit(frame) if mode == "split" else None
        return FramePacket(pkt.seq, pkt.t, main, orig, stats)

    def _handle_error(self, exc: Exception, where: str = "frame") -> None:
        self._error_streaks[where] += 1
        now = time.perf_counter()
        if now - self._last_error_t > 3.0:
            self._last_error_t = now
            log.error("Processing error: %s\n%s", exc, traceback.format_exc())
            self._emit("error", message=f"Processing error: {exc}")
        if self._error_streaks[where] == 10 and self.device != "cpu":
            self._emit("notice", message="The GPU keeps failing - switching to CPU.")
            self.load_pipeline("cpu")

    # ------------------------------------------------ motion-compensated mode
    def _process_async(self, pipe: FaceSwapPipeline, frame: np.ndarray, s: SwapSettings,
                       t_capture: float):
        """Track and composite every frame; generate new faces asynchronously.

        The generated face lives in aligned face space, so the most recent
        result can be re-projected onto the current head position each
        frame. Head motion stays perfectly smooth even when the swap network
        only manages a few updates per second.
        """
        t0 = time.perf_counter()
        faces = pipe.analyze(frame, s, t_capture)  # filter time = capture time
        t1 = time.perf_counter()
        with self._async_cond:
            if self._async_job is None:
                self._async_job = (pipe, frame, [f for f in faces], s, t_capture)
                self._async_cond.notify()
            results = dict(self._async_results)
            last = self._async_last
        out = frame.copy()
        live_ids = {f.track_id for f in faces}
        plan = []
        for f in faces:
            res = results.get(f.track_id)
            if res is None and len(faces) == 1 and last is not None \
                    and time.perf_counter() - last.created < 3.0:
                # Track was re-created (e.g. swap was paused): the generated face
                # lives in aligned space, so the latest one may still be valid.
                res = last
            valid = None
            if res is not None:
                carried = self._carry(frame, f, res, self._async_eyes)
                res, valid = carried if carried is not None else (None, None)
            plan.append((f, res, valid))
        if s.face_shield:
            # no usable swapped face yet (or still fading in): blur instead of
            # showing the real one
            conceal_faces(out, [(f, 1.0) for f in pipe.others]
                          + [(f, unswapped_weight(f, res is not None)) for f, res, _ in plan])
        for f, res, valid in plan:
            if res is not None:
                pipe.composite(frame, f, res, s, out, t_capture, valid=valid)
        with self._async_cond:
            for tid in list(self._async_results):
                if tid not in live_ids:
                    del self._async_results[tid]
                    self._async_eyes.forget(tid)
        if s.show_overlay:
            draw_overlay(out, faces)
        t2 = time.perf_counter()
        return out, {"faces": len(faces), "detect_ms": (t1 - t0) * 1000,
                     "swap_ms": self._async_busy_ms.value or 0.0,
                     "composite_ms": (t2 - t1) * 1000}

    @staticmethod
    def _carry(frame: np.ndarray, face, res: SwapResult, eyes: Optional[EyeMemory] = None):
        """The newest generated face, carried to this frame: (result, validity
        map or None), or None when it shows another view of the face (the head
        turned since) and must not be used. See motion.py."""
        if res.grey is None or not res.grey_size:
            return res, None
        grey_now = aligned_grey(frame, estimate_norm(face.kps, res.grey_size), res.grey_size)
        carried = carry_face(res.crop, res.grey, grey_now, eyes, face.track_id,
                             (res.source_uid, res.size), res.created, time.perf_counter())
        if carried is None:
            return None
        crop, valid = carried
        if crop is not res.crop:
            res = dataclasses.replace(res, crop=crop)
        return res, valid

    def _async_loop(self, gen: int) -> None:
        while self._running and gen == self._run_gen:
            with self._async_cond:
                while self._running and gen == self._run_gen and self._async_job is None:
                    self._async_cond.wait(0.5)
                if not self._running or gen != self._run_gen:
                    return
                job = self._async_job
            pipe, frame, faces, s, t_capture = job
            try:
                t0 = time.perf_counter()
                new = {}
                for f in faces:
                    if f.presence <= 0:
                        continue
                    new[f.track_id] = pipe.generate(frame, f, s, t_capture)
                self._async_busy_ms((time.perf_counter() - t0) * 1000)
                self._error_streaks["swap"] = 0
                with self._async_cond:
                    # another reference may have been chosen while this ran
                    new = {k: r for k, r in new.items() if r.source_uid == pipe.source_uid}
                    if pipe is self.pipeline:
                        self._async_results.update(new)
                        if faces and faces[0].track_id in new:
                            self._async_last = new[faces[0].track_id]
            except Exception as exc:
                self._handle_error(exc, "swap")
            finally:
                with self._async_cond:
                    self._async_job = None
