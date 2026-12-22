"""Bugs that were fixed once and must not come back. Needs no AI models:

    python tests/test_regressions.py
"""

from __future__ import annotations

import http.server
import os
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visage.engine import camera, models, recorder  # noqa: E402
from visage.engine.detector import Face  # noqa: E402
from visage.engine.recorder import VideoRecorder  # noqa: E402
from visage.engine.runtime import ProcessingEngine  # noqa: E402
from visage.engine.tracking import FaceTracker, pick_same_face  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="visage_reg_"))


def face(cx, cy, size) -> Face:
    b = np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2], np.float32)
    k = np.array([[-.2, -.1], [.2, -.1], [0, .05], [-.15, .25], [.15, .25]], np.float32)
    return Face(bbox=b, score=0.9, kps=k * size + [cx, cy])


def test_same_person():
    user, friend = face(300, 300, 200), face(900, 300, 260)
    assert pick_same_face(None, [friend, user]) is friend                 # nobody yet: largest
    assert pick_same_face(user.bbox, [friend, user]) is user              # stays with the user
    moved = face(480, 300, 205)
    assert pick_same_face(user.bbox, [friend, moved]) is moved            # quick move, no overlap
    assert pick_same_face(user.bbox, [friend]) is friend                  # the user left


def test_recorder_gap():
    r = VideoRecorder(TMP / "gap.mp4", (64, 48), 30.0)
    r.start()
    for t in [i / 30 for i in range(30)] + [9 + i / 30 for i in range(30)]:
        r._q.put((np.zeros((48, 64, 3), np.uint8), r.started_at + t))
    r.stop()
    assert 85 <= r.frames_written <= 95, r.frames_written                 # 1 s + 1 s held + 1 s


def test_recorder_stop_after_failure():
    r = VideoRecorder(TMP / "dead.mp4", (64, 48), 30.0)
    r.start()

    class Broken:
        def write(self, _):
            raise MemoryError("no memory")

        def release(self):
            pass

    r._writer.release()
    r._writer = Broken()
    for _ in range(40):
        r.push(np.zeros((48, 64, 3), np.uint8), time.perf_counter())
        time.sleep(0.002)
    done = threading.Event()
    threading.Thread(target=lambda: (r.stop(), done.set()), daemon=True).start()
    assert done.wait(5), "stop() is blocked"
    assert r.error


def test_recorder_disk_full():
    keep = recorder.MIN_FREE_BYTES
    r = VideoRecorder(TMP / "full.mp4", (64, 48), 30.0)
    r.start()
    try:
        recorder.MIN_FREE_BYTES = 1 << 62
        r.push(np.zeros((48, 64, 3), np.uint8), time.perf_counter())
        time.sleep(0.3)
        assert r.error and "disk" in r.error
        try:
            VideoRecorder(TMP / "no.mp4", (64, 48), 30.0).start()
            raise AssertionError("recording started on a full disk")
        except IOError:
            pass
    finally:
        recorder.MIN_FREE_BYTES = keep
        r.stop()


def test_exposure_restored():
    hw = {"auto": 3}

    class Cap:
        def __init__(self, *_): pass
        def isOpened(self): return True
        def getBackendName(self): return "FAKE"
        def get(self, _): return -1.0
        def release(self): pass

        def set(self, p, v):
            if p == cv2.CAP_PROP_AUTO_EXPOSURE:
                hw["auto"] = v
            return True

        def read(self):
            time.sleep(0.005)
            return True, np.zeros((48, 64, 3), np.uint8)

    real, backends, win = cv2.VideoCapture, camera._backends, camera.IS_WIN
    cv2.VideoCapture, camera._backends, camera.IS_WIN = Cap, lambda: [cv2.CAP_V4L2], False
    try:
        cam = camera.CameraStream(0, 64, 48)
        cam.set_low_light(True)
        cam.start()
        time.sleep(0.3)
        assert hw["auto"] == 1
        cam.stop()
        assert hw["auto"] == 3, "the camera was left on manual exposure"
    finally:
        cv2.VideoCapture, camera._backends, camera.IS_WIN = real, backends, win


def test_download_complete_part():
    data = os.urandom(5000)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def do_GET(self):
            self.send_response(416)
            self.end_headers()

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    (TMP / "m.onnx.part").write_bytes(data)
    models._download(f"http://127.0.0.1:{srv.server_port}/m", TMP / "m.onnx", len(data), None, None)
    assert (TMP / "m.onnx").read_bytes() == data


def test_tracker_reset_race():
    tr, stop, old = FaceTracker(), threading.Event(), sys.getswitchinterval()
    sys.setswitchinterval(1e-5)

    def resets():
        while not stop.is_set():
            tr.reset()
            time.sleep(0.0003)

    threading.Thread(target=resets, daemon=True).start()
    try:
        end, t = time.time() + 3, 0.0
        while time.time() < end:
            t += 1 / 30
            tr.update([face(300, 300, 200)], t)
    finally:
        stop.set()
        sys.setswitchinterval(old)


def test_swap_failures_reach_cpu():
    """Good video frames in between must not hide a swap network that always fails."""
    eng = ProcessingEngine(lambda _: None, lambda *_: None, TMP)
    asked = []
    eng.device, eng.load_pipeline = "directml", asked.append
    for _ in range(10):
        eng._handle_error(RuntimeError("device removed"), "swap")
        eng._error_streaks["frame"] = 0
    assert asked == ["cpu"], asked


def test_vc_runtime_comes_from_qt():
    """A clean Windows has no msvcp140.dll: it must be loaded before onnxruntime."""
    import ctypes
    import importlib.util
    import types

    from visage.engine import providers

    folder = Path(tempfile.mkdtemp())
    for name in ("msvcp140.dll", "msvcp140_1.dll"):
        (folder / name).write_bytes(b"")
    loaded = []
    old = sys.platform, importlib.util.find_spec, providers._vc_loaded
    ctypes.WinDLL = loaded.append
    try:
        sys.platform, providers._vc_loaded = "win32", False
        importlib.util.find_spec = lambda name: types.SimpleNamespace(
            submodule_search_locations=[str(folder)])
        providers.load_vc_runtime()
        providers.load_vc_runtime()
    finally:
        sys.platform, importlib.util.find_spec, providers._vc_loaded = old
        del ctypes.WinDLL
    assert [Path(x).name for x in loaded] == ["msvcp140.dll", "msvcp140_1.dll"], loaded


def test_batch_files_have_windows_line_ends():
    """cmd.exe can miss labels in files with Unix line ends."""
    for bat in Path(__file__).resolve().parents[1].glob("*.bat"):
        data = bat.read_bytes()
        assert data.count(b"\n") == data.count(b"\r\n"), bat.name


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("ALL REGRESSION CHECKS PASSED")
    sys.stdout.flush()
    os._exit(0)
