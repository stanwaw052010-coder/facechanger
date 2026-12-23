"""Bugs that were fixed once and must not come back. Needs no AI models:

    python tests/test_regressions.py
"""

from __future__ import annotations

import http.server
import logging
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
from visage.engine.align import arcface_template  # noqa: E402
from visage.engine.detector import Face  # noqa: E402
from visage.engine.enhance import AsyncEnhancer, EnhanceJob  # noqa: E402
from visage.engine.eyes import EYES, MAX_TRACKS, STATES, EyeMemory  # noqa: E402
from visage.engine.flow import flow_grey, soft  # noqa: E402
from visage.engine.identity import FaceMemory  # noqa: E402
from visage.engine.motion import carry_face  # noqa: E402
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


class _ColourNet:
    """Stands in for the recognition network: a person is a colour."""

    def __init__(self, error=False):
        self.error = error

    def embed_aligned(self, crop):
        if self.error:
            raise RuntimeError("no model")
        v = crop.reshape(-1, 3).mean(0).astype(np.float32) - 60.0
        return v / np.linalg.norm(v)


def _scene(people):
    """people: (x, size, colour), nearest to the camera last. Returns the frame
    and the faces a detector would report (hidden ones are missing)."""
    img = np.full((480, 1000, 3), 60, np.uint8)
    faces = []
    for i, (x, size, colour) in enumerate(people):
        img[240 - size:240 + size, max(0, int(x - size)):max(0, int(x + size))] = colour
        if all(abs(x - x2) > size * 0.8 for x2, _, _ in people[i + 1:]):
            faces.append(face(x, 240, size))
    return img, faces


ME, FRIEND = (230, 70, 70), (70, 70, 230)


def _follow(memory, frames, t0=0.0, last=None):
    """Runs the choice the pipeline makes. Returns the x of the chosen faces."""
    out = []
    for i, people in enumerate(frames):
        img, faces = _scene(people)
        main = pick_same_face(last, faces)
        main = memory.choose(img, faces, main, t0 + i / 30)
        last = main.bbox.copy()
        out.append(float(main.bbox[0] + main.bbox[2]) / 2)
    return out, last


def _cover(stay=20):
    """The user alone, a friend covers them completely and steps aside."""
    path = [2000] * 30 + list(np.linspace(900, 500, 14)) + [500] * 10 \
        + list(np.linspace(500, 860, 12)) + [860] * stay
    return [[(500, 100, ME)] + ([(x, 110, FRIEND)] if x < 1000 else []) for x in path]


def test_swap_returns_after_cover():
    memory = FaceMemory(_ColourNet, threaded=False)
    xs, _ = _follow(memory, _cover())
    assert all(abs(x - 500) < 1 for x in xs[:30]), xs[:30]
    assert all(abs(x - 500) < 1 for x in xs[-8:]), xs[-20:]     # back with the user
    assert memory.returns == 1 and not memory.in_doubt
    # The place alone would have left with the friend: that is what is fixed here.
    last = None
    for people in _cover():
        last = pick_same_face(last, _scene(people)[1]).bbox
    assert (last[0] + last[2]) / 2 > 800


def test_swap_returns_after_long_cover():
    """Covered for 8 seconds: the swap still comes back at once."""
    memory = FaceMemory(_ColourNet, threaded=False)
    path = [2000] * 30 + list(np.linspace(900, 500, 14)) + [500] * 240 \
        + list(np.linspace(500, 860, 12)) + [860] * 20
    scenes = [[(500, 100, ME)] + ([(x, 110, FRIEND)] if x < 1000 else []) for x in path]
    both = next(i for i in range(284, len(scenes)) if len(_scene(scenes[i])[1]) == 2)
    xs, _ = _follow(memory, scenes)
    back = next(i for i in range(both, len(xs)) if abs(xs[i] - 500) < 1)
    assert back - both <= 12, (both, back)
    assert all(abs(x - 500) < 1 for x in xs[back:])


def test_memory_rests_without_doubt():
    memory = FaceMemory(_ColourNet, threaded=False)
    _follow(memory, [[(500, 100, ME)]] * 900)           # 30 seconds alone
    assert memory.checks == 6, memory.checks            # only the samples


def test_memory_new_user():
    """Another person takes the seat: swapped at once, learned after a while."""
    memory = FaceMemory(_ColourNet, threaded=False)
    _, last = _follow(memory, [[(500, 100, ME)]] * 60)
    xs, last = _follow(memory, [[(760, 100, FRIEND)]] * 780, 2.0, last)
    assert all(abs(x - 760) < 1 for x in xs)
    assert memory.knows_user
    swapped = [[(500, 100, FRIEND)] + ([(x, 110, ME)] if x < 1000 else [])
               for x in [2000] * 40 + list(np.linspace(900, 500, 14)) + [500] * 10
               + list(np.linspace(500, 860, 12)) + [860] * 20]
    xs, _ = _follow(memory, swapped, 28.0, None)
    assert all(abs(x - 500) < 1 for x in xs[-8:]), xs[-20:]


def test_memory_after_gap():
    """The user leaves, a guest sits down at the same place: the guest must not
    be learned as the user."""
    memory = FaceMemory(_ColourNet, threaded=False)
    _, last = _follow(memory, [[(500, 100, ME)]] * 40)
    _, last = _follow(memory, [[(500, 100, FRIEND)]] * 120, 5.0, last)
    assert memory.in_doubt
    guest = memory._samples[0] @ _ColourNet().embed_aligned(np.full((112, 112, 3), FRIEND, np.uint8))
    assert guest < 0.3 and all(memory._samples[0] @ s > 0.9 for s in memory._samples)
    xs, _ = _follow(memory, [[(500, 110, FRIEND), (820, 100, ME)]] * 30, 9.0, last)
    assert all(abs(x - 820) < 1 for x in xs[-8:]), xs


def test_memory_lookalike_does_not_flip():
    """Too alike to tell apart: the place decides, as before."""
    twin = (228, 72, 74)
    memory = FaceMemory(_ColourNet, threaded=False)
    xs, _ = _follow(memory, [[(300, 100, ME)] + ([(700, 100, twin)] if i > 40 else [])
                             for i in range(300)])
    assert all(abs(x - 300) < 1 for x in xs) and memory.returns == 0


def test_memory_forgets():
    memory = FaceMemory(_ColourNet, threaded=False)
    _follow(memory, [[(500, 100, ME)]] * 60)
    assert memory.knows_user
    memory.reset()
    assert not memory.knows_user
    memory.close()
    xs, _ = _follow(memory, _cover())                   # closed: harmless
    assert len(xs) == len(_cover()) and not memory.knows_user


def test_memory_without_model():
    """No network: no crash, the swap follows the place as before."""
    memory = FaceMemory(lambda: _ColourNet(error=True))
    logging.disable(logging.CRITICAL)
    try:
        for _ in range(100):
            _follow(memory, [[(500, 100, ME)]] * 30)
            if memory.failed:
                break
            time.sleep(0.02)
    finally:
        logging.disable(logging.NOTSET)
    assert memory.failed
    xs, _ = _follow(memory, _cover())
    assert xs[-1] > 800


def test_memory_thread():
    """Answers arrive later from the worker, also while the UI resets."""
    class Slow(_ColourNet):
        def embed_aligned(self, crop):
            time.sleep(0.03)
            return super().embed_aligned(crop)

    memory = FaceMemory(Slow)
    last, xs = None, []
    for i, people in enumerate(_cover(45)):
        img, faces = _scene(people)
        t0 = time.perf_counter()
        main = memory.choose(img, faces, pick_same_face(last, faces), i / 30)
        assert time.perf_counter() - t0 < 0.025         # never waits for the network
        last = main.bbox.copy()
        xs.append(float(main.bbox[0] + main.bbox[2]) / 2)
        time.sleep(1 / 30)
    assert all(abs(x - 500) < 1 for x in xs[-8:]), xs[-30:]
    stop = threading.Event()

    def resets():
        while not stop.is_set():
            memory.reset()
            time.sleep(0.004)

    th = threading.Thread(target=resets)
    th.start()
    try:
        _follow(memory, _cover() * 3)
    finally:
        stop.set()
        th.join()
    memory.close(wait=True)
    assert not memory._thread.is_alive()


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


# ---- eyes through a blink (eyes.py) -----------------------------------------
def _face_crop(shut: float, iris: tuple, skin: tuple, n: int = 256) -> np.ndarray:
    """A drawn aligned face: skin, brows, mouth, and eyes closed by ``shut``."""
    img = np.full((n, n, 3), skin, np.uint8)
    k = n / 128.0
    eyes = arcface_template(128)[:2]
    for cx, cy in eyes:
        c = (int(cx * k), int(cy * k))
        cv2.ellipse(img, (c[0], int(c[1] - 13 * k)), (int(12 * k), int(2 * k)), 0, 0, 360, (40, 50, 60), -1)
        if shut < 1.0:
            eye = np.zeros((n, n), np.uint8)
            cv2.ellipse(eye, c, (int(10 * k), int(5 * k)), 0, 0, 360, 255, -1)
            eye[:int(c[1] + (2 * shut - 1) * 5 * k)] = 0
            full = np.full_like(img, 235)
            cv2.circle(full, c, int(4.5 * k), iris, -1)
            cv2.circle(full, c, int(2 * k), (10, 10, 10), -1)
            img[eye > 0] = full[eye > 0]
        else:
            cv2.ellipse(img, c, (int(10 * k), int(5 * k)), 0, 0, 180, (30, 30, 40), max(1, int(k)))
    cv2.ellipse(img, (n // 2, int(100 * k)), (int(16 * k), int(4 * k)), 0, 0, 360, (90, 90, 190), -1)
    return cv2.GaussianBlur(img, (0, 0), 0.6 * k)


CAM = dict(iris=(220, 120, 40), skin=(170, 190, 220))     # the user: blue eyes
REF = dict(iris=(30, 70, 120), skin=(150, 175, 215))      # the reference: brown eyes


def _shown(shut_now: float, shut_made: float, memory, now: float, made: float) -> np.ndarray:
    """What motion-compensated mode shows of the eyes (camera where the face is not valid)."""
    cam = _face_crop(shut_now, **CAM)
    out = carry_face(_face_crop(shut_made, **REF), flow_grey(_face_crop(shut_made, **CAM)),
                     flow_grey(cam), memory, 1, ("ref",), made, now)
    assert out is not None, "the face was dropped"
    face, valid = out
    v = np.ones((256, 256), np.float32) if valid is None else cv2.resize(valid, (256, 256))
    return face * v[..., None] + cam * (1.0 - v[..., None])


def _iris(img: np.ndarray) -> float:
    """Blue minus red in the middle of both eyes: > 0 for the user's own eyes."""
    vals = []
    for cx, cy in arcface_template(256)[:2]:
        y, x = int(cy), int(cx)
        p = img[y - 7:y + 8, x - 7:x + 8].astype(np.float32)
        vals.append(float((p[..., 0] - p[..., 2]).mean()))
    return float(np.mean(vals))


def test_eyes_blink_carried_face():
    """The user's own eyes never show while the face made before (or during) a
    blink is still in use; from the second blink on the shut eyes are shown."""
    want_open, want_shut = _iris(_face_crop(0.0, **REF)), _iris(_face_crop(1.0, **REF))
    own = _iris(_face_crop(0.0, **CAM))
    assert own > want_open + 60
    # as it was without the memory: the camera's eye after the blink
    assert _iris(_shown(0.0, 1.0, None, 1.1, 1.0)) > want_open + 0.5 * (own - want_open)
    mem = EyeMemory()
    _shown(0.0, 0.0, mem, 1.00, 1.00)                       # open
    for shut in (0.4, 1.0):                                 # the first blink begins
        assert _iris(_shown(shut, 0.0, mem, 1.1, 1.0)) < want_open + 15
    after = _iris(_shown(0.0, 1.0, mem, 1.3, 1.2))          # made while shut, open again
    assert abs(after - want_open) < 15, (after, want_open)
    shut = _shown(1.0, 0.0, mem, 3.0, 2.9)                  # the second blink
    diff = np.abs(shut - _face_crop(1.0, **REF))[90:120, 60:200].mean()
    assert diff < 6, diff
    assert abs(_iris(shut) - want_shut) < 15


def test_eyes_hand_over_face():
    """Something covering the eyes and what is around them is not painted over."""
    mem = EyeMemory()
    _shown(0.0, 0.0, mem, 1.0, 1.0)
    cam = _face_crop(0.0, **CAM)
    rng = np.random.default_rng(3)
    hand = cv2.resize(rng.integers(20, 120, (12, 20, 3)).astype(np.uint8), (256, 100))
    cam[55:155] = hand
    out = carry_face(_face_crop(0.0, **REF), flow_grey(_face_crop(0.0, **CAM)), flow_grey(cam),
                     mem, 1, ("ref",), 1.0, 1.1)
    if out is not None:
        face, valid = out
        assert valid is not None and float(valid[EYES.part].mean()) < 0.5, float(valid[EYES.part].mean())


def test_eyes_blink_enhancer():
    """The enhancer's detail of the eyes is back on the first open frame."""
    def run(merged):
        return np.clip(merged.astype(np.int16) + np.int16([-30, 0, 30]), 0, 255).astype(np.uint8)

    def job(shut, t):
        face = cv2.resize(_face_crop(shut, **REF), (512, 512))
        return EnhanceJob(1, lambda: (face, np.float32([[1, 0, 0], [0, 1, 0]])),
                          flow_grey(_face_crop(shut, **CAM)), ("ref", 512), t)

    def gain(ae, t):
        """How much of the detail reaches the open eyes at time ``t``."""
        face = cv2.resize(_face_crop(0.0, **REF), (512, 512))
        out = ae.apply(1, face, flow_grey(_face_crop(0.0, **CAM)), ("ref", 512), t, 1.0)
        cy, cx = (int(v) for v in arcface_template(512)[0][::-1])
        part = (slice(cy - 14, cy + 15), slice(cx - 14, cx + 15))
        full = run(face)[part].astype(np.float32) - face[part]
        return float(np.abs(out[part].astype(np.float32) - face[part]).sum() / np.abs(full).sum())

    with_open = AsyncEnhancer(run, "cpu", threaded=False)
    without = AsyncEnhancer(run, "cpu", threaded=False)
    with_open.submit(job(0.0, 1.0))
    without.submit(job(1.0, 1.0))
    for ae in (with_open, without):
        ae.submit(job(1.0, 2.0))                            # newest layer: eyes shut
    got, blind = gain(with_open, 2.1), gain(without, 2.1)
    assert got > 0.9 and blind < 0.5, (got, blind)
    with_open.reset()
    assert with_open._eyes.count(1) == 0


def test_eyes_memory_is_bounded():
    mem = EyeMemory()
    grey = np.zeros((128, 128), np.uint8)
    rng = np.random.default_rng(0)
    for i in range(40):                                     # ever new states, many faces
        g = cv2.resize(rng.integers(0, 255, (16, 16)).astype(np.uint8), (128, 128))
        mem.remember(i % 20, np.zeros((128, 128, 3), np.uint8), g, soft(g), ("a",), 1.0 + i * 0.01)
    assert len(mem._items) <= MAX_TRACKS
    for i in range(10):
        g = cv2.resize(rng.integers(0, 255, (16, 16)).astype(np.uint8), (128, 128))
        mem.remember(5, np.zeros((128, 128, 3), np.uint8), g, soft(g), ("a",), 2.0 + i * 0.01)
    assert mem.count(5) == STATES
    mem.remember(5, np.zeros((128, 128, 3), np.uint8), grey, soft(grey), ("b",), 3.0)
    assert mem.count(5) == 1                                # another reference face: all dropped


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("ALL REGRESSION CHECKS PASSED")
    sys.stdout.flush()
    os._exit(0)
