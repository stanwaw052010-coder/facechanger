"""End-to-end engine test with a simulated camera.

Usage:
    python tests/test_engine.py --models <dir> --target <photo> --reference <photo>
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import fake_vcam  # noqa: E402
from fake_camera import FakeCameraWorld  # noqa: E402
from fake_vcam import FakeOBSState  # noqa: E402
from visage.engine import camera as camera_mod  # noqa: E402
from visage.engine.runtime import ProcessingEngine  # noqa: E402


def lap_var(img: np.ndarray, box=None) -> float:
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if box is not None:
        x1, y1, x2, y2 = box
        img = img[y1:y2, x1:x2]
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def wait_until(cond, timeout: float) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--out", default=tempfile.mkdtemp(prefix="visage_test_"))
    args = ap.parse_args()

    world = FakeCameraWorld(cv2.imread(args.target), size=(960, 540))
    real_capture = cv2.VideoCapture
    camera_mod.cv2.VideoCapture = world.factory()  # test-only injection

    frames, events = [], []
    got_frame = threading.Event()

    def on_frame(p):
        frames.append(p)
        got_frame.set()

    def on_event(kind, data):
        events.append((time.perf_counter(), kind, data))
        print(f"  [event] {kind}: {data}")

    eng = ProcessingEngine(on_frame, on_event, Path(args.models))
    eng.load_pipeline(args.device)
    refs = []
    done = threading.Event()
    eng.analyze_reference(args.reference, lambda f, e, img: (refs.extend(f or []), done.set()))
    assert done.wait(60), "reference analysis timed out"
    assert refs, "no face found in reference"
    eng.set_reference(refs[0])
    t_wait = time.perf_counter()
    while eng.pipeline_state != "ready" and time.perf_counter() - t_wait < 120:
        time.sleep(0.1)
    assert eng.pipeline_state == "ready", eng.pipeline_state

    eng.set_view("split", 800, 450)
    eng.start(0, 960, 540, mirror=True)
    assert got_frame.wait(10), "no frames"
    failures = []

    def run_phase(name, seconds, **settings):
        eng.update_settings(**settings)
        n0 = len(frames)
        time.sleep(seconds)
        sub = frames[n0:]
        swapped = [p for p in sub if p.stats.swapping and p.stats.faces > 0]
        last = sub[-1].stats if sub else None
        print(f"{name}: {len(sub)} frames, {len(swapped)} swapped, "
              f"fps={last.fps:.1f} cam={last.camera_fps:.1f} lat={last.process_ms:.0f}ms "
              f"det={last.detect_ms:.0f} swap={last.swap_ms:.0f} comp={last.composite_ms:.1f}"
              if last else f"{name}: no frames")
        if not swapped:
            failures.append(f"{name}: no swapped frames")
        return sub

    sync = run_phase("sync", args.seconds, async_swap=False)
    asy = run_phase("motion-compensated", args.seconds, async_swap=True)
    if sync and asy and asy[-1].stats.fps <= sync[-1].stats.fps:
        print("  note: motion-compensated mode was not faster on this machine")

    # ------------------------------------------------------- face enhancer
    # GFPGAN runs beside the frame loop: switching it on must not hold the
    # video up (before 1.3.1 every frame waited for it).
    if (Path(args.models) / "gfpgan_1.4.onnx").is_file():
        def frame_rate(sub):
            ts = [p.t_capture for p in sub if p.stats.swapping]
            return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0

        # (same mode as the checks below: on a CPU, sync mode is too slow to measure)
        off = run_phase("enhancer off", 4.0, enhance=False)
        eng.update_settings(enhance=True)
        # GFPGAN loads in the background; on a CPU its first run takes seconds
        ready = wait_until(lambda: eng.pipeline.async_enhancer is not None
                           and eng.pipeline.async_enhancer.runs >= 1, 90)
        on = run_phase("enhancer on", max(10.0, args.seconds), enhance=True)
        ae = eng.pipeline.async_enhancer
        if not ready:
            failures.append("face enhancer never finished a run")
        r_off, r_on = frame_rate(off), frame_rate(on[len(on) // 3:])
        print(f"enhancer: video {r_off:.1f} fps off -> {r_on:.1f} fps on; enhancer ran "
              f"{ae.runs if ae else 0}x, {ae.run_ms if ae else 0:.0f} ms per run, "
              f"{on[-1].stats.enhance_rate if on else 0:.2f} updates/s, duty {ae.duty if ae else 0:.2f}")
        if ae is None or ae.error:
            failures.append(f"face enhancer not running ({ae.error if ae else 'not loaded'})")
        elif ae.runs < 1:
            failures.append("face enhancer produced no updates")
        if r_off > 0 and r_on < 0.5 * r_off:
            failures.append(f"enhancer slowed the video down ({r_off:.1f} -> {r_on:.1f} fps)")
        eng.update_settings(enhance=False)
        wait_until(lambda: not ae._busy, 15)   # let a run in progress end before timing more

    # outputs
    out_dir = Path(args.out)
    shot = eng.screenshot(out_dir)
    assert shot.is_file() and shot.stat().st_size > 10_000, "screenshot missing"
    print("screenshot:", shot)
    rec_path = eng.start_recording(out_dir)
    time.sleep(3.0)
    rec_path = eng.stop_recording()
    vc = real_capture(str(rec_path))
    n = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vc.get(cv2.CAP_PROP_FPS)
    vc.release()
    print(f"recording: {rec_path} frames={n} fps={fps:.1f} duration={n / max(fps, 1):.2f}s")
    if not (2.0 <= n / max(fps, 1) <= 4.0):
        failures.append(f"recording duration wrong ({n} frames @ {fps})")

    # ------------------------------------------------------ virtual camera
    eng.vcam.backend = fake_vcam.install()
    eng.vcam.RETRY_S = 0.3
    eng.vcam.STALE_S = 1.0
    eng.enable_virtual_camera((960, 540))
    if not wait_until(lambda: eng.vcam.state == "live" and FakeOBSState.sent > 15, 10):
        failures.append(f"virtual camera not live ({eng.vcam.state}: {eng.vcam.message})")
    else:
        _, vimg = FakeOBSState.latest()
        with eng._out_lock:
            out = eng._last_out.copy()
        d_flip = float(np.abs(vimg.astype(int) - cv2.flip(out, 1)).mean())
        d_same = float(np.abs(vimg.astype(int) - out).mean())
        print(f"virtual camera: {eng.vcam.device_name} {vimg.shape[1]}x{vimg.shape[0]}, "
              f"sent={FakeOBSState.sent}, diff vs unmirrored={d_flip:.1f} vs mirrored={d_same:.1f}")
        if vimg.shape[:2] != (540, 960):
            failures.append(f"virtual camera size {vimg.shape}")
        if not d_flip < d_same:
            failures.append("virtual camera should send the non-mirrored picture")
        n0 = FakeOBSState.sent
        time.sleep(1.0)
        rate = FakeOBSState.sent - n0
        print(f"virtual camera frame rate: {rate} fps (processing {frames[-1].stats.fps:.1f} fps)")
        if rate < 5:
            failures.append(f"virtual camera too slow ({rate} fps)")
        eng.vcam_mirror = True
        time.sleep(0.4)
        _, vimg = FakeOBSState.latest()
        with eng._out_lock:
            out = eng._last_out.copy()
        if not float(np.abs(vimg.astype(int) - out).mean()) < \
                float(np.abs(vimg.astype(int) - cv2.flip(out, 1)).mean()):
            failures.append("'mirror for viewers' not applied")
        eng.vcam_mirror = False
    cv2.imwrite(str(Path(args.out) / "vcam_live.jpg"), FakeOBSState.latest()[1])

    # ---------------------------------------------------------- face shield
    eng.update_settings(face_shield=True, async_swap=True)
    world.face_hidden.set()
    n0 = len(frames)
    time.sleep(1.2)
    sub = frames[n0:]
    shielded = [p for p in sub if p.stats.shielded]
    with eng._out_lock:
        raw, out = eng._last_orig.copy(), eng._last_out.copy()
    vimg = FakeOBSState.latest()[1]
    top = (0, 0, vimg.shape[1], int(vimg.shape[0] * 0.8))   # skip the AI-generated label
    lv_raw, lv_out, lv_vcam = lap_var(raw, top), lap_var(out, top), lap_var(vimg, top)
    print(f"face shield (person left): {len(shielded)}/{len(sub)} frames shielded, sharpness "
          f"raw={lv_raw:.1f} output={lv_out:.2f} virtual cam={lv_vcam:.2f}")
    if not sub or not sub[-1].stats.shielded or lv_out > 0.2 * lv_raw or lv_vcam > 0.2 * lv_raw:
        failures.append("face shield did not blur the picture with no face in view")
    eng.update_settings(face_shield=False)
    time.sleep(0.6)
    if frames[-1].stats.shielded:
        failures.append("face shield still active after being turned off")
    eng.update_settings(face_shield=True)
    world.face_hidden.clear()
    if not wait_until(lambda: frames[-1].stats.faces > 0 and not frames[-1].stats.shielded, 5):
        failures.append("face shield did not clear when the face came back")

    # A new reference in motion-compensated mode: the swap network needs a
    # while (about 1 s on CPU) - the face must be hidden, not shown, meanwhile.
    eng.update_settings(swap_enabled=False)
    wait_until(lambda: eng._async_job is None, 10)
    eng.set_reference(refs[0])
    n0 = len(frames)
    t_ref = time.perf_counter()
    eng.update_settings(swap_enabled=True)
    time.sleep(5.0)
    ratios = []
    for pkt in frames[n0:]:
        if pkt.original is None or not pkt.stats.swapping:
            continue
        orig = cv2.cvtColor(pkt.original, cv2.COLOR_BGRA2BGR)
        dets = eng.pipeline.detector.detect(orig, 0.5, 320, 1)
        if not dets:
            continue
        x1, y1, x2, y2 = dets[0].bbox
        cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * 0.3, (y2 - y1) * 0.3
        box = (int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh))
        ratios.append((pkt.t_capture, lap_var(pkt.main, box) / max(lap_var(orig, box), 1e-6)))
    hidden = [r for _, r in ratios if r < 0.15]
    first_swapped = next((i for i, (_, r) in enumerate(ratios) if r >= 0.15), None)
    t_first = (ratios[first_swapped][0] - t_ref) if first_swapped is not None else float("nan")
    print(f"new reference: {len(ratios)} frames, first {first_swapped} hidden, swapped face "
          f"after {t_first:.2f}s (sharpness ratios {[round(r, 2) for _, r in ratios[:4]]} ... "
          f"{[round(r, 2) for _, r in ratios[-3:]]})")
    if not ratios or ratios[0][1] >= 0.15:
        failures.append("real face visible before the swapped face was ready")
    if first_swapped is None:
        failures.append("swapped face never appeared after the new reference")
    elif any(r < 0.15 for _, r in ratios[first_swapped + 2:]):
        failures.append("face hidden again after the swap was ready")
    del hidden

    # disconnect / reconnect
    print("simulating unplug...")
    world.unplugged.set()
    time.sleep(2.5)
    statuses = [d["status"] for _, k, d in events if k == "camera"]
    if "reconnecting" not in statuses:
        failures.append("no reconnecting status after unplug")
    _, vimg = FakeOBSState.latest()
    if vimg is None or float(vimg.mean()) > 60:
        failures.append("virtual camera did not switch to the waiting card while unplugged")
    n_before = len(frames)
    world.unplugged.clear()
    t0 = time.perf_counter()
    while len(frames) == n_before and time.perf_counter() - t0 < 10:
        time.sleep(0.1)
    if len(frames) == n_before:
        failures.append("camera did not recover")
    else:
        print(f"recovered after {time.perf_counter() - t0:.2f}s")

    # split view packets carry both images
    last = frames[-1]
    if last.original is None or last.main.shape != last.original.shape:
        failures.append("split view packet malformed")
    cv2.imwrite(str(out_dir / "last_main.jpg"), cv2.cvtColor(last.main, cv2.COLOR_BGRA2BGR))
    eng.stop()
    time.sleep(0.6)
    _, vimg = FakeOBSState.latest()
    cv2.imwrite(str(out_dir / "vcam_paused.jpg"), vimg)
    if float(vimg.mean()) > 60:
        failures.append("virtual camera did not show the paused card after stop")
    ae = eng.pipeline.async_enhancer if eng.pipeline is not None else None
    eng.shutdown()
    if FakeOBSState.open_count != 0 or eng.vcam.state != "off":
        failures.append("virtual camera not released on shutdown")
    if ae is not None and ae._thread is not None and ae._thread.is_alive():
        failures.append("enhancer thread still running after shutdown")
    print("output dir:", out_dir)
    if failures:
        print("FAILURES:", *failures, sep="\n  ")
        return 1
    print("ALL ENGINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
