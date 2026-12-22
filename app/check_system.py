"""Diagnostics: python check_system.py

Prints everything needed to troubleshoot an installation: Python, packages,
ONNX Runtime providers (with a real GPU test), cameras and models.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
import time
from pathlib import Path


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def camera_speed_test(cams, problems: list) -> None:
    """Open the first real webcam at 1280x720 the way the app does and measure
    how many frames per second it really delivers."""
    from visage.engine.camera import CameraStream
    from visage.engine.virtualcam import is_virtual_camera_name

    real = [c for c in cams if not is_virtual_camera_name(c.name)]
    if not real:
        return
    cam = real[0]
    print(f"  Frame rate test on [{cam.index}] {cam.label} at 1280x720 (about 6 s)...")
    stream = CameraStream(cam.index, 1280, 720, 30, mirror=False)
    stream.start()
    try:
        deadline = time.perf_counter() + 12.0
        while time.perf_counter() < deadline and stream.status != "live":
            time.sleep(0.1)
        if stream.status != "live":
            print("  could not open it - is it in use by another app?")
            return
        time.sleep(5.0)  # let auto exposure settle, then measure the last 30 frames
        fps = stream.measured_fps
        w, h = stream.actual_size
        fmt = stream.format_name or "format unknown"
        print(f"  {w}x{h} {fmt} via {stream.backend_name}: {fps:.1f} fps delivered by the camera")
        if fps < 20:
            if stream.format_name and stream.format_name != "MJPG" and w >= 1280:
                problems.append(f"The webcam delivers only {fps:.1f} fps at {w}x{h}: it has no "
                                "compressed mode at this size. Choose 640 x 480 in the app.")
            else:
                problems.append(f"The webcam itself delivers only {fps:.1f} fps - usually dim "
                                "light (longer exposure). Add light or turn off low-light "
                                "compensation in Camera settings in the app.")
    finally:
        stream.stop()


def main() -> int:
    problems = []
    section("System")
    print(f"Python      {sys.version.split()[0]} ({platform.architecture()[0]}) at {sys.executable}")
    print(f"OS          {platform.platform()}")
    if not ((3, 11) <= sys.version_info[:2] <= (3, 14)):
        problems.append("Python 3.11 - 3.13 is required (3.12 recommended)")
    root = Path(__file__).resolve().parent
    try:
        free = shutil.disk_usage(root).free
        print(f"Disk        {free / 2 ** 30:.1f} GB free on {root.anchor or root}")
        if free < 2 ** 30:
            problems.append("Less than 1 GB of free disk space - model downloads and recordings can fail")
    except OSError:
        pass
    if "onedrive" in str(root).lower():
        print(f"Folder      {root}  (inside OneDrive)")
        problems.append("The app folder is inside OneDrive - move it out (e.g. to C:\\VisageLive)")

    section("Packages")
    import visage  # noqa: F401  (sets OpenCV environment options before cv2 loads)

    for mod, name in (("numpy", "numpy"), ("cv2", "opencv"), ("PySide6", "PySide6"),
                      ("onnx", "onnx"), ("onnxruntime", "onnxruntime")):
        try:
            m = importlib.import_module(mod)
            print(f"{name:<12}{getattr(m, '__version__', '?')}")
        except Exception as exc:
            print(f"{name:<12}MISSING ({exc})")
            problems.append(f"{name} is not installed")
    if sys.platform.startswith("win"):
        try:
            importlib.import_module("pygrabber")
            print("pygrabber   ok (camera names)")
        except Exception:
            print("pygrabber   missing - cameras will be shown as 'Camera 0', 'Camera 1'...")

    section("Compute devices")
    try:
        from visage.engine import providers

        providers.load_vc_runtime()
        import onnxruntime as ort

        print("Providers compiled in:", ", ".join(ort.get_available_providers()))
        gpu = providers.nvidia_gpu_name()
        print("NVIDIA GPU:", gpu or "none detected (nvidia-smi not found)")
        for d in providers.probe_all():
            state = "WORKING" if d.working else ("available but FAILED" if d.available else "not installed")
            print(f"  {d.label:<14} {state:<22} {d.detail}")
        best = providers.best_device()
        print("Best device:", best)
        if gpu and best == "cpu":
            problems.append("An NVIDIA GPU is present but CUDA is not working - re-run install.bat "
                            "or update the NVIDIA driver")
    except Exception as exc:
        print("Could not query ONNX Runtime:", exc)

    section("Cameras")
    try:
        from visage.engine.camera import list_cameras

        cams = list_cameras()
        for c in cams:
            print(f"  [{c.index}] {c.label}")
        if not cams:
            print("  none found")
            problems.append("No webcam detected")
        else:
            camera_speed_test(cams, problems)
    except Exception as exc:
        print("Camera enumeration failed:", exc)

    section("Virtual camera (streaming / calls)")
    try:
        from visage.engine.virtualcam import library_available, obs_virtualcam_installed

        ok, why = library_available()
        if not ok:
            print(" ", why)
            problems.append("pyvirtualcam missing - the Virtual Cam button will not work")
        else:
            import pyvirtualcam

            print(f"  pyvirtualcam {getattr(pyvirtualcam, '__version__', 'ok')}")
            obs = obs_virtualcam_installed()
            if obs is True:
                print("  OBS Virtual Camera: installed")
            elif obs is False:
                print("  OBS Virtual Camera: NOT installed - install OBS Studio (free) from "
                      "https://obsproject.com/download to stream or video-call with the swapped face")
            elif sys.platform.startswith("linux"):
                import glob

                print("  v4l2loopback devices:", ", ".join(
                    d for d in sorted(glob.glob("/sys/devices/virtual/video4linux/video*"))) or
                    "none (sudo modprobe v4l2loopback devices=1 exclusive_caps=1)")
            else:
                print("  macOS: uses the OBS Virtual Camera (OBS 30 or newer)")
    except Exception as exc:
        print("Virtual camera check failed:", exc)

    section("Models")
    try:
        from visage.engine import models as M
        from visage.engine.paths import models_dir

        print("Folder:", models_dir())
        for key, st in M.all_status().items():
            print(f"  {'installed' if st.installed else 'missing  '}  {st.package.title}")
        if not M.required_ready():
            problems.append("Required models missing - run download_models.py or use the Models "
                            "button in the app")
    except Exception as exc:
        print("Model check failed:", exc)

    section("Speed test")
    try:
        from visage.engine import models as M

        if M.required_ready():
            import numpy as np

            from visage.engine import providers
            from visage.engine.pipeline import FaceSwapPipeline

            dev = providers.best_device()
            pipe = FaceSwapPipeline(dev)
            pipe.warmup()
            frame = np.full((720, 1280, 3), 120, np.uint8)
            kps = np.array([[590, 330], [690, 330], [640, 390], [600, 440], [680, 440]], np.float32)
            lat = pipe.swapper.latent(np.ones(512, np.float32) / np.sqrt(512))
            n = 20 if dev != "cpu" else 3
            t0 = time.perf_counter()
            for _ in range(n):
                pipe.detector.detect(frame, 0.5, 320)
            det_ms = (time.perf_counter() - t0) / n * 1000
            t0 = time.perf_counter()
            for _ in range(n):
                pipe.swapper.swap(frame, kps, lat, 1)
            swap_ms = (time.perf_counter() - t0) / n * 1000
            est = 1000.0 / (det_ms + swap_ms + 4.0)
            print(f"Device {dev}: detection {det_ms:.1f} ms, face swap {swap_ms:.1f} ms "
                  f"-> about {min(est, 60):.0f} FPS for one face")
        else:
            print("skipped (models missing)")
    except Exception as exc:
        print("Speed test failed:", exc)

    section("Summary")
    if problems:
        for p in problems:
            print(" !", p)
        return 1
    print("Everything looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
