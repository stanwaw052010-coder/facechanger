"""ONNX Runtime execution-provider discovery and session creation.

Handles three device classes:

* ``cuda``     - NVIDIA GPUs through onnxruntime-gpu (CUDA + cuDNN). The CUDA
                 and cuDNN DLLs are loaded from the ``nvidia-*`` pip wheels via
                 ``onnxruntime.preload_dlls()`` so no CUDA Toolkit install is
                 needed - only an up-to-date NVIDIA driver.
* ``directml`` - Any DirectX 12 GPU on Windows (AMD / Intel / NVIDIA) through
                 onnxruntime-directml.
* ``cpu``      - Always available fallback.

A provider being *listed* by onnxruntime does not mean it *works* (missing
DLLs make onnxruntime silently fall back to CPU), so every GPU device is
probed by building a tiny model and checking which provider actually ran it.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
import threading
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

_lock = threading.Lock()
_preloaded = False
_vc_loaded = False
_probe_cache: dict[str, "DeviceInfo"] = {}


@dataclass
class DeviceInfo:
    key: str                     # "cuda" | "directml" | "cpu"
    label: str                   # human readable
    available: bool              # provider compiled into the installed onnxruntime
    working: bool = False        # probe succeeded
    detail: str = ""             # GPU name or failure reason
    providers: list = field(default_factory=list)

    @property
    def is_gpu(self) -> bool:
        return self.key in ("cuda", "directml")


_PROVIDER_FOR = {
    "cuda": "CUDAExecutionProvider",
    "directml": "DmlExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


def load_vc_runtime() -> None:
    """onnxruntime needs msvcp140.dll but does not bring it along, and a clean
    Windows has none: the import then fails and a working GPU looks broken.
    Qt for Python ships a current copy, so load that one first. Windows then
    uses it for every library that asks for the same name."""
    global _vc_loaded
    if _vc_loaded or sys.platform != "win32":
        return
    _vc_loaded = True
    import ctypes
    import importlib.util

    spec = importlib.util.find_spec("shiboken6")
    for folder in (spec.submodule_search_locations or ()) if spec else ():
        for name in ("msvcp140.dll", "msvcp140_1.dll"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                try:
                    ctypes.WinDLL(path)
                except OSError as exc:
                    log.warning("Could not load %s: %s", path, exc)


def _ort():
    load_vc_runtime()
    import onnxruntime as ort  # imported lazily so the UI can start without it

    return ort


def preload_gpu_libraries() -> None:
    """Load CUDA/cuDNN DLLs shipped as pip wheels (onnxruntime >= 1.21)."""
    global _preloaded
    with _lock:
        if _preloaded:
            return
        _preloaded = True
    ort = _ort()
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
            log.info("Preloaded CUDA/cuDNN libraries from pip packages")
        except Exception as exc:  # pragma: no cover - depends on the machine
            log.warning("onnxruntime.preload_dlls() failed: %s", exc)


def onnxruntime_version() -> str:
    try:
        return _ort().__version__
    except Exception:
        return "not installed"


def nvidia_gpu_name() -> str:
    from . import nvidia

    info = nvidia.query(timeout=5.0)
    if not info:
        return ""
    return f"{info['name']} (driver {info['driver'] or '?'})"


def provider_config(key: str, device_id: int = 0) -> list:
    """The ``providers`` argument for an InferenceSession on ``key``."""
    if key == "cuda":
        return [
            ("CUDAExecutionProvider", {
                "device_id": device_id,
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "arena_extend_strategy": "kSameAsRequested",
                "do_copy_in_default_stream": True,
            }),
            "CPUExecutionProvider",
        ]
    if key == "directml":
        return [("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def cpu_threads(role: str) -> int:
    """Intra-op thread budget on CPU. The light per-frame models (detector,
    landmarks) and the heavy generator run concurrently in motion-compensated
    mode, so they get separate budgets instead of each grabbing every core.
    "background" (the face enhancer, which runs beside the frame loop) gets
    half of the cores."""
    n = os.cpu_count() or 4
    if role == "light":
        return max(1, min(4, n // 2))
    if role == "background":
        return max(1, n // 2)
    return max(1, n - 1) if n <= 8 else max(1, n - 2)


def session_options(key: str, role: str = "heavy"):
    ort = _ort()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3  # errors only
    if key == "cpu":
        so.intra_op_num_threads = cpu_threads(role)
        # Busy-waiting threads would steal cores from the other sessions.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    else:
        # On a GPU only the odd shape or post-processing node runs on the CPU.
        # A small pool that does not busy-wait leaves the cores to the camera
        # decoder, the compositing code and the UI. By default every core would
        # spin after each inference, which slows the rest of the frame down.
        so.intra_op_num_threads = 2
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if key == "directml":
        # Required by the DirectML provider.
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return so


class LockedSession:
    """An InferenceSession that runs one inference at a time.

    The DirectML provider does not allow two threads to run the same session
    at once: it can hang the GPU or crash the process. That can happen here
    for a moment, e.g. when motion-compensated mode is switched off while its
    background thread is still swapping a face. CUDA and CPU sessions allow
    it, but one run at a time costs them nothing either: the GPU works
    through the runs one by one anyway."""

    def __init__(self, sess):
        self._sess = sess
        self._lock = threading.Lock()

    def run(self, *args, **kwargs):
        with self._lock:
            return self._sess.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._sess, name)


def create_session(model_path: str, key: str, role: str = "heavy"):
    """Create an InferenceSession on ``key`` and verify the provider used.
    ``role`` is "light" for small per-frame models, "heavy" otherwise."""
    ort = _ort()
    if key != "cpu":
        preload_gpu_libraries()
    sess = ort.InferenceSession(
        model_path, sess_options=session_options(key, role), providers=provider_config(key)
    )
    wanted = _PROVIDER_FOR[key]
    if wanted not in sess.get_providers():
        raise RuntimeError(
            f"{wanted} could not be initialised for {os.path.basename(model_path)}; "
            f"onnxruntime fell back to {sess.get_providers()}"
        )
    return LockedSession(sess)


def _tiny_model_bytes() -> bytes:
    """A 1-node Conv model used to check that a provider really executes."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.ones((4, 3, 3, 3), np.float32), name="w")
    node = helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])
    graph = helper.make_graph(
        [node], "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 16, 16])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


def probe_device(key: str, force: bool = False) -> DeviceInfo:
    """Check whether ``key`` is usable. Results are cached."""
    if not force and key in _probe_cache:
        return _probe_cache[key]
    labels = {"cuda": "NVIDIA CUDA", "directml": "DirectML GPU", "cpu": "CPU"}
    info = DeviceInfo(key=key, label=labels[key], available=False)
    try:
        ort = _ort()
    except Exception as exc:
        info.detail = f"onnxruntime not installed ({exc})"
        _probe_cache[key] = info
        return info

    info.available = _PROVIDER_FOR[key] in ort.get_available_providers()
    if not info.available:
        info.detail = {
            "cuda": "Install onnxruntime-gpu to enable CUDA",
            "directml": "Install onnxruntime-directml to enable DirectML",
            "cpu": "",
        }[key]
        _probe_cache[key] = info
        return info

    if key == "cpu":
        info.working = True
        info.detail = platform.processor() or platform.machine()
        info.providers = provider_config("cpu")
        _probe_cache[key] = info
        return info

    try:
        import numpy as np

        preload_gpu_libraries()
        sess = ort.InferenceSession(
            _tiny_model_bytes(), sess_options=session_options(key),
            providers=provider_config(key),
        )
        if _PROVIDER_FOR[key] not in sess.get_providers():
            raise RuntimeError("provider failed to initialise (missing GPU libraries?)")
        sess.run(None, {"x": np.ones((1, 3, 16, 16), np.float32)})
        info.working = True
        info.providers = provider_config(key)
        info.detail = nvidia_gpu_name() if key == "cuda" else "DirectX 12 adapter 0"
    except Exception as exc:
        info.working = False
        msg = str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)
        info.detail = msg[:300]
        log.warning("Device probe failed for %s: %s", key, msg)
    _probe_cache[key] = info
    return info


def probe_all(force: bool = False) -> list[DeviceInfo]:
    return [probe_device(k, force) for k in ("cuda", "directml", "cpu")]


def best_device(devices: list[DeviceInfo] | None = None) -> str:
    devices = devices or probe_all()
    for d in devices:
        if d.working:
            return d.key
    return "cpu"
