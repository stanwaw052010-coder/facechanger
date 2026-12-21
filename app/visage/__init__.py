"""Visage Live - real-time webcam face swapping, processed locally."""

import os as _os

# Set before OpenCV is first imported anywhere: keep it quiet when probing
# camera indices that do not exist, and avoid the multi-second Media
# Foundation camera-open delay seen on some Windows PCs.
_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
# GPUs newer than a CUDA build (e.g. RTX 50 with the CUDA 12 build) run its
# kernels through driver JIT compilation. A large cache keeps the compiled code
# between launches instead of recompiling at every start (limit is 4 GiB).
_os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))

APP_NAME = "Visage Live"
APP_ID = "VisageLive"
ORG_NAME = "VisageLive"
__version__ = "1.3.2"
