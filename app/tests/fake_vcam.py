"""Test-only pyvirtualcam backend that behaves like the OBS virtual camera.

It enforces a single writer (like OBS's shared-memory queue), can pretend
that OBS is not installed or that the device is busy, and records every frame
it receives so tests can check what viewers would see.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pyvirtualcam

BACKEND_NAME = "fake_obs"


class FakeOBSState:
    lock = threading.Lock()
    installed = True
    busy = False             # e.g. OBS's own "Start Virtual Camera" is on
    open_count = 0           # writers currently open
    opens = []               # (width, height, fps) per successful open
    frames: list = []        # (t, HxWx3 BGR) - newest kept
    sent = 0
    max_keep = 8

    @classmethod
    def reset(cls):
        with cls.lock:
            cls.installed, cls.busy, cls.open_count = True, False, 0
            cls.opens, cls.frames, cls.sent = [], [], 0

    @classmethod
    def latest(cls):
        with cls.lock:
            return cls.frames[-1] if cls.frames else (0.0, None)


class FakeOBSCamera:
    def __init__(self, *, width, height, fps, fourcc, device, **kw):
        st = FakeOBSState
        if not st.installed:
            raise RuntimeError("OBS Virtual Camera device not found! Did you install OBS?")
        with st.lock:
            if st.busy or st.open_count:
                raise RuntimeError("virtual camera output could not be started")
            st.open_count += 1
            st.opens.append((width, height, fps))
        self.w, self.h = width, height
        self.closed = False

    def close(self):
        with FakeOBSState.lock:
            FakeOBSState.open_count -= 1
        self.closed = True

    def send(self, frame: np.ndarray):
        img = frame.reshape(self.h, self.w, 3).copy()
        st = FakeOBSState
        with st.lock:
            st.sent += 1
            st.frames.append((time.perf_counter(), img))
            del st.frames[:-st.max_keep]

    def device(self):
        return "OBS Virtual Camera"

    def native_fourcc(self):
        return None


def install():
    pyvirtualcam.register_backend(BACKEND_NAME, FakeOBSCamera)
    FakeOBSState.reset()
    return BACKEND_NAME
