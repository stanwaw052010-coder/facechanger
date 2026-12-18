"""Qt bridge for the GUI-free engine.

Engine callbacks arrive on worker threads; emitting a Qt signal from there
queues delivery onto the GUI thread. Frames use a "latest wins" slot so a
slow paint can never build up a backlog (which would add latency).
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal

from ..engine.runtime import FramePacket, ProcessingEngine


class EngineBridge(QObject):
    frameReady = Signal()
    event = Signal(str, dict)
    referenceAnalyzed = Signal(object, str, object, str)   # faces, error, image, path
    devicesProbed = Signal(object)
    camerasListed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._pending = False
        self.engine = ProcessingEngine(self._on_frame, self._on_event)

    # called from worker threads
    def _on_frame(self, packet: FramePacket) -> None:
        with self._lock:
            self._latest = packet
            if self._pending:
                return
            self._pending = True
        self.frameReady.emit()

    def _on_event(self, kind: str, data: dict) -> None:
        self.event.emit(kind, dict(data))

    # called on the GUI thread
    def take_frame(self) -> FramePacket | None:
        with self._lock:
            pkt, self._latest = self._latest, None
            self._pending = False
        return pkt

    def analyze_reference(self, path: str) -> None:
        self.engine.analyze_reference(
            path, lambda faces, err, img: self.referenceAnalyzed.emit(faces, err or "", img, path))

    def probe_devices(self) -> None:
        def work():
            from ..engine import providers

            try:
                devs = providers.probe_all()
            except Exception as exc:  # pragma: no cover
                devs = []
                self.event.emit("error", {"message": f"Device detection failed: {exc}"})
            self.devicesProbed.emit(devs)

        threading.Thread(target=work, name="device-probe", daemon=True).start()

    def list_cameras(self, skip: set[int] | None = None) -> None:
        def work():
            from ..engine.camera import list_cameras

            try:
                cams = list_cameras(skip=skip)
            except Exception:
                cams = []
            self.camerasListed.emit(cams)

        threading.Thread(target=work, name="camera-list", daemon=True).start()
