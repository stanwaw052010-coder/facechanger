"""Main application window."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
from PySide6.QtCore import QEasingCurve, QSettings, QSize, Qt, QTimer, QUrl, QVariantAnimation
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QShortcut, QStandardItemModel
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QGraphicsDropShadowEffect,
                               QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, watchdog
from ..engine import models as M
from ..engine.camera import IS_WIN
from ..engine.paths import default_output_dir
from ..engine.pipeline import ReferenceFace
from ..engine.virtualcam import OBS_DOWNLOAD_URL, is_virtual_camera_name
from . import icons, theme
from .bridge import EngineBridge
from .dialogs import ModelManagerDialog, ResponsibleUseDialog, open_in_file_manager
from .preview import PreviewWidget
from .reference_panel import ReferencePanel
from .widgets import (CollapsibleSection, ElidedLabel, SegmentedControl, SliderRow, StatusChip,
                      Toast, ToggleRow, icon_button, label)

log = logging.getLogger(__name__)

RESOLUTIONS = [("640 × 480", 640, 480), ("1280 × 720  (HD)", 1280, 720),
               ("1920 × 1080  (Full HD)", 1920, 1080)]
DET_SIZES = [("256 px · fastest", 256), ("320 px · balanced", 320), ("480 px · far faces", 480),
             ("640 px · most accurate", 640)]
VIEW_MODES = ["swapped", "original", "split"]
pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(icons.app_icon())
        self.resize(1440, 900)
        self.setMinimumSize(1080, 680)
        self.qs = QSettings()
        self.bridge = EngineBridge(self)
        self.engine = self.bridge.engine
        self.devices = []
        self.cameras = []
        self.ref_faces: list[ReferenceFace] = []
        self.ref_image_small = None
        self.ref_scale = 1.0
        self.history: list[ReferenceFace] = []
        self._history_images: dict[int, tuple] = {}
        self.selected_ref: Optional[ReferenceFace] = None
        self.output_dir = Path(self.qs.value("output/dir", str(default_output_dir())))
        self._last_metrics = 0.0
        self._camera_status = "stopped"
        self._pipeline_msg = ""
        self._manager: Optional[ModelManagerDialog] = None
        self._closing = False
        self._vcam_last_error = ""
        self._vcam_announced = False
        self._metrics_compact = False
        self._behind_since = 0.0
        self._fast_since = 0.0
        self._speed_grace_until = 0.0   # no speed decisions while things warm up
        self._async_auto = False        # motion-compensated mode was turned on by the app
        self._async_auto_off_used = False
        # The hang detector (watchdog.py) notices when the UI thread stops ticking.
        self._ui_beat = QTimer(self)
        self._ui_beat.timeout.connect(lambda: watchdog.beat("ui"))
        self._ui_beat.start(500)
        watchdog.beat("ui")
        self._narrow = False
        self._subtitle_text = "Processed locally - nothing leaves this computer"

        self._build()
        self._restore()
        self._wire()
        self.bridge.probe_devices()
        self.bridge.list_cameras()
        self._refresh_models_chip()
        self._update_hint()

    # =============================================================== layout
    def _build(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        root.addWidget(self._build_main(), 1)
        self.setCentralWidget(central)
        self.toast = Toast(central, anchor=self.preview)
        for combo in (self.camera_combo, self.res_combo, self.device_combo, self.det_size):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(356)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(20, 18, 20, 12)
        head.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(icons.logo(36))
        head.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label(APP_NAME, "appTitle"))
        names.addWidget(label("Real-time face swap · runs locally", "subtitle"))
        head.addLayout(names, 1)
        lay.addLayout(head)

        scroll = QScrollArea()
        scroll.setObjectName("sidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(14, 4, 10, 14)
        il.setSpacing(12)

        # ---- camera
        cam = CollapsibleSection("Camera", "camera")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.camera_combo = QComboBox()
        self.camera_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.camera_combo.addItem("Searching for cameras...")
        row.addWidget(self.camera_combo, 1)
        self.camera_refresh = icon_button("refresh", "Rescan cameras")
        row.addWidget(self.camera_refresh)
        cam.addWidget(label("Webcam"))
        cam.addLayout(row)
        cam.addWidget(label("Capture & output resolution"))
        self.res_combo = QComboBox()
        for text, *_ in RESOLUTIONS:
            self.res_combo.addItem(text)
        cam.addWidget(self.res_combo)
        self.mirror_row = ToggleRow("Mirror image", "Flip horizontally, like a mirror", True)
        cam.addWidget(self.mirror_row)
        self.lowlight_row = ToggleRow(
            "Low-light mode", "Keeps 30 FPS in a dim room: short exposure, brightened by the app",
            False)
        cam.addWidget(self.lowlight_row)
        self.cam_settings_btn = QPushButton("  Camera settings")
        self.cam_settings_btn.setObjectName("ghost")
        self.cam_settings_btn.setIcon(icons.icon("sliders", theme.TEXT_MUTED))
        self.cam_settings_btn.setToolTip(
            "Opens your webcam driver's own settings: exposure, brightness, low-light "
            "compensation.\nMany webcams drop to 7-15 FPS in dim light; turning off low-light "
            "compensation (or automatic exposure) keeps them at 30 FPS.")
        self.cam_settings_btn.setEnabled(False)
        self.cam_settings_btn.setVisible(IS_WIN)  # DirectShow property pages are Windows-only
        cam.addWidget(self.cam_settings_btn)
        il.addWidget(cam)

        # ---- reference
        ref = CollapsibleSection("Reference face", "face")
        self.ref_panel = ReferencePanel()
        ref.addWidget(self.ref_panel)
        il.addWidget(ref)

        # ---- virtual camera (streaming / calls)
        vc = CollapsibleSection("Virtual camera", "broadcast")
        self.vcam_row = ToggleRow("Send to virtual camera",
                                  "Shows up as “OBS Virtual Camera” in OBS, Discord, Zoom, "
                                  "Telegram and browsers", False)
        vc.addWidget(self.vcam_row)
        self.vcam_status = label("", "hint", wrap=True)
        self.vcam_status.setVisible(False)
        vc.addWidget(self.vcam_status)
        self.obs_btn = QPushButton("  Get OBS Studio (free)")
        self.obs_btn.setIcon(icons.icon("external", theme.TEXT_MUTED))
        self.obs_btn.setToolTip(OBS_DOWNLOAD_URL)
        self.obs_btn.setVisible(False)
        vc.addWidget(self.obs_btn)
        self.shield_row = ToggleRow("Face shield",
                                    "Blur the picture instead of ever showing your real face "
                                    "when the swap can't keep up. Other faces in view "
                                    "are blurred too", True)
        vc.addWidget(self.shield_row)
        self.vmirror_row = ToggleRow("Mirror for viewers",
                                     "Off: viewers see you the right way round, like in calls",
                                     False)
        vc.addWidget(self.vmirror_row)
        vc.addWidget(label("In your streaming or call app, pick “OBS Virtual Camera” as the "
                           "camera instead of your webcam.", "hint", wrap=True))
        il.addWidget(vc)

        # ---- face swap
        sw = CollapsibleSection("Face swap", "sliders")
        self.swap_row = ToggleRow("Face swap", "Turn off to preview your camera unprocessed", True)
        sw.addWidget(self.swap_row)
        self.blend = SliderRow("Blend strength", 0, 1, 1.0, 0.01, pct,
                               "How strongly the reference face replaces yours")
        sw.addWidget(self.blend)
        self.color = SliderRow("Skin & lighting match", 0, 1, 0.6, 0.01, pct,
                               "Match the swapped face's colour and contrast to your camera lighting")
        sw.addWidget(self.color)
        self.sharp = SliderRow("Sharpness", 0, 1, 0.25, 0.01, pct)
        sw.addWidget(self.sharp)
        self.soft = SliderRow("Edge softness", 0, 1, 0.5, 0.01, pct,
                              "Feathering of the blend boundary")
        sw.addWidget(self.soft)
        self.precise_row = ToggleRow("Precise face mask", "Follow your face outline (106 landmarks)", True)
        sw.addWidget(self.precise_row)
        self.mouth_row = ToggleRow("Keep my mouth", "Show your real teeth and tongue when talking", False)
        sw.addWidget(self.mouth_row)
        self.all_row = ToggleRow("Swap every face", "Otherwise one face is swapped, and it stays the same person", False)
        sw.addWidget(self.all_row)
        self.boost_row = ToggleRow("High detail (256 px)",
                                  "About 40% sharper face, 4× the GPU work · on by itself "
                                  "with NVIDIA when the GPU keeps up", False)
        sw.addWidget(self.boost_row)
        self.enh_row = ToggleRow("Face enhancer (GFPGAN)",
                                 "Restores fine detail · runs beside the video, so it does not "
                                 "lower the FPS · GPU recommended", False)
        sw.addWidget(self.enh_row)
        self.enh_strength = SliderRow("Enhancer strength", 0, 1, 0.6, 0.01, pct)
        self.enh_strength.setVisible(False)
        sw.addWidget(self.enh_strength)
        il.addWidget(sw)

        # ---- performance
        perf = CollapsibleSection("Performance", "gauge")
        perf.addWidget(label("Compute device"))
        self.device_combo = QComboBox()
        self.device_combo.addItem("Detecting hardware...")
        perf.addWidget(self.device_combo)
        self.device_hint = label("", "hint", wrap=True)
        perf.addWidget(self.device_hint)
        self.det_conf = SliderRow("Face detection confidence", 0.1, 0.9, 0.5, 0.01,
                                  lambda v: f"{v:.2f}",
                                  "Higher = fewer false detections, lower = finds harder faces")
        perf.addWidget(self.det_conf)
        perf.addWidget(label("Detection resolution"))
        self.det_size = QComboBox()
        for text, _ in DET_SIZES:
            self.det_size.addItem(text)
        perf.addWidget(self.det_size)
        self.stability = SliderRow("Tracking stability", 0, 1, 0.5, 0.01, pct,
                                   "Steadies head position, expression and skin texture. "
                                   "Higher = steadier, lower = snappier")
        perf.addWidget(self.stability)
        self.async_row = ToggleRow("Motion-compensated mode",
                                   "Keeps tracking smooth on slow hardware; the face itself "
                                   "updates as fast as your device allows", False)
        perf.addWidget(self.async_row)
        self.overlay_row = ToggleRow("Show tracking overlay", "Draw detected landmarks", False)
        perf.addWidget(self.overlay_row)
        il.addWidget(perf)

        # ---- output
        out = CollapsibleSection("Output", "folder", expanded=False)
        out.addWidget(label("Screenshots & recordings folder"))
        self.out_btn = QPushButton()
        self.out_btn.setIcon(icons.icon("folder", theme.TEXT_MUTED))
        self.out_btn.setStyleSheet("text-align: left; padding-left: 10px; font-weight: 500;")
        out.addWidget(self.out_btn)
        open_out = QPushButton("  Open folder")
        open_out.setObjectName("ghost")
        open_out.setIcon(icons.icon("folder", theme.TEXT_MUTED))
        open_out.clicked.connect(lambda: open_in_file_manager(self._ensure_output_dir()))
        out.addWidget(open_out)
        self.label_row = ToggleRow("AI-generated label",
                                   "Small “AI-generated face” tag on screenshots, recordings and "
                                   "the virtual camera", True)
        out.addWidget(self.label_row)
        il.addWidget(out)
        il.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)

        foot = QHBoxLayout()
        foot.setContentsMargins(14, 10, 14, 14)
        self.models_btn = QPushButton("  Models")
        self.models_btn.setIcon(icons.icon("cube", theme.TEXT_MUTED))
        self.models_btn.setObjectName("ghost")
        foot.addWidget(self.models_btn)
        foot.addStretch(1)
        foot.addWidget(label(f"v{__version__}", "hint"))
        lay.addLayout(foot)
        return side

    def _build_main(self) -> QWidget:
        main = QWidget()
        lay = QVBoxLayout(main)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(14)

        top = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("Live preview", "pageTitle"))
        self.subtitle = ElidedLabel(self._subtitle_text, "hint")
        titles.addWidget(self.subtitle)
        top.addLayout(titles, 1)
        self.chip_camera = StatusChip("Camera off")
        self.chip_vcam = StatusChip("Virtual cam", theme.ACCENT)
        self.chip_vcam.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chip_vcam.setVisible(False)
        self.chip_device = StatusChip("Detecting hardware", theme.ACCENT)
        self.chip_models = StatusChip("Models")
        self.chip_models.setCursor(Qt.CursorShape.PointingHandCursor)
        for c in (self.chip_camera, self.chip_vcam, self.chip_device, self.chip_models):
            top.addWidget(c)
        lay.addLayout(top)

        self.preview = PreviewWidget()
        lay.addWidget(self.preview, 1)

        bar = QFrame()
        bar.setObjectName("controlBar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.setSpacing(10)
        self.view_seg = SegmentedControl([("face", "Swapped"), ("eye", "Original"),
                                          ("split", "Compare")])
        bl.addWidget(self.view_seg)
        self.metrics = label("", "metrics")
        self.metrics.setMinimumWidth(120)
        bl.addWidget(self.metrics, 1)
        bl.addStretch(0)  # keeps the buttons right-aligned when the metrics are hidden
        self.shot_btn = QPushButton("  Screenshot")
        self.shot_btn.setObjectName("tool")
        self.shot_btn.setIcon(icons.icon("shot"))
        self.shot_btn.setIconSize(QSize(17, 17))
        self.shot_btn.setToolTip("Save the current frame (Ctrl+S)")
        bl.addWidget(self.shot_btn)
        self.rec_btn = QPushButton("  Record")
        self.rec_btn.setObjectName("tool")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setIcon(icons.icon("record", "#ff6b7a"))
        self.rec_btn.setIconSize(QSize(17, 17))
        self.rec_btn.setToolTip("Record the processed video to MP4 (Ctrl+R)")
        bl.addWidget(self.rec_btn)
        self.vcam_btn = QPushButton("  Virtual Cam")
        self.vcam_btn.setObjectName("toolAccent")
        self.vcam_btn.setCheckable(True)
        self.vcam_btn.setIcon(icons.icon("broadcast", "#aab3ff"))
        self.vcam_btn.setIconSize(QSize(17, 17))
        self.vcam_btn.setToolTip("Send the processed video to the virtual webcam "
                                 "“OBS Virtual Camera” for streams and calls (Ctrl+B)")
        bl.addWidget(self.vcam_btn)
        self.start_btn = QPushButton("  Start Camera")
        self.start_btn.setObjectName("primary")
        self.start_btn.setIcon(icons.icon("play", "#ffffff"))
        self.start_btn.setIconSize(QSize(16, 16))
        self.start_btn.setMinimumWidth(170)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.setToolTip("Start or stop the camera (Space)")
        self._glow = QGraphicsDropShadowEffect(self.start_btn)
        self._glow.setOffset(0, 0)
        self._glow.setBlurRadius(26)
        self._glow.setColor(QColor(109, 124, 255, 130))
        self.start_btn.setGraphicsEffect(self._glow)
        self._glow_anim = QVariantAnimation(self)
        self._glow_anim.setStartValue(14.0)
        self._glow_anim.setKeyValueAt(0.5, 34.0)
        self._glow_anim.setEndValue(14.0)
        self._glow_anim.setDuration(2400)
        self._glow_anim.setLoopCount(-1)
        self._glow_anim.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._glow_anim.valueChanged.connect(lambda v: self._glow.setBlurRadius(float(v)))
        self._glow_anim.start()
        bl.addWidget(self.start_btn)
        lay.addWidget(bar)
        self._set_capture_buttons(False)
        return main

    # ============================================================ settings
    def _restore(self) -> None:
        q = self.qs
        self.res_combo.setCurrentIndex(int(q.value("camera/resolution", 1)))
        self.mirror_row.setChecked(q.value("camera/mirror", True, bool))
        self.lowlight_row.setChecked(q.value("camera/lowlight", False, bool))
        self.engine.set_low_light(self.lowlight_row.isChecked())
        self.swap_row.setChecked(q.value("swap/enabled", True, bool))
        self.blend.setValue(float(q.value("swap/blend", 1.0)))
        self.color.setValue(float(q.value("swap/color", 0.6)))
        self.sharp.setValue(float(q.value("swap/sharpness", 0.25)))
        self.soft.setValue(float(q.value("swap/softness", 0.5)))
        self.precise_row.setChecked(q.value("swap/precise", True, bool))
        self.mouth_row.setChecked(q.value("swap/mouth", False, bool))
        self.all_row.setChecked(q.value("swap/all", False, bool))
        self.boost_row.setChecked(q.value("swap/boost", False, bool))
        self.enh_strength.setValue(float(q.value("swap/enhance_strength", 0.6)))
        if q.value("swap/enhance", False, bool) and \
                M.package_status(M.PACKAGE_BY_KEY["gfpgan"]).installed:
            self.enh_row.setChecked(True)
            self.enh_strength.setVisible(True)
        self.det_conf.setValue(float(q.value("perf/det_conf", 0.5)))
        sizes = [s for _, s in DET_SIZES]
        det = int(q.value("perf/det_size", 320))
        self.det_size.setCurrentIndex(sizes.index(det) if det in sizes else 1)
        self.stability.setValue(float(q.value("perf/stability", 0.5)))
        self.overlay_row.setChecked(q.value("perf/overlay", False, bool))
        self.label_row.setChecked(q.value("output/label", True, bool))
        self.shield_row.setChecked(q.value("swap/shield", True, bool))
        self.vmirror_row.setChecked(q.value("vcam/mirror", False, bool))
        self.engine.vcam_mirror = self.vmirror_row.isChecked()
        if q.value("vcam/enabled", False, bool):
            QTimer.singleShot(0, lambda: self.set_virtual_camera(True, quiet=True))
        mode = q.value("view/mode", "swapped")
        if mode in VIEW_MODES:
            self.view_seg.setIndex(VIEW_MODES.index(mode), animate=False, emit=False)
            self.preview.set_mode(mode)
        self.out_btn.setText("  " + self._short_path(self.output_dir))
        geo = q.value("window/geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.engine.add_disclosure = self.label_row.isChecked()
        self._push_settings()

    def _push_settings(self, *_):
        s = dict(
            swap_enabled=self.swap_row.isChecked(), opacity=self.blend.value(),
            color_match=self.color.value(), sharpness=self.sharp.value(),
            edge_softness=self.soft.value(), precise_mask=self.precise_row.isChecked(),
            keep_mouth=self.mouth_row.isChecked(), swap_all_faces=self.all_row.isChecked(),
            detail_boost=self.boost_row.isChecked(), enhance=self.enh_row.isChecked(),
            enhance_strength=self.enh_strength.value(), det_threshold=self.det_conf.value(),
            det_size=DET_SIZES[self.det_size.currentIndex()][1],
            stability=self.stability.value(), async_swap=self.async_row.isChecked(),
            show_overlay=self.overlay_row.isChecked(), face_shield=self.shield_row.isChecked())
        self.engine.update_settings(**s)
        q = self.qs
        q.setValue("swap/enabled", s["swap_enabled"])
        q.setValue("swap/blend", s["opacity"])
        q.setValue("swap/color", s["color_match"])
        q.setValue("swap/sharpness", s["sharpness"])
        q.setValue("swap/softness", s["edge_softness"])
        q.setValue("swap/precise", s["precise_mask"])
        q.setValue("swap/mouth", s["keep_mouth"])
        q.setValue("swap/all", s["swap_all_faces"])
        q.setValue("swap/boost", s["detail_boost"])
        q.setValue("swap/enhance", s["enhance"])
        q.setValue("swap/enhance_strength", s["enhance_strength"])
        q.setValue("perf/det_conf", s["det_threshold"])
        q.setValue("perf/det_size", s["det_size"])
        q.setValue("perf/stability", s["stability"])
        q.setValue("perf/overlay", s["show_overlay"])
        q.setValue("swap/shield", s["face_shield"])
        self._update_hint()

    # ================================================================ wiring
    def _wire(self) -> None:
        b = self.bridge
        b.frameReady.connect(self._on_frame)
        b.event.connect(self._on_event)
        b.referenceAnalyzed.connect(self._on_reference)
        b.devicesProbed.connect(self._on_devices)
        b.camerasListed.connect(self._on_cameras)

        self.start_btn.clicked.connect(self.toggle_camera)
        self.shot_btn.clicked.connect(self.screenshot)
        self.rec_btn.clicked.connect(self.toggle_recording)
        self.view_seg.changed.connect(self._on_view)
        self.preview.displaySizeChanged.connect(self._on_display_size)
        self.preview.doubleClicked.connect(self.toggle_fullscreen)
        self.camera_refresh.clicked.connect(self._rescan_cameras)
        self.camera_combo.activated.connect(self._on_camera_changed)
        self.res_combo.activated.connect(self._on_resolution_changed)
        self.mirror_row.toggled.connect(self._on_mirror)
        self.cam_settings_btn.clicked.connect(self.open_camera_settings)
        self.lowlight_row.toggled.connect(self._on_low_light)
        self.boost_row.toggled.connect(self._on_boost)
        self.device_combo.activated.connect(self._on_device_changed)
        self.models_btn.clicked.connect(self.open_model_manager)
        self.chip_models.clicked.connect(self.open_model_manager)
        self.out_btn.clicked.connect(self._choose_output_dir)
        self.label_row.toggled.connect(self._on_label)
        self.vcam_btn.clicked.connect(self.set_virtual_camera)
        self.vcam_row.toggled.connect(self.set_virtual_camera)
        self.vmirror_row.toggled.connect(self._on_vcam_mirror)
        self.obs_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(OBS_DOWNLOAD_URL)))
        self.chip_vcam.clicked.connect(self._show_vcam_status)

        for w in (self.blend, self.color, self.sharp, self.soft, self.enh_strength,
                  self.det_conf, self.stability):
            w.valueChanged.connect(self._push_settings)
        for w in (self.swap_row, self.precise_row, self.mouth_row, self.all_row, self.boost_row,
                  self.overlay_row, self.shield_row):
            w.toggled.connect(self._push_settings)
        self.enh_row.toggled.connect(self._on_enhancer)
        self.async_row.toggled.connect(self._on_async)
        self.det_size.activated.connect(self._push_settings)

        self.ref_panel.fileChosen.connect(self.load_reference)
        self.ref_panel.faceSelected.connect(self._on_face_selected)
        self.ref_panel.historySelected.connect(self._on_history_selected)

        sc = lambda key, fn: QShortcut(QKeySequence(key), self, activated=fn)  # noqa: E731
        sc(Qt.Key.Key_Space, self.toggle_camera)
        sc("Ctrl+S", self.screenshot)
        sc("Ctrl+R", lambda: (self.rec_btn.setChecked(not self.rec_btn.isChecked()),
                              self.toggle_recording()))
        sc("Ctrl+O", self.ref_panel.browse)
        sc("1", lambda: self.view_seg.setIndex(0))
        sc("2", lambda: self.view_seg.setIndex(1))
        sc("3", lambda: self.view_seg.setIndex(2))
        sc("Ctrl+B", lambda: self.set_virtual_camera(not self.engine.vcam.enabled))
        sc("F11", self.toggle_fullscreen)
        sc("Esc", lambda: self.showNormal() if self.isFullScreen() else None)

    # ============================================================= startup
    def first_run(self) -> bool:
        """Consent + model check. Returns False if the user quit."""
        if not self.qs.value("consent/accepted", False, bool):
            dlg = ResponsibleUseDialog(self)
            if dlg.exec() != ResponsibleUseDialog.DialogCode.Accepted:
                return False
            self.qs.setValue("consent/accepted", True)
        if not M.required_ready():
            QTimer.singleShot(250, self.open_model_manager)
        return True

    def showEvent(self, e):
        super().showEvent(e)
        theme.dark_title_bar(self)

    # ============================================================== camera
    def _rescan_cameras(self) -> None:
        self.camera_combo.clear()
        self.camera_combo.addItem("Searching for cameras...")
        skip = {self.engine.camera_index} if self.engine.running else set()
        self.bridge.list_cameras(skip)

    def _on_cameras(self, cams) -> None:
        self.cameras = cams
        self.camera_combo.clear()
        if not cams:
            self.camera_combo.addItem("No camera found")
            self.camera_combo.setEnabled(False)
            return
        self.camera_combo.setEnabled(True)
        for c in cams:
            self.camera_combo.addItem(icons.icon("camera", theme.TEXT_MUTED), c.label, c.index)
        real = [c for c in cams if not is_virtual_camera_name(c.name)]
        saved = int(self.qs.value("camera/index", (real or cams)[0].index))
        current = self.engine.camera_index if self.engine.running else saved
        idx = next((i for i, c in enumerate(cams) if c.index == current), 0)
        self.camera_combo.setCurrentIndex(idx)

    def _selected_camera(self) -> Optional[int]:
        data = self.camera_combo.currentData()
        return int(data) if data is not None else None

    def _on_camera_changed(self, _=None) -> None:
        idx = self._selected_camera()
        if idx is None:
            return
        if self.engine.vcam.enabled and self._input_is_virtual():
            self._refuse_virtual_input()
            return
        self.qs.setValue("camera/index", idx)
        if self.engine.running and idx != self.engine.camera_index:
            self._restart_camera(f"Switched to {self.camera_combo.currentText()}")

    def _on_resolution_changed(self, i: int) -> None:
        self.qs.setValue("camera/resolution", i)
        if self.engine.running:
            self._restart_camera(f"Resolution set to {RESOLUTIONS[i][0].split('  ')[0]}")

    def _on_mirror(self, on: bool) -> None:
        self.qs.setValue("camera/mirror", on)
        self.engine.set_mirror(on)

    def _restart_camera(self, message: str) -> None:
        if self.rec_btn.isChecked():
            self.rec_btn.setChecked(False)
            self.toggle_recording()
        if self.start_camera():
            self.toast.show_message(message, "info", ms=2200)

    def toggle_camera(self) -> None:
        if self.engine.running:
            self.stop_camera()
        else:
            self.start_camera()

    def _refuse_virtual_input(self) -> None:
        self.toast.show_message(
            f"“{self.camera_combo.currentText()}” is a virtual camera - Visage Live can't "
            "read from the camera it sends to. Choose your real webcam.", "error", ms=7000)
        keep = self.engine.camera_index if self.engine.running else \
            int(self.qs.value("camera/index", -1))
        i = self.camera_combo.findData(keep)
        if i >= 0 and not is_virtual_camera_name(self.camera_combo.itemText(i)):
            self.camera_combo.setCurrentIndex(i)  # show the camera actually in use

    def _settings_window_blocks(self) -> bool:
        """The camera can't be closed while its driver's settings window is
        open (that window uses the device)."""
        if self.engine.camera_settings_open:
            self.toast.show_message("Close the camera settings window first.", "warning", ms=4000)
            return True
        return False

    def open_camera_settings(self) -> None:
        if not self.engine.camera_settings_available:
            self.toast.show_message("Start the camera first - its settings open while it runs.",
                                    "info", ms=4000)
            return
        if not self.engine.open_camera_settings():
            self.toast.show_message("This camera has no settings window.", "warning", ms=4000)

    def start_camera(self) -> bool:
        if self._settings_window_blocks():
            return False
        idx = self._selected_camera()
        if idx is None:
            self.toast.show_message("No webcam found. Connect a camera and press the rescan button.",
                                    "error", "Rescan", self._rescan_cameras)
            return False
        if self.engine.vcam.enabled and self._input_is_virtual():
            self._refuse_virtual_input()
            return False
        _, w, h = RESOLUTIONS[self.res_combo.currentIndex()]
        self.preview.clear()
        self.preview.running = True
        self.engine.start(idx, w, h, self.mirror_row.isChecked())
        self._set_running_ui(True)
        return True

    def stop_camera(self) -> None:
        if self._settings_window_blocks():
            return
        if self.rec_btn.isChecked():
            self.rec_btn.setChecked(False)
            self.toggle_recording()
        self.engine.stop()
        self.preview.running = False
        self.preview.status_text = ""
        self.preview.clear()
        self._set_running_ui(False)
        self._set_camera_chip("stopped", "")

    def _set_running_ui(self, running: bool) -> None:
        self.start_btn.setText("  Stop Camera" if running else "  Start Camera")
        self.start_btn.setIcon(icons.icon("stop" if running else "play", "#ffffff"))
        self.start_btn.setProperty("running", running)
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        if running:
            self._glow_anim.stop()
            self._glow.setColor(QColor(0, 0, 0, 0))
        else:
            self._glow.setColor(QColor(109, 124, 255, 130))
            self._glow_anim.start()
        self._set_capture_buttons(running)
        self.metrics.setText("")
        self._update_hint()

    def _set_capture_buttons(self, enabled: bool) -> None:
        self.shot_btn.setEnabled(enabled)
        self.rec_btn.setEnabled(enabled)

    # ================================================================ frames
    def _on_frame(self) -> None:
        pkt = self.bridge.take_frame()
        if pkt is None or not self.engine.running:
            return
        self.preview.set_packet(pkt)
        now = time.perf_counter()
        if now - self._last_metrics > 0.25:
            self._last_metrics = now
            s = pkt.stats
            w, h = s.frame_size
            lat = self.preview.display_latency_ms
            if self._metrics_compact:
                line1 = (f"Detect {s.detect_ms:.0f}  ·  Swap {s.swap_ms:.0f} ms" if s.swapping
                         else "Face swap idle")
                line2 = f"Cam {s.camera_fps:.0f} fps  ·  Screen {lat:.0f} ms"
            else:
                line1 = (f"Detect {s.detect_ms:.0f}  ·  Swap {s.swap_ms:.0f}  ·  "
                         f"Blend {s.composite_ms:.1f} ms" if s.swapping else "Face swap idle")
                line2 = f"Cam {s.camera_fps:.0f} fps  ·  {w}×{h}  ·  On screen {lat:.0f} ms"
            if s.swapping and s.enhance_rate > 0:
                r = s.enhance_rate
                rate = f"{r:.0f}/s" if r >= 2 else f"{r:.1f}/s"
                line1 += f"  ·  Enh {rate}" if self._metrics_compact else f"  ·  Enhance {rate}"
            self.metrics.setText(f"{line1}\n{line2}")
            self._check_processing_speed(s)
            self.metrics.setToolTip(
                "Detect: face detection + landmarks (ms per frame)\n"
                "Swap: face generation network (ms per face)"
                + (" (runs in the background in motion-compensated mode)" if
                   self.engine.settings.async_swap else "")
                + "\nBlend: masking, colour matching and compositing"
                + "\nEnhance: face enhancer updates per second (it runs beside the video;"
                  " between updates its detail follows your face)"
                + "\nOn screen: time from camera capture to display")
            self._update_hint(pkt)

    def _on_display_size(self, w: int, h: int) -> None:
        self.engine.set_view(VIEW_MODES[self.view_seg.index()], w, h)

    def _on_view(self, i: int) -> None:
        mode = VIEW_MODES[i]
        self.preview.set_mode(mode)
        dpr = self.preview.devicePixelRatioF()
        self.engine.set_view(mode, int(self.preview.width() * dpr), int(self.preview.height() * dpr))
        self.qs.setValue("view/mode", mode)

    def _update_hint(self, pkt=None) -> None:
        hint = ""
        st = self.engine.pipeline_state
        if not self.swap_row.isChecked():
            hint = "Face swap is off - showing your camera unprocessed"
        elif st == "missing":
            hint = "AI models are not installed - open Models to download them"
        elif st == "loading":
            hint = "Loading AI models..."
        elif st == "error":
            hint = "AI models failed to load - see Models / Performance"
        elif self.selected_ref is None:
            hint = "Add a reference face photo in the sidebar to start swapping"
        elif pkt is not None and pkt.stats.swapping and pkt.stats.faces == 0:
            hint = ("No face detected - picture hidden by Face shield" if pkt.stats.shielded
                    else "No face detected - face the camera with good lighting")
        if pkt is not None and pkt.stats.shielded and st == "loading":
            hint = "Loading AI models - picture hidden until the swap is ready"
        self.preview.hint_text = hint

    # ================================================================ events
    def _on_event(self, kind: str, data: dict) -> None:
        if kind == "camera":
            self._set_camera_chip(data["status"], data.get("message", ""))
        elif kind == "pipeline":
            self._on_pipeline(data)
        elif kind == "recording":
            st = data["state"]
            if st == "stopped":
                path = Path(data["path"])
                self.toast.show_message(f"Recording saved ({data.get('seconds', 0):.1f} s): {path.name}",
                                        "success", "Show",
                                        lambda: open_in_file_manager(path, select=True), 6000)
            elif st == "error":
                self.rec_btn.setChecked(False)     # it stopped by itself
                self._set_rec_text()
                self.preview.set_recording(False)
                self.toast.show_message(f"Recording stopped: {data.get('message')}.", "error", ms=8000)
        elif kind == "vcam":
            self._on_vcam(data)
        elif kind == "camera_slow":
            self._on_camera_slow(data)
        elif kind == "camera_notice":
            what = data.get("what")
            if what == "settings_failed":
                self.toast.show_message("This camera's driver has no settings window.",
                                        "warning", ms=5000)
            elif what == "exposure_ok":
                self.toast.show_message("Low-light mode on: the camera now uses a 1/30 s "
                                        "exposure and the app brightens the picture.",
                                        "success", ms=5000)
            elif what == "exposure_failed":
                self.toast.show_message(
                    "Your camera did not accept a fixed exposure, so it may still slow down in "
                    "the dark. The app still brightens the picture. Turn off low-light "
                    "compensation in Camera settings, or add light.", "warning",
                    "Camera settings" if self.engine.camera_settings_available else "",
                    self.open_camera_settings if self.engine.camera_settings_available else None,
                    10000)
        elif kind == "notice":
            self.toast.show_message(data["message"], "warning", ms=6000)
        elif kind == "error":
            self.toast.show_message(data["message"], "error", ms=5000)

    def _set_camera_chip(self, status: str, message: str) -> None:
        was, self._camera_status = self._camera_status, status
        self.cam_settings_btn.setEnabled(status == "live" and self.engine.camera_settings_available)
        if status == "live":
            if was != "live":
                self._speed_grace(6.0)
            self.chip_camera.set(f"Live · {message.split(' via ')[0]}", theme.SUCCESS, True, message)
            self.preview.status_text = ""
        elif status in ("connecting", "reconnecting"):
            self.chip_camera.set("Connecting" if status == "connecting" else "Reconnecting",
                                 theme.WARNING, True, message)
            self.preview.status_text = message if status == "reconnecting" else ""
        else:
            self.chip_camera.set("Camera off", theme.TEXT_FAINT, False)
            self.preview.status_text = ""
        self.preview.update()

    def _on_pipeline(self, data: dict) -> None:
        state = data["state"]
        dev = next((d for d in self.devices if d.key == data.get("device")), None)
        name = dev.label if dev else data.get("device", "").upper()
        if state == "loading":
            self.chip_device.set(f"Loading on {name}", theme.ACCENT, True, data.get("message", ""))
        elif state == "ready":
            color = theme.SUCCESS if data["device"] != "cpu" else theme.WARNING
            tip = f"{name}: {dev.detail if dev else ''}\nSwap model: {data.get('swapper')}"
            self.chip_device.set(name, color, False, tip)
            if data["device"] == "cpu":
                self._set_subtitle("Running on CPU - a GPU is needed for 25-30 FPS swapping")
            else:
                self._set_subtitle("Processed locally on your GPU - nothing leaves this computer")
            self._sync_device_combo(data["device"])
            self._apply_async_default(data["device"])
            self._apply_quality_default(data["device"])
            self._speed_grace(6.0)
        elif state == "missing":
            self.chip_device.set("Models missing", theme.DANGER, False)
        elif state == "error":
            self.chip_device.set("Model error", theme.DANGER, False, data.get("message", ""))
            self.toast.show_message(f"Could not load models: {data.get('message')}", "error", ms=8000)
        self._refresh_models_chip()
        self._update_hint()

    # =============================================================== devices
    def _on_devices(self, devices) -> None:
        self.devices = devices
        model = QStandardItemModel()
        self.device_combo.setModel(model)
        working = [d for d in devices if d.working]
        for d in devices:
            text = d.label + ("" if d.working else "  (unavailable)")
            self.device_combo.addItem(icons.icon("monitor" if d.is_gpu else "chip",
                                                 theme.TEXT_MUTED), text, d.key)
            item = model.item(model.rowCount() - 1)
            item.setEnabled(d.working)
            item.setToolTip(d.detail)
        saved = self.qs.value("device", "")
        keys = [d.key for d in working]
        choice = saved if saved in keys else (keys[0] if keys else "cpu")
        self._sync_device_combo(choice)
        self._describe_device(choice)
        if M.required_ready():
            self.engine.load_pipeline(choice)
        else:
            self.engine.pipeline_state = "missing"
            self.chip_device.set("Models missing", theme.DANGER, False)
            self._update_hint()

    def _sync_device_combo(self, key: str) -> None:
        for i in range(self.device_combo.count()):
            if self.device_combo.itemData(i) == key:
                self.device_combo.setCurrentIndex(i)
                break
        self._describe_device(key)

    def _describe_device(self, key: str) -> None:
        dev = next((d for d in self.devices if d.key == key), None)
        lines = []
        if dev is not None and dev.detail:
            lines.append(dev.detail)
        cuda = next((d for d in self.devices if d.key == "cuda"), None)
        if key == "cpu":
            if cuda is not None and cuda.available and not cuda.working:
                lines.append(f"CUDA found but not usable: {cuda.detail}")
            elif not any(d.working and d.is_gpu for d in self.devices):
                lines.append("No GPU acceleration available. Install onnxruntime-gpu (NVIDIA) or "
                             "onnxruntime-directml (AMD/Intel) for real-time speed.")
        self.device_hint.setText("\n".join(lines))

    def _on_device_changed(self, i: int) -> None:
        key = self.device_combo.itemData(i)
        if not key or key == self.engine.device and self.engine.pipeline_state == "ready":
            return
        self.qs.setValue("device", key)
        self._describe_device(key)
        if M.required_ready():
            self.engine.load_pipeline(key)

    def _apply_async_default(self, device: str) -> None:
        if self.qs.value("perf/async_user_set", False, bool):
            on = self.qs.value("perf/async", False, bool)
            self._async_auto = False
        else:
            on = device == "cpu"
            self._async_auto = on
        self._set_async_row(on)

    def _speed_grace(self, seconds: float) -> None:
        """Ignore the speed check for a while: right after the camera starts,
        the models load or the enhancer is switched on, the first frames are
        slow for reasons that pass (GPU kernels being chosen, buffers
        allocated), and they must not switch quality modes."""
        self._speed_grace_until = max(self._speed_grace_until, time.perf_counter() + seconds)
        self._behind_since = 0.0
        self._fast_since = 0.0

    def _on_camera_slow(self, d: dict) -> None:
        fps = d.get("fps", 0.0)
        fps_text = f"{fps:.1f}".rstrip("0").rstrip(".") if fps < 10 else f"{fps:.0f}"
        fmt = d.get("format") or ""
        w = (d.get("size") or (0, 0))[0]
        if fmt and fmt != "MJPG" and w >= 1280:
            # The camera has no compressed mode at this size: USB 2 can't carry
            # more uncompressed frames than this.
            text = (f"Your webcam sends only {fps_text} FPS: at {w} px it has no compressed "
                    f"mode, and uncompressed {fmt} video is limited by USB. 640 × 480 runs "
                    f"at 30 FPS.")
            self.toast.show_message(text, "warning", "Use 640 × 480", self._use_low_resolution,
                                    14000)
            return
        if not d.get("low_light"):
            text = (f"Your webcam itself sends only {fps_text} FPS - usually because it lengthens "
                    "the exposure in dim light. Low-light mode keeps it at 30 FPS.")
            self.toast.show_message(text, "warning", "Turn on low-light mode",
                                    lambda: self.lowlight_row.setChecked(True), 14000)
            return
        text = (f"Your webcam still sends only {fps_text} FPS in low-light mode. Turn off "
                "low-light compensation / auto exposure in the camera settings, or add light "
                "in front of you.")
        if d.get("settings"):
            self.toast.show_message(text, "warning", "Camera settings",
                                    self.open_camera_settings, 14000)
        else:
            self.toast.show_message(text, "warning", ms=14000)

    def _use_low_resolution(self) -> None:
        self.res_combo.setCurrentIndex(0)
        self._on_resolution_changed(0)

    def _set_async_row(self, on: bool) -> None:
        """Change the motion-compensated switch without marking it user-set."""
        if self.async_row.isChecked() != on:
            self.async_row.switch.blockSignals(True)
            self.async_row.setChecked(on)
            self.async_row.switch.blockSignals(False)
            self.async_row.switch._animate(on)
        self.engine.update_settings(async_swap=on)

    def _check_processing_speed(self, s) -> None:
        """When the face model can't keep up with the camera, switch to
        motion-compensated mode (unless the user chose a mode): the video then
        runs at the camera's frame rate and the face updates as fast as the
        hardware allows."""
        now = time.perf_counter()
        if now < self._speed_grace_until:
            return
        if self._check_async_auto_off(s, now):
            return
        auto_boost = self.engine.settings.detail_boost and not self._boost_user_set()
        auto_async = not self.engine.settings.async_swap and \
            not self.qs.value("perf/async_user_set", False, bool)
        behind = (s.swapping and s.faces > 0 and s.camera_fps >= 12
                  and s.fps < 0.75 * s.camera_fps and (auto_boost or auto_async))
        if not behind:
            self._behind_since = 0.0
            return
        if not self._behind_since:
            self._behind_since = now
            return
        if now - self._behind_since < 3.0:
            return
        self._behind_since = 0.0
        if auto_boost:
            # First give up the extra detail the app chose by itself.
            self._set_boost_row(False)
            self.toast.show_message(
                f"High detail is off: your GPU needed {s.swap_ms:.0f} ms per face and couldn't "
                f"keep the camera's {s.camera_fps:.0f} FPS.", "info", ms=7000)
            return
        self._set_async_row(True)
        self._async_auto = True
        self._speed_grace(3.0)
        self.toast.show_message(
            f"The face model needs {s.detect_ms + s.swap_ms + s.composite_ms:.0f} ms per frame, so "
            f"motion-compensated mode is now on: the video keeps the camera's "
            f"{s.camera_fps:.0f} FPS. You can turn it off under Performance.", "info", ms=9000)

    def _check_async_auto_off(self, s, now: float) -> bool:
        """Motion-compensated mode that the app turned on by itself goes off
        again once the face model clearly keeps up with the camera (it was
        slow for a passing reason). Returns True when it did that."""
        if not self.engine.settings.async_swap:
            self._fast_since = 0.0
            return False
        if (not self._async_auto or self._async_auto_off_used
                or self.qs.value("perf/async_user_set", False, bool)
                or self.engine.device == "cpu"):
            return False
        budget = 1000.0 / max(s.camera_fps, 1.0)
        fast = (s.swapping and s.faces > 0 and s.camera_fps >= 12 and s.swap_ms > 0
                and s.detect_ms + s.swap_ms + s.composite_ms < 0.6 * budget)
        if not fast:
            self._fast_since = 0.0
            return False
        if not self._fast_since:
            self._fast_since = now
            return False
        if now - self._fast_since < 5.0:
            return False
        self._fast_since = 0.0
        self._async_auto = False
        self._async_auto_off_used = True     # once per session: no flapping
        self._set_async_row(False)
        self._speed_grace(4.0)
        self.toast.show_message(
            "Motion-compensated mode is off again: the face model now keeps up with the "
            f"camera's {s.camera_fps:.0f} FPS, so every frame gets a freshly made face.",
            "info", ms=7000)
        return True

    def _on_low_light(self, on: bool) -> None:
        self.qs.setValue("camera/lowlight", on)
        self.engine.set_low_light(on)
        if on and not self.engine.running:
            self.toast.show_message("Low-light mode will be used when the camera starts.",
                                    "info", ms=3500)

    def _boost_user_set(self) -> bool:
        return self.qs.value("swap/boost_user_set", False, bool)

    def _on_boost(self, on: bool) -> None:
        self.qs.setValue("swap/boost_user_set", True)
        if on:
            self._speed_grace(4.0)

    def _set_boost_row(self, on: bool) -> None:
        """Change High detail without marking it as the user's choice."""
        if self.boost_row.isChecked() != on:
            self.boost_row.switch.blockSignals(True)
            self.boost_row.setChecked(on)
            self.boost_row.switch.blockSignals(False)
            self.boost_row.switch._animate(on)
        self.engine.update_settings(detail_boost=on)
        self.qs.setValue("swap/boost", on)

    def _apply_quality_default(self, device: str) -> None:
        """Auto quality: on an NVIDIA GPU the 256 px swap (about 40% sharper on a
        webcam close-up) usually fits in the frame time, so it is on unless
        the user chose otherwise. If the GPU can't keep up, the speed check
        turns it off again before anything else."""
        if not self._boost_user_set():
            self._set_boost_row(device == "cuda")

    def _on_async(self, on: bool) -> None:
        self._async_auto = False
        self.qs.setValue("perf/async_user_set", True)
        self.qs.setValue("perf/async", on)
        self._push_settings()

    def _on_enhancer(self, on: bool) -> None:
        if on and not M.package_status(M.PACKAGE_BY_KEY["gfpgan"]).installed:
            self.enh_row.switch.blockSignals(True)
            self.enh_row.setChecked(False)
            self.enh_row.switch.blockSignals(False)
            self.toast.show_message("The GFPGAN enhancer model is not installed.", "warning",
                                    "Open Models", self.open_model_manager, 6000)
            return
        self.enh_strength.setVisible(on)
        if on:
            self._speed_grace(8.0)
        self._push_settings()

    # ================================================================ models
    def _refresh_models_chip(self) -> None:
        if M.required_ready():
            extra = " + enhancer" if (M.package_status(M.PACKAGE_BY_KEY["gfpgan"]).installed
                                      and not self._narrow) else ""
            self.chip_models.set(f"Models ready{extra}", theme.SUCCESS, False,
                                 "Click to manage AI models")
        else:
            self.chip_models.set("Models missing", theme.DANGER, True, "Click to download")

    def open_model_manager(self) -> None:
        if self._manager is not None and self._manager.isVisible():
            self._manager.raise_()
            return
        self._manager = ModelManagerDialog(self)
        self._manager.changed.connect(self._on_models_changed)
        self._manager.finished.connect(lambda _: self._on_models_changed())
        self._manager.show()

    def _on_models_changed(self) -> None:
        self._refresh_models_chip()
        if M.required_ready() and self.engine.pipeline_state in ("missing", "unloaded", "error"):
            key = self.device_combo.currentData() or "cpu"
            self.engine.load_pipeline(key)
        elif not M.required_ready():
            self.engine.unload_pipeline()
            self.engine.pipeline_state = "missing"
        self._update_hint()

    # ============================================================ reference
    def load_reference(self, path: str) -> None:
        needed = [f for f in ("det_10g.onnx", "w600k_r50.onnx")
                  if not M.file_path(f).is_file()]
        if needed:
            self.toast.show_message("Download the required AI models before adding a face.",
                                    "warning", "Open Models", self.open_model_manager, 6000)
            return
        self.ref_panel.drop.set_busy(True)
        self.ref_panel.status.setText(f"Detecting faces in {Path(path).name}...")
        self.bridge.analyze_reference(path)

    def _on_reference(self, faces, error: str, image, path: str) -> None:
        self.ref_panel.drop.set_busy(False)
        if error:
            self.ref_panel.status.setText("Could not read that image.")
            self.toast.show_message(f"Could not load the image: {error}", "error", ms=6000)
            return
        h, w = image.shape[:2]
        scale = min(1.0, 900.0 / max(h, w))
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale < 1 else image
        if not faces:
            self.ref_panel.drop.set_image(small, [], -1)
            self.ref_panel.faces.hide()
            self.ref_panel.faces_label.hide()
            self.ref_panel.status.setText("No face found in this photo. Use a clear, front-facing "
                                          "photo where the face is well lit.")
            self.toast.show_message("No face detected in that photo.", "warning")
            return
        self.ref_faces = faces
        self.ref_image_small, self.ref_scale = small, scale
        for f in faces:
            self._history_images[f.uid] = (small, faces, scale)
        self.ref_panel.show_faces(small, faces, 0, scale)
        self._choose_reference(faces[0])
        if len(faces) > 1:
            self.toast.show_message(f"{len(faces)} faces found - the largest one is selected. "
                                    "Pick another below the photo.", "info", ms=4500)

    def _choose_reference(self, ref: ReferenceFace) -> None:
        self.selected_ref = ref
        self.engine.set_reference(ref)
        if all(r.uid != ref.uid for r in self.history):
            self.history.insert(0, ref)
            del self.history[12:]
            keep = {r.uid for r in self.history} | {f.uid for f in self.ref_faces}
            for uid in [u for u in self._history_images if u not in keep]:
                del self._history_images[uid]
        self.ref_panel.show_history(self.history, ref.uid)
        faces = self._history_images.get(ref.uid, (None, [ref], 1))[1]
        pos = next((i for i, f in enumerate(faces) if f.uid == ref.uid), 0)
        name = Path(ref.source_path).name
        self.ref_panel.status.setText(
            f"Using face {pos + 1} of {len(faces)} from {name}" if len(faces) > 1
            else f"Using the face from {name}")
        self._update_hint()

    def _on_face_selected(self, i: int) -> None:
        if 0 <= i < len(self.ref_faces):
            self.ref_panel.select_face(i)
            self._choose_reference(self.ref_faces[i])

    def _on_history_selected(self, i: int) -> None:
        if not (0 <= i < len(self.history)):
            return
        ref = self.history[i]
        small, faces, scale = self._history_images.get(ref.uid, (None, [ref], 1.0))
        self.ref_faces = faces
        sel = next((k for k, f in enumerate(faces) if f.uid == ref.uid), 0)
        if small is not None:
            self.ref_panel.show_faces(small, faces, sel, scale)
        self._choose_reference(ref)

    # ======================================================== virtual camera
    def _input_is_virtual(self) -> bool:
        return is_virtual_camera_name(self.camera_combo.currentText())

    def set_virtual_camera(self, on: bool, quiet: bool = False) -> None:
        on = bool(on)
        if on and self.engine.running and self._input_is_virtual():
            self._sync_vcam_controls(False)
            self.toast.show_message(
                f"“{self.camera_combo.currentText()}” is a virtual camera - pick your real "
                "webcam first. Visage Live can't send to the camera it reads from.", "error",
                ms=7000)
            return
        if on != self.engine.vcam.enabled:
            if on:
                _, w, h = RESOLUTIONS[self.res_combo.currentIndex()]
                self._vcam_last_error = ""
                self._vcam_announced = quiet
                self.engine.enable_virtual_camera((w, h))
            else:
                self.engine.disable_virtual_camera()
        self.qs.setValue("vcam/enabled", on)
        self._sync_vcam_controls(on)

    def _sync_vcam_controls(self, on: bool) -> None:
        self.vcam_btn.setChecked(on)
        if self.vcam_row.isChecked() != on:
            self.vcam_row.switch.blockSignals(True)
            self.vcam_row.setChecked(on)
            self.vcam_row.switch.blockSignals(False)
            self.vcam_row.switch._animate(on)
        if not on:
            self.chip_vcam.setVisible(False)
            self.vcam_status.setVisible(False)
            self.obs_btn.setVisible(False)
            self.preview.vcam_live = False
            self.preview.update()

    def _on_vcam(self, d: dict) -> None:
        st, msg = d.get("state"), d.get("message", "")
        enabled = self.engine.vcam.enabled
        if not enabled and st != "error":
            self._sync_vcam_controls(False)
            return
        live = st == "live"
        self.preview.vcam_live = live
        self.obs_btn.setVisible(st == "error" and bool(d.get("needs_obs")))
        self.chip_vcam.setVisible(True)
        self.vcam_status.setVisible(True)
        if live:
            w, h = d.get("size") or (0, 0)
            self.chip_vcam.set("Virtual cam", theme.SUCCESS, True,
                               f"Sending to {d.get('device')} · {w}×{h}")
            self.vcam_status.setText(f"Live - sending to {d.get('device')} · {w}×{h} · 30 fps")
            self.vcam_status.setStyleSheet(f"color: {theme.SUCCESS};")
            self._vcam_last_error = ""
            if not self._vcam_announced:
                self._vcam_announced = True
                self.toast.show_message("Virtual camera is on. In OBS, Discord, Zoom or Telegram "
                                        "choose “OBS Virtual Camera”.", "success", ms=5000)
        elif st == "starting":
            self.chip_vcam.set("Virtual cam", theme.WARNING, True, msg)
            self.vcam_status.setText(msg)
            self.vcam_status.setStyleSheet("")
        elif st == "error":
            self.chip_vcam.set("Virtual cam", theme.DANGER, False, msg)
            self.vcam_status.setText(msg)
            self.vcam_status.setStyleSheet("color: #ff9aa5;")
            if msg != self._vcam_last_error:
                self._vcam_last_error = msg
                if d.get("needs_obs"):
                    self.toast.show_message(msg, "error", "Get OBS",
                                            lambda: QDesktopServices.openUrl(QUrl(OBS_DOWNLOAD_URL)),
                                            9000)
                else:
                    self.toast.show_message(msg, "error", ms=7000)
            if not enabled:  # gave up (e.g. library missing)
                self._sync_vcam_controls(False)
                self.qs.setValue("vcam/enabled", False)
        self.preview.update()

    def _show_vcam_status(self) -> None:
        vc = self.engine.vcam
        kind = {"live": "success", "error": "error"}.get(vc.state, "info")
        self.toast.show_message(vc.message or "Virtual camera", kind, ms=5000)

    def _on_vcam_mirror(self, on: bool) -> None:
        self.engine.vcam_mirror = on
        self.qs.setValue("vcam/mirror", on)

    # =============================================================== outputs
    def _ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    @staticmethod
    def _short_path(p: Path, n: int = 38) -> str:
        s = str(p)
        return s if len(s) <= n else "..." + s[-(n - 3):]

    def _choose_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Save screenshots and recordings to",
                                             str(self.output_dir))
        if d:
            self.output_dir = Path(d)
            self.qs.setValue("output/dir", d)
            self.out_btn.setText("  " + self._short_path(self.output_dir))

    def _on_label(self, on: bool) -> None:
        self.engine.add_disclosure = on
        self.qs.setValue("output/label", on)

    def screenshot(self) -> None:
        if not self.engine.running:
            return
        try:
            path = self.engine.screenshot(self._ensure_output_dir())
        except Exception as exc:
            self.toast.show_message(f"Screenshot failed: {exc}", "error")
            return
        self.preview.flash()
        self.toast.show_message(f"Screenshot saved: {path.name}", "success", "Show",
                                lambda: open_in_file_manager(path, select=True))

    def toggle_recording(self) -> None:
        if self.rec_btn.isChecked():
            if not self.engine.running:
                self.rec_btn.setChecked(False)
                return
            try:
                self.engine.start_recording(self._ensure_output_dir())
            except Exception as exc:
                self.rec_btn.setChecked(False)
                self.toast.show_message(f"Could not start recording: {exc}", "error")
                return
            self._set_rec_text()
            self.preview.set_recording(True)
        else:
            self.engine.stop_recording()
            self._set_rec_text()
            self.preview.set_recording(False)

    # ========================================================== responsive
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def _relayout(self) -> None:
        """Collapse controls progressively so everything fits down to the
        minimum window width (sidebar is fixed, the main area shrinks)."""
        w = self.width() - 400            # control bar width
        full = w >= 1180
        self._tool_text = full
        self.shot_btn.setText("  Screenshot" if full else "")
        self._set_rec_text()
        self.vcam_btn.setText("  Virtual Cam" if w >= 980 else "")
        self.view_seg.setCompact(w < 900)
        self._metrics_compact = not full
        self.metrics.setVisible(w >= 720)
        narrow = self.width() < 1300
        if narrow != self._narrow:
            self._narrow = narrow
            self._refresh_models_chip()

    def _set_rec_text(self) -> None:
        if getattr(self, "_tool_text", True):
            self.rec_btn.setText("  Stop" if self.rec_btn.isChecked() else "  Record")
        else:
            self.rec_btn.setText("")

    def _set_subtitle(self, text: str) -> None:
        self._subtitle_text = text
        self.subtitle.setFullText(text)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    # ================================================================ close
    def closeEvent(self, e):
        self._closing = True
        watchdog.stop("ui")   # shutting down may take a moment: not a hang
        self.qs.setValue("window/geometry", self.saveGeometry())
        self.hide()  # disappear at once; workers may need a moment to finish
        try:
            self.engine.shutdown()
        finally:
            super().closeEvent(e)
