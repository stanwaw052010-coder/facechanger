"""Model Manager and first-run dialogs."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QScrollArea, QTextBrowser, QVBoxLayout, QWidget)

from ..engine import models as M
from ..engine.paths import models_dir
from . import icons, theme
from .widgets import label


def open_in_file_manager(path: Path, select: bool = False) -> None:
    path = Path(path)
    try:
        if sys.platform.startswith("win"):
            if select and path.exists():
                subprocess.Popen(["explorer", "/select,", str(path)])
            else:
                os.startfile(str(path if path.is_dir() else path.parent))  # type: ignore[attr-defined]
            return
    except Exception:
        pass
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path if path.is_dir() else path.parent)))


class _Signals(QObject):
    progress = Signal(str, int, int, str)
    finished = Signal(str, str)   # key, error ("" on success)


class ModelRow(QFrame):
    def __init__(self, pkg: M.ModelPackage, dialog: "ModelManagerDialog"):
        super().__init__()
        self.pkg = pkg
        self.dialog = dialog
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)
        top = QHBoxLayout()
        title = label(pkg.title, "sectionTitle")
        top.addWidget(title, 1)
        self.badge = QLabel()
        top.addWidget(self.badge)
        lay.addLayout(top)
        desc = label(pkg.description, "hint", wrap=True)
        lay.addWidget(desc)
        bottom = QHBoxLayout()
        self.info = label(f"Download {M.human_size(pkg.download_size)}", "hint")
        bottom.addWidget(self.info)
        bottom.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(170)
        self.progress.setRange(0, 1000)
        self.progress.hide()
        bottom.addWidget(self.progress)
        self.button = QPushButton()
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self._clicked)
        bottom.addWidget(self.button)
        lay.addLayout(bottom)
        self.downloading = False
        self.refresh()

    def refresh(self) -> None:
        st = M.package_status(self.pkg)
        if self.downloading:
            self.badge.setText("")
            self.button.setText("Cancel")
            self.button.setObjectName("danger")
            self.button.setIcon(icons.icon("close", "#ff8f9b"))
        elif st.installed:
            self._set_badge("Installed", theme.SUCCESS)
            self.button.setText("Remove")
            self.button.setObjectName("ghost")
            self.button.setIcon(icons.icon("trash", theme.TEXT_MUTED))
            self.progress.hide()
        else:
            tag = {"required": "Required", "swapper": "Swap model", "optional": "Optional"}[self.pkg.role]
            self._set_badge(f"Not installed · {tag}",
                            theme.WARNING if self.pkg.role != "optional" else theme.TEXT_FAINT)
            self.button.setText("Download")
            self.button.setObjectName("")
            self.button.setIcon(icons.icon("download"))
            self.button.setEnabled(self.dialog.accepted_box.isChecked())
            self.progress.hide()
        if st.installed or self.downloading:
            self.button.setEnabled(True)
        self.button.style().unpolish(self.button)
        self.button.style().polish(self.button)

    def _set_badge(self, text: str, color: str) -> None:
        self.badge.setText(text)
        self.badge.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: 600; padding: 3px 8px;"
            f" border-radius: 8px; background: rgba(255,255,255,0.04);")

    def _clicked(self) -> None:
        if self.downloading:
            self.dialog.cancel(self.pkg.key)
        elif M.package_status(self.pkg).installed:
            M.remove_package(self.pkg)
            self.dialog.changed.emit()
            self.refresh()
        else:
            self.dialog.download(self.pkg.key)

    def on_progress(self, done: int, total: int, phase: str) -> None:
        self.progress.show()
        self.progress.setValue(int(1000 * done / max(total, 1)))
        if phase == "Downloading":
            self.info.setText(f"{M.human_size(done)} of {M.human_size(total)}")
        else:
            self.info.setText(phase)


class ModelManagerDialog(QDialog):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("appDialog")
        self.setWindowTitle("Model Manager")
        self.setMinimumSize(640, 640)
        self.settings = QSettings()
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.finished.connect(self._on_finished)
        self._cancel: dict[str, threading.Event] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(12)
        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(icons.pixmap("cube", 26, "#aab3ff", 2.0))
        head.addWidget(logo)
        t = label("AI models", "pageTitle")
        head.addWidget(t)
        head.addStretch(1)
        lay.addLayout(head)
        lay.addWidget(label(
            "Visage Live runs entirely on this computer. The neural networks below are downloaded "
            "once, checked against SHA-256 hashes, and stored in the models folder. Webcam frames "
            "and photos are never uploaded.", "hint", wrap=True))

        lic = QTextBrowser()
        lic.setOpenExternalLinks(True)
        lic.setMaximumHeight(150)
        lic.setHtml(
            f"<p style='color:{theme.TEXT}'><b>Licence terms</b></p>"
            "<p><b>InsightFace models</b> (buffalo_l detector / landmarks / recogniser and "
            "inswapper_128): the InsightFace authors provide their pretrained models "
            "<b>for non-commercial research purposes only</b> "
            "(<a href='https://github.com/deepinsight/insightface#license'>InsightFace licence</a>). "
            "buffalo_l is downloaded from the official InsightFace GitHub release; inswapper_128 "
            "is no longer hosted by InsightFace and is fetched from the public FaceFusion asset "
            "mirror on GitHub.</p>"
            "<p><b>GFPGAN v1.4</b> (optional enhancer): Tencent ARC Lab, "
            "<a href='https://github.com/TencentARC/GFPGAN/blob/master/LICENSE'>Apache-2.0</a>.</p>"
            "<p>You are responsible for using these models lawfully, and only with the consent of "
            "the people whose faces you process.</p>")
        lay.addWidget(lic)
        self.accepted_box = QCheckBox(
            "I accept these licence terms (non-commercial use of the InsightFace models)")
        self.accepted_box.setChecked(self.settings.value("models/license_accepted", False, bool))
        self.accepted_box.toggled.connect(self._accept_toggled)
        lay.addWidget(self.accepted_box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 0, 4, 0)
        il.setSpacing(10)
        self.rows: dict[str, ModelRow] = {}
        for pkg in M.PACKAGES:
            row = ModelRow(pkg, self)
            self.rows[pkg.key] = row
            il.addWidget(row)
        il.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)

        foot = QHBoxLayout()
        self.folder_btn = QPushButton("  Open models folder")
        self.folder_btn.setIcon(icons.icon("folder"))
        self.folder_btn.clicked.connect(lambda: open_in_file_manager(models_dir()))
        foot.addWidget(self.folder_btn)
        self.required_btn = QPushButton("  Download required models")
        self.required_btn.setIcon(icons.icon("download", "#ffffff"))
        self.required_btn.setObjectName("primary")
        self.required_btn.clicked.connect(self.download_required)
        foot.addStretch(1)
        foot.addWidget(self.required_btn)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        foot.addWidget(close)
        lay.addLayout(foot)
        self.status = label("", "hint", wrap=True)
        lay.addWidget(self.status)
        self._update_footer()

    # ------------------------------------------------------------------
    def showEvent(self, e):
        super().showEvent(e)
        theme.dark_title_bar(self)

    def _accept_toggled(self, on: bool) -> None:
        self.settings.setValue("models/license_accepted", on)
        for r in self.rows.values():
            r.refresh()
        self._update_footer()

    def _update_footer(self) -> None:
        missing = M.missing_required_keys()
        busy = any(r.downloading for r in self.rows.values())
        self.required_btn.setVisible(bool(missing))
        self.required_btn.setEnabled(bool(missing) and self.accepted_box.isChecked() and not busy)
        if not missing:
            self.status.setText(f"All required models are installed in {models_dir()}")
            self.status.setStyleSheet(f"color: {theme.SUCCESS};")
        else:
            total = sum(M.PACKAGE_BY_KEY[k].download_size for k in missing)
            self.status.setText(f"Required download: {M.human_size(total)}. "
                                f"Or copy the .onnx files manually into {models_dir()}")
            self.status.setStyleSheet(f"color: {theme.TEXT_FAINT};")

    def download_required(self) -> None:
        for key in M.missing_required_keys():
            self.download(key)

    def download(self, key: str) -> None:
        if not self.accepted_box.isChecked() or key in self._cancel:
            return
        pkg = M.PACKAGE_BY_KEY[key]
        cancel = threading.Event()
        self._cancel[key] = cancel
        row = self.rows[key]
        row.downloading = True
        row.refresh()
        self._update_footer()

        def work():
            try:
                M.install_package(pkg, lambda d, t, ph: self._signals.progress.emit(key, d, t, ph),
                                  cancel)
                self._signals.finished.emit(key, "")
            except M.DownloadCancelled:
                self._signals.finished.emit(key, "cancelled")
            except Exception as exc:
                self._signals.finished.emit(key, str(exc) or exc.__class__.__name__)

        threading.Thread(target=work, name=f"download-{key}", daemon=True).start()

    def cancel(self, key: str) -> None:
        ev = self._cancel.get(key)
        if ev:
            ev.set()

    def _on_progress(self, key, done, total, phase):
        self.rows[key].on_progress(done, total, phase)

    def _on_finished(self, key: str, error: str) -> None:
        self._cancel.pop(key, None)
        row = self.rows[key]
        row.downloading = False
        if error == "cancelled":
            row.info.setText("Download paused - click Download to resume")
        elif error:
            row.info.setText("Failed - see message below")
            self.status.setText(f"{row.pkg.title}: {error}")
            self.status.setStyleSheet(f"color: {theme.DANGER};")
        else:
            row.info.setText("Verified and installed")
        row.refresh()
        if not error:
            self._update_footer()
            self.changed.emit()
        else:
            self.required_btn.setEnabled(self.accepted_box.isChecked())

    def closeEvent(self, e):
        for ev in self._cancel.values():
            ev.set()
        super().closeEvent(e)

    def reject(self):
        for ev in self._cancel.values():
            ev.set()
        super().reject()


class ResponsibleUseDialog(QDialog):
    """Shown once on first launch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("appDialog")
        self.setWindowTitle("Before you start")
        lay = QVBoxLayout(self)
        lay.setSizeConstraint(QVBoxLayout.SizeConstraint.SetFixedSize)
        lay.setContentsMargins(26, 24, 26, 22)
        lay.setSpacing(14)
        head = QHBoxLayout()
        ic = QLabel()
        ic.setPixmap(icons.pixmap("shield", 30, "#aab3ff", 2.0))
        head.addWidget(ic)
        head.addWidget(label("Use face swapping responsibly", "pageTitle"), 1)
        lay.addLayout(head)
        text = QLabel(
            "<p>Visage Live replaces your face in your own webcam feed with a face from a photo. "
            "Everything is processed locally on this computer.</p>"
            "<ul style='margin-left:-20px'>"
            "<li>Only use photos of people who have given you their <b>consent</b>.</li>"
            "<li>Do not use it to impersonate someone, deceive people, harass, or "
            "to create sexual or defamatory content. Doing so may be illegal.</li>"
            "<li>Screenshots, recordings and the virtual camera are labelled "
            "<i>AI-generated face</i> by default. Keep that disclosure when you share or "
            "stream, and tell people in calls that the face is synthetic.</li></ul>")
        text.setWordWrap(True)
        text.setFixedWidth(468)
        text.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        lay.addWidget(text)
        self.box = QCheckBox("I understand and will only use faces with permission")
        lay.addWidget(self.box)
        btns = QHBoxLayout()
        btns.addStretch(1)
        quit_btn = QPushButton("Quit")
        quit_btn.clicked.connect(self.reject)
        btns.addWidget(quit_btn)
        self.ok = QPushButton("Continue")
        self.ok.setObjectName("primary")
        self.ok.setEnabled(False)
        self.ok.clicked.connect(self.accept)
        self.box.toggled.connect(self.ok.setEnabled)
        btns.addWidget(self.ok)
        lay.addLayout(btns)

    def showEvent(self, e):
        super().showEvent(e)
        theme.dark_title_bar(self)
