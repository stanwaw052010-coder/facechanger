"""Application entry point."""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import traceback
from pathlib import Path


def _log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "state")
    d = Path(base) / "VisageLive" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging() -> Path:
    log_file = _log_dir() / "visage.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=2,
                                              encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if sys.stderr is not None:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    _enable_crash_log(log_file.parent / "crash.log")
    return log_file


_crash_file = None


def _enable_crash_log(path: Path) -> None:
    """A crash inside a native library (GPU driver, ONNX Runtime, Qt) closes
    the app without a Python error. faulthandler still writes where every
    thread was at that moment, so the cause can be found afterwards."""
    global _crash_file
    try:
        if path.is_file() and path.stat().st_size > 1_000_000:
            path.replace(path.with_suffix(".old.log"))
        _crash_file = open(path, "a", encoding="utf-8")
        from . import __version__
        import time
        _crash_file.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                          f"Visage Live {__version__} started ===\n")
        _crash_file.flush()
        faulthandler.enable(file=_crash_file, all_threads=True)
    except Exception:  # never stop the app over its crash log
        _crash_file = None
    from . import watchdog
    watchdog.start(_crash_file)


def _missing_dependencies() -> list[str]:
    missing = []
    for mod, pip_name in (("numpy", "numpy"), ("cv2", "opencv-python-headless"),
                          ("onnxruntime", "onnxruntime-gpu / onnxruntime-directml / onnxruntime"),
                          ("onnx", "onnx")):
        try:
            __import__(mod)
        except Exception as exc:  # ImportError or DLL load failures
            missing.append(f"{pip_name}  ({exc.__class__.__name__}: {exc})")
    return missing


def main() -> int:
    log_file = setup_logging()
    log = logging.getLogger("visage")
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QApplication, QMessageBox
    except Exception as exc:
        print("PySide6 is not installed or failed to load:", exc, file=sys.stderr)
        print("Run install.bat (Windows) or: pip install -r requirements.txt", file=sys.stderr)
        return 1

    from . import APP_ID, APP_NAME, ORG_NAME, __version__

    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_ID}.App")
        except Exception:
            pass

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setOrganizationName(ORG_NAME)
    app.setApplicationName(APP_ID)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(__version__)

    from .ui import icons, theme

    theme.apply(app)
    app.setWindowIcon(icons.app_icon())
    log.info("%s %s starting (Python %s, %s)", APP_NAME, __version__, sys.version.split()[0],
             sys.platform)

    missing = _missing_dependencies()
    if missing:
        QMessageBox.critical(
            None, APP_NAME,
            "Some required Python packages are missing or failed to load:\n\n  "
            + "\n  ".join(missing)
            + "\n\nRun install.bat again (or pip install -r requirements.txt).\n"
            f"Details are in {log_file}")
        return 1

    def excepthook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("Unhandled exception:\n%s", text)
        try:
            QMessageBox.warning(None, APP_NAME, f"An unexpected error occurred:\n\n{exc}\n\n"
                                f"The full report was written to {log_file}")
        except Exception:
            pass

    sys.excepthook = excepthook

    from .ui.main_window import MainWindow

    win = MainWindow()
    win.show()
    if not win.first_run():
        win.close()
        return 0
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
