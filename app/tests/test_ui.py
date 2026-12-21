"""Drive the real GUI headlessly with a simulated camera and capture screenshots.

Usage (Linux/CI):
    QT_QPA_PLATFORM=offscreen VISAGE_MODELS_DIR=<models> \
        python tests/test_ui.py --target <photo> --reference <photo> --out <dir>
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cv2  # noqa: E402

from fake_camera import FakeCameraWorld  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", default=tempfile.mkdtemp(prefix="visage_ui_"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from visage.engine import camera as camera_mod
    from visage.engine.camera import CameraInfo

    world = FakeCameraWorld(cv2.imread(args.target), size=(1280, 720))
    camera_mod.cv2.VideoCapture = world.factory()
    camera_mod.list_cameras = lambda **kw: [CameraInfo(0, "Integrated Webcam (simulated)"),
                                            CameraInfo(1, "USB Camera (simulated, offline)"),
                                            CameraInfo(2, "OBS Virtual Camera")]

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(out / "settings"))
    app = QApplication(sys.argv)
    app.setOrganizationName("VisageLiveTest")
    app.setApplicationName("VisageLiveTest")
    QSettings().setValue("consent/accepted", True)
    QSettings().setValue("models/license_accepted", True)

    from visage.ui import theme

    theme.apply(app)
    from visage.ui.main_window import MainWindow

    win = MainWindow()
    win.resize(1440, 900)
    win.show()
    failures: list[str] = []

    def pump(seconds: float):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.005)

    def wait_for(cond, timeout: float, what: str) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        failures.append(f"timeout waiting for {what}")
        return False

    def shot(name: str, widget=None):
        pm = (widget or win).grab()
        path = out / f"{name}.png"
        pm.save(str(path))
        print("saved", path)

    pump(0.5)
    shot("01_startup")
    wait_for(lambda: win.engine.pipeline_state == "ready", 120, "pipeline ready")
    print("device:", win.engine.device, "| combo:", win.device_combo.currentText())

    # reference image with several faces
    win.load_reference(args.reference)
    wait_for(lambda: win.selected_ref is not None, 60, "reference analysed")
    print("faces in reference:", len(win.ref_faces))
    if len(win.ref_faces) > 1:
        win.ref_panel.faces._buttons[1].click()
        pump(0.1)
        if win.selected_ref is not win.ref_faces[1]:
            failures.append("face selection did not change the reference")
    shot("02_reference_loaded")

    # start camera
    win.start_btn.click()
    wait_for(lambda: win.preview._packet is not None, 20, "first frame")
    wait_for(lambda: win.preview._packet is not None and win.preview._packet.stats.faces > 0
             and win.preview._packet.stats.swapping, 60, "swapped frame")
    pump(6.0)
    st = win.preview._packet.stats
    print(f"running: fps={st.fps:.1f} cam={st.camera_fps:.1f} latency={st.process_ms:.0f}ms "
          f"faces={st.faces} swapping={st.swapping} metrics='{win.metrics.text()}'")
    shot("03_live_swapped")

    # face enhancer: runs beside the video, the stats line shows its update rate
    from visage.engine import models as M
    if M.package_status(M.PACKAGE_BY_KEY["gfpgan"]).installed:
        win.enh_row.setChecked(True)
        pump(0.3)
        if not win.engine.settings.enhance:
            failures.append("enhancer switch not applied")
        ran = wait_for(lambda: win.engine.pipeline.async_enhancer is not None
                       and win.engine.pipeline.async_enhancer.runs >= 2, 150, "two enhancer runs")
        pump(1.0)
        print(f"enhancer: runs={win.engine.pipeline.async_enhancer.runs} "
              f"metrics='{win.metrics.text()}'")
        if ran and "Enh" not in win.metrics.text():
            failures.append("stats line does not show the enhancer")
        shot("03b_enhancer_on")
        win.enh_row.setChecked(False)
        pump(0.5)
        if win.engine.settings.enhance:
            failures.append("enhancer did not switch off")

    win.view_seg.setIndex(2)
    pump(2.0)
    win.preview._split = 0.45
    pump(0.3)
    shot("04_compare_split")
    if win.preview._packet.original is None:
        failures.append("split view has no original frame")
    win.view_seg.setIndex(1)
    pump(1.0)
    shot("05_original_view")
    win.view_seg.setIndex(0)

    # settings round-trip
    win.blend.setValue(0.5)
    win.mouth_row.setChecked(True)
    win.overlay_row.setChecked(True)
    pump(0.3)
    s = win.engine.settings
    if not (abs(s.opacity - 0.5) < 1e-6 and s.keep_mouth and s.show_overlay):
        failures.append(f"settings not applied: {s}")
    pump(3.0)
    shot("06_overlay")
    win.overlay_row.setChecked(False)
    win.blend.setValue(1.0)
    win.mouth_row.setChecked(False)

    # preview without swapping
    win.swap_row.setChecked(False)
    pump(1.5)
    if win.preview._packet.stats.swapping:
        failures.append("swap toggle off but frames still swapped")
    shot("07_swap_off")
    win.swap_row.setChecked(True)

    # screenshot + recording
    win.output_dir = out / "media"
    win.screenshot()
    pump(0.3)
    shot("08_screenshot_toast")
    win.rec_btn.setChecked(True)
    win.toggle_recording()
    pump(3.0)
    shot("09_recording")
    win.rec_btn.setChecked(False)
    win.toggle_recording()
    pump(0.5)
    media = sorted((out / "media").glob("*"))
    print("media:", [m.name for m in media])
    if not any(m.suffix == ".png" for m in media) or not any(m.suffix in (".mp4", ".avi") for m in media):
        failures.append("screenshot or recording missing")

    # virtual camera: OBS missing -> clear error + download button; then live
    import fake_vcam
    from fake_vcam import FakeOBSState

    win.engine.vcam.backend = fake_vcam.install()
    win.engine.vcam.RETRY_S = 0.3
    FakeOBSState.installed = False
    win.vcam_btn.click()
    wait_for(lambda: win.engine.vcam.state == "error", 5, "virtual camera error without OBS")
    pump(0.5)
    if not (win.obs_btn.isVisible() and win.chip_vcam.isVisible() and win.vcam_row.isChecked()):
        failures.append("missing-OBS state not shown (button/chip/toggle)")
    shot("09b_vcam_no_obs")
    FakeOBSState.installed = True
    wait_for(lambda: win.engine.vcam.state == "live" and win.preview.vcam_live, 8,
             "virtual camera live")
    pump(1.5)
    shot("09c_vcam_live")
    print(f"virtual camera: {win.engine.vcam.message} sent={FakeOBSState.sent} "
          f"status='{win.vcam_status.text()}'")
    if win.obs_btn.isVisible() or FakeOBSState.sent < 10 or not win.vcam_btn.isChecked():
        failures.append("virtual camera live state wrong")
    if FakeOBSState.latest()[1].shape[:2] != (720, 1280):
        failures.append(f"virtual camera size {FakeOBSState.latest()[1].shape}")

    # feeding the virtual camera back into itself is refused
    win.camera_combo.setCurrentIndex(2)
    win._on_camera_changed()
    pump(0.5)
    if win.engine.camera_index != 0 or not win.engine.running or win._selected_camera() != 0:
        failures.append("virtual camera was accepted as the input device")
    if "virtual camera" not in win.toast._text.text():
        failures.append(f"refusal not explained, toast='{win.toast._text.text()}'")
    shot("09d_vcam_loop_refused")

    # face shield: person leaves the picture
    world.face_hidden.set()
    pump(1.5)
    if not (win.preview._packet.stats.shielded and "Face shield" in win.preview.hint_text):
        failures.append(f"face shield not shown: hint='{win.preview.hint_text}'")
    shot("09e_face_shield")
    world.face_hidden.clear()
    wait_for(lambda: win.preview._packet.stats.faces > 0 and not win.preview._packet.stats.shielded,
             8, "face back after shield")

    # narrowest window: control bar must still fit
    win.resize(1080, 680)
    pump(0.8)
    shot("09f_narrow_window")
    bar = win.start_btn.parentWidget()
    if win.start_btn.geometry().right() > bar.width() or win.metrics.width() < 60:
        failures.append("control bar overflows at minimum width")
    win.resize(1440, 900)
    pump(0.3)

    win.vcam_btn.click()
    wait_for(lambda: win.engine.vcam.state == "off", 5, "virtual camera off")
    pump(0.3)
    if FakeOBSState.open_count or win.chip_vcam.isVisible() or win.preview.vcam_live:
        failures.append("virtual camera not released / UI not reset")

    # camera unplug -> reconnect overlay
    world.unplugged.set()
    pump(1.5)
    shot("10_reconnecting")
    if win._camera_status != "reconnecting":
        failures.append(f"camera status {win._camera_status} after unplug")
    world.unplugged.clear()
    wait_for(lambda: win._camera_status == "live", 10, "camera recovery")

    # camera switch to a camera that is offline -> reconnecting, then back
    win.camera_combo.setCurrentIndex(1)
    win._on_camera_changed()
    pump(1.5)
    print("after switching to offline cam:", win._camera_status)
    win.camera_combo.setCurrentIndex(0)
    win._on_camera_changed()
    wait_for(lambda: win._camera_status == "live", 10, "switch back to camera 0")

    # model manager dialog
    win.open_model_manager()
    pump(0.6)
    shot("11_model_manager", win._manager)
    win._manager.close()

    win.stop_camera()
    pump(0.6)
    shot("12_stopped")

    # responsible-use dialog render
    from visage.ui.dialogs import ResponsibleUseDialog

    dlg = ResponsibleUseDialog(win)
    dlg.show()
    pump(0.3)
    shot("13_consent_dialog", dlg)
    dlg.close()

    win.close()
    pump(0.3)
    print("output:", out)
    if failures:
        print("FAILURES:", *failures, sep="\n  ")
        return 1
    print("ALL UI CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
