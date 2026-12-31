"""Keyboard and session checks against the native dashboard controls."""

import os
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialogButtonBox

from ui import MainWindow, PipelineWorker, RuntimeSettings, SettingsDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_settings_keyboard_toggle_and_cancel(app):
    settings = RuntimeSettings()
    dialog = SettingsDialog(settings)
    dialog.show()
    dialog.activateWindow()
    app.processEvents()
    try:
        assert not dialog.side_camera_spin.isEnabled()
        dialog.front_camera_spin.setFocus()
        QTest.keyClick(dialog.front_camera_spin, Qt.Key_Tab)
        assert dialog.camera_mode.hasFocus()
        QTest.keyClick(dialog.camera_mode, Qt.Key_Down)
        assert dialog.side_camera_spin.isEnabled()
        QTest.keyClick(dialog.camera_mode, Qt.Key_Tab)
        assert dialog.side_camera_spin.hasFocus()
        QTest.keyClick(dialog.side_camera_spin, Qt.Key_Up)
        QTest.keyClick(dialog.side_camera_spin, Qt.Key_Tab)
        assert dialog.confidence_slider.hasFocus()
        QTest.keyClick(dialog.confidence_slider, Qt.Key_Right)
        assert dialog.confidence_value.text() == "76%"
        assert settings.side_camera_index == 2
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Cancel).click()
        assert settings == RuntimeSettings()
    finally:
        dialog.close()


def test_keyboard_navigation_overflow_and_clear(app, monkeypatch):
    window = MainWindow()
    window.resize(760, 540)
    window.show()
    window.activateWindow()
    app.processEvents()

    def configure(dialog):
        dialog.camera_mode.setCurrentIndex(1)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()
        return dialog.result()

    monkeypatch.setattr(SettingsDialog, "exec_", configure)
    try:
        window.start_button.setFocus()
        QTest.keyClick(window.start_button, Qt.Key_Tab)
        assert window.settings_button.hasFocus()
        QTest.keyClick(window.settings_button, Qt.Key_Space)
        assert window.settings.stereo_enabled
        assert window.side_status.text() == "Stopped"
        QTest.keyClick(window.settings_button, Qt.Key_Tab)
        assert window.presentation_button.hasFocus()
        QTest.keyClick(window.presentation_button, Qt.Key_Tab)
        assert window.clear_button.hasFocus()
        QTest.keyClick(window.clear_button, Qt.Key_Tab)
        display = window.ticker.text_display
        assert display.hasFocus()
        assert display.font().pointSize() >= 24
        words = [f"SIGN{i}" for i in range(80)]
        for word in words:
            window.ticker.add_gloss(word)
        app.processEvents()
        assert window.ticker.text == " ".join(words)
        scroll = display.verticalScrollBar()
        assert scroll.maximum() > 0
        assert display.viewport().rect().intersects(display.cursorRect())
        QTest.keyClick(display, Qt.Key_Tab)
        assert window.start_button.hasFocus()
        window.clear_button.click()
        assert not window.ticker.glosses
    finally:
        window.close()


def test_start_stop_restart_and_fallback(app):
    release = Event()

    class CameraStub(PipelineWorker):
        def run(self):
            self._stop_event.wait(3)
            release.wait(3)

    window = MainWindow(RuntimeSettings(stereo_enabled=True), worker_factory=CameraStub)
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    try:
        window.start_button.click()
        first = window.worker
        first.frames_ready.emit(frame, frame)
        first.telemetry_ready.emit({"sync_delta_ms": 1, "fusion_status": "Triangulated"})
        assert window.session_label.text() == "Running"
        assert window.side_view.has_frame
        first.telemetry_ready.emit({"single_camera": True, "fallback_reason": "Side stopped"})
        first.frames_ready.emit(frame, frame)
        assert window.front_view.has_frame and not window.side_view.has_frame
        assert window.side_status.text() == "Unavailable"
        window.stop_button.click()
        assert window.session_label.text() == "Stopping"
        assert not window.start_button.isEnabled()
        first.frames_ready.emit(frame, frame)
        assert not window.front_view.has_frame
        release.set()
        assert first.wait(1500)
        app.processEvents()
        assert window.session_label.text() == "Stopped"
        window.start_button.click()
        assert window.worker is not first
        window.worker.frames_ready.emit(frame, frame)
        assert window.side_view.has_frame
        assert window.fallback_label.isHidden()
        assert window.stop_button.isEnabled()
    finally:
        release.set()
        window.stop_pipeline()
        assert window.worker.wait(1500)
        window.close()


@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("maximized", [False, True])
def test_presentation_round_trip_during_recognition(app, stereo, maximized):
    class DemoWorker(PipelineWorker):
        def run(self):
            self._stop_event.wait(5)

    window = MainWindow(RuntimeSettings(stereo_enabled=stereo), worker_factory=DemoWorker)
    window.resize(760, 540)
    if maximized:
        window.showMaximized()
    else:
        window.show()
    window.activateWindow()
    window.start_button.click()
    worker = window.worker
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    try:
        worker.frames_ready.emit(frame, frame)
        worker.prediction_ready.emit("HELLO", .95, 5)
        app.processEvents()
        size = window.size()
        display = window.ticker.text_display
        assert window.side_view.isVisible() == stereo
        assert display.font().pointSize() == 32
        display.setFocus()
        QTest.keyClick(display, Qt.Key_F11)
        app.processEvents()
        assert window.isFullScreen() and window.metrics.isVisible()
        assert display.font().pointSize() >= 40
        assert window.side_view.isVisible() == stereo
        assert window.stop_button.isVisible()
        worker.prediction_ready.emit("WORLD", .92, 5)
        assert display.extraSelections()[0].cursor.selectedText() == "WORLD"
        QTest.keyClick(display, Qt.Key_Escape)
        app.processEvents()
        assert not window.isFullScreen() and window.isMaximized() == maximized
        assert window.size() == size
        assert window.worker is worker and worker.isRunning()
        assert window.metrics.isVisible() and display.font().pointSize() == 32
        assert window.ticker.text == "HELLO WORLD"
        window.presentation_button.click()
        assert window.isFullScreen()
        QTest.keyClick(window, Qt.Key_F11)
        assert not window.isFullScreen()
        window.clear_button.click()
        assert not display.extraSelections()
    finally:
        window.stop_pipeline()
        worker.wait(1500)
        window.close()


def test_fallback_expands_front_and_recovers_stereo(app):
    window = MainWindow(RuntimeSettings(stereo_enabled=True))
    window.show()
    try:
        app.processEvents()
        width = window.front_view.width()
        window._update_telemetry({"single_camera": True, "fallback_reason": "Side stopped"})
        app.processEvents()
        assert window.front_view.width() > width * 1.9
        assert not window.side_view.isVisible()
        assert window.fallback_label.isVisible()
        assert window.fallback_label.text() == "Second camera unavailable — single-camera mode active."
        assert window.fallback_label.toolTip() == "Side stopped"
        assert not window._fallback_row.isVisible()
        assert window.settings.stereo_enabled
        assert SettingsDialog(window.settings).camera_mode.currentText() == "Dual Cameras"
        assert window.front_view._letterbox_color.name() == "#19232a"
        window._update_telemetry({"sync_delta_ms": 5})
        app.processEvents()
        assert window.side_view.isVisible()
        assert not window.fallback_label.isVisible()
        assert window.front_view._letterbox_color.name() == "#080808"
        assert abs(window.front_view.width() - window.side_view.width()) <= 1
    finally:
        window.close()


def test_confidence_percent_input_validation_and_apply(app):
    settings = RuntimeSettings()
    dialog = SettingsDialog(settings)
    dialog.show()
    app.processEvents()
    try:
        spin = dialog.confidence_value
        dialog.confidence_slider.setValue(78)
        assert spin.value() == 78
        spin.setValue(65)
        assert dialog.confidence_slider.value() == 65
        assert settings.confidence_threshold == pytest.approx(.65)
        from PyQt5.QtGui import QValidator
        for invalid in ("101%", "abc%", "-1%"):
            assert spin.validate(invalid, len(invalid))[0] != QValidator.Acceptable
        assert spin.validate("65%", 3)[0] == QValidator.Acceptable
        spin.setValue(2)
        assert spin.value() == dialog.confidence_slider.minimum()
        spin.setValue(150)
        assert spin.value() == dialog.confidence_slider.maximum()
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin.lineEdit(), "65")
        spin.interpretText()
        assert spin.value() == 65 and dialog.confidence_slider.value() == 65
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()
        assert settings.confidence_threshold == pytest.approx(.65)
    finally:
        dialog.close()


def test_confidence_default_live_apply_and_new_launch(app, monkeypatch):
    from types import SimpleNamespace
    from asl_stereo.models import InferenceEngine
    from asl_stereo.preprocessing import PreprocessingPipeline
    from tests.fixtures.synthetic_landmarks import make_normalized_motion

    class Engine:
        class_map = {0: "HELLO", 1: "NO", 2: "YES"}

        def predict(self, tensor):
            return SimpleNamespace(probabilities=(0.70, 0.20, 0.10), latency_ms=1.0)

    class CameraStub(PipelineWorker):
        def run(self):
            self._stop_event.wait(10)

    workers = []

    def factory(settings):
        worker = CameraStub(settings, inference_engine=Engine())
        workers.append(worker)
        return worker

    def adjust(dialog):
        assert dialog.confidence_value.value() == 75
        dialog.confidence_value.setValue(65)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()
        return dialog.result()

    def cancel(dialog):
        assert dialog.confidence_slider.value() == 65
        dialog.confidence_slider.setValue(90)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Cancel).click()
        return dialog.result()

    def classify(worker):
        worker._classify_gesture(
            make_normalized_motion(12), PreprocessingPipeline(), timestamp_ns=1
        )
        app.processEvents()

    window = MainWindow(worker_factory=factory)
    try:
        assert window.settings.confidence_threshold == pytest.approx(0.75)
        window.start_pipeline()
        first = window.worker
        engine = first.inference_engine
        assert first._confidence_threshold == pytest.approx(0.75)
        assert InferenceEngine.MIN_MARGIN == pytest.approx(0.15)
        classify(first)
        assert window.ticker.text == ""
        monkeypatch.setattr(SettingsDialog, "exec_", adjust)
        window.open_settings()
        assert window.settings.confidence_threshold == pytest.approx(0.65)
        assert first._confidence_threshold == pytest.approx(0.65)
        assert window.worker is first and first.inference_engine is engine
        assert first.isRunning() and not first._stop_event.is_set() and len(workers) == 1
        classify(first)
        assert window.ticker.text == "HELLO"
        monkeypatch.setattr(SettingsDialog, "exec_", cancel)
        window.open_settings()
        assert first._confidence_threshold == pytest.approx(0.65)
        assert window.settings.confidence_threshold == pytest.approx(0.65)
    finally:
        window.stop_pipeline()
        assert window.worker.wait(1500)
        window.close()
        app.processEvents()

    relaunched = MainWindow(worker_factory=factory)
    try:
        relaunched.start_pipeline()
        assert relaunched.settings.confidence_threshold == pytest.approx(0.75)
        assert relaunched.worker._confidence_threshold == pytest.approx(0.75)
        assert SettingsDialog(relaunched.settings).confidence_value.value() == 75
        classify(relaunched.worker)
        assert relaunched.ticker.text == ""
        assert len(workers) == 2
    finally:
        relaunched.stop_pipeline()
        assert relaunched.worker.wait(1500)
        relaunched.close()
        app.processEvents()


def test_dual_preview_fallback_keeps_equal_views(app):
    window = MainWindow(RuntimeSettings(stereo_enabled=True))
    window.resize(900, 600)
    window.show()
    try:
        frame = np.ones((90, 160, 3), dtype=np.uint8)
        window._update_telemetry(dict(single_camera=True, side_preview_available=True,
                                      fallback_reason="Calibration missing"))
        window._update_frames(frame, frame)
        app.processEvents()
        assert window.front_view.has_frame and window.side_view.has_frame
        assert window.side_view.isVisible()
        assert "Single-camera recognition" in window.fallback_label.text()
        assert window.fusion_badge.text() == "Fallback"
        assert abs(window.front_view.width() - window.side_view.width()) <= 1
        assert window.front_view.height() == window.side_view.height()
        window.settings.stereo_enabled = False
        window._reset_session("Idle")
        app.processEvents()
        assert not window.side_view.isVisible()
        assert window.front_view.width() > 800
    finally:
        window.close()
