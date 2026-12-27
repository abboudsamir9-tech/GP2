"""Runtime camera settings and sync transitions without camera hardware."""

import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from asl_stereo.contracts import TimestampedFrame
from asl_stereo.stereo import StereoCalibration
from tests.fixtures.synthetic_cameras import make_projection_matrices
from tests.fixtures.synthetic_landmarks import make_landmark_frame
from ui import MainWindow, PipelineWorker, RuntimeSettings, SettingsDialog
from ui.qt_messages import map_telemetry


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def until(app, condition):
    deadline = time.monotonic() + 2
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert condition()


@pytest.mark.parametrize("enabled", [False, True])
def test_toggle_waits_for_release_and_confidence_is_live(app, monkeypatch, enabled):
    workers = []
    release = threading.Event()

    class Worker(PipelineWorker):
        def run(self):
            self._stop_event.wait(3)
            release.wait(3)

    def factory(settings):
        workers.append(Worker(settings))
        return workers[-1]

    def adjust(dialog):
        dialog.confidence_slider.setValue(74)
        return dialog.Accepted

    def toggle(dialog):
        dialog.stereo_checkbox.setChecked(not enabled)
        return dialog.Accepted

    window = MainWindow(RuntimeSettings(stereo_enabled=enabled), worker_factory=factory)
    window.start_pipeline()
    try:
        first = workers[0]
        monkeypatch.setattr(SettingsDialog, "exec_", adjust)
        window.open_settings()
        assert first._confidence_threshold == pytest.approx(0.74)
        assert not first._stop_event.is_set()
        monkeypatch.setattr(SettingsDialog, "exec_", toggle)
        window.open_settings()
        assert first._stop_event.is_set()
        app.processEvents()
        window.start_pipeline()
        assert len(workers) == 1 and not first.cleanup_complete
        release.set()
        until(app, lambda: len(workers) == 2)
        assert first.cleanup_complete
        assert workers[1].settings.stereo_enabled is not enabled
        assert workers[1]._confidence_threshold == pytest.approx(0.74)
    finally:
        release.set()
        window.stop_pipeline()
        assert window.worker.wait(1500)
        window.close()
        app.processEvents()


class Extractor:
    last_results = None

    def process(self, *args, **kwargs):
        return SimpleNamespace(coordinates=make_landmark_frame(), hand_presence=np.ones(2))

    def close(self):
        pass


def frame(name, stamp):
    return TimestampedFrame(camera_id=name, frame_index=0, timestamp_ns=stamp,
                            frame_buffer=np.zeros((2, 2, 3), dtype=np.uint8), health_meta={})


class Camera:
    is_running = True
    actual_fps = capture_fps = 30.0
    last_error = None

    def __init__(self, name, times=()):
        self.name = name
        self.times = iter(times)

    def start(self, *, timeout):
        self.is_running = True

    def get_frame(self, *, timeout):
        stamp = next(self.times, None)
        return None if stamp is None else frame(self.name, stamp)

    def request_stop(self):
        self.is_running = False

    def stop(self):
        self.request_stop()


@pytest.mark.parametrize(("case", "reason"), [
    ("missing", "missing"),
    ("invalid", "Invalid stereo calibration"),
    ("same", "Both views"),
    ("unavailable", "Side camera 1 unavailable"),
])
def test_front_continues_with_visible_reason(app, monkeypatch, tmp_path, case, reason):
    monkeypatch.setattr("ui.dashboard.PROJECT_ROOT", tmp_path)
    if case == "invalid":
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/calibration_params.json").write_text("{", encoding="utf-8")
    opened = []
    front = Camera("front", [1])

    def factory(index, *, camera_id, **kwargs):
        opened.append(index)
        if camera_id == "side":
            raise RuntimeError("device busy")
        return front

    worker = PipelineWorker(
        RuntimeSettings(stereo_enabled=True, side_camera_index=0 if case == "same" else 1),
        camera_factory=factory, extractor_factory=Extractor, inference_engine=object(),
        calibration=StereoCalibration(*make_projection_matrices()) if case == "unavailable" else None,
    )
    window = MainWindow()
    window.worker = worker
    worker.telemetry_ready.connect(window._update_telemetry)
    observed = []
    errors = []
    worker.error_occurred.connect(errors.append)

    def display(camera):
        until(app, lambda: bool(worker._extraction_times))
        app.processEvents()
        observed.append(camera.is_running)
        worker.stop()

    monkeypatch.setattr(worker, "_display_loop", display)
    worker.run()
    app.processEvents()
    assert not errors
    assert observed == [True]
    assert opened == ([0, 1] if case == "unavailable" else [0])
    assert reason in window.fallback_label.text()
    assert not window.fallback_label.isHidden()
    assert "SINGLE-CAMERA" in window.sync_badge.text()
    window.close()


def test_calibration_checks_order_size_and_geometry(monkeypatch, tmp_path):
    front, side = make_projection_matrices()
    data = dict(front_camera_index=0, side_camera_index=1, image_size=[640, 480],
                P_front=front, P_side=side)
    monkeypatch.setattr("asl_stereo.stereo.calibration._read_json", lambda _: data)
    path = tmp_path / "calibration_params.json"
    assert StereoCalibration.for_camera_pair(path, (0, 1), (640, 480)).available
    with pytest.raises(ValueError, match="calibrated for"):
        StereoCalibration.for_camera_pair(path, (1, 0), (640, 480))
    with pytest.raises(ValueError, match="size"):
        StereoCalibration.for_camera_pair(path, (0, 1), (1280, 720))
    data["P_side"] = front
    with pytest.raises(ValueError, match="distinct"):
        StereoCalibration.for_camera_pair(path, (0, 1), (640, 480))
    del data["side_camera_index"]
    with pytest.raises(ValueError, match="indices"):
        StereoCalibration.for_camera_pair(path, (0, 1), (640, 480))


def test_rejection_and_recovery_bypass_throttle(app):
    # +40 ms, then +40 ms plus one ns, then -40 ms.
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), extractor_factory=Extractor,
                            calibration=StereoCalibration(*make_projection_matrices()))
    front = Camera("front", [200_000_000, 300_000_000])
    side = Camera("side", [240_000_001, 260_000_000])
    states, errors = [], []
    window = MainWindow()
    window.worker = worker
    worker.error_occurred.connect(errors.append)
    worker.telemetry_ready.connect(window._update_telemetry)

    def collect(values):
        states.append((values.get("sync_delta_ms"), window.sync_badge.text()))
        if len(states) == 3:
            worker.stop()

    worker.telemetry_ready.connect(collect)
    worker._vision_loop(front, side, frame("front", 100_000_000), frame("side", 140_000_000))
    assert not errors
    assert [s[0] for s in states] == [40, None, -40]
    assert "Synchronized" in states[0][1]
    assert "Desynced" in states[1][1]
    assert "Synchronized" in states[2][1]
    assert not map_telemetry({"sync_delta_ms": -40.000001}).sync_ok
    window.close()


@pytest.mark.parametrize("condition", ["disconnected", "silent", "out_of_sync"])
def test_side_loss_keeps_front_processing(app, monkeypatch, condition):
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), extractor_factory=Extractor)
    front = Camera("front", [100, 200, 300, 400, 500])
    side = Camera("side")
    side.is_running = condition != "disconnected"
    now = 0.0

    def next_side(*, timeout):
        nonlocal now
        now += 1
        if condition == "out_of_sync":
            return frame("side", int(now * 100_000_000))
        return None

    monkeypatch.setattr("ui.dashboard.time", SimpleNamespace(
        monotonic=lambda: now, perf_counter=time.perf_counter))
    monkeypatch.setattr(side, "get_frame", next_side)
    states, errors = [], []
    worker.error_occurred.connect(errors.append)

    def collect(values):
        states.append(values)
        if values.get("single_camera") and "fps" in values:
            worker.stop()

    worker.telemetry_ready.connect(collect)
    worker._vision_loop(front, side, frame("front", 1), None)
    assert not errors
    if condition != "disconnected":
        assert states[0]["sync_lost"] and now == 3
    expected = "No synchronized pairs" if condition == "out_of_sync" else "Side camera 1 stopped"
    assert expected in states[-1]["fallback_reason"]
    assert states[-1]["single_camera"] and states[-1]["mediapipe_tracking"]
    assert not side.is_running


def test_silence_expires_and_single_camera_cancels_timer(app, monkeypatch):
    monkeypatch.setattr("ui.dashboard.SYNC_STALE_MS", 30)
    window = MainWindow()
    window._update_telemetry({"sync_delta_ms": 40})
    until(app, lambda: "Desynced" in window.sync_badge.text())
    window._update_telemetry({"sync_delta_ms": -40})
    assert "Synchronized" in window.sync_badge.text()
    window._update_telemetry({"single_camera": True, "fallback_reason": "Side stopped"})
    assert not window._sync_timer.isActive()
    assert "SINGLE-CAMERA" in window.sync_badge.text()
    assert window.fallback_label.text() == "Side stopped"
    window.close()
