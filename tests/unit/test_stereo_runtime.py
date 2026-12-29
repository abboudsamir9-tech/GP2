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
        dialog.confidence_value.setValue(74)
        return dialog.Accepted

    def toggle(dialog):
        dialog.camera_mode.setCurrentIndex(int(not enabled))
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
    # The scripted clock is strictly ordered, so use its tick as frame identity.
    return TimestampedFrame(camera_id=name, frame_index=stamp, timestamp_ns=stamp,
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
    front = Camera("front", [time.monotonic_ns()])

    def factory(index, *, camera_id, **kwargs):
        opened.append(index)
        if camera_id == "side":
            if case == "unavailable":
                raise RuntimeError("device busy")
            return Camera("side", [time.monotonic_ns()])
        return front

    worker = PipelineWorker(
        RuntimeSettings(stereo_enabled=True, side_camera_index=0 if case == "same" else 1),
        camera_factory=factory, extractor_factory=Extractor, inference_engine=object(),
        calibration=StereoCalibration(*make_projection_matrices()) if case == "unavailable" else None,
    )
    window = MainWindow(worker.settings)
    window.worker = worker
    worker.telemetry_ready.connect(window._update_telemetry)
    observed = []
    notices = []
    errors = []
    worker.error_occurred.connect(errors.append)

    def display(camera):
        until(app, lambda: bool(worker._extraction_times))
        app.processEvents()
        observed.append(camera.is_running)
        notices.append((window.fallback_label.text(), window.fallback_label.toolTip(),
                        not window.fallback_label.isHidden(), window.sync_badge.text()))
        worker.stop()

    monkeypatch.setattr(worker, "_display_loop", display)
    worker.run()
    app.processEvents()
    assert not errors
    assert observed == [True]
    assert opened == ([0] if case == "same" else [0, 1])
    message, detail, visible, sync_status = notices[0]
    assert reason in detail
    assert visible and "SINGLE-CAMERA" in sync_status
    if case in ("missing", "invalid"):
        assert reason in message
    else:
        assert message == "Second camera unavailable — single-camera mode active."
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
                            calibration=StereoCalibration(*make_projection_matrices()),
                            monotonic_ns=lambda: 300_000_000)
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
    now = 0.0
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), extractor_factory=Extractor,
                            monotonic_ns=lambda: int(now * 1e9))
    front = Camera("front", [100, 200, 300, 400, 500])
    side = Camera("side")
    side.is_running = condition != "disconnected"
    worker._side_camera = side
    monkeypatch.setattr(front, "get_frame", lambda *, timeout: frame("front", int(now * 1e9)))

    def next_side(*, timeout):
        nonlocal now
        now += 1
        if condition == "out_of_sync":
            return frame("side", int(now * 1e9))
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
    worker._vision_loop(front, side, frame("front", 0), None)
    assert not errors
    if condition != "disconnected":
        assert states[0]["sync_lost"] and now == 3
    expected = "No synchronized pairs" if condition == "out_of_sync" else "Side camera 1 stopped"
    assert expected in states[-1]["fallback_reason"]
    assert states[-1]["single_camera"] and states[-1]["mediapipe_tracking"]
    assert side.is_running == (condition == "out_of_sync")
    assert (worker._side_camera is side) == (condition == "out_of_sync")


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


@pytest.mark.parametrize("calibrated", [False, True])
def test_dual_camera_keeps_live_preview_when_calibration_unavailable(app, monkeypatch, calibrated):
    """Both live capture handles are owned even when only front recognition runs."""
    calibration = StereoCalibration(*make_projection_matrices()) if calibrated else StereoCalibration()
    front = Camera("front", [time.monotonic_ns()])
    side = Camera("side", [time.monotonic_ns()])
    for camera, shade in ((front, 40), (side, 120)):
        camera.peek_latest_frame = lambda camera=camera, shade=shade: TimestampedFrame(
            camera_id=camera.name, frame_index=1, timestamp_ns=time.monotonic_ns(),
            frame_buffer=np.full((2, 2, 3), shade, dtype=np.uint8), health_meta={})
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), calibration=calibration,
                            camera_factory=lambda index, **kwargs: (front, side)[index])
    window = MainWindow(worker.settings)
    window.worker = worker
    window.show()
    states = []
    worker.telemetry_ready.connect(states.append)
    worker.telemetry_ready.connect(window._update_telemetry)
    try:
        camera, first = worker._open_camera(0, "front")
        recognition_side, first_side = worker._open_side_camera(0, first)
        assert worker._side_camera is side and side.is_running
        assert (recognition_side is side) == calibrated
        assert (first_side is not None) == calibrated
        if not calibrated:
            assert states[-1]["single_camera"] and states[-1]["side_preview_available"]
        published = []

        def deliver(front_frame, side_frame, **metadata):
            published.append((front_frame.copy(), side_frame.copy()))
            window._update_frames(front_frame, side_frame)
            if len(published) == 1:
                side.request_stop()
            else:
                worker.stop()

        monkeypatch.setattr(worker, "_publish_frames", deliver)
        worker._display_loop(camera)
        assert published[0][0].mean() == 40 and published[0][1].mean() == 120
        assert published[1][1].size == 0
        assert not window.side_view.has_frame
        assert window.side_status.text() == "Unavailable"
        worker._shutdown_resources(None)
        assert not front.is_running and not side.is_running
    finally:
        worker.stop()
        worker._shutdown_resources(None)
        window.close()


def test_preview_staleness_clears_cached_side_frame_without_waiting_for_fusion(app, monkeypatch):
    now = 1
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), monotonic_ns=lambda: now)
    front, side = Camera("front"), Camera("side")
    worker._side_camera = side
    def fresh():
        fresh.index += 1
        return TimestampedFrame(camera_id="front", frame_index=fresh.index, timestamp_ns=now,
                                frame_buffer=np.ones((2, 2, 3), dtype=np.uint8), health_meta={})
    fresh.index = 0
    front.peek_latest_frame = fresh
    # The capture backend still reports running but never changes its cached frame.
    side.peek_latest_frame = lambda: frame("side", 1)
    worker._single_camera("Missing calibration", keep_preview=True)
    states = []
    monkeypatch.setattr(worker, "_publish_telemetry", states.append)
    segmenter = SimpleNamespace(accept_capture=lambda *_: True, append=lambda _: None,
                                state=SimpleNamespace(value="Waiting"))
    monkeypatch.setattr("ui.dashboard.PREVIEW_STALE_S", 0.001)
    published = []

    def collect(front_frame, side_frame, **metadata):
        nonlocal now
        published.append(side_frame.size)
        worker._process_single_frame(frame("front", now), Extractor(), None, segmenter, 0, 0)
        now += 2_000_000
        if len(published) == 2:
            side.peek_latest_frame = fresh
        if len(published) >= 3:
            worker.stop()

    monkeypatch.setattr(worker, "_publish_frames", collect)
    worker._display_loop(front)
    assert published == [12, 0, 12]
    assert [s["side_preview_available"] for s in states] == [True, False, True]
    assert "stopped delivering" in states[1]["fallback_reason"]
    assert states[2]["fallback_reason"] == "Missing calibration"
