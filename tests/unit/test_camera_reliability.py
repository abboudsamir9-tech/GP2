"""Controlled capture-age, Qt ordering and camera recovery regressions."""

import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from asl_stereo.capture import CameraWorker, Synchronizer
from asl_stereo.contracts import SynchronizedFramePair, TimestampedFrame
from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS, frame_is_fresh
from asl_stereo.stereo import StereoCalibration
from tests.fixtures.synthetic_cameras import make_projection_matrices
from ui import MainWindow, PipelineWorker, RuntimeSettings
from ui.video_widget import VideoWidget


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def frame(role, stamp, index=0, **meta):
    return TimestampedFrame(role, index, stamp, np.ones((8, 8, 3), np.uint8), meta)


def until(predicate, timeout=4.0, app=None):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        time.sleep(0.005)
    assert predicate()


@pytest.mark.parametrize("age, expected", [
    (-1, False), (0, True), (FRAME_FRESHNESS_NS - 1, True),
    (FRAME_FRESHNESS_NS, False), (FRAME_FRESHNESS_NS + 1, False),
])
def test_acquisition_age_boundary(age, expected):
    now = 10_000_000_000
    assert frame_is_fresh(frame("front", now - age), now) is expected


def test_read_start_is_conservative_when_native_delivery_is_delayed():
    now = 1_000_000_000
    record = frame("front", now, read_started_ns=now - FRAME_FRESHNESS_NS)
    assert not frame_is_fresh(record, now)


@pytest.mark.parametrize("origin", [None, -1, 1_000_000_001, "old"])
def test_invalid_acquisition_metadata_is_rejected(origin):
    now = 1_000_000_000
    assert not frame_is_fresh(frame("front", now, read_started_ns=origin), now)


class Capture:
    def __init__(self, role, mode=lambda: "live"):
        self.role = role
        self.mode = mode
        self.releases = 0
        self.released = threading.Event()

    def isOpened(self):
        return not self.released.is_set()

    def set(self, *args):
        return True

    def read(self):
        self.released.wait(0.012)
        if self.released.is_set() or self.mode() == "stall":
            return False, None
        if self.mode() == "disconnect":
            raise RuntimeError("synthetic disconnected camera")
        return True, np.full((8, 8, 3), 50 if self.role == "front" else 100, np.uint8)

    def release(self):
        self.releases += 1
        self.released.set()


def test_camera_restart_cannot_return_previous_session_cache():
    mode = "live"
    first = Capture("front", lambda: mode)
    second = Capture("front", lambda: mode)
    handles = iter((first, second))
    camera = CameraWorker(0, camera_id="front", warmup_frames=0,
                          capture_factory=lambda _: next(handles))
    try:
        camera.start()
        old = camera.get_frame(timeout=1)
        assert old is not None
        mode = "disconnect"
        until(lambda: not camera.is_running)
        assert camera.peek_latest_frame() is None
        assert camera.get_frame() is None
        mode = "stall"
        camera.start()
        assert camera.peek_latest_frame() is None
        assert camera.get_frame(timeout=0.03) is None
        mode = "live"
        new = camera.get_frame(timeout=1)
        assert new is not None
        assert new.health_meta["camera_session"] != old.health_meta["camera_session"]
        assert new.frame_index > old.frame_index
    finally:
        camera.stop()
    assert first.releases == second.releases == 1


def test_native_delayed_read_is_never_published():
    now = 1_000_000_000
    delivered = threading.Event()

    class DelayedCapture(Capture):
        def read(self):
            nonlocal now
            if not delivered.is_set():
                now += FRAME_FRESHNESS_NS
                delivered.set()
                return True, np.ones((8, 8, 3), np.uint8)
            return super().read()

    capture = DelayedCapture("front")
    camera = CameraWorker(0, camera_id="front", warmup_frames=0,
                          capture_factory=lambda _: capture, monotonic_ns=lambda: now)
    try:
        camera.start()
        assert delivered.wait(1)
        record = camera.get_frame(timeout=1)
        assert record is not None and record.frame_buffer.mean() == 50
        assert camera.peek_latest_frame().frame_buffer.mean() == 50
    finally:
        camera.stop()


def test_running_camera_cache_expires_even_without_index_change():
    now = 1_000_000_000
    mode = "live"
    capture = Capture("front", lambda: mode)
    camera = CameraWorker(0, camera_id="front", warmup_frames=0,
                          capture_factory=lambda _: capture, monotonic_ns=lambda: now)
    try:
        camera.start()
        assert camera.get_frame(timeout=1) is not None
        mode = "stall"
        now += FRAME_FRESHNESS_NS
        assert camera.is_running
        assert camera.peek_latest_frame() is None
        assert camera.get_frame() is None
    finally:
        camera.stop()


def test_live_synchronizer_rejects_already_stale_and_expired_queued_frames():
    now = 1_000_000_000
    sync = Synchronizer(monotonic_ns=lambda: now)
    assert sync.add_front(frame("front", now - FRAME_FRESHNESS_NS)) is None
    assert sync.add_side(frame("side", now - FRAME_FRESHNESS_NS)) is None
    assert sync.queue_sizes == (0, 0)
    assert sync.add_front(frame("front", now)) is None
    now += FRAME_FRESHNESS_NS
    assert sync.add_side(frame("side", now - FRAME_FRESHNESS_NS + 1)) is None
    assert sync.queue_sizes == (0, 1)
    sync.purge()
    assert sync.add_front(frame("front", now - 40_000_000)) is None
    pair = sync.add_side(frame("side", now))
    assert pair is not None and pair.delta_t_ns == 40_000_000


class Adapter:
    is_running = True
    last_error = None
    capture_fps = actual_fps = 30.0

    def __init__(self, record=None):
        self.record = record

    def peek_latest_frame(self):
        return self.record

    def get_frame(self, timeout=0):
        result, self.record = self.record, None
        return result

    def stop(self):
        self.is_running = False

    request_stop = stop


@pytest.mark.parametrize("age, expected", [
    (FRAME_FRESHNESS_NS - 1, True), (FRAME_FRESHNESS_NS, False),
    (5_000_000_000, False),
])
def test_display_loop_first_observation_checks_capture_age(app, age, expected):
    now = 10_000_000_000
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), monotonic_ns=lambda: now)
    front = Adapter(frame("front", now - age))
    worker._side_camera = Adapter(frame("side", now - age))
    observed = []

    def deliver(front_view, side_view, **metadata):
        observed.append((bool(front_view.size), bool(side_view.size)))
        worker.stop()

    worker._publish_frames = deliver
    worker._display_loop(front)
    assert observed == [(expected, expected)]


def test_invalid_image_cannot_mark_camera_live_or_reach_recognition(app):
    window = MainWindow()
    worker = PipelineWorker(RuntimeSettings())
    bad = np.ones((8, 8), dtype=np.uint8)
    record = TimestampedFrame("front", 1, time.monotonic_ns(), bad, {})
    try:
        window._update_frames(bad, bad)
        assert not window.front_view.has_frame
        assert window.front_status.text() == "No signal"
        extractor = Mock()
        worker._process_single_frame(record, extractor, None, Mock(), 0, 0)
        extractor.process.assert_not_called()
    finally:
        window.close()

def test_startup_rejects_stale_record_and_uses_first_fresh_one(app):
    now = 1_000_000_000
    stale, valid = frame("front", now - FRAME_FRESHNESS_NS), frame("front", now, 1)
    camera = Adapter()
    camera.start = lambda **kwargs: None
    camera.get_frame = Mock(side_effect=[stale, valid])
    worker = PipelineWorker(RuntimeSettings(), camera_factory=lambda *a, **k: camera,
                            monotonic_ns=lambda: now)
    opened, first = worker._open_camera(0, "front")
    assert opened is camera and first is valid
    assert camera.get_frame.call_count == 2
    worker._shutdown_resources(None)


@pytest.mark.parametrize("dual", [False, True])
def test_startup_and_delayed_vision_input_cannot_enter_processing(app, dual):
    now = 1_000_000_000
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=dual), extractor_factory=Mock(),
                            monotonic_ns=lambda: now)
    stale_front = frame("front", now - FRAME_FRESHNESS_NS)
    stale_side = frame("side", now - FRAME_FRESHNESS_NS)
    front = Adapter(stale_front)
    side = Adapter(stale_side) if dual else None
    called = Mock()
    worker._process_single_frame = called
    worker._process_pair = called

    def poll(*, timeout):
        worker.stop()
        return stale_front

    front.get_frame = poll
    worker._vision_loop(front, side, stale_front, stale_side if dual else None)
    called.assert_not_called()


def test_pair_expires_during_extraction_before_fusion(app):
    now = 1_000_000_000
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), monotonic_ns=lambda: now)
    pair = SynchronizedFramePair(frame("front", now), frame("side", now), 0, 0)
    extractor = Mock()
    extractor.last_results = None

    def process(*args, **kwargs):
        nonlocal now
        now += FRAME_FRESHNESS_NS
        return SimpleNamespace(coordinates=np.zeros((46, 3)), hand_presence=np.zeros(2))

    extractor.process.side_effect = process
    matcher = Mock()
    segmenter = Mock()
    worker._process_pair(pair, extractor, extractor, matcher, None, segmenter, Mock(), 0, 0)
    assert extractor.process.call_count == 1
    matcher.match.assert_not_called()
    segmenter.append.assert_not_called()


def test_single_frame_expires_during_extraction_before_recognition(app):
    now = 1_000_000_000
    worker = PipelineWorker(RuntimeSettings(), monotonic_ns=lambda: now)
    extractor = Mock()

    def process(*args, **kwargs):
        nonlocal now
        now += FRAME_FRESHNESS_NS
        return SimpleNamespace(coordinates=np.zeros((46, 3)), hand_presence=np.zeros(2))

    extractor.process.side_effect = process
    segmenter = Mock()
    worker._process_single_frame(frame("front", now), extractor, None, segmenter, 0, 0)
    segmenter.append.assert_not_called()


def attach_window(worker, queued=False):
    window = MainWindow(worker.settings)
    window.worker = worker
    worker.frames_ready.connect(window._update_frames, Qt.QueuedConnection if queued else Qt.AutoConnection)
    worker.telemetry_ready.connect(window._update_telemetry)
    return window


def publish(worker, front, side, deadline):
    image = np.ones((8, 8, 3), np.uint8)
    empty = np.empty((0, 0, 3), np.uint8)
    worker._publish_frames(
        image if front else empty, image if side else empty,
        sources=(worker._front_camera, worker._side_camera),
        deadlines=(deadline if front else None, deadline if side else None),
    )


def test_qt_delivery_rechecks_age_and_expires_painted_preview(app):
    now = time.monotonic_ns()
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), monotonic_ns=lambda: now)
    worker._front_camera = Adapter()
    worker._side_camera = Adapter()
    window = attach_window(worker, queued=True)
    try:
        publish(worker, True, True, now + FRAME_FRESHNESS_NS)
        now += FRAME_FRESHNESS_NS
        app.processEvents()
        assert not window.front_view.has_frame and not window.side_view.has_frame
        assert window.front_status.text() == "No signal"
        assert window.side_status.text() == "Unavailable"
        publish(worker, True, True, now + FRAME_FRESHNESS_NS)
        app.processEvents()
        assert window.front_view.has_frame and window.side_view.has_frame
        now += FRAME_FRESHNESS_NS
        window._expire_previews()
        assert not window.front_view.has_frame and not window.side_view.has_frame
        assert window.side_status.text() == "Unavailable"
    finally:
        window.worker = None
        window.close()


def test_deferred_qt_paint_never_draws_expired_pixels(app):
    now = time.monotonic_ns()
    view = VideoWidget("Synthetic preview")
    view.resize(320, 200)
    pixels = np.full((20, 20, 3), (0, 0, 255), dtype=np.uint8)
    try:
        view.set_frame(pixels, expires_at_ns=now + FRAME_FRESHNESS_NS, clock_ns=lambda: now)
        assert view.grab().toImage().pixelColor(100, 30).red() == 255
        now += FRAME_FRESHNESS_NS
        color = view.grab().toImage().pixelColor(100, 30)
        assert (color.red(), color.green(), color.blue()) != (255, 0, 0)
    finally:
        view.close()


@pytest.mark.parametrize("telemetry_first", [False, True])
def test_first_valid_side_frame_restores_layout_in_either_signal_order(app, telemetry_first):
    now = time.monotonic_ns()
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), monotonic_ns=lambda: now)
    worker._front_camera = Adapter()
    worker._side_camera = Adapter()
    window = attach_window(worker)
    failed = {"single_camera": True, "side_preview_available": False, "fallback_reason": "stalled"}
    recovered = {"single_camera": True, "side_preview_available": True, "fallback_reason": "Missing calibration"}
    try:
        window._update_telemetry(failed)
        publish(worker, True, False, now + FRAME_FRESHNESS_NS)
        assert window.side_panel.isHidden() and not window.side_view.has_frame
        assert window.fallback_label.text() == "Second camera unavailable — single-camera mode active."
        if telemetry_first:
            window._update_telemetry(recovered)
        publish(worker, True, True, now + FRAME_FRESHNESS_NS)
        assert not window.side_panel.isHidden() and window.side_view.has_frame
        if not telemetry_first:
            window._update_telemetry(recovered)
        window._update_telemetry(failed)  # Delayed availability event cannot erase fresh pixels.
        assert window.side_view.has_frame and not window.side_panel.isHidden()
        assert window.front_view.has_frame and window.settings.stereo_enabled
    finally:
        window.worker = None
        window.close()


def test_obsolete_generation_mailbox_and_qt_signal_are_rejected(app):
    now = time.monotonic_ns()
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), monotonic_ns=lambda: now)
    worker._front_camera = Adapter()
    old_side = Adapter()
    worker._side_camera = old_side
    window = attach_window(worker, queued=True)
    try:
        publish(worker, True, True, now + FRAME_FRESHNESS_NS)
        worker._side_camera = Adapter()
        app.processEvents()
        assert window.front_view.has_frame and not window.side_view.has_frame
        publish(worker, True, True, now + FRAME_FRESHNESS_NS)
        app.processEvents()
        assert window.side_view.has_frame
        other = PipelineWorker(worker.settings)
        window.worker = other
        worker.frames_ready.emit(np.ones((8, 8, 3), np.uint8), np.empty((0, 0, 3), np.uint8))
        worker.telemetry_ready.emit({"single_camera": True, "fallback_reason": "obsolete"})
        app.processEvents()
        assert window.side_view.has_frame
    finally:
        window.worker = None
        window.close()


def test_recovered_calibrated_side_waits_for_a_fresh_synchronized_pair(app):
    now = 300_000_000
    calibration = StereoCalibration(*make_projection_matrices())
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), calibration=calibration,
                            extractor_factory=Mock(), monotonic_ns=lambda: now)
    front = Adapter()
    front.get_frame = Mock(side_effect=[frame("front", 200_000_000), frame("front", now)])
    side = Adapter()
    side.get_frame = Mock(side_effect=[
        frame("side", 150_000_000), frame("side", 250_000_000), frame("side", now),
    ])
    worker._front_camera = front
    worker._side_camera = worker._recognition_side = side
    single, paired = [], []
    worker._process_single_frame = lambda record, *args: single.append(record.timestamp_ns)

    def process_pair(pair, *args):
        paired.append(pair.delta_t_ns)
        worker.stop()

    worker._process_pair = process_pair
    worker._vision_loop(front, None, frame("front", 100_000_000), None)
    assert single == [100_000_000, 200_000_000]
    assert paired == [0]


@pytest.mark.parametrize("calibrated", [False, True])
def test_repeated_side_recovery_preserves_primary_and_releases_every_handle(app, monkeypatch, calibrated):
    monkeypatch.setattr("ui.dashboard.SIDE_RETRY_S", 0.025)
    monkeypatch.setattr("ui.dashboard.PAIR_FALLBACK_S", 0.15)
    mode = "disconnect"
    captures = []
    active = []
    duplicate = []
    front_extractions = []

    def factory(index, *, camera_id, **kwargs):
        if camera_id == "side" and mode == "disconnect":
            raise RuntimeError("synthetic camera absent")
        def open_capture(_):
            if any(c.role == camera_id and not c.released.is_set() for c in captures):
                duplicate.append(camera_id)
            capture = Capture(camera_id, (lambda: mode) if camera_id == "side" else lambda: "live")
            captures.append(capture)
            return capture
        camera = CameraWorker(index, camera_id=camera_id, warmup_frames=0, capture_factory=open_capture, **kwargs)
        active.append(camera)
        return camera

    class Extractor:
        last_results = None

        def process(self, pixels, **kwargs):
            if pixels.mean() == 50:
                front_extractions.append(kwargs["timestamp_ns"])
            return SimpleNamespace(
                coordinates=np.full((46, 3), np.nan, dtype=np.float32),
                hand_presence=np.zeros(2),
            )

        def close(self):
            pass

    calibration = StereoCalibration(*make_projection_matrices()) if calibrated else StereoCalibration()
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True), calibration=calibration,
                            camera_factory=factory, extractor_factory=Extractor, inference_engine=object())
    window = attach_window(worker)
    states, errors = [], []
    worker.telemetry_ready.connect(states.append)
    worker.error_occurred.connect(errors.append)
    worker.start()
    try:
        until(lambda: window.front_view.has_frame and len(front_extractions) > 1, app=app)
        assert not window.side_view.has_frame and window.settings.stereo_enabled
        for interruption in ("stall", "disconnect", "stall"):
            mode = "live"
            until(lambda: window.side_view.has_frame, app=app)
            if calibrated:
                until(lambda: any("pair_deadline_ns" in state for state in states), app=app)
            else:
                assert not any("pair_deadline_ns" in state for state in states)
            states.clear()
            mode = interruption
            until(lambda: not window.side_view.has_frame, app=app)
            before = len(front_extractions)
            until(lambda: len(front_extractions) >= before + 2, app=app)
            assert window.front_view.has_frame
            assert window.settings.stereo_enabled
        assert not errors
        assert not duplicate
        assert sum(c.role == "front" for c in captures) == 1
    finally:
        worker.stop()
        assert worker.wait(6000)
        app.processEvents()
        window.worker = None
        window.close()
    assert worker.cleanup_complete
    assert all(camera.shutdown_complete for camera in active)
    assert all(capture.releases == 1 for capture in captures)


def test_shutdown_during_side_reopen_retains_late_native_handle(app, monkeypatch):
    monkeypatch.setattr("ui.dashboard.SIDE_RETRY_S", 0.025)
    monkeypatch.setattr("ui.dashboard.SHUTDOWN_TIMEOUT_S", 0.15)
    entered, unblock = threading.Event(), threading.Event()
    front = Capture("front")
    side = Capture("side")
    side_attempts = []

    def blocked_open(_):
        entered.set()
        unblock.wait(2.0)
        return side

    def factory(index, *, camera_id, **kwargs):
        if camera_id == "side":
            side_attempts.append(index)
            if len(side_attempts) == 1:
                raise RuntimeError("initially missing side")
        return CameraWorker(
            index, camera_id=camera_id, warmup_frames=0,
            capture_factory=(lambda _: front) if camera_id == "front" else blocked_open, **kwargs,
        )

    extractor = Mock()
    extractor.last_results = None
    extractor.process.return_value = SimpleNamespace(
        coordinates=np.full((46, 3), np.nan, dtype=np.float32), hand_presence=np.zeros(2),
    )
    worker = PipelineWorker(
        RuntimeSettings(stereo_enabled=True), inference_engine=object(),
        camera_factory=factory, extractor_factory=lambda: extractor,
    )
    worker.start()
    try:
        assert entered.wait(3)
        started = time.monotonic()
        worker.stop()
        assert worker.wait(700)
        assert time.monotonic() - started < 0.7
        assert not worker.cleanup_complete
        assert front.releases == 1
        assert len(side_attempts) == 2
        unblock.set()
        until(lambda: worker.cleanup_complete, app=app)
        assert side.releases == 1
    finally:
        unblock.set()
        worker.stop()
        worker.wait(1000)
