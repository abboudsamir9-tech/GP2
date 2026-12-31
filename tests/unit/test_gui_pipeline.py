"""Regression checks for the live GUI inference-to-ticker path."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QLabel

from asl_stereo.contracts import LandmarkFrame, TimestampedFrame
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.inference import InferenceResult
from asl_stereo.preprocessing import (
    GestureSegmenter,
    PreprocessingPipeline,
    SlidingWindowBuffer,
)
from asl_stereo.stereo import StereoCalibration
from tests.fixtures.synthetic_cameras import make_projection_matrices
from tests.fixtures.synthetic_landmarks import make_landmark_frame, make_normalized_motion
from ui import MainWindow, PipelineWorker, RuntimeSettings, SettingsDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_dashboard_viewports_are_labels(app):
    window = MainWindow()
    try:
        assert isinstance(window.front_view, QLabel)
        assert isinstance(window.side_view, QLabel)
    finally:
        window.close()


def test_dashboard_viewports_fit_frames_and_preserve_overlay(app, monkeypatch):
    worker = PipelineWorker(RuntimeSettings(stereo_enabled=True))
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(RuntimeSettings(stereo_enabled=True), worker_factory=lambda settings: worker)
    window.start_pipeline()
    front = np.full((100, 200, 3), 60, dtype=np.uint8)
    side = np.full_like(front, 120)
    for frame in (front, side):
        frame[20:30, 45:55] = (0, 215, 255)  # Off-center BGR overlay marker.
    originals = front.copy(), side.copy()
    try:
        worker.frames_ready.emit(front, side)
        app.processEvents()
        for view, shade in ((window.front_view, 60), (window.side_view, 120)):
            # Expected image origins and uniform scales for a 2:1 frame.
            for width, height, left, top, scale in (
                (1000, 400, 100, 0, 4),
                (600, 700, 0, 200, 3),
            ):
                view.setFixedSize(width, height)
                image = QImage(width, height, QImage.Format_RGB32)
                view.render(image)
                row = [image.pixelColor(x, height // 2).red() for x in range(width)]
                col = [image.pixelColor(width // 2, y).red() for y in range(height)]
                assert row == [8] * left + [shade] * (200 * scale) + [8] * left
                assert col == [8] * top + [shade] * (100 * scale) + [8] * top
                x, y = left + 50 * scale, top + 25 * scale
                assert image.pixelColor(x, y).name() == "#ffd700"
                for offset in (-5 * scale - 1, 5 * scale):
                    assert image.pixelColor(x + offset, y).red() == shade
                    assert image.pixelColor(x, y + offset).red() == shade
        np.testing.assert_array_equal(front, originals[0])
        np.testing.assert_array_equal(side, originals[1])
    finally:
        window.close()


def test_gui_defaults_to_diagnostic_confidence_floor(app) -> None:
    settings = RuntimeSettings()
    dialog = SettingsDialog(settings)
    worker = PipelineWorker(settings)

    assert settings.confidence_threshold == pytest.approx(0.75)
    assert dialog.confidence_slider.value() == 75
    assert worker._confidence_threshold == pytest.approx(0.75)
    assert settings.front_camera_index == 0
    assert settings.stereo_enabled is False
    assert dialog.confidence_slider.minimum() <= 35
    worker.update_confidence_threshold(0.40)
    assert worker._confidence_threshold == pytest.approx(0.40)


@pytest.mark.parametrize("dual, expected", [(False, [7]), (True, [7, 0, 1, 2])])
def test_camera_discovery_respects_display_mode(app, monkeypatch, dual, expected):
    worker = PipelineWorker(RuntimeSettings(front_camera_index=7, stereo_enabled=dual))
    attempted = []

    def unavailable(index, role):
        assert role == "front"
        attempted.append(index)
        raise RuntimeError("unavailable")

    monkeypatch.setattr(worker, "_load_default_engine", lambda: None)
    monkeypatch.setattr(worker, "_open_camera", unavailable)
    errors = []
    worker.error_occurred.connect(errors.append)
    worker.run()
    assert attempted == expected
    assert len(errors) == 1 and "No working front camera" in errors[0]


def test_front_camera_discovery_accepts_camera_one_after_zero_fails(app) -> None:
    attempted: list[int] = []

    class FakeCamera:
        actual_fps = 60.0
        last_error = None

        def __init__(self, index: int, **kwargs) -> None:
            attempted.append(index)
            self.index = index
            self.is_running = False

        def start(self, *, timeout: float) -> None:
            if self.index == 0:
                raise RuntimeError("camera unavailable")
            self.is_running = True

        def get_frame(self, *, timeout: float = 0.0) -> TimestampedFrame | None:
            return TimestampedFrame(
                camera_id="front",
                frame_index=0,
                timestamp_ns=time.monotonic_ns(),
                frame_buffer=np.zeros((2, 2, 3), dtype=np.uint8),
                health_meta={},
            )

        def stop(self) -> None:
            self.is_running = False

    worker = PipelineWorker(
        RuntimeSettings(front_camera_index=0), camera_factory=FakeCamera
    )
    chosen = None
    for index in dict.fromkeys((worker.settings.front_camera_index, 0, 1, 2)):
        try:
            chosen, frame = worker._open_camera(index, "front")
            break
        except RuntimeError:
            continue

    assert attempted == [0, 1]
    assert chosen is not None and chosen.index == 1
    assert frame.frame_buffer.shape == (2, 2, 3)
    chosen.stop()


@pytest.mark.parametrize(
    ("stereo_enabled", "calibrated"),
    [(True, False), (False, True), (True, True)],
)
def test_display_mode_opens_side_independent_of_calibration(
    app, monkeypatch, caplog, stereo_enabled: bool, calibrated: bool
) -> None:
    opened: list[str] = []

    class FakeCamera:
        actual_fps = 30.0
        last_error = None

        def __init__(self, index: int, *, camera_id: str, **kwargs) -> None:
            opened.append(camera_id)
            self.is_running = True

        def start(self, *, timeout: float) -> None:
            pass

        def get_frame(self, *, timeout: float = 0.0) -> TimestampedFrame:
            return TimestampedFrame(
                camera_id="front", frame_index=0, timestamp_ns=time.monotonic_ns(),
                frame_buffer=np.zeros((2, 2, 3), dtype=np.uint8), health_meta={},
            )

        def request_stop(self) -> None:
            pass

        def stop(self) -> None:
            self.is_running = False

    calibration = (
        StereoCalibration(*make_projection_matrices())
        if calibrated else StereoCalibration()
    )
    worker = PipelineWorker(
        RuntimeSettings(front_camera_index=0, side_camera_index=1,
                        stereo_enabled=stereo_enabled),
        calibration=calibration, camera_factory=FakeCamera,
    )
    monkeypatch.setattr(worker, "_load_default_engine", lambda: None)
    monkeypatch.setattr(worker, "_vision_loop", lambda *args: None)
    monkeypatch.setattr(worker, "_display_loop", lambda camera: worker.stop())

    worker.run()

    assert opened == (["front", "side"] if stereo_enabled else ["front"])
    assert ("Stereo calibration unavailable" in caplog.text) == (stereo_enabled and not calibrated)


def test_one_handed_live_window_emits_finite_tensor(app) -> None:
    preprocessor = PreprocessingPipeline()
    buffer = SlidingWindowBuffer()
    frame = make_landmark_frame()
    frame[21:42] = np.nan
    window = None
    for index in range(45):
        window = buffer.append_landmarks(
            frame, timestamp_ns=index + 1, preprocessor=preprocessor
        )

    assert window is not None
    assert tuple(window.shape) == (1, 45, 138)
    assert bool(window.isfinite().all())
    assert bool((window[:, :, 63:126] == 0).all())


def test_active_hand_with_long_gap_is_not_imputed(app) -> None:
    raw = np.repeat(make_landmark_frame()[None, :, :], 45, axis=0)
    raw[10:15, 0:21, :] = np.nan

    cleaned = PreprocessingPipeline().process_live_window(raw)

    assert np.isnan(cleaned[10:15, 0:63]).all()


def test_live_inference_cadence_emits_at_45_then_51_valid_frames(app) -> None:
    preprocessor = PreprocessingPipeline()
    buffer = SlidingWindowBuffer(stride=6)
    frame = make_landmark_frame()
    emitted: list[int] = []
    for index in range(1, 52):
        if buffer.append_landmarks(
            frame, timestamp_ns=index, preprocessor=preprocessor
        ) is not None:
            emitted.append(index)

    assert emitted == [45, 51]


def test_display_loop_publishes_frames_without_vision_processing(app, monkeypatch) -> None:
    worker = PipelineWorker(RuntimeSettings())
    published: list[np.ndarray] = []

    class FakeCamera:
        def __init__(self) -> None:
            self.index = 0

        def peek_latest_frame(self) -> TimestampedFrame:
            self.index += 1
            return TimestampedFrame(
                camera_id="front",
                frame_index=self.index,
                timestamp_ns=time.monotonic_ns(),
                frame_buffer=np.zeros((100, 100, 3), dtype=np.uint8),
                health_meta={},
            )

    def publish(front: np.ndarray, side: np.ndarray, **metadata) -> None:
        published.append(front)
        if len(published) == 4:
            worker.stop()

    monkeypatch.setattr(worker, "_publish_frames", publish)
    worker._display_loop(FakeCamera())

    assert len(published) == 4


def test_gui_threshold_accepts_and_emits_confident_prediction(app) -> None:
    class FakeEngine:
        class_map = {0: "HELLO", 1: "NO", 2: "YES"}

        def predict(self, tensor) -> InferenceResult:
            return InferenceResult(
                predicted_gloss="HELLO",
                class_index=0,
                confidence_score=0.82,
                probabilities=(0.82, 0.10, 0.08),
                latency_ms=3.0,
            )

    worker = PipelineWorker(RuntimeSettings(), inference_engine=FakeEngine())
    received: list[tuple[str, float, float]] = []
    worker.prediction_ready.connect(lambda *args: received.append(args))

    confidence = worker._classify_gesture(
        make_normalized_motion(30), PreprocessingPipeline(), timestamp_ns=1
    )
    app.processEvents()

    assert confidence == pytest.approx(0.82)
    assert received == [("HELLO", 0.82, 3.0)]


def test_prediction_signal_reaches_visible_ticker(app, monkeypatch) -> None:
    worker = PipelineWorker(RuntimeSettings())
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: worker)
    window.start_pipeline()

    worker.prediction_ready.emit("HELLO", 0.52, 3.0)
    app.processEvents()

    assert window.ticker.text == "HELLO"
    assert "Last detected: HELLO" in window.prediction_detail.text()
    assert window.ticker.text_display.styleSheet().find("#FFFFFF") >= 0
    window.close()


def test_dashboard_suppresses_repeated_predictions_until_clear(app, monkeypatch):
    worker = PipelineWorker(RuntimeSettings())
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: worker)
    window.start_pipeline()
    now = 0.0
    monkeypatch.setattr(window.ticker, "_clock", lambda: now)
    for now in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        worker.prediction_ready.emit("HELLO", 0.8, 3.0)
        app.processEvents()
    assert window.ticker.text == "HELLO"
    window.clear_button.click()
    assert window.ticker.text == ""
    worker.prediction_ready.emit("HELLO", 0.8, 3.0)
    worker.prediction_ready.emit("WORLD", 0.8, 3.0)
    assert window.ticker.text == "HELLO WORLD"
    window.close()


class _FakeEngine:
    class_map = {0: "HELLO", 1: "NO", 2: "YES"}

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, tensor) -> InferenceResult:
        assert tuple(tensor.shape) == (1, 45, 138)
        self.calls += 1
        return InferenceResult(
            predicted_gloss="HELLO",
            class_index=0,
            confidence_score=0.82,
            probabilities=(0.82, 0.10, 0.08),
            latency_ms=3.0,
        )


class _FakeExtractor:
    """Left hand visible while ``signing`` is true; upper body always visible."""

    last_results = None

    def __init__(self) -> None:
        self.signing = True

    def process(self, frame, *, timestamp_ns, frame_index) -> LandmarkFrame:
        coordinates = make_landmark_frame()
        coordinates[21:42] = np.nan
        if not self.signing:
            coordinates[0:21] = np.nan
        return LandmarkFrame(
            coordinates=coordinates,
            hand_presence=np.array([float(self.signing), 0.0], dtype=np.float32),
            joint_mask=np.isfinite(coordinates).all(axis=1).astype(np.float32),
            timestamp_ns=timestamp_ns,
            frame_index=frame_index,
        )


def _run_frames(worker, extractor, segmenter, start: int, count: int) -> int:
    preprocessor = PreprocessingPipeline()
    for index in range(start, start + count):
        frame = TimestampedFrame(
            camera_id="front",
            frame_index=index,
            timestamp_ns=time.monotonic_ns(),
            frame_buffer=np.zeros((100, 100, 3), dtype=np.uint8),
            health_meta={},
        )
        worker._process_single_frame(
            frame, extractor, preprocessor, segmenter, index, 1.0
        )
    return start + count


def test_single_camera_sign_reaches_ticker_once_after_hands_are_lowered(
    app, monkeypatch
) -> None:
    engine = _FakeEngine()
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: worker)
    window.start_pipeline()
    extractor, segmenter = _FakeExtractor(), GestureSegmenter()

    position = _run_frames(worker, extractor, segmenter, 0, 30)
    app.processEvents()
    # Regression: the model must not guess while the sign is still being made.
    assert engine.calls == 0
    assert window.ticker.text == ""

    extractor.signing = False
    _run_frames(worker, extractor, segmenter, position, 10)
    app.processEvents()

    assert engine.calls == 1
    assert window.ticker.text == "HELLO"
    assert "Last detected: HELLO" in window.prediction_detail.text()
    window.close()


def test_separate_hello_signs_survive_telemetry_throttle(app, monkeypatch):
    engine = _FakeEngine()
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: worker)
    window.start_pipeline()
    monkeypatch.setattr(window.ticker, "_clock", lambda: 10.0)
    extractor, segmenter = _FakeExtractor(), GestureSegmenter()
    position = 0
    for _ in range(2):
        extractor.signing = True
        position = _run_frames(worker, extractor, segmenter, position, 30)
        extractor.signing = False
        position = _run_frames(worker, extractor, segmenter, position, 8)
        app.processEvents()
    assert engine.calls == 2
    assert window.ticker.text == "HELLO HELLO"
    window.close()


def test_held_sign_must_return_to_waiting_before_repeat(app, monkeypatch):
    engine = _FakeEngine()
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: worker)
    window.start_pipeline()
    now = 0.0
    monkeypatch.setattr(window.ticker, "_clock", lambda: now)
    extractor, segmenter = _FakeExtractor(), GestureSegmenter(max_frames=30)
    position = _run_frames(worker, extractor, segmenter, 0, 30)
    assert window.ticker.text == ""
    now = 4.0
    position = _run_frames(worker, extractor, segmenter, position, 15)
    assert engine.calls == 0
    worker.prediction_ready.emit("HELLO", 0.8, 3.0)
    worker.prediction_ready.emit("HELLO", 0.8, 3.0)
    assert window.ticker.text == "HELLO"
    extractor.signing = False
    position = _run_frames(worker, extractor, segmenter, position, 8)
    worker.telemetry_ready.emit({"sync_lost": True})
    extractor.signing = True
    position = _run_frames(worker, extractor, segmenter, position, 30)
    assert window.ticker.text == "HELLO"
    extractor.signing = False
    _run_frames(worker, extractor, segmenter, position, 8)
    assert window.ticker.text == "HELLO HELLO"
    window.close()


def test_idle_camera_never_calls_the_model(app) -> None:
    engine = _FakeEngine()
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    extractor = _FakeExtractor()
    extractor.signing = False

    _run_frames(worker, extractor, GestureSegmenter(), 0, 200)

    assert engine.calls == 0


def test_long_sign_averages_its_windows_into_one_prediction(app) -> None:
    engine = _FakeEngine()
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    received: list[tuple[str, float, float]] = []
    worker.prediction_ready.connect(lambda *args: received.append(args))

    worker._classify_gesture(
        make_normalized_motion(61), PreprocessingPipeline(), timestamp_ns=1
    )
    app.processEvents()

    assert engine.calls == 3  # windows start at frames 0, 8 and 16
    assert received == [("HELLO", pytest.approx(0.82), pytest.approx(9.0))]


def test_sign_capture_state_is_shown_in_the_status_panel(app, monkeypatch) -> None:
    worker = PipelineWorker(RuntimeSettings(), inference_engine=_FakeEngine())
    monkeypatch.setattr(worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: worker)
    window.start_pipeline()

    worker.telemetry_ready.emit(
        {"gesture_state": "Recording sign", "gesture_recording": True}
    )
    app.processEvents()

    assert "Recording sign" in window.capture_badge.text()
    window.close()


def test_finished_sign_runs_through_the_real_model(app) -> None:
    # No fake here: the real classifier, feature alignment and filter must
    # accept what the window builder produces for a one-handed, 61-frame sign.
    class_map = {index: f"SIGN {index}" for index in range(24)}
    engine = InferenceEngine(SignSequenceClassifier(num_classes=24), class_map)
    results: list[InferenceResult] = []
    predict = engine.predict

    def recording_predict(window) -> InferenceResult:
        results.append(predict(window))
        return results[-1]

    engine.predict = recording_predict
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    clip = make_normalized_motion(61)
    clip[:, 21:42] = 0.0

    worker._classify_gesture(clip, PreprocessingPipeline(), timestamp_ns=1)

    assert len(results) == 3
    assert all(sum(result.probabilities) == pytest.approx(1.0, abs=1e-5) for result in results)
    assert worker._last_inference_latency_ms > 0


def test_fallback_viewport_fits_entire_image_on_panel_surface(app):
    window = MainWindow(RuntimeSettings(stereo_enabled=True))
    try:
        frame = np.full((100, 200, 3), 120, dtype=np.uint8)
        frame[:, 0:2] = (0, 215, 255)
        frame[:, -2:] = (255, 0, 0)
        window._update_telemetry({"single_camera": True, "fallback_reason": "Side stopped"})
        view = window.front_view
        view.set_frame(frame)
        view.setFixedSize(1000, 400)
        result = QImage(1000, 400, QImage.Format_RGB32)
        view.render(result)
        assert result.pixelColor(0, 200).name() == "#19232a"
        assert result.pixelColor(99, 200).name() == "#19232a"
        assert result.pixelColor(100, 200).name() == "#ffd700"
        assert result.pixelColor(899, 200).name() == "#0000ff"
        assert result.pixelColor(900, 200).name() == "#19232a"
    finally:
        window.close()
