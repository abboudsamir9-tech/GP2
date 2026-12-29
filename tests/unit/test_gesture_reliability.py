"""Gesture boundary regressions through the live worker and pure segmenter."""
import numpy as np
import pytest
from dataclasses import replace
from PyQt5.QtWidgets import QApplication

from asl_stereo.capture import SyncWatchdog
from asl_stereo.contracts import LandmarkFrame, SynchronizedFramePair, TimestampedFrame
from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS
from asl_stereo.preprocessing import GestureSegmenter, GestureState, PreprocessingPipeline
from asl_stereo.stereo import StereoCalibration, StereoMatcher
from tests.fixtures.synthetic_cameras import make_projection_matrices, project_points
from tests.fixtures.synthetic_landmarks import make_landmark_frame
from tests.unit.test_gui_pipeline import _FakeEngine
from ui import MainWindow, PipelineWorker, RuntimeSettings


def observation(kind):
    frame = make_landmark_frame()
    if kind == "idle":
        frame[:42] = np.nan
    elif kind == "unknown":
        frame[:] = np.nan
    return frame


class Extractor:
    last_results = None
    kind = "active"

    def process(self, frame, *, timestamp_ns, frame_index):
        values = observation(self.kind)
        return LandmarkFrame(
            values,
            np.array([self.kind == "active"] * 2, dtype=np.float32),
            np.isfinite(values).all(axis=1).astype(np.float32),
            timestamp_ns,
            frame_index,
        )

    def close(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Stream:
    """RAM-only host-clock stream through the actual Qt worker methods."""

    def __init__(self, *, cadence_ns=50_000_000, engine=None):
        self.now = 1_000_000_000
        self.cadence_ns = cadence_ns
        self.index = 0
        self.session = 1
        self.engine = engine if engine is not None else _FakeEngine()
        self.worker = PipelineWorker(RuntimeSettings(), inference_engine=self.engine,
                                     monotonic_ns=lambda: self.now)
        self.segmenter = GestureSegmenter()
        self.extractor = Extractor()
        self.side_extractor = self.extractor
        self.preprocessor = PreprocessingPipeline()
        self.matcher = StereoMatcher()
        self.watchdog = SyncWatchdog()
        self.clips = []
        self.predictions = []
        self.worker.prediction_ready.connect(lambda *args: self.predictions.append(args))
        classify = self.worker._classify_gesture

        def observe(clip, *args, **kwargs):
            if clip is not None:
                self.clips.append(len(clip))
            return classify(clip, *args, **kwargs)

        self.worker._classify_gesture = observe

    def send(self, kind, *, gap_ns=None, stale=False, paired=False,
             stamp=None, index=None, session=None):
        self.now += self.cadence_ns if gap_ns is None else gap_ns
        stamp = self.now if stamp is None else stamp
        if stale:
            stamp -= FRAME_FRESHNESS_NS
        self.index += 1
        self.extractor.kind = kind
        self.side_extractor.kind = kind
        front = TimestampedFrame(
            "front", self.index if index is None else index, stamp,
            np.ones((8, 8, 3), dtype=np.uint8),
            {"camera_session": self.session if session is None else session},
        )
        if paired:
            side = TimestampedFrame("side", self.index, stamp, front.frame_buffer,
                                    {"camera_session": self.session})
            pair = SynchronizedFramePair(front, side, 0, self.index)
            self.worker._process_pair(
                pair, self.extractor, self.side_extractor, self.matcher, self.preprocessor,
                self.segmenter, self.watchdog, self.index, 1.0,
            )
        else:
            self.worker._process_single_frame(
                front, self.extractor, self.preprocessor, self.segmenter, self.index, 1.0,
            )

    def send_many(self, kind, count, **kwargs):
        for _ in range(count):
            self.send(kind, **kwargs)

    def complete(self, frames=6, **kwargs):
        self.send_many("active", frames, **kwargs)
        self.send_many("idle", 8, **kwargs)


@pytest.mark.parametrize("paired", [False, True])
def test_b07_three_second_gap_cannot_join_four_frame_fragments(app, paired):
    stream = Stream()
    stream.send_many("active", 4, paired=paired)
    stream.send("active", gap_ns=3_000_000_000, paired=paired)
    stream.send_many("active", 3, paired=paired)
    stream.send_many("idle", 8, paired=paired)
    assert stream.clips == []
    assert stream.engine.calls == 0
    stream.complete(paired=paired)
    assert stream.clips == [6]
    assert len(stream.predictions) == 1


def test_b07_active_tail_after_gap_requires_observed_release(app):
    stream = Stream()
    stream.send_many("active", 15)
    stream.send("active", gap_ns=FRAME_FRESHNESS_NS)
    stream.send_many("active", 15)
    stream.send_many("idle", 8)
    assert stream.clips == []
    stream.complete()
    assert stream.clips == [6]


def test_b07_session_change_and_delayed_previous_session(app):
    stream = Stream()
    stream.send_many("active", 4)
    stream.session = 2
    stream.send_many("active", 4)
    stream.send_many("idle", 8, session=1)
    stream.send_many("active", 6)
    stream.send_many("idle", 8)
    assert stream.clips == []
    stream.complete()
    assert stream.clips == [6]


def test_b07_source_changes_do_not_join_fragments(app):
    stream = Stream()
    stream.send_many("active", 4)
    stream.send_many("active", 4, paired=True)
    stream.send_many("active", 6)
    stream.send_many("idle", 8)
    assert stream.clips == []
    stream.complete()
    assert stream.clips == [6]


def test_b07_stale_frames_do_not_supply_idle_or_recovery(app):
    stream = Stream()
    stream.send_many("active", 6)
    stream.send_many("idle", 8, stale=True)
    assert stream.clips == []
    stream.send("active", gap_ns=FRAME_FRESHNESS_NS)
    stream.send_many("idle", 8)
    assert stream.clips == []
    stream.complete()
    assert stream.clips == [6]


@pytest.mark.parametrize("cadence", [33_333_333, 66_666_667, 102_040_816])
def test_normal_slow_stream_with_one_missing_frame(app, cadence):
    stream = Stream(cadence_ns=cadence)
    stream.send_many("active", 3)
    stream.send("active", gap_ns=cadence * 2)
    stream.send_many("active", 2)
    stream.send_many("idle", 7)
    assert stream.clips == []
    stream.send("idle")
    assert stream.clips == [6]
    assert len(stream.predictions) == 1


def test_temporary_pose_loss_preserves_valid_motion(app):
    stream = Stream()
    stream.send_many("active", 8)
    stream.send_many("unknown", 3)
    stream.send_many("active", 8)
    stream.send_many("idle", 8)
    assert stream.clips == [19]
    assert len(stream.predictions) == 1


def test_sustained_unobservable_body_is_not_completion(app):
    stream = Stream()
    stream.send_many("active", 15)
    stream.send_many("unknown", 8)
    assert stream.clips == []
    stream.send_many("active", 10)
    stream.send_many("idle", 8)
    assert stream.clips == []
    stream.complete()
    assert stream.clips == [6]


@pytest.mark.parametrize("length", [6, 30, 89, 90])
def test_boundary_naturally_completed_clip(length):
    segmenter = GestureSegmenter()
    for _ in range(length):
        assert segmenter.append(observation("active")) is None
    for _ in range(7):
        assert segmenter.append(observation("idle")) is None
    clip = segmenter.append(observation("idle"))
    assert len(clip) == length
    assert segmenter.state is GestureState.WAITING


def test_b18_unfinished_overlong_no_inference_or_ticker_then_recovers(app, monkeypatch):
    stream = Stream()
    monkeypatch.setattr(stream.worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: stream.worker)
    window.start_pipeline()
    try:
        stream.send_many("active", 90)
        app.processEvents()
        assert stream.engine.calls == 0
        assert window.ticker.text == ""
        stream.send_many("active", 200)
        assert len(stream.segmenter._frames) == 0
        assert stream.segmenter.state is GestureState.LOWER_HANDS
        stream.send_many("idle", 8)
        assert stream.predictions == []
        stream.complete()
        app.processEvents()
        assert stream.clips == [6]
        assert stream.engine.calls == 1
        assert window.ticker.text == "HELLO"
    finally:
        window.close()


def test_vision_loop_expires_partial_on_empty_capture_and_rejects_queued_prefix(app):
    stream = Stream()
    stream.worker._extractor_factory = lambda: stream.extractor
    events = iter(["active"] * 4 + ["outage", "queued"] + ["active"] * 4
                  + ["idle"] * 8 + ["active"] * 6 + ["idle"] * 8)

    class Camera:
        is_running = True
        last_error = None

        def get_frame(self, *, timeout):
            kind = next(events, None)
            if kind is None:
                stream.worker.stop()
                return None
            if kind == "outage":
                stream.now += FRAME_FRESHNESS_NS
                return None
            stream.now += stream.cadence_ns
            stream.index += 1
            stream.extractor.kind = "idle" if kind == "queued" else kind
            stamp = stream.now - 2 * stream.cadence_ns if kind == "queued" else stream.now
            return TimestampedFrame("front", stream.index, stamp,
                                    np.ones((8, 8, 3), dtype=np.uint8),
                                    {"camera_session": 1})

    stream.worker._vision_loop(Camera(), None, None, None)
    # A new session must never include a queued pre-expiry image or either fragment.
    assert stream.clips == [6]
    assert stream.engine.calls == 1


def test_duplicate_and_delayed_fresh_frames_do_not_count_as_release(app):
    stream = Stream()
    stream.send_many("active", 6)
    stream.send_many("idle", 7)
    last_index, last_stamp = stream.index, stream.now
    stream.send("idle", index=last_index, stamp=last_stamp)
    stream.send("idle", stamp=last_stamp - 1)
    assert stream.clips == []
    stream.send("idle")
    assert stream.clips == [6]
    assert stream.engine.calls == 1


def test_cap_rejects_span_with_internal_missing_observations_then_rearms(app):
    stream = Stream()
    stream.send_many("active", 89)
    stream.send_many("idle", 3)
    stream.send("active")
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    assert len(stream.segmenter._frames) == 0
    stream.send_many("unknown", 20)
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    stream.send_many("idle", 8)
    stream.complete()
    assert stream.clips == [6]


def test_calibrated_synthetic_pair_and_side_generation_change(app):
    stream = Stream()
    front, side = make_projection_matrices()
    stream.matcher = StereoMatcher(StereoCalibration(front, side), fallback_scope="frame")

    class ProjectedExtractor(Extractor):
        def __init__(self, projection):
            self.projection = projection

        def process(self, image, *, timestamp_ns, frame_index):
            values = observation(self.kind) / 5.0
            values[:, 2] += 4.0
            values[:, :2] = project_points(self.projection, values).astype(np.float32) / 8
            return LandmarkFrame(
                values, np.array([self.kind == "active"] * 2, np.float32),
                np.isfinite(values).all(axis=1).astype(np.float32), timestamp_ns, frame_index,
            )

    stream.extractor, stream.side_extractor = ProjectedExtractor(front), ProjectedExtractor(side)
    stream.send_many("active", 4, paired=True)
    stream.worker._side_generation += 1
    stream.send_many("active", 4, paired=True)
    stream.send_many("idle", 8, paired=True)
    assert stream.clips == []
    stream.complete(paired=True)
    assert stream.clips == [6]
    assert len(stream.predictions) == 1


def test_real_robust_int8_only_sees_completed_recovery_clip(app, monkeypatch):
    worker = PipelineWorker(RuntimeSettings())
    worker._load_default_engine()
    engine = worker.inference_engine
    predict = engine.predict
    probabilities = []

    def observed_predict(window):
        result = predict(window)
        probabilities.append(result.probabilities)
        return result

    monkeypatch.setattr(engine, "predict", observed_predict)
    stream = Stream(engine=engine)
    stream.send_many("active", 4)
    stream.send("active", gap_ns=3_000_000_000)
    stream.send_many("active", 3)
    stream.send_many("idle", 8)
    assert probabilities == []
    stream.complete()
    assert stream.clips == [6]
    assert len(probabilities) == 1
    assert len(probabilities[0]) == 31
    assert np.isfinite(probabilities[0]).all()
    assert sum(probabilities[0]) == pytest.approx(1.0, abs=1e-6)


def test_diagnostic_capture_rejects_interruption_and_preserves_fps(monkeypatch):
    from scripts.compare_live_to_dataset import capture_clips
    from tests.unit.test_compare_live_to_dataset import FakeCamera, FakeExtractor, make_clip, _idle

    class InterruptedCamera(FakeCamera):
        def get_frame(self, **kwargs):
            result = super().get_frame(**kwargs)
            if result is not None and result.frame_index >= 4:
                result = replace(result, timestamp_ns=result.timestamp_ns + 3_000_000_000)
            return result

    monkeypatch.setattr(FakeExtractor, "schedule",
                        [*make_clip(8), *_idle(8), *make_clip(6), *_idle(8)])
    clips = capture_clips(1, 0, camera_factory=InterruptedCamera,
                          extractor_factory=FakeExtractor, timeout_s=5)
    assert [len(clip.landmarks) for clip in clips] == [6]
    assert clips[0].fps == pytest.approx(20.0)
