"""Exercise the opt-in front dashboard with synthetic observations, never a camera."""
from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from asl_stereo.contracts import TimestampedFrame
from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS
from asl_stereo.models.inference import InvalidModelOutput
from asl_stereo.preprocessing import GestureSegmenter, PreprocessingPipeline, clip_feature_windows
from tests.fixtures.synthetic_landmarks import make_landmark_frame, make_normalized_motion
from ui import PipelineWorker, RuntimeSettings
from ui.attempt_diagnostics import SIGNS, DiagnosticWindow, next_sign, summarize


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Engine:
    class_map = {0: "HELP", 1: "BREAD", 2: "YES"}

    def __init__(self):
        self.votes = [(0.80, 0.15, 0.05)]
        self.calls = []

    def predict(self, tensor):
        self.calls.append(tensor.numpy().copy())
        if not self.votes:
            raise InvalidModelOutput("invalid distribution")
        return SimpleNamespace(probabilities=self.votes.pop(0), latency_ms=1.0)


IDLE = make_landmark_frame()
IDLE[:42] = np.nan
ACTIVE = make_landmark_frame()
LOST = np.full_like(IDLE, np.nan)


class Replay:
    def __init__(self, window):
        self.window = window
        self.worker = window.worker
        self.diag = self.worker.diagnostics
        self.processor = PreprocessingPipeline()
        self.segmenter = GestureSegmenter()
        self.engine = self.worker.inference_engine = Engine()
        self.index = 0
        self.now = time.monotonic_ns()
        self.worker._monotonic_ns = lambda: self.now

    def feed(self, frames):
        for coords in frames:
            self.now += 30_000_000
            self.index += 1
            self.diag.tick(self.segmenter, self.now)
            self.segmenter.expire_capture(self.now)
            frame = TimestampedFrame("front", self.index, self.now,
                                     np.zeros((2, 2, 3), dtype=np.uint8), {})
            extractor = SimpleNamespace(
                last_results=None, process=lambda *a, **kw: SimpleNamespace(
                    coordinates=coords, hand_presence=np.array([True, False]),
                ),
            )
            self.worker._process_single_frame(
                frame, extractor, self.processor, self.segmenter, self.index, 1.0,
            )

    def arm(self):
        self.feed([IDLE] * 3)
        self.window._refresh()
        assert self.window.begin.isEnabled()
        self.window.begin.click()
        self.diag.current.start_ns = self.now
        assert not self.window.begin.isEnabled()

    def report(self):
        self.window._refresh()
        self.window._refresh()
        return json.loads(self.window.report.path.read_text(encoding="utf-8"))

    def one(self):
        row, = self.report()["attempts"]
        assert row["id"] == 1
        return row


@pytest.fixture
def replay(app, tmp_path, monkeypatch):
    window = DiagnosticWindow(tmp_path)
    monkeypatch.setattr(PipelineWorker, "start", lambda w: None)
    window.start_pipeline()
    monkeypatch.setattr(window.worker, "isRunning", lambda: True)
    run = Replay(window)
    yield run
    monkeypatch.setattr(window.worker, "isRunning", lambda: False)
    window.close()


@pytest.mark.parametrize(("frames", "reason"), [
    ([ACTIVE] * 5 + [IDLE] * 8, "insufficient_active_frames"),
    ([ACTIVE] * 8 + [LOST] * 8, "missing_hands_down_confirmation"),
    ([ACTIVE] * 91, "gesture_length_limit"),
    ([IDLE] * 401, "no_active_frame_timeout"),
])
def test_no_clip_including_timeout(replay, frames, reason):
    replay.arm()
    replay.feed(frames)
    replay.feed([IDLE] * 20)
    row = replay.one()
    assert row["reason"] == reason
    assert row["outcome"] == "no_output"
    assert row["windows"] == row["gate"] == "not_reached"
    assert row["segmentation"]["clip_frames"] == 0
    assert row["segmentation"]["recording_began"] == (frames[0] is ACTIVE)
    assert row["capture"]["usable"] <= len(frames)
    assert not replay.engine.calls


def test_capture_expiration_and_rejected_frames(replay):
    replay.arm()
    replay.feed([ACTIVE] * 6)
    replay.diag.drop("stale_or_invalid")
    replay.diag.tick(replay.segmenter, replay.now + FRAME_FRESHNESS_NS)
    replay.segmenter.expire_capture(replay.now + FRAME_FRESHNESS_NS)
    row = replay.one()
    assert row["blocking_stage"] == "capture"
    assert row["reason"] == "capture_expired"
    assert row["capture"]["stale_or_invalid"] == 1


def test_gap_rejects_primary_and_recovery(replay):
    replay.arm()
    replay.feed(([ACTIVE] * 6 + [LOST] * 5) * 2 + [ACTIVE] * 6 + [IDLE] * 8)
    row = replay.one()
    assert row["blocking_stage"] == "windows"
    assert row["reason"] == "zero_windows"
    assert row["segmentation"]["clip_frames"] == 28
    assert row["capture"]["upper_body_finite"] == 26
    assert not replay.engine.calls
    windows = row["windows"]
    assert windows["primary_valid"] == windows["recovered"] == 0
    assert windows["primary_rejected"] == 1 and windows["recovery_ran"]
    assert row["inference"] == "not_reached"


def test_recovery_and_actual_gate_rejection(replay):
    replay.engine.votes = [(0.39, 0.35, 0.26)]
    replay.arm()
    replay.feed([ACTIVE] * 9 + [LOST] * 5 + [ACTIVE] * 6 + [IDLE] * 8)
    row = replay.one()
    windows = row["windows"]
    assert windows["primary_valid"] == 0 and windows["primary_rejected"] == 1
    assert windows["recovery_ran"] and windows["recovered"] == 1
    assert windows["recovery"]["segment_span_in_trimmed_clip"] == [0, 9]
    assert row["gate"]["reason"] == "confidence_below_threshold,margin_below_threshold"
    assert row["blocking_stage"] == "gate"
    assert row["ticker"] == "not_reached"
    assert not replay.window.ticker.glosses


def test_second_hand_retained_at_half_the_dominant_observations(replay):
    motion = make_normalized_motion(20)
    motion[10:, :21] = np.nan
    replay.arm()
    replay.feed([*motion, *[IDLE] * 8])
    row = replay.one()
    presence = row["windows"]["hand_presence"]
    assert presence["before"] == presence["after"] == {"left": 10, "right": 20}
    assert presence["zeroed"] == [] and "left_hand_zeroed" not in row["anomalies"]
    model_input, = replay.engine.calls
    assert np.any(model_input[0, :10, :63], axis=1).all()
    assert not model_input[0, 10:, :63].any()


def test_wrong_output_queued_to_real_ticker_and_private_report(replay, app, capsys, caplog):
    replay.arm()
    motion = make_normalized_motion(20)
    motion[9:, :21] = np.nan
    replay.engine.votes = [(0.15, 0.80, 0.05)]
    thread = threading.Thread(target=replay.feed, args=([*motion, *[IDLE] * 8],))
    thread.start()
    thread.join()
    assert not replay.diag.current.done
    app.processEvents()
    row = replay.one()
    assert row["capture"]["usable"] == 28
    assert row["capture"]["left"] == 9
    assert row["anomalies"] == ["left_hand_zeroed"]
    assert row["windows"]["hand_presence"] == dict(
        frames=20, before=dict(left=9, right=20), after=dict(left=0, right=20), zeroed=["left"],
    )
    assert row["outcome"] == "wrong_output" and row["blocking_stage"] is None
    assert row["accepted_label"] == "BREAD"
    assert row["handler_reached"] is True and row["ticker"] == "appended"
    assert replay.window.ticker.glosses == ("BREAD",)
    assert replay.report()["summary"]["HELP"]["wrong_labels"] == {"BREAD": 1}
    logs = capsys.readouterr().out + caplog.text
    assert "HELP" not in logs and "BREAD" not in logs
    assert "coordinates" not in json.dumps(row) and "frame_buffer" not in json.dumps(row)


def test_aggregate_gate_matches_ordinary_dashboard(replay):
    motion = make_normalized_motion(54)
    votes = [(0.90, 0.08, 0.02), (0.70, 0.20, 0.10)]
    normal = PipelineWorker(RuntimeSettings(), inference_engine=Engine())
    assert normal.diagnostics is None
    normal.inference_engine.votes = votes.copy()
    assert normal._classify_gesture(motion, replay.processor, timestamp_ns=1) == pytest.approx(0.8)
    replay.engine.votes = votes.copy()
    replay.arm()
    replay.feed([*motion, *[IDLE] * 8])
    row = replay.one()
    assert row["outcome"] == "correct_output"
    assert row["gate"]["confidence_threshold"] == 0.75
    assert row["gate"]["margin_threshold"] == 0.15
    assert row["inference"] == dict(top1="HELP", score1=0.80, top2="BREAD", score2=0.14,
                                    margin=0.66)
    np.testing.assert_array_equal(replay.engine.calls, normal.inference_engine.calls)


def test_debounce_and_abort_have_separate_denominators(replay, monkeypatch):
    assert not replay.window.report.path.exists()
    replay.feed([IDLE] * 30)
    assert not replay.window.report.path.exists()
    replay.arm()
    replay.window.abort.click()
    replay.feed([IDLE] * 5)
    assert replay.one()["outcome"] == "aborted"
    replay.arm()
    monkeypatch.setattr(replay.window.ticker, "add_gloss", lambda gloss: False)
    replay.feed([ACTIVE] * 10 + [IDLE] * 8)
    report = replay.report()
    aborted, miss = report["attempts"]
    assert aborted["id"] == 1 and miss["id"] == 2
    assert miss["ticker"] == "debounced" and miss["accepted_label"] == "HELP"
    totals = report["summary"]["HELP"]
    assert totals["aborted"] == totals["completed"] == totals["misses"] == 1
    assert totals["blocking_stages"] == {"dashboard": 1}


def test_invalid_model_output(replay):
    replay.arm()
    replay.engine.votes = []
    replay.feed([ACTIVE] * 7 + [IDLE] * 8)
    row = replay.one()
    assert row["blocking_stage"] == "inference"
    assert row["gate"] == "not_reached"


def test_trim_is_separate_from_presence_and_outputs_unchanged():
    clip = np.array([IDLE] * 3 + [ACTIVE] * 12 + [IDLE] * 4)
    clip[0, :21] = ACTIVE[:21]
    clip[0, 42:] = np.nan
    trace = {}
    observed = clip_feature_windows(clip, diagnostics=trace)
    np.testing.assert_array_equal(observed, clip_feature_windows(clip))
    assert trace["trimmed_span"] == [3, 15]
    assert trace["input_observed"]["left"] == 13
    assert trace["hand_presence"]["before"]["left"] == 12
    assert not trace["hand_presence"]["zeroed"]


def test_protocol_extends_help_only_if_needed():
    rows = [dict(intended=sign, outcome="correct_output") for sign in SIGNS for _ in range(5)]
    assert next_sign(summarize(rows)) == "HELP"
    rows[0].update(outcome="wrong_output", accepted_label="BREAD")
    assert next_sign(summarize(rows)) is None
    assert summarize(rows)["HELP"]["reproduction"] == "reproduced"
    assert summarize(rows)["GIVE"]["reproduction"] == "unreproduced"


def test_shutdown_flushes_one_aborted_attempt(replay, monkeypatch):
    replay.arm()
    replay.feed([ACTIVE] * 7)
    monkeypatch.setattr(replay.worker, "isRunning", lambda: False)
    replay.window.close()
    row = replay.one()
    assert row["reason"] == "session_stopped" and row["outcome"] == "aborted"
    assert replay.report()["summary"]["HELP"]["completed"] == 0


def test_unarmed_output_does_not_claim_a_later_attempt(replay, app):
    replay.engine.votes = [(0.05, 0.90, 0.05), (0.80, 0.15, 0.05)]
    thread = threading.Thread(target=replay.feed, args=([ACTIVE] * 10 + [IDLE] * 8,))
    thread.start()
    thread.join()
    replay.arm()
    app.processEvents()
    assert not replay.window.report.path.exists()
    replay.feed([ACTIVE] * 10 + [IDLE] * 8)
    row = replay.one()
    assert row["outcome"] == "correct_output" and row["accepted_label"] == "HELP"


def test_capture_interrupted_during_recording(replay):
    replay.arm()
    replay.feed([ACTIVE] * 10)
    replay.segmenter.interrupt()
    row = replay.one()
    assert row["reason"] == "capture_interrupted"
    assert row["segmentation"]["buffered_frames"] == 10
    assert row["blocking_stage"] == "capture"
