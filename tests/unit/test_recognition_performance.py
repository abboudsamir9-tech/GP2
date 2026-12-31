"""Real dashboard boundaries, model responses and sequence contract."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PyQt5.QtWidgets import QApplication

from asl_stereo.landmarks import PoseHandsExtractor
from asl_stereo.models import InferenceEngine
from asl_stereo.preprocessing import GestureSegmenter, GestureState, PreprocessingPipeline
from tests.fixtures.synthetic_landmarks import make_normalized_motion
from tests.unit.test_gesture_reliability import Stream, observation
from tests.unit.test_landmark_mapping import _FakeTracker, _point
from ui import MainWindow, PipelineWorker, RuntimeSettings


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("hz", [10, 15, 20, 30, 60])
@pytest.mark.parametrize("length", [6, 90])
def test_completion_requires_eight_observations(app, hz, length):
    stream = Stream(cadence_ns=round(1e9 / hz))
    stream.send_many("active", length)
    last = stream.now
    stream.send_many("idle", 7)
    assert not stream.clips and not stream.predictions
    stream.send("idle")
    assert stream.now - last == pytest.approx(8e9 / hz, abs=4)
    assert stream.clips == [length]
    assert stream.engine.calls == (1 if length == 6 else 6)
    assert len(stream.predictions) == 1


def test_jitter_pause_tracking_loss_and_recovery(app):
    stream = Stream()
    stream.send_many("active", 6)
    for gap in (420, 20, 100, 60):
        stream.send("idle", gap_ns=gap * 1_000_000)
    stream.send_many("active", 6)
    stream.send_many("unknown", 2)
    stream.send_many("active", 2)
    assert stream.engine.calls == 0
    stream.send_many("idle", 8)
    assert stream.clips == [20]
    stream.send_many("active", 6)
    stream.send("idle", gap_ns=500_000_000)
    stream.send_many("idle", 6)
    stream.send_many("idle", 2, stale=True)
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    stream.send("idle")
    assert stream.segmenter.state is GestureState.WAITING
    stream.complete()
    assert stream.clips == [20, 6]
    assert len(stream.predictions) == 2


def test_accidental_motion_and_overlong_hold_never_reach_ticker(app, monkeypatch):
    stream = Stream()
    monkeypatch.setattr(stream.worker, "start", lambda: None)
    window = MainWindow(worker_factory=lambda settings: stream.worker)
    window.start_pipeline()
    try:
        stream.send_many("idle", 30)
        for n in (1, 3, 5, 91):
            stream.complete(n)
        assert stream.engine.calls == 0
        assert window.ticker.text == ""
        stream.complete()
        stream.worker.prediction_ready.emit(*stream.predictions[0])
        assert window.ticker.glosses == ("HELLO",)
        stream.complete()
        assert window.ticker.glosses == ("HELLO", "HELLO")
    finally:
        window.close()


@pytest.mark.parametrize("problem", ["partial", "infinity", "collapsed"])
@pytest.mark.parametrize("recovering", [False, True])
def test_invalid_observation_neither_finishes_nor_rearms(problem, recovering):
    seg = GestureSegmenter()
    for frame in make_normalized_motion(6):
        seg.append(frame)
    if recovering:
        seg.interrupt()
    invalid = observation("idle")
    if problem == "partial":
        invalid[2] = 1
    elif problem == "infinity":
        invalid[:21] = np.inf
    else:
        invalid[43] = invalid[42]
    for _ in range(8):
        assert seg.append(invalid) is None
    assert seg.state is GestureState.LOWER_HANDS
    for _ in range(8):
        assert seg.append(observation("idle")) is None
    assert seg.state is GestureState.WAITING


@pytest.mark.parametrize("paired", [False, True])
def test_invalid_detector_candidate_is_not_hands_down(app, paired):
    stream = Stream()
    stream.send_many("active", 6, paired=paired)
    pose = SimpleNamespace(landmark=[_point(i / 100) for i in range(33)])
    hand = SimpleNamespace(landmark=[_point(.2)] * 20 + [_point(float("nan"))])
    with PoseHandsExtractor(
        pose_factory=lambda **kw: _FakeTracker(SimpleNamespace(pose_landmarks=pose), kw),
        hands_factory=lambda **kw: _FakeTracker(SimpleNamespace(multi_hand_landmarks=[hand]), kw),
    ) as extractor:
        stream.extractor = extractor
        stream.send_many("idle", 8, paired=paired)
    assert stream.engine.calls == 0
    assert not stream.predictions
    assert stream.segmenter.state is GestureState.LOWER_HANDS


class Model(torch.nn.Module):
    def __init__(self, outputs, classes=3):
        super().__init__()
        self.outputs = iter(outputs)
        self.classes = classes
        self.inputs = []

    def forward(self, tensor):
        self.inputs.append(tensor.clone())
        probabilities = torch.tensor(next(self.outputs), dtype=torch.float32)
        return torch.zeros(1, self.classes), probabilities


def classify(outputs, length):
    model = Model(outputs)
    engine = InferenceEngine(model, ["A", "B", "C"])
    worker = PipelineWorker(RuntimeSettings(confidence_threshold=0.40), inference_engine=engine)
    received = []
    worker.prediction_ready.connect(lambda *args: received.append(args))
    worker._classify_gesture(make_normalized_motion(length), PreprocessingPipeline(), timestamp_ns=1)
    return model, received


@pytest.mark.parametrize("bad", [
    [[.9, .2, .1]], [[.9, -.1, .2]], [[.9, .05, .05], [.1, .1, .8]],
    [[.9, np.nan, .1]], [[.9, .1]], [[np.inf, 0., 0.]],
])
def test_malformed_window_cannot_be_hidden_by_average(app, bad):
    model, received = classify([bad, [[.7, .1, 0.]]], 53)
    assert not received
    assert len(model.inputs) == 1


@pytest.mark.parametrize("values,accepted", [
    ([.399, .301, .300], False), ([.45, .3001, .2499], False),
    ([.45, .2999, .2501], True), ([.5, .4999, .0001], False),
])
def test_dashboard_margin_and_near_ties(app, values, accepted):
    _, received = classify([[values]], 6)
    assert bool(received) is accepted


def test_script_warmup_is_silent_once_and_keeps_first_real_result(app, monkeypatch):
    calls = []
    predict = InferenceEngine.predict

    def observe(engine, window):
        calls.append((engine, tuple(window.shape), bool(torch.count_nonzero(window))))
        return predict(engine, window)

    monkeypatch.setattr(InferenceEngine, "predict", observe)
    worker = PipelineWorker(RuntimeSettings())
    received = []
    worker.prediction_ready.connect(lambda *args: received.append(args))
    worker._load_default_engine()
    worker._load_default_engine()
    engine = worker.inference_engine
    assert isinstance(engine.model, torch.jit.ScriptModule)
    assert calls == [(engine, (1, 45, 138), False)] * 2
    assert engine.last_latency_ms is None and not received
    result = engine.predict(torch.ones(1, 45, 138))
    assert len(result.probabilities) == 31
    assert sum(result.probabilities) == pytest.approx(1, abs=1e-6)
    assert engine.last_latency_ms == result.latency_ms


@pytest.mark.parametrize("score,accepted", [(0.399999, False), (0.4, True), (0.400001, True)])
def test_dashboard_confidence_edge_and_adjustment(app, score, accepted):
    row = [[score, .2, .2, .6 - score]]
    model = Model([row, row], classes=4)
    engine = InferenceEngine(model, ["A", "B", "C", "D"])
    worker = PipelineWorker(RuntimeSettings(), inference_engine=engine)
    received = []
    worker.prediction_ready.connect(lambda *args: received.append(args))
    for index, threshold in enumerate((.4, .41)):
        worker.update_confidence_threshold(threshold)
        worker._classify_gesture(make_normalized_motion(6), PreprocessingPipeline(), timestamp_ns=index)
        assert len(received) == int(accepted)


@pytest.mark.parametrize("length", [6, 45, 53, 90])
@pytest.mark.parametrize("gap", [0, 4, 5])
def test_windows_match_full_scipy_filter_and_keep_order(monkeypatch, length, gap):
    from asl_stereo.preprocessing import clip_feature_windows, pipeline

    rng = np.random.default_rng(4096 + length)
    raw = rng.uniform(.1, .9, (length, 46, 3)).astype(np.float32)
    raw[:, 21:42] = np.nan
    if gap:
        start = min(42, (length - gap) // 2)
        raw[start:start + gap, :21] = np.nan
    actual = clip_feature_windows(raw)
    smooth = pipeline.smooth_trajectories

    def reference(values, **kwargs):
        # Explicit float64 takes the original full SciPy route.
        return smooth(values.astype(np.float64), **kwargs)

    monkeypatch.setattr(pipeline, "smooth_trajectories", reference)
    expected = clip_feature_windows(raw)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape[1:] == (45, 138)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    if gap == 0:
        assert len(actual) == max(1, 1 + (length - 45) // 8)
        for i, window in enumerate(actual):
            source = raw[i * 8]
            center = (source[42].astype(float) + source[43]) / 2
            span = np.linalg.norm(source[42].astype(float) - source[43])
            target = (source - center) / span
            target[21:42] = 0
            np.testing.assert_array_equal(window[0], target.astype(np.float32).ravel())
        if length < 45:
            tail = np.repeat(actual[0, length - 1:length], 45 - length, 0)
            np.testing.assert_array_equal(actual[0, length:], tail)
    if gap == 4 and length >= 45:
        assert len(actual) >= 1
    if gap == 5 and length == 45:
        # The original whole window fails, the longest clean span is recovered.
        assert len(actual) == 1 and np.array_equal(actual[0, -1], actual[0, -2])


@pytest.mark.parametrize("special", ["ordinary", "zero", "near_zero", "nan", "constant"])
def test_quadratic_smoothing_matches_scipy_and_owns_output(special):
    from asl_stereo.preprocessing import smooth_trajectories

    x = np.random.default_rng(42).uniform(.01, 1, (90, 138)).astype("f")[::2]
    if special == "constant":
        x[:, :63] = 0
    elif special != "ordinary":
        x[0, 0] = {"zero": 0, "near_zero": 1e-20, "nan": np.nan}[special]
    result = smooth_trajectories(x, window_length=3, polyorder=2)
    expected = smooth_trajectories(x.astype(float), window_length=3, polyorder=2)
    np.testing.assert_array_equal(result, expected)
    assert result.flags.c_contiguous and not np.shares_memory(result, x)


def test_dashboard_ordered_votes_match_independent_mean(app):
    from asl_stereo.preprocessing import clip_feature_windows

    rows = [[[.6, .3, .1]], [[.3, .2, .5]]]
    model, received = classify(rows, 53)
    actual = torch.cat(model.inputs).numpy()
    np.testing.assert_array_equal(actual, clip_feature_windows(make_normalized_motion(53)))
    assert len(received) == 1 and received[0][0] == "A"
    assert received[0][1] == pytest.approx(.45)


def test_nonfinite_logits_cannot_be_masked_by_valid_probabilities(app):
    class Broken(torch.nn.Module):
        def forward(self, tensor):
            return torch.tensor([[np.nan, 0.]]), torch.tensor([[.9, .1]])

    engine = InferenceEngine(Broken(), ["A", "B"])
    with pytest.raises(ValueError, match="finite"):
        engine.predict(torch.zeros(1, 45, 138))


def test_stop_during_script_warmup_never_reaches_capture(app, monkeypatch):
    worker = PipelineWorker(RuntimeSettings())
    seen = []

    def cancel(engine, window):
        seen.append(tuple(window.shape))
        worker.stop()

    monkeypatch.setattr(InferenceEngine, "predict", cancel)
    monkeypatch.setattr(worker, "_open_camera", lambda *args: pytest.fail("opened after stop"))
    worker.run()
    assert seen == [(1, 45, 138)]
    assert worker.inference_engine is None
    assert worker.cleanup_complete


def test_invalid_later_window_discards_whole_vote_then_next_sign_works(app):
    model = Model([[[.95, .03, .02]], [[.6, -.1, .5]], [[.1, .8, .1]]])
    engine = InferenceEngine(model, ["A", "B", "C"])
    stream = Stream(engine=engine)
    stream.complete(53)
    assert len(model.inputs) == 2
    assert not stream.predictions
    stream.complete(6)
    assert len(model.inputs) == 3
    assert [r[0] for r in stream.predictions] == ["B"]

