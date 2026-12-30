"""Local privacy defaults and bounded diagnostic recording regressions."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import tracemalloc
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PyQt5.QtWidgets import QApplication

from scripts import benchmark_occlusion, compare_live_to_dataset, diagnose_live_sign, optimize_model
from tests.fixtures.synthetic_landmarks import make_normalized_motion
from ui import MainWindow, PipelineWorker, RuntimeSettings
from asl_stereo.preprocessing import PreprocessingPipeline

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def fresh_ignore(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    return tmp_path


@pytest.mark.parametrize("path", [
    "configs/calibration_params.json", "configs/calibration_office.json",
    "calibration/projection_matrices.npz", "data/raw/video.mp4",
    "data/processed/csv_audits/private.csv", "private.landmarks.csv",
    "landmarks.npz", "recording.avi", "logs/translation.log",
    "diagnostics/comparison.txt", "heldout_replay_comparison.txt",
    "paired_model_comparison.txt", "reports/occlusion_benchmark.json",
    "reports/trajectory_occlusion_plot.png", "tmp/recovery.partial",
])
def test_private_paths_are_ignored_in_fresh_checkout(fresh_ignore, path):
    result = subprocess.run(["git", "-c", f"core.excludesFile={os.devnull}",
                             "check-ignore", "--", path], cwd=fresh_ignore)
    assert result.returncode == 0


@pytest.mark.parametrize("path", ["configs/class_map.json", "configs/cameras.yaml",
                                  "configs/model.yaml", "configs/logging.yaml",
                                  "calibration/README.md", "data/data.csv"])
def test_public_configuration_remains_trackable(fresh_ignore, path):
    assert (ROOT / path).is_file()
    result = subprocess.run(["git", "-c", f"core.excludesFile={os.devnull}",
                             "check-ignore", "--", path], cwd=fresh_ignore)
    assert result.returncode == 1


class Tracker:
    def __init__(self, *, bad=None):
        self.closed = False
        self.bad = bad
        self.motion = make_normalized_motion(300)
        self.motion[:, :21] = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def process(self, image, *, frame_index):
        assert not self.closed
        if self.bad == "exception":
            raise RuntimeError("synthetic tracker failure")
        coordinates = self.motion[frame_index].copy()
        if self.bad == "infinity":
            coordinates[0, 0] = np.inf
        if self.bad == "absent":
            coordinates[:42] = np.nan
        return SimpleNamespace(coordinates=coordinates)


class Capture:
    def __init__(self, count, *, opened=True, fail_set=False):
        self.count = count
        self.position = 0
        self.opened = opened
        self.fail_set = fail_set
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, *_):
        if self.fail_set:
            raise OSError("configuration failed")
        return True

    def read(self):
        if self.position == self.count:
            return False, None
        self.position += 1
        return True, np.zeros((16, 20, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class Engine:
    class_map = {0: "PRIVATE_PHRASE", 1: "NO", 2: "OTHER"}
    feature_alignment_enabled = True

    def __init__(self):
        self.predictions = 0

    def predict(self, window):
        assert window.shape == (1, 45, 138)
        self.predictions += 1
        return SimpleNamespace(probabilities=(0.8, 0.1, 0.1),
                               predicted_gloss=self.class_map[0], confidence_score=0.8,
                               latency_ms=1.0)


@pytest.fixture
def gui_stubs(monkeypatch):
    module = diagnose_live_sign
    monkeypatch.setattr(module.cv2, "putText", lambda *a: None)
    monkeypatch.setattr(module.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(module.cv2, "imwrite", lambda *a: pytest.fail("private image write"))
    monkeypatch.setattr(module.cv2, "VideoWriter", lambda *a: pytest.fail("private video write"))
    destroyed = []
    monkeypatch.setattr(module.cv2, "destroyAllWindows", lambda: destroyed.append(True))
    return destroyed


def drive(monkeypatch, keys, *, tracker_bad=None, clock=None, capture=None):
    captured = capture or Capture(len(keys))
    trackers, buffers = [], []
    engine = Engine()

    def factory():
        tracker = Tracker(bad=tracker_bad)
        trackers.append(tracker)
        return tracker

    original = diagnose_live_sign.LandmarkTake

    class WatchTake(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            buffers.append(weakref.ref(self.coordinates))

    monkeypatch.setattr(diagnose_live_sign, "LandmarkTake", WatchTake)
    iterator = iter(keys)
    monkeypatch.setattr(diagnose_live_sign.cv2, "waitKey", lambda _: next(iterator))
    status = diagnose_live_sign.run_diagnostic(
        captured, engine, extractor_factory=factory, clock=clock or (lambda: 0.0))
    assert all(tracker.closed for tracker in trackers)
    assert all(ref() is None for ref in buffers)
    return status, engine, trackers


def test_fixed_payload_and_limit_even_if_clock_does_not_advance():
    take = diagnose_live_sign.LandmarkTake(Tracker(), clock=lambda: 0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(300):
        take.append(frame)
    assert take.count == 300
    assert take.coordinates.nbytes == 300 * 46 * 3 * 4
    with pytest.raises(diagnose_live_sign.RecordingLimitError, match="300"):
        take.append(frame)
    assert take.count == 300
    with pytest.raises(diagnose_live_sign.RecordingLimitError, match="already exceeded"):
        take.windows()


def test_wall_clock_limit_before_and_after_extraction():
    now = [0.]
    tracker = Tracker()
    take = diagnose_live_sign.LandmarkTake(tracker, clock=lambda: now[0])
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    process = tracker.process

    def slow(*args, **kwargs):
        now[0] = 10.
        return process(*args, **kwargs)

    tracker.process = slow
    with pytest.raises(diagnose_live_sign.RecordingLimitError, match="10-second"):
        take.append(frame)
    assert take.count == 0
    with pytest.raises(diagnose_live_sign.RecordingLimitError):
        take.append(frame)


@pytest.mark.parametrize("repeats", [1, 3, 10])
def test_successful_repeated_takes_release_buffers_before_next_take(monkeypatch, gui_stubs, repeats, capsys):
    keys = ([32] + [-1] * 11 + [32]) * repeats + [ord("q")]
    status, engine, trackers = drive(monkeypatch, keys)
    assert status == 0 and engine.predictions == repeats and len(trackers) == repeats
    assert capsys.readouterr().out.count("Top 3:") == repeats


@pytest.mark.parametrize("kind", ["limit", "timeout", "quit", "read_failure", "short",
                                  "absent", "exception", "infinity"])
def test_incomplete_invalid_and_overrun_takes_never_score(monkeypatch, gui_stubs, capsys, kind):
    clock = None
    tracker_bad = kind if kind in ("absent", "exception", "infinity") else None
    if kind == "limit":
        keys = [32] + [-1] * 305 + [ord("q")]
    elif kind == "timeout":
        keys = [32] + [-1] * 20 + [ord("q")]
        times = iter(range(1000))
        clock = lambda: float(next(times))
    elif kind == "quit":
        keys = [32, -1, ord("q")]
    elif kind == "read_failure":
        keys = [32, -1]
    elif kind == "short":
        keys = [32, -1, 32, ord("q")]
    else:
        keys = [32] + [-1] * 11 + ([32] if kind == "absent" else []) + [ord("q")]
    status, engine, _ = drive(monkeypatch, keys, tracker_bad=tracker_bad, clock=clock)
    assert engine.predictions == 0
    assert status == (1 if kind == "read_failure" else 0)
    text = capsys.readouterr()
    if kind not in ("quit", "read_failure"):
        assert "Take discarded" in text.out


@pytest.mark.parametrize("case", ["open", "configuration", "read", "unexpected"])
def test_camera_release_on_all_main_failures(monkeypatch, gui_stubs, case):
    cap = Capture(0, opened=case != "open", fail_set=case == "configuration")
    monkeypatch.setattr(diagnose_live_sign.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(diagnose_live_sign, "load_engine", lambda *_: Engine())
    monkeypatch.setattr(sys, "argv", ["diagnose_live_sign"])
    if case == "unexpected":
        def fail(*args):
            raise KeyboardInterrupt
        monkeypatch.setattr(diagnose_live_sign, "run_diagnostic", fail)
    if case in ("configuration", "unexpected"):
        with pytest.raises((OSError, KeyboardInterrupt)):
            diagnose_live_sign.main()
    else:
        assert diagnose_live_sign.main() == 1
    assert cap.released and gui_stubs == [True]


@pytest.mark.parametrize("count,timeout", [(0, 1), (101, 1), (1, 0), (1, float("inf"))])
def test_automatic_capture_rejects_unbounded_requests(count, timeout):
    with pytest.raises(ValueError):
        compare_live_to_dataset.capture_clips(
            count, 0, timeout_s=timeout, camera_factory=lambda *a, **k: pytest.fail("opened camera"))


def test_automatic_camera_start_failure_still_calls_stop():
    class BrokenCamera:
        stopped = False

        def start(self, **kwargs):
            raise RuntimeError("synthetic startup error")

        def stop(self):
            self.stopped = True

    camera = BrokenCamera()
    with pytest.raises(RuntimeError, match="startup error"):
        compare_live_to_dataset.capture_clips(1, 0, camera_factory=lambda *a, **k: camera,
                                              extractor_factory=Tracker)
    assert camera.stopped


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_gui_logs_no_recognized_content_and_clear_removes_both_texts(app, capsys):
    worker = PipelineWorker(RuntimeSettings(), inference_engine=Engine())
    clip = make_normalized_motion(12)
    worker._classify_gesture(clip, PreprocessingPipeline(), timestamp_ns=1)
    window = MainWindow()
    try:
        window._handle_prediction("PRIVATE_PHRASE", 0.8, 1.0)
        window._handle_prediction("SECOND_SECRET", 0.8, 1.0)
        assert window.ticker.text == "PRIVATE_PHRASE SECOND_SECRET"
        assert "SECOND_SECRET" in window.prediction_detail.text()
        output = capsys.readouterr().out
        assert "PRIVATE_PHRASE" not in output and "SECOND_SECRET" not in output
        assert "latency=" in output and "ticker updated" in output
        window.clear_button.click()
        assert not window.ticker.text and not window.ticker.glosses
        assert "SECOND_SECRET" not in window.prediction_detail.text()
        window._handle_prediction("SECOND_SECRET", 0.8, 1.0)
        assert window.ticker.text == "SECOND_SECRET"
        window.prediction_detail.setText("Camera failure")
        window.clear_button.click()
        assert window.prediction_detail.text() == "Camera failure"
    finally:
        window.close()


@pytest.mark.parametrize("frames,evaluated", [(5, 0), (10, 1), (53, 1), (90, 1), (91, 0)])
def test_occlusion_gesture_metrics_use_completed_clip_and_dashboard_gate(frames, evaluated):
    class MediumEngine(Engine):
        def predict(self, window):
            return SimpleNamespace(probabilities=(0.5, 0.3, 0.2),
                                   predicted_gloss=self.class_map[0], confidence_score=0.5,
                                   latency_ms=1.0)

    clip = make_normalized_motion(frames)
    engine = MediumEngine()
    result = benchmark_occlusion.completed_gesture_metrics(clip, engine, "PRIVATE_PHRASE")
    assert result["evaluated_gestures"] == evaluated
    assert result["accepted_correct"] == bool(evaluated)
    if frames == 10:
        assert benchmark_occlusion.classification_metrics(clip, engine, "PRIVATE_PHRASE").evaluated_windows == 0
        assert result["windows"] == 1
    if frames == 53:
        assert benchmark_occlusion.classification_metrics(clip, engine, "PRIVATE_PHRASE").false_rejection_rate == 1


def test_plot_defaults_exclude_raw_trajectory(tmp_path):
    clip = make_normalized_motion(12)
    figure, trajectory = benchmark_occlusion.create_figures(clip, clip, 0., tmp_path)
    assert figure.is_file() and trajectory is None
    assert not (tmp_path / "trajectory_occlusion_plot.png").exists()


def test_python_allocation_tracing_is_separate_from_latency(tmp_path):
    observed = []

    class Model(torch.nn.Module):
        def forward(self, value):
            observed.append(tracemalloc.is_tracing())
            return value

    artifact = tmp_path / "fixture.pt"
    artifact.touch()
    result = optimize_model.benchmark_model(Model(), torch.zeros(1, 45, 138),
                                            artifact, warmup=2, iterations=4)
    assert observed == [False] * 6 + [True] * 4
    assert result.peak_python_alloc_mb >= 0.0
    assert "Peak traced Python MiB" in optimize_model.format_comparison_table(result, result)
    assert not tracemalloc.is_tracing()


@pytest.mark.parametrize("mode", ["aligned", "skew", "repeated", "unequal", "open_failure", "constructor"])
def test_video_diagnostic_checks_pairing_and_releases_captures(monkeypatch, mode):
    from asl_stereo.stereo import StereoCalibration, StereoMatcher
    import cv2

    class Video:
        def __init__(self, times, opened=True):
            self.times = times
            self.position = 0
            self.opened = opened
            self.released = False

        def isOpened(self):
            return self.opened

        def read(self):
            if self.position == len(self.times):
                return False, None
            self.position += 1
            return True, np.zeros((16, 20, 3), dtype=np.uint8)

        def get(self, prop):
            assert prop == cv2.CAP_PROP_POS_MSEC
            return self.times[self.position-1]

        def release(self):
            self.released = True

    front = Video([0, 33, 66])
    side = Video({"skew": [0, 85, 118], "repeated": [0, 0, 66],
                  "unequal": [0, 33]}.get(mode, [0, 33, 66]),
                 opened=mode != "open_failure")
    def capture(path):
        if "side" in path:
            if mode == "constructor":
                raise OSError("failed construction")
            return side
        return front

    monkeypatch.setattr(cv2, "VideoCapture", capture)
    monkeypatch.setattr(benchmark_occlusion, "PoseHandsExtractor", Tracker)
    matcher = StereoMatcher(StereoCalibration())
    if mode == "aligned":
        baseline, fused, statuses = benchmark_occlusion.extract_video_tracks(
            Path("front.mp4"), Path("side.mp4"), matcher)
        assert baseline.shape == fused.shape == (3, 46, 3) and statuses.shape == (3, 46)
    else:
        with pytest.raises((ValueError, RuntimeError, OSError)):
            benchmark_occlusion.extract_video_tracks(Path("front.mp4"), Path("side.mp4"), matcher)
    assert front.released
    assert side.released == (mode != "constructor")


def test_allocation_trace_stops_on_failure(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, value):
            if tracemalloc.is_tracing():
                raise RuntimeError("trace fixture failure")
            return value
    artifact = tmp_path / "fixture.pt"
    artifact.touch()
    with pytest.raises(RuntimeError, match="trace fixture failure"):
        optimize_model.benchmark_model(Model(), torch.zeros(1, 45, 138), artifact,
                                        warmup=0, iterations=1)
    assert not tracemalloc.is_tracing()


@pytest.mark.parametrize("path", ["configs/room.json", "data/private.json", "calibration.json",
                                  "configs/CalibrationRoom.JSON"])
def test_calibration_rejects_unignored_custom_json(tmp_path, monkeypatch, path):
    from scripts import calibrate_stereo

    monkeypatch.setattr(calibrate_stereo, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="private calibration"):
        calibrate_stereo.calibration_output_paths(tmp_path / path, tmp_path / "matrices.npz")


@pytest.mark.parametrize("path", ["configs/calibration_room.json", "calibration/custom.json", "diagnostics/room.json"])
def test_calibration_custom_private_path_allowed(tmp_path, monkeypatch, path):
    from scripts import calibrate_stereo

    monkeypatch.setattr(calibrate_stereo, "PROJECT_ROOT", tmp_path)
    json_path, archive = calibrate_stereo.calibration_output_paths(
        tmp_path / path, tmp_path / "matrices.npz")
    assert json_path == tmp_path / path and archive == tmp_path / "matrices.npz"


def test_rejected_prediction_does_not_log_label(app, capsys):
    class RejectedEngine(Engine):
        def predict(self, window):
            return SimpleNamespace(probabilities=(0.4, 0.35, 0.25), latency_ms=1.0)

    worker = PipelineWorker(RuntimeSettings(), inference_engine=RejectedEngine())
    worker._classify_gesture(make_normalized_motion(12), PreprocessingPipeline(), timestamp_ns=1)
    output = capsys.readouterr().out
    assert "PRIVATE_PHRASE" not in output and "margin_below_threshold" in output


def test_custom_archive_extension_is_portably_ignored(tmp_path, monkeypatch):
    from scripts import calibrate_stereo

    monkeypatch.setattr(calibrate_stereo, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="lowercase"):
        calibrate_stereo.calibration_output_paths(tmp_path / "calibration/room.json",
                                                  tmp_path / "room.NPZ")
