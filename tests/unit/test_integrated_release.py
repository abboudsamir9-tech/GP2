"""Release checks for the combined 31-sign recognition and camera code."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import pytest
import torch

from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.preprocessing import GestureSegmenter
from scripts import compare_live_to_dataset, check_video_shapes, live_test_harness
from tests.fixtures.synthetic_landmarks import make_normalized_motion
from ui import dashboard

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_release_map_and_metadata_agree():
    cmap = load_class_map(ROOT / "configs/class_map.json")
    report = json.loads((ROOT / "reports/evaluation_metrics.json").read_text())
    assert len(cmap) == 31
    assert list(cmap.values()) == report["class_order"]
    assert digest(ROOT / "weights/optimized_model.pt") == report["candidate_sha256"]
    assert digest(ROOT / "artifacts/baseline_31/optimized_model.pt") == report["baseline_sha256"]
    assert digest(ROOT / "artifacts/baseline_31/evaluation_metrics.json") == report["baseline_report_sha256"]
    with (ROOT / "data/data.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({row["Video file"] for row in rows}) == 919
    assert {row["Gloss"] for row in rows} == set(cmap.values())


@pytest.mark.parametrize("path", [
    "weights/best_model.pth", "weights/optimized_model.pt",
    "artifacts/baseline_31/best_model.pth", "artifacts/baseline_31/optimized_model.pt",
])
def test_all_preserved_model_artifacts_can_infer(path):
    cmap = load_class_map(ROOT / "configs/class_map.json")
    torch.set_num_threads(1)
    engine = InferenceEngine(SignSequenceClassifier(31), cmap, checkpoint_path=ROOT / path)
    prediction = engine.predict(torch.zeros(1, 45, 138))
    assert engine.feature_alignment_enabled
    assert len(prediction.probabilities) == 31
    assert np.isfinite(prediction.probabilities).all()
    assert sum(prediction.probabilities) == pytest.approx(1.0, abs=1e-6)
    assert prediction.predicted_gloss == cmap[prediction.class_index]


@pytest.mark.parametrize("n, expected", [(5, False), (6, True), (7, True)])
def test_short_sign_boundary(n, expected):
    segmenter = GestureSegmenter()
    active = make_normalized_motion(n)
    idle = active[-1].copy()
    idle[:42] = np.nan
    clips = [segmenter.append(frame) for frame in [*active, *[idle] * 8]]
    emitted = [clip for clip in clips if clip is not None]
    assert len(emitted) == int(expected)
    if expected:
        assert len(emitted[0]) == n


def test_diagnostics_use_same_camera_request():
    assert dashboard.CAMERA_RESOLUTION == compare_live_to_dataset.CAMERA_RESOLUTION
    assert dashboard.CAMERA_RESOLUTION == check_video_shapes.WEBCAM_RESOLUTION
    assert dashboard.CAMERA_RESOLUTION == live_test_harness.CAPTURE_RESOLUTION == (640, 480)
    assert dashboard.CAMERA_FPS == compare_live_to_dataset.CAMERA_FPS == live_test_harness.REQUESTED_FPS == 30.0
