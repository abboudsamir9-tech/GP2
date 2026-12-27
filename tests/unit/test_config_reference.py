"""The YAML files in ``configs/`` document defaults that live in the code.

They are not loaded at runtime, so nothing would notice if they went stale.
These checks keep every documented value equal to the real one.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from asl_stereo.capture import Synchronizer, SyncWatchdog
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.feature_alignment import ALIGNMENT_VERSION
from asl_stereo.preprocessing import GestureSegmenter, PreprocessingConfig
from asl_stereo.preprocessing.windows import STRIDE, WINDOW_SIZE
from ui import dashboard

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_preprocessing_reference_matches_code() -> None:
    reference = load("preprocessing.yaml")
    config = PreprocessingConfig()
    segmenter = GestureSegmenter()

    assert reference == {
        "max_interpolation_gap": config.max_interpolation_gap,
        "savgol_window_length": config.savgol_window_length,
        "savgol_polyorder": config.savgol_polyorder,
        "normalization_epsilon": config.normalization_epsilon,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "min_gesture_frames": segmenter.min_frames,
        "end_patience_frames": segmenter.end_patience,
        "max_gesture_frames": segmenter.max_frames,
    }


def test_camera_reference_matches_code() -> None:
    reference = load("cameras.yaml")
    settings = dashboard.RuntimeSettings()
    synchronizer = Synchronizer(front_camera_id="front", side_camera_id="side")
    watchdog = SyncWatchdog()

    assert reference == {
        "front_camera_index": settings.front_camera_index,
        "side_camera_index": settings.side_camera_index,
        "stereo_enabled": settings.stereo_enabled,
        "resolution": list(dashboard.CAMERA_RESOLUTION),
        "target_fps": dashboard.CAMERA_FPS,
        "sync_tolerance_ms": synchronizer.tolerance_ns / 1_000_000,
        "watchdog_window_frames": watchdog.window_size,
        "drop_rate_threshold": watchdog.drop_rate_threshold,
    }


def test_model_reference_matches_code() -> None:
    reference = load("model.yaml")
    model = SignSequenceClassifier(num_classes=24)

    assert reference["input_features"] == model.input_features
    assert reference["projection_features"] == model.projection_features
    assert reference["hidden_size"] == model.hidden_size
    assert reference["num_lstm_layers"] == model.num_layers
    assert reference["bidirectional"] is model.temporal_backbone.bidirectional
    assert reference["model_type"] == model.model_type
    assert reference["recurrent_dropout"] == pytest.approx(model.dropout_probability)
    assert reference["feature_alignment"] == ALIGNMENT_VERSION
    assert model.feature_alignment_enabled
    assert reference["confidence_threshold"] == pytest.approx(
        dashboard.RuntimeSettings().confidence_threshold
    )
    assert reference["confidence_floor"] == pytest.approx(dashboard.GUI_MIN_CONFIDENCE)
    assert reference["margin_threshold"] == pytest.approx(InferenceEngine.MIN_MARGIN)


def test_runtime_reference_matches_code() -> None:
    reference = load("runtime.yaml")
    engine = InferenceEngine(SignSequenceClassifier(num_classes=2), ["A", "B"])

    assert reference["device"] == engine.device.type
    assert reference["privacy"] == {
        "persist_live_frames": False,
        "transmit_live_frames": False,
    }
