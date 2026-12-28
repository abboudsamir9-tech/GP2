"""Deployment model selection using real artifacts and isolated failure cases."""

import json
import logging
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from asl_stereo.models import SignSequenceClassifier
from asl_stereo.models.checkpoint import ModelArtifactError, load_checkpoint
from asl_stereo.preprocessing import clip_feature_windows
from tests.fixtures.synthetic_landmarks import make_normalized_motion
from ui import dashboard


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def model_directory(tmp_path, monkeypatch):
    """Copy the verified backup without touching either deployed artifact."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "weights").mkdir()
    shutil.copy2(PROJECT_ROOT / "configs/class_map.json", tmp_path / "configs/class_map.json")
    shutil.copy2(PROJECT_ROOT / "weights/best_model.pth", tmp_path / "weights/best_model.pth")
    monkeypatch.setattr(dashboard, "PROJECT_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def preferred(model_directory):
    return model_directory / "weights/optimized_model.pt"


def deployed_script_with_metadata():
    extra_files = {"metadata.json": ""}
    scripted = torch.jit.load(
        str(PROJECT_ROOT / "weights/optimized_model.pt"),
        map_location="cpu",
        _extra_files=extra_files,
    )
    return scripted, json.loads(extra_files["metadata.json"])


def assert_real_inference(worker):
    engine = worker.inference_engine
    assert engine is not None
    cmap = json.loads((PROJECT_ROOT / "configs/class_map.json").read_text(encoding="utf8"))
    assert engine.class_map == {int(index): gloss for index, gloss in cmap.items()}
    windows = clip_feature_windows(make_normalized_motion(45))
    result = engine.predict(np.ascontiguousarray(windows[:1]))
    assert len(result.probabilities) == 31
    assert np.isfinite(result.probabilities).all()
    assert sum(result.probabilities) == pytest.approx(1.0, abs=1e-6)
    assert result.predicted_gloss == engine.class_map[result.class_index]
    assert result.latency_ms > 0


def assert_fp32_fallback(caplog, reason):
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    with caplog.at_level(logging.WARNING, logger=dashboard.__name__):
        worker._load_default_engine()
    assert isinstance(worker.inference_engine.model, SignSequenceClassifier)
    assert "optimized_model.pt" in caplog.text
    assert reason in caplog.text
    assert "Using fallback model:" in caplog.text
    assert "best_model.pth" in caplog.text
    assert_real_inference(worker)


def test_valid_deployed_int8_is_preferred(preferred, caplog):
    shutil.copy2(PROJECT_ROOT / "weights/optimized_model.pt", preferred)
    # The backup must not be needed to load the valid preferred model.
    (preferred.parent / "best_model.pth").write_bytes(b"invalid backup")
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    worker._load_default_engine()
    assert isinstance(worker.inference_engine.model, torch.jit.ScriptModule)
    assert "Using fallback model:" not in caplog.text
    assert_real_inference(worker)


@pytest.mark.parametrize(
    "contents, reason",
    [
        (b"corrupted synthetic artifact", "UnpicklingError"),
        (b"", "EOFError"),
        (b"\x80\x02R.", "IndexError"),
        (b"\x80\x02K", "IndexError"),
        (b"\x80\x02J\x01", "error: unpack"),
        (b"\x80\x02h\x01.", "KeyError"),
        (b"\x80\x02}]K\x01s.", "TypeError: unhashable type"),
    ],
    ids=[
        "invalid-text", "empty", "stack-underflow", "short-byte",
        "short-integer", "bad-memo", "unhashable-key",
    ],
)
def test_corrupted_int8_falls_back_with_both_decoder_reasons(preferred, caplog, contents, reason):
    preferred.write_bytes(contents)
    assert_fp32_fallback(caplog, reason)
    assert "TorchScript load failed" in caplog.text
    assert "Restricted checkpoint load or validation failed" in caplog.text
    assert "Re-running" not in caplog.text


def test_truncated_int8_archive_falls_back(preferred, caplog):
    with (PROJECT_ROOT / "weights/optimized_model.pt").open("rb") as stream:
        preferred.write_bytes(stream.read(1300))
    assert_fp32_fallback(caplog, "PytorchStreamReader")


def test_missing_int8_falls_back_with_logged_reason(preferred, caplog):
    assert not preferred.exists()
    assert_fp32_fallback(caplog, "missing or not a file")


def test_unreadable_int8_falls_back(preferred, monkeypatch, caplog):
    shutil.copy2(PROJECT_ROOT / "weights/optimized_model.pt", preferred)
    original = torch.jit.load

    def deny_preferred(path, *args, **kwargs):
        if Path(path) == preferred:
            raise PermissionError("simulated access denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(torch.jit, "load", deny_preferred)
    assert_fp32_fallback(caplog, "PermissionError: simulated access denied")


@pytest.mark.parametrize(
    "scenario, reason",
    [
        ("reordered-map", "class map does not match"),
        ("wrong-count", "class map size does not match"),
        ("wrong-feature-dim", "feature_dim must be 138"),
        ("missing-metadata", "missing metadata.json"),
        ("invalid-json", "metadata is invalid"),
        ("non-object", "metadata must be a JSON object"),
        ("null-dimension", "metadata dimensions must be integers"),
        ("invalid-map", "class map must be an embedded object or list"),
        ("unknown-alignment", "unsupported feature alignment version"),
    ],
)
def test_incompatible_int8_falls_back(preferred, caplog, scenario, reason):
    scripted, metadata = deployed_script_with_metadata()
    if scenario == "reordered-map":
        cmap = metadata["class_map"]
        cmap["0"], cmap["1"] = cmap["1"], cmap["0"]
    elif scenario == "wrong-count":
        metadata["num_classes"] = 5
    elif scenario == "wrong-feature-dim":
        metadata["feature_dim"] = 99
    elif scenario == "null-dimension":
        metadata["window_size"] = None
    elif scenario == "invalid-map":
        metadata["class_map"] = "not an embedded map"
    elif scenario == "unknown-alignment":
        metadata["feature_alignment"] = "unknown"

    raw = json.dumps(metadata)
    if scenario == "invalid-json":
        raw = "{"
    elif scenario == "non-object":
        raw = "[]"
    elif scenario == "missing-metadata":
        raw = ""
    torch.jit.save(scripted, str(preferred), _extra_files={"metadata.json": raw})
    assert_fp32_fallback(caplog, reason)


@pytest.mark.parametrize(
    "scenario, reason",
    [
        ("missing", "missing or not a file"),
        ("corrupt", "UnpicklingError"),
        ("empty", "EOFError"),
        ("wrong-count", "checkpoint num_classes does not match model"),
        ("wrong-head", "size mismatch for classification_head.weight"),
        ("null-dimension", "checkpoint dimensions must be integers"),
        ("invalid-config", "checkpoint model_config must be a mapping"),
    ],
)
def test_invalid_fp32_fallback_reports_failure_of_both_models(preferred, caplog, scenario, reason):
    preferred.write_bytes(b"corrupted synthetic artifact")
    backup = preferred.parent / "best_model.pth"
    if scenario == "missing":
        backup.unlink()
    elif scenario == "corrupt":
        backup.write_bytes(b"corrupted synthetic artifact")
    elif scenario == "empty":
        backup.write_bytes(b"")
    else:
        checkpoint = dict(load_checkpoint(backup))
        if scenario == "wrong-count":
            checkpoint["num_classes"] = 5
        elif scenario == "wrong-head":
            checkpoint["model_state_dict"]["classification_head.weight"] = torch.zeros(5, 256)
        elif scenario == "null-dimension":
            checkpoint["num_classes"] = None
        elif scenario == "invalid-config":
            checkpoint["model_config"] = []
        torch.save(checkpoint, backup)

    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    with pytest.raises(RuntimeError, match="No usable model artifact") as failure:
        worker._load_default_engine()
    message = str(failure.value)
    assert str(preferred) in message and "UnpicklingError" in message
    assert str(backup) in message and reason in message.split(str(backup), 1)[1]
    assert isinstance(failure.value.__cause__, ModelArtifactError)
    assert reason in str(failure.value.__cause__)
    assert worker.inference_engine is None
    assert "Using fallback model:" not in caplog.text


def test_both_missing_models_fail_before_opening_camera(preferred, monkeypatch):
    (preferred.parent / "best_model.pth").unlink()
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    errors = []
    worker.error_occurred.connect(errors.append)

    def forbidden_camera(*args, **kwargs):
        pytest.fail("camera should not open when no model is usable")

    monkeypatch.setattr(worker, "_open_camera", forbidden_camera)
    worker.run()
    assert len(errors) == 1
    assert "No usable model artifact" in errors[0]
    assert "optimized_model.pt" in errors[0] and "best_model.pth" in errors[0]
    assert worker.inference_engine is None


@pytest.mark.parametrize("error_type", [AssertionError, TypeError])
def test_unrelated_exception_does_not_trigger_fallback(preferred, monkeypatch, caplog, error_type):
    shutil.copy2(PROJECT_ROOT / "weights/optimized_model.pt", preferred)

    def programming_error(*args, **kwargs):
        raise error_type("unexpected programming defect")

    monkeypatch.setattr(torch.jit, "load", programming_error)
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    with pytest.raises(error_type, match="unexpected programming defect"):
        worker._load_default_engine()
    assert "Using fallback model:" not in caplog.text
    assert worker.inference_engine is None


def test_model_constructor_error_is_not_misreported_as_an_artifact_failure(
    preferred, monkeypatch, caplog
):
    calls = []

    def fail_constructor(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("model construction failed")

    monkeypatch.setattr(dashboard, "SignSequenceClassifier", fail_constructor)
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    with pytest.raises(RuntimeError, match="model construction failed"):
        worker._load_default_engine()
    assert len(calls) == 1
    assert "Model artifact unavailable" not in caplog.text
    assert worker.inference_engine is None
