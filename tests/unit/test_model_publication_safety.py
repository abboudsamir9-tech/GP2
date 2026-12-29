"""Validate offline model outputs and inject failures before and during publication."""

import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

from asl_stereo import artifact_io
from asl_stereo.models import SignSequenceClassifier
from asl_stereo.models.checkpoint import load_checkpoint, load_class_map, save_class_map, save_training_checkpoint
from scripts import aligned_bilstm_training as aligned, optimize_model, train, train_classifier
from tests.unit.test_model_comparison import _comparison_fixture
from tests.unit.test_training_pipeline import _make_h5

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(paths):
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def assert_clean(directory):
    assert not list(directory.rglob("*.tmp"))
    assert not list(directory.rglob("*.backup"))


def small_model(num_classes, **kwargs):
    return SignSequenceClassifier(num_classes, projection_features=16, hidden_size=16)


def save_small_checkpoint(path, cmap):
    model = small_model(len(cmap)).eval()
    save_training_checkpoint(
        model, path, num_classes=len(cmap), window_size=45, feature_dim=138,
        epoch=1, best_val_acc=0.5, class_map=cmap,
    )
    return model


def copy_previous_bundle(directory):
    directory.mkdir()
    files = tuple(directory / name for name in (
        "best_model.pth", "optimized_model.pt", "class_map.json",
        "evaluation_metrics.json", "quantization_benchmark.json",
    ))
    originals = (
        ROOT / "weights/best_model.pth",
        ROOT / "weights/optimized_model.pt",
        ROOT / "configs/class_map.json",
        ROOT / "reports/evaluation_metrics.json",
        ROOT / "reports/quantization_benchmark.json",
    )
    for original, dest in zip(originals, files, strict=True):
        shutil.copy2(original, dest)
    return files


@pytest.fixture
def optimizer_case(tmp_path, monkeypatch):
    cmap = {0: "A", 1: "B"}
    source = tmp_path / "source.pth"
    save_small_checkpoint(source, cmap)
    vocabulary = tmp_path / "source-map.json"
    vocabulary.write_text(json.dumps(cmap), encoding="utf-8")
    previous = copy_previous_bundle(tmp_path / "out")
    output, report = previous[1], previous[4]
    argv = [
        "optimize_model", "--input-weights", str(source), "--class-map", str(vocabulary),
        "--output-model", str(output), "--report-out", str(report),
        "--warmup", "0", "--iterations", "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        optimize_model, "benchmark_model",
        lambda *args, **kwargs: optimize_model.BenchmarkStats(1.0, 5.0, 5.0, 5.0, 0.1),
    )
    return source, vocabulary, previous


def test_optimizer_success_publishes_validated_export_and_report(optimizer_case, tmp_path):
    source, vocabulary, previous = optimizer_case
    before = fingerprint([source, vocabulary, *previous])
    assert optimize_model.main() == 0
    output, report = previous[1], previous[4]
    cmap = load_class_map(vocabulary)
    scripted = optimize_model.load_validated_export(
        output, torch.zeros(1, 45, 138), class_map=cmap,
        feature_alignment="dominant_right_neutral_prefix_v1",
    )
    assert scripted(torch.zeros(1, 45, 138))[1].shape == (1, 2)
    assert json.loads(report.read_text())["latency_gate_passed"] is True
    assert fingerprint([output, report]) != {p: before[p] for p in (output, report)}
    for path in (source, vocabulary, previous[0], previous[2], previous[3]):
        assert fingerprint([path])[path] == before[path]
    assert_clean(tmp_path)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_quantization_failure_preserves_previous_outputs(optimizer_case, tmp_path, monkeypatch, failure):
    source, vocabulary, previous = optimizer_case
    before = fingerprint([source, vocabulary, *previous])

    def broken(_model):
        raise failure("quantization failed")

    monkeypatch.setattr(optimize_model, "quantize_dynamic_model", broken)
    with pytest.raises(failure, match="quantization failed"):
        optimize_model.main()
    assert fingerprint(before) == before
    assert_clean(tmp_path)


def test_failed_latency_gate_preserves_previous_model_and_report(optimizer_case, tmp_path, monkeypatch):
    source, vocabulary, previous = optimizer_case
    before = fingerprint([source, vocabulary, *previous])
    monkeypatch.setattr(
        optimize_model, "benchmark_model",
        lambda *args, **kwargs: optimize_model.BenchmarkStats(1.0, 100.0, 100.0, 100.0, 0.1),
    )
    with pytest.raises(AssertionError, match="p95 latency"):
        optimize_model.main()
    assert fingerprint(before) == before
    assert_clean(tmp_path)


def test_invalid_serialized_model_is_never_published(optimizer_case, tmp_path, monkeypatch):
    source, vocabulary, previous = optimizer_case
    before = fingerprint([source, vocabulary, *previous])

    def invalid_save(_model, path, **kwargs):
        Path(path).write_bytes(b"invalid exported archive")

    monkeypatch.setattr(torch.jit, "save", invalid_save)
    with pytest.raises(RuntimeError, match="PytorchStreamReader"):
        optimize_model.main()
    assert fingerprint(before) == before
    assert_clean(tmp_path)


def test_optimizer_rejects_permuted_bound_class_map(optimizer_case, tmp_path, monkeypatch):
    source, vocabulary, previous = optimizer_case
    vocabulary.write_text(json.dumps({0: "B", 1: "A"}), encoding="utf-8")
    before = fingerprint([source, vocabulary, *previous])
    monkeypatch.setattr(
        optimize_model, "quantize_dynamic_model", lambda _: pytest.fail("must validate first"),
    )
    with pytest.raises(ValueError, match="checkpoint vocabulary order"):
        optimize_model.main()
    assert fingerprint(before) == before
    assert_clean(tmp_path)


def test_failed_optimizer_report_publication_rolls_back_model(optimizer_case, tmp_path, monkeypatch):
    source, vocabulary, previous = optimizer_case
    before = fingerprint([source, vocabulary, *previous])
    original = artifact_io.replace_with_retry

    def broken(stage, destination):
        if destination == previous[4]:
            assert fingerprint([previous[1]])[previous[1]] != before[previous[1]]
            raise OSError("benchmark publication failed")
        return original(stage, destination)

    monkeypatch.setattr(artifact_io, "replace_with_retry", broken)
    with pytest.raises(OSError, match="benchmark publication failed"):
        optimize_model.main()
    assert fingerprint(before) == before
    assert_clean(tmp_path)


@pytest.mark.parametrize("invalid", ["malformed", "wrong-tensor", "nonfinite"])
def test_invalid_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch, invalid):
    path = tmp_path / "best_model.pth"
    cmap = {0: "A", 1: "B"}
    model = save_small_checkpoint(path, cmap)
    before = fingerprint([path])
    original = torch.save

    def broken(payload, stream):
        if invalid == "malformed":
            stream.write(b"broken checkpoint")
            return
        payload = dict(payload)
        payload["model_state_dict"] = dict(payload["model_state_dict"])
        value = payload["model_state_dict"]["classification_head.weight"]
        payload["model_state_dict"]["classification_head.weight"] = (
            torch.full_like(value, float("nan")) if invalid == "nonfinite" else value + 1
        )
        original(payload, stream)

    monkeypatch.setattr(torch, "save", broken)
    with pytest.raises((ValueError, RuntimeError)):
        save_training_checkpoint(
            model, path, num_classes=2, window_size=45, feature_dim=138,
            epoch=2, best_val_acc=0.5, class_map=cmap,
        )
    assert fingerprint([path]) == before
    assert_clean(tmp_path)


@pytest.fixture
def compact_case(tmp_path, monkeypatch):
    data, membership, metadata, vocabulary = _comparison_fixture(tmp_path)
    previous = copy_previous_bundle(tmp_path / "out")
    run_dir = tmp_path / "run"
    monkeypatch.setattr(aligned, "SignSequenceClassifier", small_model)

    def mock_epoch(model, loader, criterion, optimizer):
        # No gradient update/training is performed. Advance the optimizer's
        # step counter so the unchanged scheduler can be exercised.
        optimizer.step()
        return 1.0, 0.5

    def mock_predictions(model, loader):
        labels = np.concatenate([targets.numpy() for _, targets in loader])
        return labels, np.eye(5, dtype=np.float32)[labels]

    monkeypatch.setattr(aligned, "run_epoch", mock_epoch)
    monkeypatch.setattr(aligned, "evaluate", lambda *args: (1.0, 0.5))
    monkeypatch.setattr(aligned, "predict_test_windows", mock_predictions)

    def synthetic_export(checkpoint, class_map, destination):
        fp32, _ = optimize_model.load_fp32_classifier(checkpoint)
        optimize_model.export_torchscript(
            optimize_model.quantize_dynamic_model(fp32), destination, torch.zeros(1, 45, 138),
            class_map=load_class_map(class_map),
        )
        destination.with_name("quantization_benchmark.json").write_text(
            json.dumps({
                "latency_gate_passed": True, "source_sha256": aligned.sha256(checkpoint),
                "export_sha256": aligned.sha256(destination),
            }), encoding="utf-8",
        )

    monkeypatch.setattr(aligned, "optimize_saved_checkpoint", synthetic_export)
    def run(**kwargs):
        return aligned.run_aligned_bilstm(
            data, vocabulary, previous[0], optimized_model_out=previous[1],
            report_out=previous[3], membership_report=membership, metadata_csv=metadata,
            experiment_dir=run_dir, min_epochs=1, patience=1, **kwargs,
        )
    return run, previous, (data, membership, metadata, vocabulary), run_dir


def test_compact_training_success_publishes_a_matching_bundle(compact_case, tmp_path):
    run, previous, inputs, run_dir = compact_case
    original_inputs = fingerprint(inputs)
    prior = fingerprint(previous)
    assert run(epochs=1) == previous[0]
    assert fingerprint(inputs) == original_inputs
    assert all(fingerprint([p])[p] != prior[p] for p in previous)
    cmap = load_class_map(inputs[3])
    assert load_class_map(previous[2]) == cmap
    assert load_class_map(load_checkpoint(previous[0])["class_map"]) == cmap
    fp32, _ = optimize_model.load_fp32_classifier(previous[0])
    int8 = optimize_model.load_validated_export(
        previous[1], torch.zeros(1, 45, 138), class_map=cmap,
        feature_alignment="dominant_right_neutral_prefix_v1",
    )
    assert fp32(torch.zeros(1, 45, 138))[1].shape == int8(torch.zeros(1, 45, 138))[1].shape == (1, 5)
    report = json.loads(previous[3].read_text())
    assert report["status"] == "complete" and report["protocol"]["test_evaluation_count"] == 1
    assert json.loads((run_dir / "run_report.json").read_text()) == report
    assert_clean(tmp_path)


@pytest.mark.parametrize("scenario", ["training", "optimization", "bad-export", "test-interrupt", "publication"])
def test_failed_compact_experiment_preserves_previous_outputs(compact_case, tmp_path, monkeypatch, scenario):
    run, previous, inputs, run_dir = compact_case
    before = fingerprint([*previous, *inputs])
    if scenario == "training":
        original_epoch = aligned.run_epoch
        calls = []

        def fail_second(*args):
            calls.append(None)
            if len(calls) == 2:
                raise RuntimeError("training interrupted after selected checkpoint")
            return original_epoch(*args)

        monkeypatch.setattr(aligned, "run_epoch", fail_second)
        expected, message, epochs = RuntimeError, "training interrupted", 2
    elif scenario == "optimization":
        def fail_export(*args):
            raise RuntimeError("optimization failed")

        monkeypatch.setattr(aligned, "optimize_saved_checkpoint", fail_export)
        expected, message, epochs = RuntimeError, "optimization failed", 1
    elif scenario == "bad-export":
        def invalid_export(checkpoint, class_map, destination):
            destination.write_bytes(b"corrupted output")
            destination.with_name("quantization_benchmark.json").write_text(
                '{"latency_gate_passed": true}', encoding="utf-8",
            )

        monkeypatch.setattr(aligned, "optimize_saved_checkpoint", invalid_export)
        expected, message, epochs = RuntimeError, "PytorchStreamReader", 1
    elif scenario == "test-interrupt":
        original_load = aligned.load_partition

        def interrupted(path, part):
            if part.name == "test":
                raise KeyboardInterrupt("test interrupted")
            return original_load(path, part)

        monkeypatch.setattr(aligned, "load_partition", interrupted)
        expected, message, epochs = KeyboardInterrupt, "test interrupted", 1
    else:
        original_replace = artifact_io.replace_with_retry

        def broken(stage, destination):
            if destination == previous[2] and stage.suffix == ".tmp":
                raise OSError("class map publication failed")
            return original_replace(stage, destination)

        monkeypatch.setattr(artifact_io, "replace_with_retry", broken)
        expected, message, epochs = OSError, "class map publication failed", 1
    with pytest.raises(expected, match=message):
        run(epochs=epochs)
    assert fingerprint(before) == before
    progress = json.loads((run_dir / "run_report.json").read_text())
    assert progress["status"] != "complete"
    test_record = previous[3].with_name(f".{previous[3].name}.test-started.json")
    if scenario in ("test-interrupt", "publication"):
        assert test_record.is_file()
        data, membership, metadata, vocabulary = inputs
        with pytest.raises(FileExistsError, match="repeated test evaluation"):
            aligned.run_aligned_bilstm(
                data, vocabulary, previous[0], optimized_model_out=previous[1],
                report_out=previous[3], membership_report=membership, metadata_csv=metadata,
                experiment_dir=tmp_path / "second-run", epochs=1, min_epochs=1, patience=1,
            )
        assert not (tmp_path / "second-run").exists()
    else:
        assert not test_record.exists()
    assert_clean(tmp_path)


def test_partitioned_training_failure_preserves_previous_model_and_map(tmp_path, monkeypatch):
    dataset = _make_h5(tmp_path / "dataset.h5")
    previous = copy_previous_bundle(tmp_path / "out")
    before = fingerprint([*previous, dataset])
    monkeypatch.setattr(train, "SignSequenceClassifier", small_model)
    monkeypatch.setattr(train, "evaluate", lambda *args: (0.5, 0.75))
    calls = []

    def fail_second(model, loader, criterion, optimizer, device):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("partitioned training interrupted")
        optimizer.step()
        return 1.0, 0.5

    monkeypatch.setattr(train, "train_one_epoch", fail_second)
    with pytest.raises(RuntimeError, match="partitioned training interrupted"):
        train.main([
            "--dataset-h5", str(dataset), "--output-weights", str(previous[0]),
            "--class-map-out", str(previous[2]), "--epochs", "2",
        ])
    assert fingerprint(before) == before
    assert_clean(tmp_path)


def test_partitioned_training_success_publishes_checkpoint_and_bound_map(tmp_path, monkeypatch):
    dataset = _make_h5(tmp_path / "dataset.h5")
    previous = copy_previous_bundle(tmp_path / "out")
    monkeypatch.setattr(train, "SignSequenceClassifier", small_model)
    monkeypatch.setattr(train, "evaluate", lambda *args: (0.5, 0.75))

    def mock_epoch(model, loader, criterion, optimizer, device):
        optimizer.step()
        return 1.0, 0.5

    monkeypatch.setattr(train, "train_one_epoch", mock_epoch)
    assert train.main([
        "--dataset-h5", str(dataset), "--output-weights", str(previous[0]),
        "--class-map-out", str(previous[2]), "--epochs", "1",
    ]) == 0
    cmap = load_class_map(previous[2])
    assert load_class_map(load_checkpoint(previous[0])["class_map"]) == cmap
    assert len(cmap) == 3
    assert_clean(tmp_path)


def test_offline_outputs_cannot_target_any_deployed_artifact(tmp_path, monkeypatch):
    previous = copy_previous_bundle(tmp_path / "protected")
    # Recreate the live path layout under a disposable fake project root.
    fake_root = tmp_path / "deployment"
    fake_paths = []
    for relative, original in zip(artifact_io.PROTECTED_ARTIFACTS, previous, strict=True):
        destination = fake_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
        fake_paths.append(destination)
    monkeypatch.setattr(artifact_io, "PROJECT_ROOT", fake_root)
    before = fingerprint(fake_paths)
    for target in fake_paths:
        with pytest.raises(ValueError, match="cannot replace deployed artifact"):
            with artifact_io.staged_outputs(target):
                pytest.fail("deployment must be rejected before staging")
    assert fingerprint(fake_paths) == before
    assert_clean(tmp_path)


def test_model_writers_reject_deployed_destinations_before_writing(tmp_path, monkeypatch):
    protected = tmp_path / "deployment"
    weights = protected / "weights/best_model.pth"
    optimized = protected / "weights/optimized_model.pt"
    cmap_path = protected / "configs/class_map.json"
    for path, original in (
        (weights, ROOT / "weights/best_model.pth"),
        (optimized, ROOT / "weights/optimized_model.pt"),
        (cmap_path, ROOT / "configs/class_map.json"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, path)
    monkeypatch.setattr(artifact_io, "PROJECT_ROOT", protected)
    before = fingerprint([weights, optimized, cmap_path])
    cmap = {0: "A", 1: "B"}
    with pytest.raises(ValueError, match="cannot replace deployed artifact"):
        save_small_checkpoint(weights, cmap)
    with pytest.raises(ValueError, match="cannot replace deployed artifact"):
        save_class_map(cmap, cmap_path)
    monkeypatch.setattr(sys, "argv", [
        "optimize_model", "--input-weights", str(weights), "--class-map", str(cmap_path),
        "--output-model", str(optimized),
    ])
    with pytest.raises(ValueError, match="cannot replace deployed artifact"):
        optimize_model.main()
    assert fingerprint(before) == before
    assert_clean(tmp_path)


@pytest.mark.parametrize("script_name", [
    "train_expanded", "train_expanded_17", "train_expanded_24", "train_expanded_31",
    "train_expanded_24_v2", "train_transfer",
])
def test_expanded_trainers_refuse_orphaned_existing_int8(script_name, tmp_path, monkeypatch):
    script = importlib.import_module(f"scripts.{script_name}")
    prior = tmp_path / "optimized_model.pt"
    shutil.copy2(ROOT / "weights/optimized_model.pt", prior)
    before = fingerprint([prior])
    monkeypatch.setattr(sys, "argv", [script_name, "--run-dir", str(tmp_path)])
    with pytest.raises(FileExistsError, match="Existing training artifacts"):
        script.main()
    assert fingerprint([prior]) == before
    assert_clean(tmp_path)
