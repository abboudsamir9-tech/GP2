"""Semantic validation and durable reader reservations at real workflow boundaries."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from asl_stereo import artifact_io as io
from asl_stereo.artifact_validation import label_ids, partition_mapping
from asl_stereo.dataset import HDF5SequenceDataset, load_grouped_windows
from asl_stereo.dataset.comparison_protocol import freeze_existing_partitions, load_partition
from asl_stereo.models import InferenceEngine, SignSequenceClassifier, load_class_map
from scripts import (
    aligned_bilstm_training, audit_feature_alignment, compare_architectures,
    compare_live_to_dataset, diagnose_dataset_signs, optimize_model, train_classifier,
)
from tests.unit.test_model_comparison import _comparison_fixture
from tests.unit.test_model_publication_safety import save_small_checkpoint, small_model
from tests.unit.test_training_pipeline import _make_h5


@pytest.mark.parametrize("invalid", [
    [0, 1.7], [0., 1.], [0, np.nan], [0, np.inf], [0, -np.inf], [-1, 0],
    [0, 2], [False, 1], [0, True], ["0", "1"], [0, 10**100],
    np.array([0, 2**64 - 1], dtype=np.uint64), np.array([0, 1], dtype=object),
    np.array([0, 1], dtype=complex), [[0], [1]], 1, [], [0, None],
])
def test_bad_ids_rejected_before_conversion_and_scoring(invalid):
    mapping = {0: "A", 1: "B"}
    with pytest.raises(ValueError):
        label_ids(invalid, mapping, count=2)
    with pytest.raises(ValueError):
        train_classifier.build_evaluation_report(invalid, np.eye(2), ["v1", "v2"], mapping)


@pytest.mark.parametrize("dtype", ["uint8", "uint64", "int8", "int32", "int64"])
def test_safe_integer_representations(dtype):
    values = label_ids(np.array([1, 0], dtype=dtype), {0: "A", 1: "B"})
    assert values.dtype == np.int64
    assert values.tolist() == [1, 0]


@pytest.mark.parametrize("mapping", [
    {0: "A", "0": "B"}, {"01": "A", "0": "B"}, {False: "A"}, {0.0: "A"},
    ["A", "A"], [None], [" "], [" A"], ["A", True], {}, {1: "A"}, {"-1": "A"},
])
def test_malformed_vocabularies(mapping):
    with pytest.raises(ValueError):
        load_class_map(mapping)


def test_duplicate_raw_json_keys_are_detected(tmp_path):
    path = tmp_path / "vocabulary.json"
    path.write_text('{"0":"WRONG","0":"A","1":"B"}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_class_map(path)


@pytest.mark.parametrize("mapping", [{"A": 0, "B": 0}, {"A": False}, {"A": "0"}, {"A": 0.3}])
def test_partitioned_gloss_mapping_is_strict(mapping):
    with pytest.raises(ValueError):
        partition_mapping(mapping)


def test_hidden_invalid_partition_label_and_lazy_generation_change(tmp_path):
    path = _make_h5(tmp_path / "dataset.h5")
    dataset = HDF5SequenceDataset(path, "train")
    with io.staged_outputs(path) as (stage,):
        _make_h5(stage)
    with pytest.raises(ValueError, match="generation"):
        dataset[0]
    with h5py.File(path, "r+") as h:
        h["train/labels"][-1] = 999
    with pytest.raises(ValueError, match="unknown class"):
        HDF5SequenceDataset(path, "train")


@pytest.mark.parametrize("case", ["swapped", "different", "extra", "missing", "unbound", "malformed",
                                  "fractional", "negative", "range", "report-order", "generation"])
def test_invalid_inputs_stop_before_comparison_audit_and_training(tmp_path, case, monkeypatch):
    inputs = _comparison_fixture(tmp_path)
    data, membership, metadata, vocabulary = inputs
    mapping = json.loads(vocabulary.read_text())
    if case == "swapped":
        mapping["0"], mapping["1"] = mapping["1"], mapping["0"]
    elif case == "different":
        mapping["0"] = "UNRELATED"
    elif case == "extra":
        mapping["5"] = "UNKNOWN"
    elif case == "missing":
        del mapping["4"]
    elif case.startswith("report") or case == "generation":
        report = json.loads(membership.read_text())
        if case == "report-order":
            report["class_order"] = list(reversed(mapping.values()))
        else:
            report["audit"] = {"dataset_sha256_before": "0" * 64}
        membership.write_text(json.dumps(report))
    else:
        with h5py.File(data, "r+") as h:
            if case == "unbound":
                del h.attrs["class_map"]
            elif case == "malformed":
                h.attrs["class_map"] = '{"0":"A","0":"B"}'
            elif case == "fractional":
                raw = h["labels"][:].astype(float)
                raw[-1] = 0.9
                del h["labels"]
                h["labels"] = raw
            else:
                h["labels"][-1] = -1 if case == "negative" else 99
    vocabulary.write_text(json.dumps(mapping))
    output = tmp_path / "report.json"
    monkeypatch.setattr(compare_architectures, "train_candidate", lambda *a, **k: pytest.fail("training"))
    monkeypatch.setattr(aligned_bilstm_training, "run_epoch", lambda *a, **k: pytest.fail("training"))
    with pytest.raises(ValueError):
        compare_architectures.compare_architectures(*inputs, tmp_path / "models", output)
    with pytest.raises(ValueError):
        audit_feature_alignment.run_audit(*inputs, tmp_path, output)
    with pytest.raises(ValueError):
        aligned_bilstm_training.run_aligned_bilstm(
            data, vocabulary, tmp_path / "output/model.pth", membership_report=membership,
            metadata_csv=metadata, experiment_dir=tmp_path / "run",
        )
    assert not output.exists() and not (tmp_path / "run").exists()
    if case not in ("report-order", "generation"):
        with pytest.raises(ValueError):
            load_grouped_windows(data, class_map=load_class_map(vocabulary))
        with pytest.raises(ValueError):
            diagnose_dataset_signs.check_inputs(tmp_path, load_class_map(vocabulary), set())


def child(paths, source):
    script = """
from pathlib import Path
import os, sys
sys.path.insert(0, sys.argv[1])
import artifact_io as io
paths = list(map(Path, sys.argv[2:]))
""" + source
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(io.__file__).parent), *map(str, paths)],
        text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 73, result.stderr


def test_interrupted_vocabulary_publication_rejected_then_recovered(tmp_path):
    inputs = _comparison_fixture(tmp_path)
    data, membership, metadata, vocab = inputs
    child([vocab, data], """
import json, shutil
rename = io.replace_with_retry
def stop(source, dest):
    rename(source, dest)
    if dest == paths[0]:
        os._exit(73)
io.replace_with_retry = stop
with io.staged_outputs(*paths) as (mapping, dataset):
    words = json.loads(paths[0].read_text())
    words["0"], words["1"] = words["1"], words["0"]
    mapping.write_text(json.dumps(words))
    shutil.copyfile(paths[1], dataset)
""")
    report = tmp_path / "comparison.json"
    for operation in (
        lambda: compare_architectures.compare_architectures(*inputs, tmp_path / "candidates", report),
        lambda: audit_feature_alignment.run_audit(*inputs, tmp_path, report),
        lambda: train_classifier.load_feature_artifact(data),
        lambda: compare_live_to_dataset.load_dataset(data),
        lambda: load_grouped_windows(data),
        lambda: load_class_map(vocab),
        lambda: freeze_existing_partitions(data, membership, metadata),
    ):
        with pytest.raises(FileExistsError, match="Unfinished publication"):
            operation()
    assert not report.exists() and not (tmp_path / "candidates").exists()
    io.recover_outputs(vocab, data)
    mapping = load_class_map(vocab)
    assert mapping[0] == "BYE"
    parts, _ = freeze_existing_partitions(data, membership, metadata, mapping)
    assert load_partition(data, parts["train"])[1].tolist() == list(range(5))


def test_read_guard_across_validation_and_use(tmp_path, monkeypatch):
    inputs = _comparison_fixture(tmp_path)
    actual = compare_architectures.load_partition
    calls = []

    class Verified(Exception):
        pass

    def after_check(path, partition):
        calls.append(partition.name)
        child(inputs, """
with io.read_artifacts(*paths):
    pass
for path in paths:
    try:
        with io.staged_outputs(path):
            raise AssertionError("writer entered")
    except BlockingIOError:
        pass
with io.staged_outputs(paths[0].with_name('independent')) as (stage,):
    stage.write_bytes(b'allowed')
os._exit(73)
""")
        return actual(path, partition)

    def at_training(*args, **kwargs):
        with pytest.raises(BlockingIOError):
            with io.staged_outputs(inputs[0]):
                pytest.fail("guard ended before training")
        raise Verified

    monkeypatch.setattr(compare_architectures, "load_partition", after_check)
    monkeypatch.setattr(compare_architectures, "train_candidate", at_training)
    with pytest.raises(Verified):
        compare_architectures.compare_architectures(*inputs, tmp_path / "models", tmp_path / "report")
    assert calls == ["train", "val"]
    assert (tmp_path / "independent").read_bytes() == b"allowed"


def test_corrupt_reservation_and_active_writer_block_reads(tmp_path):
    data, *rest = _comparison_fixture(tmp_path)
    with io.staged_outputs(data) as (stage,):
        stage.write_bytes(data.read_bytes())
        with pytest.raises(BlockingIOError):
            train_classifier.load_feature_artifact(data)
    io._marker(data).write_bytes(b"truncated")
    with pytest.raises(FileExistsError):
        train_classifier.load_feature_artifact(data)


@pytest.mark.parametrize("case", ["unbound", "reversed", "pending"])
def test_checkpoint_consumers_fail_before_inference_or_quantization(tmp_path, monkeypatch, case):
    original = {0: "A", 1: "B"}
    path = tmp_path / "model.pth"
    save_small_checkpoint(path, original)
    vocabulary = tmp_path / "classes.json"
    vocabulary.write_text(json.dumps(original))
    if case == "unbound":
        payload = torch.load(path, weights_only=True)
        del payload["class_map"]
        torch.save(payload, path)
    elif case == "reversed":
        vocabulary.write_text('["B","A"]')
    else:
        io._marker(path).write_text("bad record")
    with pytest.raises((ValueError, FileExistsError)):
        InferenceEngine(small_model(2), vocabulary, checkpoint_path=path)
    output = tmp_path / "out.pt"
    monkeypatch.setattr(sys, "argv", ["optimize", "--input-weights", str(path), "--class-map",
                                     str(vocabulary), "--output-model", str(output)])
    monkeypatch.setattr(optimize_model, "quantize_dynamic_model", lambda *a: pytest.fail("quantization"))
    with pytest.raises((ValueError, FileExistsError)):
        optimize_model.main()
    assert not output.exists()


def test_verified_legacy_model_rejects_permuted_map():
    root = Path(__file__).resolve().parents[2]
    mapping = load_class_map(root / "configs/class_map.json")
    mapping[0], mapping[1] = mapping[1], mapping[0]
    with pytest.raises(ValueError, match="Unverified"):
        InferenceEngine(SignSequenceClassifier(31), mapping, checkpoint_path=root / "weights/best_model.pth")


def test_restore_only_never_predicts(tmp_path):
    path = tmp_path / "bare.pt"
    torch.save(small_model(2).state_dict(), path)
    engine = InferenceEngine(small_model(2), ["A", "B"], checkpoint_path=path, restore_only=True)
    with pytest.raises(ValueError, match="restoration"):
        engine.predict(torch.zeros(1, 45, 138))


@pytest.mark.parametrize("suffix", [".backup", ".partial", ".gp2-txn", ".tmp"])
def test_recovery_and_unpublished_paths_cannot_serve_as_maps(tmp_path, suffix):
    path = tmp_path / ("vocabulary" + suffix)
    path.write_text('["A","B"]')
    with pytest.raises(ValueError, match="Unpublished"):
        load_class_map(path)


@pytest.mark.parametrize("layout", ["compact", "partitioned"])
@pytest.mark.parametrize("bad", [[0.9, 1.7], [True, 1], [0, 2], [-1, 0], [0, np.nan]])
def test_writers_preserve_prior_bytes_on_invalid_ids(tmp_path, layout, bad):
    from scripts.preprocess_dataset import write_dataset
    from asl_stereo.dataset.artifact_schema import PARTITIONS, write_dataset_h5

    data = tmp_path / "prior.h5"
    data.write_bytes(b"previous")
    features = np.zeros((2, 45, 138), np.float32)
    with pytest.raises(ValueError):
        if layout == "compact":
            write_dataset(data, features, bad, class_map={0: "A", 1: "B"}, source_video_count=2)
        else:
            write_dataset_h5(
                data, dict.fromkeys(PARTITIONS, features), dict.fromkeys(PARTITIONS, bad),
                class_mapping={"A": 0, "B": 1}, signer_ids=dict.fromkeys(PARTITIONS, ["s"]),
            )
    assert data.read_bytes() == b"previous"


def test_validated_expanded_export_rejects_wrong_generation(tmp_path, monkeypatch):
    from scripts.training_artifacts import evaluation_model
    from asl_stereo.artifact_validation import file_digest

    mapping = {0: "FIRST", 1: "SECOND"}
    checkpoint = tmp_path / "best_model.pth"
    save_small_checkpoint(checkpoint, mapping)
    vocabulary = tmp_path / "class_map.json"
    vocabulary.write_text(json.dumps(mapping))
    output = tmp_path / "optimized_model.pt"
    monkeypatch.setattr(sys, "argv", [
        "optimize", "--input-weights", str(checkpoint), "--class-map", str(vocabulary),
        "--output-model", str(output), "--warmup", "0", "--iterations", "1",
    ])
    monkeypatch.setattr(
        optimize_model, "benchmark_model",
        lambda *a, **k: optimize_model.BenchmarkStats(1.0, 5.0, 5.0, 5.0, 0.1),
    )
    assert optimize_model.main() == 0
    report = {"protocol": {"selected_checkpoint_sha256": file_digest(checkpoint)}}
    assert isinstance(evaluation_model(tmp_path, mapping, report), torch.jit.ScriptModule)
    engine = InferenceEngine(small_model(2), vocabulary, checkpoint_path=output)
    assert len(engine.predict(torch.zeros(1, 45, 138)).probabilities) == 2
    with pytest.raises(ValueError, match="class map"):
        InferenceEngine(small_model(2), ["SECOND", "FIRST"], checkpoint_path=output)
    save_small_checkpoint(checkpoint, mapping)
    with pytest.raises(ValueError, match="selected checkpoint"):
        evaluation_model(tmp_path, mapping, report)


@pytest.mark.parametrize("case", ["unbound", "swapped", "pending"])
def test_diagnostic_stops_before_evaluation(tmp_path, monkeypatch, case):
    data, membership, metadata, vocabulary = _comparison_fixture(tmp_path)
    mapping = load_class_map(vocabulary)
    report = json.loads(membership.read_text())
    report["class_order"] = list(mapping.values())
    (tmp_path / "evaluation_metrics.json").write_text(json.dumps(report))
    save_small_checkpoint(tmp_path / "best_model.pth", mapping)
    if case == "pending":
        io._marker(data).write_bytes(b"incomplete")
    elif case == "swapped":
        mapping[0], mapping[1] = mapping[1], mapping[0]
        vocabulary.write_text(json.dumps(mapping))
    else:
        with h5py.File(data, "r+") as h:
            del h.attrs["class_map"]
    monkeypatch.setattr(sys, "argv", ["diagnose", "--run-dir", str(tmp_path), "--signs", "BYE"])
    monkeypatch.setattr(diagnose_dataset_signs, "InferenceEngine", lambda *a, **k: pytest.fail("evaluation"))
    assert diagnose_dataset_signs.main() == 1


def test_frozen_partition_cannot_be_reused_after_replacement(tmp_path):
    data, membership, metadata, vocabulary = _comparison_fixture(tmp_path)
    parts, _ = freeze_existing_partitions(data, membership, metadata, load_class_map(vocabulary))
    with io.staged_outputs(data) as (stage,):
        stage.write_bytes(data.read_bytes())
        with h5py.File(stage, "r+") as h:
            h["labels"][0] = 1
    with pytest.raises(ValueError, match="generation"):
        load_partition(data, parts["test"])

def test_loaded_weights_retain_semantics_in_memory(tmp_path):
    from asl_stereo.models import load_model_weights

    path = tmp_path / "known.pth"
    original = {0: "A", 1: "B"}
    save_small_checkpoint(path, original)
    model = load_model_weights(small_model(2), path)
    assert InferenceEngine(model, original).class_map == original
    with pytest.raises(ValueError, match="incompatible"):
        InferenceEngine(model, ["B", "A"])


def test_unbound_int8_archive_rejected(tmp_path):
    root = Path(__file__).resolve().parents[2]
    extra = {"metadata.json": ""}
    model = torch.jit.load(str(root / "weights/optimized_model.pt"), _extra_files=extra)
    metadata = json.loads(extra["metadata.json"])
    mapping = metadata.pop("class_map")
    path = tmp_path / "unbound.pt"
    torch.jit.save(model, str(path), _extra_files={"metadata.json": json.dumps(metadata)})
    with pytest.raises(ValueError, match="class map is missing"):
        InferenceEngine(SignSequenceClassifier(31), mapping, checkpoint_path=path)


def test_unresolved_report_and_checkpoint_block_diagnostic(tmp_path, monkeypatch):
    inputs = _comparison_fixture(tmp_path)
    _, membership, _, vocabulary = inputs
    payload = json.loads(membership.read_text())
    payload["class_order"] = list(load_class_map(vocabulary).values())
    payload["protocol"] = {"selected_checkpoint_sha256": "0" * 64}
    (tmp_path / "evaluation_metrics.json").write_text(json.dumps(payload))
    save_small_checkpoint(tmp_path / "best_model.pth", load_class_map(vocabulary))
    monkeypatch.setattr(sys, "argv", ["diagnose", "--run-dir", str(tmp_path), "--signs", "BYE"])
    monkeypatch.setattr(diagnose_dataset_signs, "InferenceEngine", lambda *a, **k: pytest.fail("evaluation"))
    assert diagnose_dataset_signs.main() == 1
