"""A dataset is only replaced after every staged output has been validated."""

import hashlib
import json
import os
import csv
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from asl_stereo import artifact_io
from asl_stereo.dataset.artifact_schema import PARTITIONS, write_dataset_h5
from asl_stereo.dataset.batch_extractor import BatchFeatureExtractor
from asl_stereo.models.checkpoint import load_class_map
from scripts import extract_dataset, preprocess_dataset


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_clean(directory):
    assert not list(directory.rglob("*.tmp"))
    assert not list(directory.rglob("*.backup"))


def write_layout(path, layout, value=0):
    features = np.full((2, 45, 138), value, dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    if layout == "partitioned":
        return write_dataset_h5(
            path, dict.fromkeys(PARTITIONS, features), dict.fromkeys(PARTITIONS, labels),
            class_mapping={"A": 0, "B": 1}, signer_ids=dict.fromkeys(PARTITIONS, ["s"]),
        )
    return preprocess_dataset.write_dataset(
        path, features, labels, class_map={0: "A", 1: "B"}, source_video_count=2,
        video_ids=["a", "b"], signer_ids=["s", "s"],
    )


@pytest.mark.parametrize("layout", ["compact", "partitioned"])
def test_dataset_creation_and_successful_replacement(tmp_path, layout):
    path = tmp_path / "dataset.h5"
    assert write_layout(path, layout) == path
    before = digest(path)
    write_layout(path, layout, value=2)
    assert digest(path) != before
    with h5py.File(path, "r") as artifact:
        name = "features" if layout == "compact" else "train/features"
        assert np.all(artifact[name][:] == 2)
        assert artifact.attrs["feature_dim"] == 138
        assert artifact.attrs["window_size"] == 45
    assert_clean(tmp_path)


@pytest.mark.parametrize("layout", ["compact", "partitioned"])
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("existing", [True, False])
def test_dataset_partial_write_preserves_existing_or_absent_output(
    tmp_path, monkeypatch, layout, failure, existing,
):
    path = tmp_path / "dataset.h5"
    if existing:
        write_layout(path, layout)
    before = digest(path) if existing else None
    original = h5py.Group.create_dataset

    def broken(group, name, *args, **kwargs):
        if name == "labels":
            raise failure("injected interruption after features")
        return original(group, name, *args, **kwargs)

    monkeypatch.setattr(h5py.Group, "create_dataset", broken)
    with pytest.raises(failure, match="injected interruption"):
        write_layout(path, layout, value=3)
    if existing:
        assert digest(path) == before
    else:
        assert not path.exists()
    assert_clean(tmp_path)


def test_partitioned_missing_signers_cannot_truncate_dataset(tmp_path):
    path = write_layout(tmp_path / "dataset.h5", "partitioned")
    before = digest(path)
    features = np.zeros((2, 45, 138), dtype=np.float32)
    labels = np.array([0, 1])
    with pytest.raises(ValueError, match="missing signer metadata"):
        write_dataset_h5(
            path, dict.fromkeys(PARTITIONS, features), dict.fromkeys(PARTITIONS, labels),
            class_mapping={"A": 0, "B": 1}, signer_ids={},
        )
    assert digest(path) == before
    assert_clean(tmp_path)


@pytest.mark.parametrize("layout", ["compact", "partitioned"])
def test_empty_generated_dataset_preserves_previous_data(tmp_path, layout):
    path = write_layout(tmp_path / "dataset.h5", layout)
    before = digest(path)
    features = np.empty((0, 45, 138), dtype=np.float32)
    labels = np.empty(0, dtype=np.int64)
    with pytest.raises(ValueError, match="no feature windows"):
        if layout == "compact":
            preprocess_dataset.write_dataset(
                path, features, labels, class_map={0: "A"}, source_video_count=0,
            )
        else:
            write_dataset_h5(
                path, dict.fromkeys(PARTITIONS, features), dict.fromkeys(PARTITIONS, labels),
                class_mapping={"A": 0}, signer_ids=dict.fromkeys(PARTITIONS, []),
            )
    assert digest(path) == before
    assert_clean(tmp_path)


def test_locked_dataset_destination_preserves_existing_dataset(tmp_path, monkeypatch):
    path = write_layout(tmp_path / "dataset.h5", "compact")
    before = digest(path)
    original = os.replace

    def locked(src, dest):
        if dest == path:
            raise PermissionError(13, "sharing violation", None, 32)
        return original(src, dest)

    monkeypatch.setattr(artifact_io.os, "replace", locked)
    monkeypatch.setattr(artifact_io.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError, match="sharing violation"):
        write_layout(path, "compact", value=3)
    assert digest(path) == before
    assert_clean(tmp_path)


def test_hard_exit_during_dataset_write_keeps_previous_dataset(tmp_path):
    path = write_layout(tmp_path / "dataset.h5", "compact")
    before = digest(path)
    code = """
import os, sys, h5py, numpy as np
from scripts.preprocess_dataset import write_dataset
original = h5py.Group.create_dataset
def interrupted(group, name, *args, **kwargs):
    if name == 'labels':
        os._exit(73)
    return original(group, name, *args, **kwargs)
h5py.Group.create_dataset = interrupted
write_dataset(sys.argv[1], np.ones((2, 45, 138), np.float32),
              np.array([0, 1]), class_map={0: 'A', 1: 'B'}, source_video_count=2)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=30,
    )
    assert result.returncode == 73, result.stderr
    assert digest(path) == before
    # A forcibly terminated process cannot run finally. Its disposable
    # unpublished sibling is recognizable and can be safely removed.
    leftovers = list(tmp_path.glob(".dataset.h5.*.tmp"))
    assert len(leftovers) == 1
    leftovers[0].unlink()


@pytest.mark.parametrize("layout", ["compact", "partitioned"])
def test_generated_dataset_read_back_detects_wrong_content(tmp_path, monkeypatch, layout):
    path = write_layout(tmp_path / "dataset.h5", layout)
    before = digest(path)
    original = h5py.Group.create_dataset

    def invalid(group, name, *args, **kwargs):
        if name == "features":
            kwargs["data"] = np.zeros_like(kwargs["data"])
        return original(group, name, *args, **kwargs)

    monkeypatch.setattr(h5py.Group, "create_dataset", invalid)
    with pytest.raises(ValueError, match="read-back differs"):
        write_layout(path, layout, value=3)
    assert digest(path) == before
    assert_clean(tmp_path)


@pytest.fixture
def dataset_pair(tmp_path, monkeypatch):
    path = write_layout(tmp_path / "dataset.h5", "compact")
    vocabulary = tmp_path / "class_map.json"
    vocabulary.write_text(json.dumps({"0": "A", "1": "B"}), encoding="utf-8")
    records = [
        preprocess_dataset.VideoRecord("a", "C", tmp_path / "a-C.mp4"),
        preprocess_dataset.VideoRecord("b", "D", tmp_path / "b-D.mp4"),
    ]
    monkeypatch.setattr(preprocess_dataset, "discover_videos", lambda _: records)
    monkeypatch.setattr(preprocess_dataset, "load_signer_metadata", lambda _: {})
    monkeypatch.setattr(preprocess_dataset, "extract_landmark_trajectory", lambda _: np.ones((45, 46, 3), np.float32))
    monkeypatch.setattr(
        preprocess_dataset, "prepare_feature_windows",
        lambda *args, **kwargs: (np.ones((1, 45, 138), np.float32), 0),
    )
    return path, vocabulary


def test_preprocess_publishes_matching_dataset_and_map(dataset_pair, tmp_path):
    path, vocabulary = dataset_pair
    preprocess_dataset.preprocess_dataset(tmp_path, path, vocabulary)
    assert load_class_map(vocabulary) == {0: "C", 1: "D"}
    with h5py.File(path, "r") as artifact:
        assert load_class_map(json.loads(artifact.attrs["class_map"])) == load_class_map(vocabulary)
        assert np.all(artifact["features"][:] == 1)
    assert_clean(tmp_path)


def test_preprocess_map_write_failure_preserves_both_outputs(dataset_pair, tmp_path, monkeypatch):
    path, vocabulary = dataset_pair
    before = {p: digest(p) for p in dataset_pair}

    def broken(_class_map, destination):
        destination.write_text("{", encoding="utf-8")
        raise OSError("map write failed")

    monkeypatch.setattr(preprocess_dataset, "save_class_map", broken)
    with pytest.raises(OSError, match="map write failed"):
        preprocess_dataset.preprocess_dataset(tmp_path, path, vocabulary)
    assert {p: digest(p) for p in dataset_pair} == before
    assert_clean(tmp_path)


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_preprocess_failure_between_publications_rolls_back(dataset_pair, tmp_path, monkeypatch, failure):
    path, vocabulary = dataset_pair
    before = {p: digest(p) for p in dataset_pair}
    original = artifact_io.replace_with_retry

    def fail_second(source, destination):
        if destination == path and source.suffix == ".tmp":
            assert digest(vocabulary) != before[vocabulary]
            assert digest(path) == before[path]
            raise failure("injected second replacement failure")
        return original(source, destination)

    monkeypatch.setattr(artifact_io, "replace_with_retry", fail_second)
    with pytest.raises(failure, match="second replacement"):
        preprocess_dataset.preprocess_dataset(tmp_path, path, vocabulary)
    assert {p: digest(p) for p in dataset_pair} == before
    assert_clean(tmp_path)


def test_rollback_failure_retains_recovery_copy(dataset_pair, tmp_path, monkeypatch):
    path, vocabulary = dataset_pair
    before = digest(vocabulary)
    original = artifact_io.replace_with_retry

    def fail(source, destination):
        if destination == path:
            raise OSError("second replacement failed")
        if destination == vocabulary and source.suffix == ".backup":
            raise PermissionError("rollback target locked")
        return original(source, destination)

    monkeypatch.setattr(artifact_io, "replace_with_retry", fail)
    with pytest.raises(RuntimeError, match="rollback was incomplete.*Recovery copies"):
        preprocess_dataset.preprocess_dataset(tmp_path, path, vocabulary)
    recovery = list(tmp_path.glob(".class_map.json.*.backup"))
    assert len(recovery) == 1 and digest(recovery[0]) == before
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(FileExistsError, match="inspect recovery copies"):
        preprocess_dataset.preprocess_dataset(tmp_path, path, vocabulary)


def test_hard_exit_between_pair_publication_preserves_recovery_bytes(dataset_pair, tmp_path):
    path, vocabulary = dataset_pair
    before = {p: digest(p) for p in dataset_pair}
    code = """
import json, os, shutil, sys, h5py
from pathlib import Path
from asl_stereo import artifact_io
dataset, vocabulary = map(Path, sys.argv[1:])
original = artifact_io.replace_with_retry
def interrupted(source, destination):
    if destination == dataset:
        os._exit(74)
    original(source, destination)
artifact_io.replace_with_retry = interrupted
with artifact_io.staged_outputs(vocabulary, dataset) as (staged_map, staged_dataset):
    labels = {"0": "C", "1": "D"}
    staged_map.write_text(json.dumps(labels), encoding="utf-8")
    shutil.copyfile(dataset, staged_dataset)
    with h5py.File(staged_dataset, "r+") as artifact:
        artifact.attrs["class_map"] = json.dumps(labels)
        artifact["features"][:] = 7
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path), str(vocabulary)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=30,
    )
    assert result.returncode == 74, result.stderr
    assert digest(path) == before[path]
    recoveries = {}
    for destination in dataset_pair:
        copies = list(tmp_path.glob(f".{destination.name}.*.backup"))
        assert len(copies) == 1 and digest(copies[0]) == before[destination]
        recoveries[destination] = copies[0]
    with pytest.raises(FileExistsError, match="inspect recovery copies"):
        preprocess_dataset.preprocess_dataset(tmp_path, path, vocabulary)
    # Recover both original files from the known disposable sibling copies.
    for destination, backup in recoveries.items():
        os.replace(backup, destination)
    for staged in tmp_path.glob("*.tmp"):
        staged.unlink()
    assert {p: digest(p) for p in dataset_pair} == before
    assert_clean(tmp_path)


def test_preprocess_rejects_same_output_path_before_extraction(dataset_pair, tmp_path, monkeypatch):
    path, _ = dataset_pair
    before = digest(path)
    monkeypatch.setattr(
        preprocess_dataset, "extract_landmark_trajectory", lambda _: pytest.fail("must preflight"),
    )
    with pytest.raises(ValueError, match="distinct"):
        preprocess_dataset.preprocess_dataset(tmp_path, path, path)
    assert digest(path) == before
    assert_clean(tmp_path)


def test_partitioned_extraction_with_no_valid_windows_preserves_dataset(tmp_path, monkeypatch):
    path = write_layout(tmp_path / "dataset.h5", "partitioned")
    before = digest(path)
    metadata = pd.DataFrame({"gloss_label": ["A"]})
    reader = SimpleNamespace(
        metadata_df=metadata,
        iter_metadata=lambda _: iter([("video", "A", "signer", tmp_path / "video.mp4")]),
    )
    monkeypatch.setattr(extract_dataset, "ASLCitizenReader", lambda *args: reader)
    monkeypatch.setattr(extract_dataset, "partition_by_signer", lambda *a, **k: {"train": metadata})
    extractor = SimpleNamespace(
        extract_video=lambda *args: SimpleNamespace(accepted=False, discarded_reason="lost tracking"),
    )
    monkeypatch.setattr(extract_dataset, "BatchFeatureExtractor", lambda *a, **k: nullcontext(extractor))
    with pytest.raises(RuntimeError, match="No valid feature windows"):
        extract_dataset.main(["--output-h5", str(path)])
    assert digest(path) == before
    assert_clean(tmp_path)


def test_landmark_audit_csv_write_failure_preserves_previous_export(tmp_path, monkeypatch):
    extractor = BatchFeatureExtractor(tmp_path)
    coordinates = np.zeros((2, 46, 3), dtype=np.float32)
    path = extractor.export_audit_csv("video", coordinates)
    before = digest(path)
    original_writer = csv.writer

    def broken_writer(*args, **kwargs):
        writer = original_writer(*args, **kwargs)
        calls = []

        def write_row(row):
            calls.append(None)
            if len(calls) == 2:
                raise OSError("audit write failed")
            writer.writerow(row)

        return SimpleNamespace(writerow=write_row)

    monkeypatch.setattr(csv, "writer", broken_writer)
    with pytest.raises(OSError, match="audit write failed"):
        extractor.export_audit_csv("video", coordinates + 1)
    assert digest(path) == before
    assert_clean(tmp_path)
