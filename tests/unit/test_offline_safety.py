"""Offline tools must not mix dataset layouts or replace the deployed files."""

from __future__ import annotations

import sys

import h5py
import numpy as np
import pytest

from asl_stereo.dataset import HDF5SequenceDataset, check_dataset_format, write_dataset_h5
from scripts import (
    diagnose_dataset_signs,
    diagnose_live_sign,
    extract_dataset,
    optimize_model,
    preprocess_dataset,
    train,
    train_classifier,
)

FEATURES = np.zeros((2, 45, 138), dtype=np.float32)
LABELS = np.array([0, 1], dtype=np.int64)


def _compact(path):
    return preprocess_dataset.write_dataset(
        path, FEATURES, LABELS, class_map={0: "HELLO", 1: "YES"}, source_video_count=2,
        video_ids=["a", "b"],
    )


def _partitioned(path):
    parts = ("train", "val", "test")
    return write_dataset_h5(
        path, dict.fromkeys(parts, FEATURES), dict.fromkeys(parts, LABELS),
        class_mapping={"HELLO": 0, "YES": 1}, signer_ids=dict.fromkeys(parts, ["s1"]),
    )


def test_each_layout_is_accepted_by_its_own_reader(tmp_path) -> None:
    features, labels = train_classifier.load_feature_artifact(_compact(tmp_path / "c.h5"))
    assert features.shape == (2, 45, 138) and labels.tolist() == [0, 1]
    with HDF5SequenceDataset(_partitioned(tmp_path / "p.h5"), "train") as dataset:
        assert len(dataset) == 2


def test_wrong_layout_gives_a_clear_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="is a compact dataset.*partitioned dataset is needed"):
        HDF5SequenceDataset(_compact(tmp_path / "c.h5"), "train")
    with pytest.raises(ValueError, match="is a partitioned dataset.*compact dataset is needed"):
        train_classifier.load_feature_artifact(_partitioned(tmp_path / "p.h5"))


def test_unknown_layout_name_is_rejected(tmp_path) -> None:
    with h5py.File(_compact(tmp_path / "c.h5"), "r") as artifact:
        check_dataset_format(artifact, "compact")
        with pytest.raises(ValueError, match="unknown dataset format"):
            check_dataset_format(artifact, "other")


def test_the_two_layouts_have_different_default_paths() -> None:
    compact = preprocess_dataset.build_parser().parse_args([]).output_h5
    partitioned = extract_dataset.build_parser().parse_args([]).output_h5
    assert compact != partitioned
    weights = ["--output-weights", "w.pth", "--class-map-out", "c.json"]
    assert train.build_parser().parse_args(weights).dataset_h5 == partitioned


def test_experiment_outputs_never_default_to_the_deployed_files(capsys) -> None:
    assert preprocess_dataset.build_parser().parse_args([]).class_map_out is None
    for parser in (train.build_parser(), optimize_model.build_parser(), train_classifier.build_parser()):
        with pytest.raises(SystemExit):
            parser.parse_args([])
    assert "required" in capsys.readouterr().err


def test_preprocess_writes_the_class_map_next_to_the_dataset(monkeypatch, tmp_path) -> None:
    calls = []
    monkeypatch.setattr(
        preprocess_dataset, "preprocess_dataset", lambda *args, **kwargs: calls.append(args)
    )
    output = tmp_path / "run" / "dataset.h5"
    monkeypatch.setattr(sys, "argv", ["preprocess_dataset.py", "--output-h5", str(output)])

    assert preprocess_dataset.main() == 0
    assert calls[0][2] == tmp_path / "run" / "class_map.json"


def test_live_diagnostic_help_does_not_open_the_camera(monkeypatch, capsys) -> None:
    def no_camera(*_args, **_kwargs):
        raise AssertionError("camera must not be opened")

    monkeypatch.setattr(diagnose_live_sign.cv2, "VideoCapture", no_camera)
    monkeypatch.setattr(sys, "argv", ["diagnose_live_sign.py", "--help"])

    with pytest.raises(SystemExit) as stop:
        diagnose_live_sign.main()
    assert stop.value.code == 0
    assert "--checkpoint" in capsys.readouterr().out


def test_live_diagnostic_reports_an_unusable_model(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="missing"):
        diagnose_live_sign.load_engine(
            tmp_path / "none.pt", diagnose_live_sign.ROOT / "configs" / "class_map.json"
        )


def test_dataset_diagnostic_lists_missing_experiment_files(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(
        sys, "argv", ["diagnose_dataset_signs.py", "--run-dir", str(tmp_path)]
    )

    assert diagnose_dataset_signs.main() == 1
    assert "dataset.h5" in capsys.readouterr().err


def test_dataset_diagnostic_checks_dataset_and_class_map_together(tmp_path) -> None:
    _compact(tmp_path / "dataset.h5")
    with pytest.raises(ValueError, match="Signs not in"):
        diagnose_dataset_signs.check_inputs(tmp_path, {0: "HELLO", 1: "YES"}, {"PAY"})
    with pytest.raises(ValueError, match="labels that are not in"):
        diagnose_dataset_signs.check_inputs(tmp_path, {0: "HELLO"}, {"HELLO"})
    diagnose_dataset_signs.check_inputs(tmp_path, {0: "HELLO", 1: "YES"}, {"HELLO"})
