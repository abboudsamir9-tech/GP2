"""Disposable dataset, split and experiment integrity probes."""

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

from asl_stereo.artifact_validation import check_report, file_digest
from asl_stereo.dataset import (
    ASLCitizenReader, HDF5SequenceDataset, load_grouped_windows, read_signer_metadata,
)
from asl_stereo.dataset.comparison_protocol import freeze_existing_partitions
from asl_stereo.dataset.grouped_windows import replay_sources
from asl_stereo.dataset.provenance import manifest, source_record, validate_manifest
from asl_stereo.models.checkpoint import load_class_map, save_class_map
from scripts import extract_dataset, preprocess_dataset, train_expanded_31_robust as robust
from scripts.train_classifier import build_evaluation_report
from scripts.training_artifacts import training_provenance
from tests.fixtures.synthetic_landmarks import make_normalized_motion
from tests.unit.test_model_comparison import _comparison_fixture
from tests.unit.test_training_pipeline import _make_h5

ROOT = Path(__file__).resolve().parents[2]


def test_bundled_sources_cover_reported_video_identities():
    df = read_signer_metadata(ROOT / "data/data.csv").set_index("video_id")
    cmap = load_class_map(ROOT / "configs/class_map.json")
    report = json.loads((ROOT / "reports/evaluation_metrics.json").read_text())
    assert df.index.is_unique and len(df) == 919
    assert sorted(df.gloss_label.unique()) == report["class_order"] == list(cmap.values())
    used, people = set(), set()
    for part, count in zip(("train", "val", "test"), (642, 131, 138), strict=True):
        recorded = report["split_summary"][part]
        videos = recorded["video_ids"]
        signers = set(df.loc[videos].signer_id)
        assert len(set(videos)) == count and not used.intersection(videos)
        assert signers == set(recorded["signer_ids"]) and people.isdisjoint(signers)
        people.update(signers)
        used.update(videos)
    assert len(df.index.difference(used)) == 8 and len(people) == 43


@pytest.mark.parametrize("row", [
    "P2,01-YES.mp4,YES", "P1,01-YES.mp4,YES", "P2,02-YES.mp4,NO",
    "P1,02-YES.mp4,", "unknown,02-YES.mp4,YES", ",02-YES.mp4,YES",
    "P 1,02-YES.mp4,YES", "P2,,YES", "p1,02-YES.mp4,YES", "P2,02,!!!",
])
def test_invalid_metadata_rejected_before_decode(tmp_path, row):
    csv = tmp_path / "sources.csv"
    csv.write_text("Participant ID,Video file,Gloss\nP1,01-YES.mp4,YES\n" + row)
    with pytest.raises(ValueError):
        ASLCitizenReader(csv, tmp_path)


def test_partition_reader_preserves_source_filename(tmp_path):
    csv = tmp_path / "sources.csv"
    csv.write_text("Participant ID,Video file,Gloss\nP1,001-THANK YOU.mp4,THANK YOU")
    path = tmp_path / "001-THANK YOU.mp4"
    with pytest.raises(FileNotFoundError):
        ASLCitizenReader(csv, tmp_path)
    path.touch()
    assert list(ASLCitizenReader(csv, tmp_path)) == [("001", "THANK YOU", "P1", path)]


@pytest.mark.parametrize("case", ["duplicate", "replace", "signer", "count", "rows", "extra", "fingerprint"])
def test_frozen_protocol_rejects_substitution_and_window_leakage(tmp_path, case):
    data, membership, metadata, vocabulary = _comparison_fixture(tmp_path)
    report = json.loads(membership.read_text())
    split = report["split_summary"]
    test = split["test"]
    if case == "duplicate":
        test["video_ids"].append(test["video_ids"][0])
    elif case == "replace":
        test["video_ids"][0] = "different"
    elif case == "signer":
        test["signer_ids"].extend(split["train"]["signer_ids"])
        test["video_ids"].extend(split["train"]["video_ids"])
    elif case == "count":
        test["window_count"] = 6
    elif case == "rows":
        test["window_indices"] = [0, 11, 12, 13, 14]
    elif case == "extra":
        split["other"] = test
    else:
        report["dataset_sha256"] = "0" * 64
    membership.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        freeze_existing_partitions(data, membership, metadata)
    if case != "fingerprint":
        cmap = load_class_map(vocabulary)
        report["class_order"] = list(cmap.values())
        with pytest.raises(ValueError):
            robust.frozen_split(load_grouped_windows(data), report, cmap)


@pytest.mark.parametrize("case", ["missing", "signer", "video", "digest", "label", "count", "config", "seed"])
def test_partition_manifest_cannot_cross_roles_or_drop_windows(tmp_path, case):
    path = _make_h5(tmp_path / "fixture.h5")
    cmap = dict(enumerate(["HELLO", "HELP", "THANK_YOU"]))
    with h5py.File(path, "r+") as artifact:
        doc = validate_manifest(artifact, cmap, required=True)
        first, last = doc["sources"][0], doc["sources"][-1]
        if case == "missing":
            del artifact["source_manifest"]
        else:
            if case == "seed":
                del doc["split_seed"]
            elif case == "config":
                doc["preprocessing"]["stride"] = 1
            elif case == "label":
                last["gloss"] = "HELLO"
            elif case == "count":
                last.update(count=0, rejection="fixture")
            else:
                key = "sha256" if case == "digest" else case
                last[key] = first[key]
            artifact["source_manifest"][0] = json.dumps(doc)
        with pytest.raises(ValueError):
            validate_manifest(artifact, cmap, required=True)


@pytest.mark.parametrize("role", ["val", "test"])
def test_heldout_data_cannot_be_augmented(tmp_path, role):
    path = _make_h5(tmp_path / "fixture.h5")
    with pytest.raises(ValueError, match="training-only"):
        HDF5SequenceDataset(path, role, augment=True)


@pytest.mark.parametrize("option", ["--window-size", "--stride"])
def test_invalid_extraction_dimensions_fail_before_decode(option):
    with pytest.raises(ValueError, match="window_size=45"):
        extract_dataset.main([option, "32"])


def test_compact_extraction_records_rejections_and_guards_replay(tmp_path, monkeypatch):
    csv = tmp_path / "metadata.csv"
    csv.write_text("signer_id,video_id,gloss\ns1,01,NO\ns2,02,YES\ns3,03,YES")
    for name in ("01-NO", "02-YES", "03-YES"):
        (tmp_path / f"{name}.mp4").write_text(name)

    def extract(path):
        if path.name.startswith("03"):
            raise ValueError("fixture rejection")
        return make_normalized_motion(53)

    monkeypatch.setattr(preprocess_dataset, "extract_landmark_trajectory", extract)
    path = tmp_path / "fixture.h5"
    _, _, cmap = preprocess_dataset.preprocess_dataset(
        tmp_path, path, tmp_path / "map.json", metadata_csv=csv)
    data = load_grouped_windows(path, metadata_csv=csv, require_manifest=True)
    with h5py.File(path, "r") as artifact:
        doc = validate_manifest(artifact, cmap, metadata=csv)
        assert [r["count"] for r in doc["sources"]] == [2, 2, 0]
        assert doc["sources"][-1]["rejection"] == "fixture rejection"
    paths = replay_sources(path, tmp_path, data, [2, 3], cmap, {"YES"})
    paths["02"].write_text("different")
    with pytest.raises(ValueError, match="fingerprint"):
        replay_sources(path, tmp_path, data, [2, 3], cmap, {"YES"})
    csv.write_text(csv.read_text() + "\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_grouped_windows(path, metadata_csv=csv)
    with pytest.raises(ValueError, match="class map"):
        load_grouped_windows(path, class_map={0: "YES", 1: "NO"})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.2, 1.4, 0.2])
def test_evaluation_rejects_bad_probability_before_voting(bad):
    with pytest.raises(ValueError, match="distribution"):
        build_evaluation_report([0, 0], [[bad, 0], [0, 1]], ["v", "v"], {0: "A", 1: "B"})


def test_robust_check_only_binds_complete_fixture_without_training(tmp_path, monkeypatch):
    cmap = load_class_map(ROOT / "configs/class_map.json")
    csv, path, vocab = (tmp_path / name for name in ("sources.csv", "fixture.h5", "class_map.json"))
    save_class_map(cmap, vocab)
    split, sources, labels = {}, [], []
    for part in robust.PARTS:
        start = len(labels)
        for label, gloss in cmap.items():
            vid = str(len(labels))
            source = tmp_path / f"{vid}-{gloss}.mp4"
            source.write_text(vid)
            sources.append(source_record(source, vid, part, gloss, "compact", 1))
            labels.append(label)
        split[part] = dict(video_ids=[r["video"] for r in sources[start:]], signer_ids=[part],
                           window_count=len(cmap), window_indices=list(range(start, len(labels))))
    csv.write_text("video_id,signer_id,gloss\n" + "".join(
        f"{r['video']},{r['signer']},{r['gloss']}\n" for r in sources))
    preprocess_dataset.write_dataset(
        path, np.ones((len(labels), 45, 138), np.float32), labels,
        class_map=cmap, source_video_count=len(labels), video_ids=[r["video"] for r in sources],
        signer_ids=[r["signer"] for r in sources], extraction=manifest(csv, sources))
    report = training_provenance(path, csv, vocab, 60, Path(robust.__file__))
    assert report["recipe"]["seed"] == 42 and report["environment"]["torch"]
    baseline = ROOT / "artifacts/baseline_31/optimized_model.pt"
    report.update(status="complete", split_summary=split, class_order=list(cmap.values()),
                  candidate_sha256=file_digest(baseline))
    previous = tmp_path / "fixture.json"
    previous.write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["robust", "--check-only", "--dataset", str(path),
                                      "--metadata", str(csv), "--baseline-report", str(previous)])
    robust.main()
    for field in ("dataset_sha256", "candidate_sha256", "metadata_sha256", "class_map_sha256"):
        previous.write_text(json.dumps({**report, field: "0" * 64}))
        with pytest.raises(ValueError):
            robust.main()
    with pytest.raises(ValueError):
        check_report({**report, "status": "training"}, cmap, dataset=path)
