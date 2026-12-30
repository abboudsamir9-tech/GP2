"""Frozen signer membership and selective loading for a one-shot comparison.

Validate provenance and label integrity globally. Test features remain unopened
until the caller explicitly requests the final test partition.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from asl_stereo.artifact_io import reading
from asl_stereo.artifact_validation import (
    check_report, compact_labels, compact_map, file_digest, label_ids, read_json,
)

from .provenance import validate_manifest
from .artifact_schema import check_dataset_format
from .grouped_windows import _normalize_gloss, normalize_video_id, read_signer_metadata


def _strings(values) -> np.ndarray:
    return np.asarray([v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values])


@dataclass(frozen=True)
class FrozenPartition:
    name: str
    indices: tuple[int, ...]
    video_ids: tuple[str, ...]
    signer_ids: tuple[str, ...]
    generation: tuple[int, int, int, int]


def _version(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def verify_membership(recorded, videos, signers):
    """Validate every recorded identity and row before selecting any samples."""
    names = ("train", "val", "test")
    if not isinstance(recorded, dict) or set(recorded) != set(names):
        raise ValueError("Incomplete split summary")
    covered = set()
    indices = {}
    for name in names:
        part = recorded[name]
        for field in ("video_ids", "signer_ids"):
            values = part.get(field) if isinstance(part, dict) else None
            if (not isinstance(values, list) or not values
                    or not all(isinstance(v, str) and v and v.strip() == v for v in values)
                    or len({v.casefold() for v in values}) != len(values)):
                raise ValueError(f"Invalid or duplicate {field} in {name}")
        ix = np.flatnonzero(np.isin(signers, part["signer_ids"]))
        if set(videos[ix]) != set(part["video_ids"]) or set(signers[ix]) != set(part["signer_ids"]):
            raise ValueError(f"{name} provenance differs from the recorded split; refusing to resplit")
        count = part.get("window_count", len(ix))
        rows = part.get("window_indices", ix.tolist())
        if (type(count) is not int or count != len(ix) or not isinstance(rows, list)
                or not all(type(i) is int for i in rows) or rows != ix.tolist()):
            raise ValueError(f"Window membership mismatch in {name}")
        identities = {(key, v.casefold()) for key in ("video_ids", "signer_ids") for v in part[key]}
        if covered & identities:
            raise ValueError("Video or signer leakage in recorded split")
        covered.update(identities)
        indices[name] = ix
    if sorted(np.concatenate(list(indices.values())).tolist()) != list(range(len(videos))):
        raise ValueError("Recorded partitions must cover every window exactly once")
    return indices


@reading("dataset_path", "membership_report", "metadata_csv")
def freeze_existing_partitions(
    dataset_path: Path, membership_report: Path, metadata_csv: Path, class_map=None,
) -> tuple[dict[str, FrozenPartition], str]:
    """Use exact recorded train/val/test IDs, never regenerate a split."""
    report = read_json(membership_report)
    if "metadata_sha256" in report and file_digest(metadata_csv) != report["metadata_sha256"]:
        raise ValueError("Metadata fingerprint mismatch")
    recorded = report.get("split_summary")
    generation = _version(dataset_path)
    metadata = read_signer_metadata(metadata_csv)
    signer_map = dict(zip(metadata.video_id, metadata.signer_id, strict=True))
    with h5py.File(dataset_path, "r") as artifact:
        check_dataset_format(artifact, "compact")
        mapping = compact_map(artifact, class_map)
        check_report(report, mapping, dataset=dataset_path)
        validate_manifest(artifact, mapping, metadata=metadata_csv)
        labels = compact_labels(artifact, mapping)
        videos = np.asarray([normalize_video_id(v) for v in _strings(artifact["video_ids"][:])])
        stored_signers = _strings(artifact["signer_ids"][:])
        if stored_signers.shape != (len(videos),) or (np.any(stored_signers == "") and np.any(stored_signers != "")):
            raise ValueError("Invalid embedded signer coverage")
        if artifact["features"].dtype != np.float32 or artifact["features"].shape != (len(videos), 45, 138):
            raise ValueError("expected (N, 45, 138) features")
    glosses = dict(zip(metadata.video_id, metadata.gloss_label, strict=True))
    targets = {}
    for video, label in zip(videos, labels, strict=True):
        if targets.setdefault(video, label) != label:
            raise ValueError("Inconsistent window labels for the same source")
        if glosses.get(video) and _normalize_gloss(glosses[video]) != _normalize_gloss(mapping[int(label)]):
            raise ValueError(f"metadata gloss mismatch for video {video}")
    if any(video not in signer_map for video in videos):
        raise ValueError("metadata does not cover every dataset video")
    signers = np.asarray([signer_map[video] for video in videos])
    if np.any((stored_signers != "") & (stored_signers != signers)):
        raise ValueError("HDF5/CSV signer disagreement")
    partitions = {}
    for name, indices in verify_membership(recorded, videos, signers).items():
        partitions[name] = FrozenPartition(
            name, tuple(indices.tolist()), tuple(sorted(set(videos[indices]))),
            tuple(sorted(set(signers[indices]))), generation,
        )
    manifest = {name: {"video_ids": part.video_ids, "signer_ids": part.signer_ids,
                       "indices": part.indices} for name, part in partitions.items()}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return partitions, digest


@reading("dataset_path")
def load_partition(dataset_path: Path, partition: FrozenPartition):
    """Read only the selected rows; augmentation belongs to the train loader."""
    if _version(dataset_path) != partition.generation:
        raise ValueError("Dataset generation changed after membership validation")
    indices = np.asarray(partition.indices, dtype=np.int64)
    with h5py.File(dataset_path, "r") as artifact:
        features = np.asarray(artifact["features"][indices], dtype=np.float32)
        labels = label_ids(artifact["labels"][indices], compact_map(artifact), count=len(indices))
        videos = _strings(artifact["video_ids"][indices])
    if not len(labels) or features.shape != (len(labels), 45, 138) or not np.isfinite(features).all():
        raise ValueError("partition must contain finite float32 (N, 45, 138) features")
    return features, labels, videos


__all__ = ["FrozenPartition", "freeze_existing_partitions", "load_partition"]
