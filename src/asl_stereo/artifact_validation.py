"""Strict, format-independent class IDs and vocabulary bindings."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .artifact_io import read_artifacts


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key in artifact metadata")
    return obj


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_keys)


def read_json(path):
    with read_artifacts(path):
        return parse_json(Path(path).read_text(encoding="utf-8-sig"))


def class_indices(source):
    """Normalize integer and canonical decimal JSON keys without coercing glosses."""
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
        source = dict(enumerate(source))
    if not isinstance(source, Mapping) or not source:
        raise ValueError("Expected a non-empty embedded class map")
    result = {}
    for key, gloss in source.items():
        if isinstance(key, str) and key.isascii() and key.isdecimal() and str(int(key)) == key:
            key = int(key)
        if type(key) is not int or key in result or not 0 <= key < len(source):
            raise ValueError("class map indices must be unique contiguous integers starting at zero")
        if not isinstance(gloss, str) or not gloss or gloss != gloss.strip():
            raise ValueError("class labels must be non-empty, trimmed strings")
        result[key] = gloss
    if len(set(result.values())) != len(result):
        raise ValueError("class labels must be unique")
    return dict(sorted(result.items()))


def partition_mapping(source):
    if not isinstance(source, Mapping) or any(type(i) is not int for i in source.values()):
        raise ValueError("Expected gloss to integer class mapping")
    reverse = {i: name for name, i in source.items()}
    if len(reverse) != len(source):
        raise ValueError("Duplicate class index")
    class_indices(reverse)
    return dict(source)


def label_ids(values, classes=None, *, count=None):
    """Check the source representation before narrowing to signed int64."""
    if isinstance(values, (list, tuple)) and any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values
    ):
        raise ValueError("labels must be integers, excluding booleans")
    if np.ma.isMaskedArray(values):
        raise ValueError("Masked labels are invalid")
    raw = np.asarray(values)
    if raw.ndim != 1 or (count is not None and len(raw) != count):
        raise ValueError("labels must be one-dimensional and align with features")
    if raw.dtype.kind not in "iu":
        raise ValueError("labels must use a non-boolean integer dtype")
    limit = len(classes) if classes is not None else 2**63
    if raw.size and (int(raw.min()) < 0 or int(raw.max()) >= limit):
        raise ValueError("labels contain an unknown class index")
    return raw.astype(np.int64, copy=False)


def compact_map(artifact, expected=None):
    if "class_mapping" in artifact.attrs:
        raise ValueError("Unexpected partitioned class metadata in compact dataset")
    if "class_map" not in artifact.attrs:
        raise ValueError("Unverified dataset vocabulary: missing embedded class_map. Regenerate from labelled sources.")
    raw = artifact.attrs["class_map"]
    if not isinstance(raw, (str, bytes)):
        raise ValueError("Embedded class_map must be JSON text")
    mapping = class_indices(parse_json(raw))
    if expected is not None and mapping != class_indices(expected):
        raise ValueError("Dataset class map mismatch: labels that are not in the same vocabulary order")
    return mapping


def compact_labels(artifact, expected=None):
    mapping = compact_map(artifact, expected)
    return label_ids(artifact["labels"][...], mapping, count=len(artifact["features"]))


def file_digest(path):
    with read_artifacts(path), Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_report(report, mapping, *, dataset=None, checkpoint=None):
    if not isinstance(report, dict):
        raise ValueError("Expected an evaluation report object")
    if report.get("status", "complete") != "complete":
        raise ValueError("Evaluation report is incomplete")
    if "class_order" in report and class_indices(report["class_order"]) != mapping:
        raise ValueError("Evaluation report class order mismatch")
    if not isinstance(report.get("audit", {}), dict) or not isinstance(report.get("protocol", {}), dict):
        raise ValueError("Invalid evaluation report metadata")
    for path, digest in (
        (dataset, report.get("dataset_sha256")),
        (dataset, report.get("audit", {}).get("dataset_sha256_before")),
        (dataset, report.get("audit", {}).get("dataset_sha256_after")),
        (checkpoint, report.get("protocol", {}).get("selected_checkpoint_sha256")),
    ):
        if path is not None and digest is not None and file_digest(path) != digest:
            raise ValueError(f"Evaluation report generation mismatch for {path}")


# B05: only the two known 31-sign FP32 artifacts may use the legacy hash binding.
VERIFIED_FP32 = "be4b3c2258a4edb5179d0c0a1628dfb141dc51c9310495cadcaf24fd9d3681f9"
VERIFIED_ROBUST_FP32 = "a19e9a7adf2fd9f8251e9d8f608e477f30221af2f2eab04b61f69f90a3724003"
VERIFIED_MAP = "2c2822c0e7d9fbe2647a28ade8f28246b9965e7445ff614bed44844bdc4a4cdd"


def check_checkpoint_map(checkpoint, path, mapping):
    if "class_map" in checkpoint:
        if class_indices(checkpoint["class_map"]) != mapping:
            raise ValueError("class map does not match the checkpoint vocabulary order")
        return
    canonical = json.dumps({str(i): word for i, word in mapping.items()}, sort_keys=True)
    if (hashlib.sha256(canonical.encode()).hexdigest() != VERIFIED_MAP
            or file_digest(path) not in (VERIFIED_FP32, VERIFIED_ROBUST_FP32)):
        raise ValueError("Unverified FP32 vocabulary: missing embedded class map or verified provenance")

