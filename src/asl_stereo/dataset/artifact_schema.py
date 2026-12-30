"""Compressed HDF5 artifact schema for signer-independent windows."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from asl_stereo.artifact_validation import label_ids, partition_mapping
from asl_stereo.contracts import FEATURE_COUNT
from asl_stereo.artifact_io import staged_outputs

from .provenance import encode_manifest, validate_manifest

PARTITIONS = ("train", "val", "test")

# The project has two dataset layouts, each with its own producer and trainer.
DATASET_FORMATS = {
    "compact": "scripts/preprocess_dataset.py, used by train_classifier.py and train_expanded_*.py",
    "partitioned": "scripts/extract_dataset.py, used by train.py",
}


def check_dataset_format(artifact: h5py.File, expected: str) -> None:
    """Raise a clear error when an HDF5 file is the other dataset layout.

    Compact files keep ``features`` and ``labels`` at the top level.
    Partitioned files keep them inside ``train``, ``val`` and ``test`` groups.
    """
    if expected not in DATASET_FORMATS:
        raise ValueError(f"unknown dataset format {expected!r}")
    is_compact = "features" in artifact and "labels" in artifact
    is_partitioned = any(partition in artifact for partition in PARTITIONS)
    found = "compact" if is_compact else "partitioned" if is_partitioned else None
    if is_compact and is_partitioned:
        raise ValueError("Ambiguous dataset layout")
    if found is not None and found != expected:
        raise ValueError(
            f"{artifact.filename} is a {found} dataset ({DATASET_FORMATS[found]}), "
            f"but a {expected} dataset is needed ({DATASET_FORMATS[expected]})"
        )


def validate_written_dataset(
    path: Path, *, layout: str, arrays: Mapping[str, np.ndarray], attributes: Mapping[str, Any],
) -> None:
    """Reopen and read back every generated array before replacing a dataset.

    Validate bounded slices to avoid a second full feature array in memory.
    """
    with h5py.File(path, "r") as artifact:
        check_dataset_format(artifact, layout)
        if set(artifact) != {name.split("/")[0] for name in arrays}:
            raise ValueError("Generated dataset groups do not match the requested layout")
        actual_arrays = set()
        artifact.visititems(
            lambda name, value: actual_arrays.add(name) if isinstance(value, h5py.Dataset) else None
        )
        if actual_arrays != set(arrays):
            raise ValueError("Generated dataset arrays do not match the requested layout")
        if dict(artifact.attrs) != dict(attributes):
            raise ValueError("Generated dataset metadata does not match the requested metadata")
        for name, expected in arrays.items():
            dataset = artifact.get(name)
            if not isinstance(dataset, h5py.Dataset) or dataset.shape != expected.shape:
                raise ValueError(f"Generated dataset has a missing or invalid array: {name}")
            if expected.dtype.kind in "OUS":
                if h5py.check_string_dtype(dataset.dtype) is None:
                    raise ValueError(f"Generated dataset has invalid string data: {name}")
                reader = dataset.asstr()
            else:
                if dataset.dtype != expected.dtype:
                    raise ValueError(f"Generated dataset has invalid dtype: {name}")
                reader = dataset
            for start in range(0, len(expected), 64):
                end = start + 64
                if not np.array_equal(reader[start:end], expected[start:end]):
                    raise ValueError(f"Generated dataset read-back differs: {name}")


def write_dataset_h5(
    output_path: str | Path,
    partition_features: Mapping[str, npt.ArrayLike],
    partition_labels: Mapping[str, npt.ArrayLike],
    *,
    class_mapping: Mapping[str, int],
    signer_ids: Mapping[str, Sequence[Any]],
    window_size: int = 45,
    feature_dim: int = FEATURE_COUNT,
    provenance: dict | None = None,
) -> Path:
    if window_size != 45:
        raise ValueError("partitioned datasets require window_size=45")
    if feature_dim != FEATURE_COUNT:
        raise ValueError("feature_dim must be 138")
    class_mapping = partition_mapping(class_mapping)
    output = Path(output_path)

    validated: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]] = {}
    for partition in PARTITIONS:
        if partition not in partition_features or partition not in partition_labels:
            raise ValueError(f"missing data for partition {partition!r}")
        features = np.asarray(partition_features[partition])
        labels = label_ids(partition_labels[partition], class_mapping)
        if features.shape[1:] != (window_size, feature_dim) or features.ndim != 3:
            raise ValueError(
                f"{partition} features must have shape (samples, {window_size}, {feature_dim})"
            )
        if not len(features):
            raise ValueError(f"{partition} contains no feature windows")
        if features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError(f"{partition} features must be finite float32 values")
        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise ValueError(f"{partition} labels must align with feature samples")
        validated[partition] = (features, labels)

    missing_signers = set(PARTITIONS) - set(signer_ids)
    if missing_signers:
        raise ValueError(f"missing signer metadata for partitions: {sorted(missing_signers)}")
    attributes = {
        "schema_version": 1,
        "window_size": window_size,
        "feature_dim": feature_dim,
        "class_mapping": json.dumps(
            dict(sorted(class_mapping.items(), key=lambda item: item[1])),
            sort_keys=True,
        ),
        "signer_ids": json.dumps(
            {partition: [str(value) for value in signer_ids[partition]] for partition in PARTITIONS},
            sort_keys=True,
        ),
    }
    arrays = {}
    if provenance is not None:
        attributes.update(schema_version=2, stride=8)
        arrays["source_manifest"] = encode_manifest(provenance)
    with staged_outputs(output) as (staged,):
        with h5py.File(staged, "w") as artifact:
            if provenance is not None:
                artifact.create_dataset("source_manifest", data=arrays["source_manifest"],
                                        dtype=h5py.string_dtype("utf-8"))
            for name, value in attributes.items():
                artifact.attrs[name] = value
            for partition, (features, labels) in validated.items():
                group = artifact.create_group(partition)
                group.create_dataset(
                    "features",
                    data=features,
                    dtype=np.float32,
                    compression="gzip",
                    compression_opts=4,
                    shuffle=True,
                )
                group.create_dataset(
                    "labels",
                    data=labels,
                    dtype=np.int64,
                    compression="gzip",
                    compression_opts=4,
                    shuffle=True,
                )
                arrays[f"{partition}/features"] = features
                arrays[f"{partition}/labels"] = labels
            validate_manifest(artifact, {i: gloss for gloss, i in class_mapping.items()})
        validate_written_dataset(staged, layout="partitioned", arrays=arrays, attributes=attributes)
    return output


__all__ = ["DATASET_FORMATS", "PARTITIONS", "check_dataset_format", "write_dataset_h5"]
