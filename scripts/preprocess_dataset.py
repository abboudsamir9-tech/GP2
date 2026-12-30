"""Build a compact ASL feature dataset from filename-labelled videos.

Raw video frames are decoded and processed in memory only.  The generated HDF5
artifact contains normalized landmark features, never image or video data.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np
import numpy.typing as npt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from asl_stereo.artifact_validation import file_digest, label_ids
from asl_stereo.contracts import FEATURE_COUNT, JOINT_COUNT
from asl_stereo.dataset import load_signer_metadata
from asl_stereo.dataset.grouped_windows import read_signer_metadata, _normalize_gloss
from asl_stereo.dataset.provenance import encode_manifest, manifest, source_record, validate_manifest
from asl_stereo.dataset.artifact_schema import validate_written_dataset
from asl_stereo.artifact_io import staged_outputs, validate_output_paths
from asl_stereo.landmarks import PoseHandsExtractor
from asl_stereo.models.checkpoint import load_class_map, save_class_map
from asl_stereo.preprocessing import PreprocessingPipeline
from asl_stereo.preprocessing.windows import (
    POSE_JOINT_SLICE,
    STRIDE,
    WINDOW_SIZE,
    prepare_feature_windows,
    recover_tracked_segment_windows,
)


@dataclass(frozen=True, slots=True)
class VideoRecord:
    video_id: str
    gloss: str
    path: Path


def parse_video_filename(video_path: str | Path) -> VideoRecord:
    """Parse ``{video_id}-{GLOSS_LABEL}.mp4`` at the first hyphen."""
    path = Path(video_path)
    video_id, separator, gloss = path.stem.partition("-")
    video_id = video_id.strip()
    gloss = gloss.strip()
    if path.suffix.lower() != ".mp4" or not separator or not video_id or not gloss:
        raise ValueError(
            f"invalid video filename {path.name!r}; expected "
            "{video_id}-{GLOSS_LABEL}.mp4"
        )
    return VideoRecord(video_id=video_id, gloss=gloss, path=path)


def discover_videos(videos_dir: str | Path) -> list[VideoRecord]:
    root = Path(videos_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"video directory does not exist: {root}")
    paths = sorted(
        (path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"),
        key=lambda path: path.name.casefold(),
    )
    if not paths:
        raise FileNotFoundError(f"no .mp4 videos found in {root}")
    return [parse_video_filename(path) for path in paths]


def extract_landmark_trajectory(video_path: str | Path) -> npt.NDArray[np.float32]:
    """Decode and trim idle edges into the strict (T, 46, 3) contract."""
    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"could not open video: {path}")

    frames: list[npt.NDArray[np.float32]] = []
    active_frames: list[bool] = []
    frame_index = 0
    try:
        with PoseHandsExtractor() as extractor:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = extractor.process(frame, frame_index=frame_index)
                coordinates = np.asarray(result.coordinates, dtype=np.float32)
                if coordinates.shape != (JOINT_COUNT, 3):
                    raise RuntimeError(
                        f"extractor returned {coordinates.shape}; expected ({JOINT_COUNT}, 3)"
                    )
                frames.append(coordinates.copy())
                active_frames.append(
                    bool(result.hand_present.any())
                    and bool(np.isfinite(coordinates[POSE_JOINT_SLICE]).all())
                )
                frame_index += 1
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"video contains no decodable frames: {path}")
    if not any(active_frames):
        raise ValueError(f"video has no active frames with a hand and upper-body anchors: {path}")
    active_indices = np.flatnonzero(active_frames)
    return np.ascontiguousarray(
        np.stack(frames[active_indices[0] : active_indices[-1] + 1]),
        dtype=np.float32,
    )


def write_dataset(
    output_path: str | Path,
    features: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    class_map: dict[int, str],
    source_video_count: int,
    video_ids: npt.ArrayLike | None = None,
    signer_ids: npt.ArrayLike | None = None,
    extraction: dict | None = None,
) -> Path:
    feature_array = np.asarray(features, dtype=np.float32)
    normalized_map = load_class_map(class_map)
    label_array = label_ids(labels, normalized_map)
    if feature_array.ndim != 3 or feature_array.shape[1:] != (
        WINDOW_SIZE,
        FEATURE_COUNT,
    ):
        raise ValueError(f"features must have shape (N, {WINDOW_SIZE}, {FEATURE_COUNT})")
    if label_array.shape != (feature_array.shape[0],):
        raise ValueError("labels must have shape (N,) matching features")
    if not len(feature_array):
        raise ValueError("dataset contains no feature windows")
    if not np.isfinite(feature_array).all():
        raise ValueError("features must contain only finite values")
    provenance = {}
    for name, values in (("video_ids", video_ids), ("signer_ids", signer_ids)):
        if values is not None:
            identifiers = np.asarray(values, dtype=str)
            if identifiers.shape != label_array.shape:
                raise ValueError(f"{name} must contain one identifier per window")
            if name == "video_ids" and np.any(identifiers == ""):
                raise ValueError("video IDs cannot be empty")
            provenance[name] = identifiers.astype(object)
    if signer_ids is not None and video_ids is None:
        raise ValueError("signer_ids require video_ids")

    output = Path(output_path)
    attributes = {
        "window_size": WINDOW_SIZE,
        "feature_dim": FEATURE_COUNT,
        "stride": STRIDE,
        "source_video_count": int(source_video_count),
        "class_map": json.dumps({str(index): gloss for index, gloss in normalized_map.items()}, sort_keys=True),
    }
    if extraction is not None:
        attributes["schema_version"] = 2
        provenance["source_manifest"] = encode_manifest(extraction)
    arrays = {"features": feature_array, "labels": label_array, **provenance}
    with staged_outputs(output) as (staged,):
        with h5py.File(staged, "w") as h5_file:
            h5_file.create_dataset(
                "features",
                data=feature_array,
                dtype=np.float32,
                compression="gzip",
                shuffle=True,
            )
            h5_file.create_dataset(
                "labels",
                data=label_array,
                dtype=np.int64,
                compression="gzip",
            )
            for name, identifiers in provenance.items():
                h5_file.create_dataset(name, data=identifiers, dtype=h5py.string_dtype("utf-8"))
            for name, value in attributes.items():
                h5_file.attrs[name] = value
            validate_manifest(h5_file, normalized_map)
        validate_written_dataset(staged, layout="compact", arrays=arrays, attributes=attributes)
    return output


def preprocess_dataset(
    videos_dir: str | Path,
    output_h5: str | Path,
    class_map_out: str | Path,
    *,
    metadata_csv: str | Path | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], dict[int, str]]:
    records = discover_videos(videos_dir)
    glosses = sorted({record.gloss for record in records})
    class_map = {index: gloss for index, gloss in enumerate(glosses)}
    gloss_to_id = {gloss: index for index, gloss in class_map.items()}
    default_metadata = PROJECT_ROOT / "data" / "data.csv"
    if metadata_csv is None and default_metadata.is_file():
        metadata_csv = default_metadata
    validate_output_paths(
        output_h5, class_map_out,
        inputs=[record.path for record in records] + ([metadata_csv] if metadata_csv is not None else []),
    )
    metadata_hash = file_digest(metadata_csv) if metadata_csv else None
    signer_map = load_signer_metadata(metadata_csv)
    if len({r.video_id.casefold() for r in records}) != len(records):
        raise ValueError("Duplicate video identity in source directory")
    sources = []
    if signer_map:
        metadata = read_signer_metadata(metadata_csv).set_index("video_id")
        for record in records:
            if record.video_id not in signer_map:
                raise ValueError(f"Missing metadata for {record.video_id}")
            gloss = metadata.loc[record.video_id, "gloss_label"]
            if gloss and _normalize_gloss(gloss) != _normalize_gloss(record.gloss):
                raise ValueError(f"Metadata gloss mismatch for {record.video_id}")

    feature_batches: list[npt.NDArray[np.float32]] = []
    label_batches: list[npt.NDArray[np.int64]] = []
    video_batches: list[np.ndarray] = []
    signer_batches: list[np.ndarray] = []
    skipped: list[str] = []
    pipeline = PreprocessingPipeline()

    for position, record in enumerate(records, start=1):
        print(f"[{position:>3}/{len(records)}] {record.path.name}", flush=True)
        if signer_map:
            sources.append(source_record(record.path, record.video_id, signer_map[record.video_id],
                                         record.gloss, "compact", 0, "no_finite_windows"))
        try:
            trajectory = extract_landmark_trajectory(record.path)
            windows, rejected = prepare_feature_windows(
                trajectory, pipeline=pipeline
            )
            if rejected:
                print(
                    f"  warning: rejected {rejected} window(s) with unresolved landmark gaps",
                    file=sys.stderr,
                )
            if windows.shape[0] == 0:
                windows = recover_tracked_segment_windows(
                    trajectory, pipeline=pipeline
                )
                if windows.shape[0]:
                    print(
                        "  recovered longest fully tracked active segment",
                        flush=True,
                    )
            if windows.shape[0] == 0:
                skipped.append(record.path.name)
                print("  warning: no finite windows produced", file=sys.stderr)
                continue
            if signer_map:
                sources[-1].update(count=len(windows), rejection=None)
            feature_batches.append(windows)
            label_batches.append(
                np.full(windows.shape[0], gloss_to_id[record.gloss], dtype=np.int64)
            )
            video_batches.append(np.full(windows.shape[0], record.video_id, dtype=object))
            signer_batches.append(np.full(windows.shape[0], signer_map.get(record.video_id, ""), dtype=object))
        except (OSError, RuntimeError, ValueError) as error:
            if signer_map:
                sources[-1].update(rejection=str(error) or type(error).__name__)
            skipped.append(record.path.name)
            print(f"  warning: skipped ({error})", file=sys.stderr)

    if not feature_batches:
        raise RuntimeError("no valid feature windows were extracted")

    features = np.ascontiguousarray(np.concatenate(feature_batches), dtype=np.float32)
    labels = np.ascontiguousarray(np.concatenate(label_batches), dtype=np.int64)
    extraction = manifest(metadata_csv, sources) if signer_map else None
    if extraction and extraction["metadata_sha256"] != metadata_hash:
        raise ValueError("Metadata changed during extraction")
    # The HDF5 file is the dataset's primary output, so publish it last.
    with staged_outputs(class_map_out, output_h5) as (staged_map, staged_dataset):
        write_dataset(
            staged_dataset,
            features,
            labels,
            class_map=class_map,
            source_video_count=len(records) - len(skipped),
            video_ids=np.concatenate(video_batches),
            signer_ids=np.concatenate(signer_batches),
            extraction=extraction,
        )
        save_class_map(class_map, staged_map)
        with h5py.File(staged_dataset, "r") as artifact:
            if load_class_map(json.loads(artifact.attrs["class_map"])) != load_class_map(staged_map):
                raise ValueError("Generated dataset and class map disagree")
    print_dataset_summary(features, labels, class_map, skipped=skipped)
    return features, labels, class_map


def print_dataset_summary(
    features: npt.NDArray[np.float32],
    labels: npt.NDArray[np.int64],
    class_map: dict[int, str],
    *,
    skipped: list[str],
) -> None:
    counts = Counter(int(label) for label in labels)
    print("\nDataset summary")
    print("+----------+------------------------------+----------+")
    print("| Class ID | Gloss                        | Samples  |")
    print("+----------+------------------------------+----------+")
    for class_id, gloss in class_map.items():
        print(f"| {class_id:>8} | {gloss[:28]:<28} | {counts[class_id]:>8} |")
    print("+----------+------------------------------+----------+")
    print(f"features: {features.shape} {features.dtype}")
    print(f"labels:   {labels.shape} {labels.dtype}")
    print(f"skipped videos: {len(skipped)}")
    for video_name in skipped:
        print(f"  skipped: {video_name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract strict 46-joint ASL windows from filename-labelled videos."
    )
    parser.add_argument(
        "--videos-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "videos"
    )
    parser.add_argument(
        "--output-h5",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "asl_dataset.h5",
    )
    parser.add_argument(
        "--class-map-out",
        type=Path,
        default=None,
        help="Default: class_map.json next to --output-h5, so the deployed "
        "configs/class_map.json is never replaced by accident.",
    )
    parser.add_argument("--metadata-csv", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    class_map_out = args.class_map_out or args.output_h5.with_name("class_map.json")
    preprocess_dataset(args.videos_dir, args.output_h5, class_map_out,
                       metadata_csv=args.metadata_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
