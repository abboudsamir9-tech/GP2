"""Measure how a live webcam sign differs from the training videos of that sign.

The model recognizes a sign on dataset videos but calls it something else on
the webcam.  That means the webcam input looks different to the model.  This
script shows *where* it is different, in plain measurements.

It records a few live repetitions of one sign through the same camera, hand
tracker and sign segmenter as the application, and compares them with the
training windows of that sign (and of the sign it gets confused with).

    python scripts/compare_live_to_dataset.py --sign HELLO

Raise your hands, make the sign, lower your hands; repeat until it stops.
Only numbers are kept: no picture or video is saved.  The result is printed
and written to ``live_vs_dataset_<SIGN>.txt``.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import torch

from asl_stereo.artifact_io import reading, staged_outputs, validate_output_paths
from asl_stereo.artifact_validation import compact_labels, compact_map
from asl_stereo.contracts.frames import frame_is_fresh
from asl_stereo.models.feature_alignment import align_feature_window

try:
    from asl_stereo.preprocessing import (
        GestureSegmenter,
        GestureState,
        PreprocessingPipeline,
        clip_feature_windows,
    )
except ImportError as error:
    raise SystemExit(
        "This script only works inside the fixed project folder (from GP2ASL-fixed-v2.zip).\n"
        "It was started from the old project, which does not have the sign segmenter."
    ) from error

CAMERA_RESOLUTION = (640, 480)  # same as the application
CAMERA_FPS = 30.0
MAX_DIAGNOSTIC_REPEATS = 100
DATASET_CANDIDATES = (
    "artifacts/expanded_31_v2/dataset.h5",
    "artifacts/expanded_31/dataset.h5",
    "artifacts/expanded_24_v3/dataset.h5",
    "artifacts/expanded_24/dataset.h5",
    "data/processed/asl_dataset.h5",
)
MODEL_CANDIDATES = ("weights/optimized_model.pt", "weights/best_model.pth")
DIFFERENT_AT = 2.0  # standard deviations away from the training videos

# Joint numbers inside one hand (MediaPipe order).
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE, MIDDLE_TIP = 0, 4, 8, 9, 12

MEASUREMENTS = (
    ("hand height", "how far the wrist is above the shoulders"),
    ("hand to the side", "how far the wrist is out to the signing side"),
    ("depth offset", "depth the model sees for the hand; it comes from how the body leans"),
    ("hand size", "length of the palm"),
    ("hand openness", "finger length compared with the palm (flat hand = large)"),
    ("thumb-index gap", "distance between thumb tip and index tip"),
    ("movement per frame", "how far the wrist moves from one frame to the next"),
    ("total movement", "length of the whole wrist path"),
    ("sign length (frames)", "number of frames that contain the hand"),
    ("other hand visible", "share of frames where the second hand is seen"),
)


def measure_window(window: npt.ArrayLike) -> dict[str, float]:
    """Describe one aligned ``(45, 138)`` window in shoulder-width units."""
    joints = np.asarray(window, dtype=np.float64).reshape(-1, 46, 3)
    left, right = joints[:, 0:21], joints[:, 21:42]
    left_seen = np.any(left != 0.0, axis=(1, 2))
    right_seen = np.any(right != 0.0, axis=(1, 2))
    right_is_main = right_seen.sum() >= left_seen.sum()
    hand, seen, other_seen = (
        (right, right_seen, left_seen) if right_is_main else (left, left_seen, right_seen)
    )
    if not seen.any():
        return {name: float("nan") for name, _ in MEASUREMENTS}

    hand = hand[seen]
    wrist = hand[:, WRIST]
    palm = np.linalg.norm(hand[:, MIDDLE_KNUCKLE] - wrist, axis=1)
    fingers = (
        np.linalg.norm(hand[:, INDEX_TIP] - wrist, axis=1)
        + np.linalg.norm(hand[:, MIDDLE_TIP] - wrist, axis=1)
    ) / 2.0
    steps = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
    # Image x grows to the signer's left, image y grows downward.
    outward = -wrist[:, 0] if right_is_main else wrist[:, 0]
    return {
        "hand height": float(np.mean(-wrist[:, 1])),
        "hand to the side": float(np.mean(outward)),
        "depth offset": float(np.mean(-wrist[:, 2])),
        "hand size": float(np.mean(palm)),
        "hand openness": float(np.mean(fingers / np.maximum(palm, 1e-4))),
        "thumb-index gap": float(
            np.mean(np.linalg.norm(hand[:, THUMB_TIP] - hand[:, INDEX_TIP], axis=1))
        ),
        "movement per frame": float(np.mean(steps)) if len(steps) else 0.0,
        "total movement": float(np.sum(steps)),
        "sign length (frames)": float(seen.sum()),
        "other hand visible": float(np.mean(other_seen[seen])),
    }


def measure_windows(windows: npt.ArrayLike) -> dict[str, npt.NDArray[np.float64]]:
    """Measure every window after the same alignment the model applies."""
    values = np.ascontiguousarray(windows, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (45, 138):
        raise ValueError("windows must have shape (N, 45, 138)")
    aligned = align_feature_window(torch.from_numpy(values)).numpy()
    rows = [measure_window(window) for window in aligned]
    return {name: np.array([row[name] for row in rows]) for name, _ in MEASUREMENTS}


@dataclass(frozen=True, slots=True)
class Row:
    name: str
    live: float
    intended_mean: float
    intended_std: float
    other_mean: float
    other_std: float
    verdict: str


def _spread(mean: float, std: float) -> float:
    """Never divide by a spread that is (almost) zero."""
    return max(std, 0.05 * abs(mean), 1e-3)


def compare(
    live: dict[str, npt.NDArray[np.float64]],
    intended: dict[str, npt.NDArray[np.float64]],
    other: dict[str, npt.NDArray[np.float64]],
    *,
    other_name: str,
) -> list[Row]:
    rows = []
    for name, _ in MEASUREMENTS:
        value = float(np.nanmean(live[name]))
        mean, std = float(np.nanmean(intended[name])), float(np.nanstd(intended[name]))
        other_mean, other_std = float(np.nanmean(other[name])), float(np.nanstd(other[name]))
        distance = (value - mean) / _spread(mean, std)
        if abs(distance) < DIFFERENT_AT:
            verdict = "ok"
        else:
            size = f"{abs(distance):.1f}" if abs(distance) <= 10 else "over 10"
            verdict = f"DIFFERENT: {'higher' if distance > 0 else 'lower'} ({size} sd)"
            if abs(value - other_mean) / _spread(other_mean, other_std) < abs(distance):
                verdict += f", closer to {other_name}"
        rows.append(Row(name, value, mean, std, other_mean, other_std, verdict))
    return rows


def explain(rows: list[Row]) -> list[str]:
    """Turn the table into the most likely causes, in plain words."""
    different = {row.name for row in rows if row.verdict != "ok"}
    hints = []
    if different & {"hand height", "hand size", "hand openness", "hand to the side"}:
        hints.append(
            "Position or shape of the hand is different. Likely the picture shape "
            "(run scripts/check_video_shapes.py) or how far and how high the camera is."
        )
    if "movement per frame" in different and "total movement" not in different:
        hints.append(
            "Same movement but different speed per frame: the webcam frame rate "
            "is different from the training videos."
        )
    if "total movement" in different:
        hints.append("The movement itself is bigger or smaller than in the training videos.")
    if "sign length (frames)" in different:
        hints.append("The sign takes a different number of frames (signing speed or frame rate).")
    if "other hand visible" in different:
        hints.append("The second hand is in the picture. Keep it out of view for one-handed signs.")
    if "depth offset" in different:
        hints.append(
            "The depth value is different: how you sit or lean toward the camera, "
            "or the camera angle."
        )
    if "thumb-index gap" in different:
        hints.append("The fingers are held differently (handshape).")
    return hints or ["No measurement is clearly different. The cause is in the finer hand detail."]


@dataclass(frozen=True, slots=True)
class CapturedClip:
    landmarks: npt.NDArray[np.float32]
    fps: float
    frame_size: tuple[int, int]


def capture_clips(
    count: int,
    camera_index: int,
    *,
    camera_factory=None,
    extractor_factory=None,
    timeout_s: float = 180.0,
) -> list[CapturedClip]:
    """Record ``count`` signs through the application's own capture path."""
    if not 1 <= count <= MAX_DIAGNOSTIC_REPEATS:
        raise ValueError(f"repeats must be between 1 and {MAX_DIAGNOSTIC_REPEATS}")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout must be finite and positive")
    if camera_factory is None:
        from asl_stereo.capture import CameraWorker as camera_factory
    if extractor_factory is None:
        from asl_stereo.landmarks import PoseHandsExtractor as extractor_factory

    camera = camera_factory(
        camera_index, camera_id="front", resolution=CAMERA_RESOLUTION, target_fps=CAMERA_FPS
    )
    clips: list[CapturedClip] = []
    try:
        camera.start(timeout=5.0)
        deadline = time.monotonic() + timeout_s
        with extractor_factory() as extractor:
            segmenter = GestureSegmenter()
            stamps: list[int] = []
            shown = None
            while len(clips) < count and time.monotonic() < deadline:
                frame = camera.get_frame(timeout=0.05)
                if frame is None:
                    if not camera.is_running:
                        raise RuntimeError("the camera stopped delivering frames")
                    segmenter.expire_capture(time.monotonic_ns())
                    continue
                landmarks = extractor.process(
                    frame.frame_buffer,
                    timestamp_ns=frame.timestamp_ns,
                    frame_index=frame.frame_index,
                )
                # CameraWorker supplies host acquisition metadata. Synthetic
                # replay sources may instead use a relative capture clock.
                if ("read_started_ns" in frame.health_meta
                        and not frame_is_fresh(frame, time.monotonic_ns())):
                    segmenter.expire_capture(time.monotonic_ns())
                    continue
                if not segmenter.accept_capture(frame):
                    continue
                before = segmenter.state
                clip = segmenter.append(
                    landmarks.coordinates, hand_candidate=getattr(extractor, "last_hand_candidate", False),
                )
                after = segmenter.state
                if GestureState.RECORDING in (before, after):
                    stamps.append(frame.timestamp_ns)
                if clip is not None:
                    seconds = (stamps[len(clip) - 1] - stamps[0]) / 1e9
                    fps = (len(clip) - 1) / seconds if seconds > 0 else float("nan")
                    height, width = frame.frame_buffer.shape[:2]
                    clips.append(CapturedClip(clip, fps, (width, height)))
                    print(
                        f"  got sign {len(clips)} of {count}: {len(clip)} frames, {fps:.1f} FPS",
                        flush=True,
                    )
                if after is not GestureState.RECORDING:
                    stamps = []
                if after is not shown and len(clips) < count:
                    print(f"  [{after.value}]", flush=True)
                    shown = after
    finally:
        camera.stop()
    return clips


def find_dataset(path: Path | None) -> Path:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"dataset file does not exist: {path}")
        return path
    candidates = [PROJECT_ROOT / name for name in DATASET_CANDIDATES]
    candidates += sorted((PROJECT_ROOT / "artifacts").glob("*/dataset.h5"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "no dataset.h5 found; pass it with --dataset, for example "
        "--dataset artifacts/expanded_24_v3/dataset.h5"
    )


@reading("path")
def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    import h5py

    with h5py.File(path, "r") as h5_file:
        from asl_stereo.dataset.provenance import validate_manifest

        features = np.asarray(h5_file["features"])
        if (features.dtype != np.float32 or features.shape[1:] != (45, 138)
                or not len(features) or not np.isfinite(features).all()):
            raise ValueError("Expected finite float32 (N, 45, 138) feature windows")
        class_map = compact_map(h5_file)
        labels = compact_labels(h5_file, class_map)
        validate_manifest(h5_file, class_map)
    return features, labels, class_map


def class_id(class_map: dict[int, str], name: str) -> int:
    wanted = " ".join(name.upper().replace("_", " ").split())
    for index, sign in class_map.items():
        if sign.upper() == wanted:
            return index
    raise ValueError(f"unknown sign {name!r}; choose one of: {', '.join(class_map.values())}")


def load_engine(class_map: dict[int, str]):
    """Load the model the application would load, or ``None`` if there is none."""
    from asl_stereo.models import InferenceEngine, SignSequenceClassifier

    torch.set_num_threads(1)
    for name in MODEL_CANDIDATES:
        artifact = PROJECT_ROOT / name
        if not artifact.is_file():
            continue
        try:
            engine = InferenceEngine(
                SignSequenceClassifier(num_classes=len(class_map)),
                class_map,
                checkpoint_path=artifact,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            print(f"  could not load {name}: {error}", flush=True)
            continue
        return engine, name
    return None, None


def top_three(engine, windows: np.ndarray) -> str:
    tensor = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    if getattr(engine, "feature_alignment_enabled", False):
        tensor = align_feature_window(tensor)
    scores = np.mean(
        [engine.predict(window.unsqueeze(0)).probabilities for window in tensor], axis=0
    )
    best = np.argsort(scores)[::-1][:3]
    return ", ".join(f"{engine.class_map[int(index)]} {scores[index]:.0%}" for index in best)


def format_report(
    sign: str,
    other: str,
    rows: list[Row],
    *,
    dataset: str,
    model: str | None,
    clip_lines: list[str],
    window_counts: tuple[int, int],
) -> str:
    lines = [
        f"Live {sign} compared with the training videos",
        f"dataset: {dataset}",
        f"model:   {model or 'no model file found (measurements only)'}",
        f"training windows: {window_counts[0]} of {sign}, {window_counts[1]} of {other}",
        "",
        "Each live sign:",
        *clip_lines,
        "",
        "All values are in shoulder widths, except the last two rows.",
        "",
        f"{'Measurement':<22}{'Your ' + sign:>12}{'Dataset ' + sign:>22}{'Dataset ' + other:>22}  Verdict",
    ]
    for row in rows:
        lines.append(
            f"{row.name:<22}{row.live:>12.3f}"
            f"{f'{row.intended_mean:.3f} +/- {row.intended_std:.3f}':>22}"
            f"{f'{row.other_mean:.3f} +/- {row.other_std:.3f}':>22}  {row.verdict}"
        )
    lines += ["", "What this points to:"]
    lines += [f"- {hint}" for hint in explain(rows)]
    lines += ["", "What each row means:"]
    lines += [f"- {name}: {meaning}" for name, meaning in MEASUREMENTS]
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, camera_factory=None, extractor_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sign", required=True, help="the sign you will make, e.g. HELLO")
    parser.add_argument("--other", default="LOOK FOR", help="the sign it gets confused with")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= MAX_DIAGNOSTIC_REPEATS:
        parser.error(f"--repeats must be between 1 and {MAX_DIAGNOSTIC_REPEATS}")

    dataset_path = find_dataset(args.dataset)
    features, labels, class_map = load_dataset(dataset_path)
    sign_id, other_id = class_id(class_map, args.sign), class_id(class_map, args.other)
    sign, other = class_map[sign_id], class_map[other_id]
    report_path = args.report or PROJECT_ROOT / f"live_vs_dataset_{sign.replace(' ', '_')}.txt"
    validate_output_paths(report_path, inputs=(dataset_path, *(PROJECT_ROOT / p for p in MODEL_CANDIDATES)))
    for name, index in ((sign, sign_id), (other, other_id)):
        if not (labels == index).any():
            raise ValueError(f"the dataset has no windows of {name}")
    intended = measure_windows(features[labels == sign_id])
    confused = measure_windows(features[labels == other_id])
    engine, model_name = load_engine(class_map)

    print(f"Make the sign {sign} {args.repeats} times. Lower your hands after each one.", flush=True)
    clips = capture_clips(
        args.repeats, args.camera,
        camera_factory=camera_factory, extractor_factory=extractor_factory,
    )
    if not clips:
        print("No sign was captured. Is the upper body in the picture?", flush=True)
        return 1

    pipeline = PreprocessingPipeline()
    live_windows, clip_lines = [], []
    for number, clip in enumerate(clips, start=1):
        windows = clip_feature_windows(clip.landmarks, pipeline=pipeline)
        width, height = clip.frame_size
        line = (
            f"  {number}. {len(clip.landmarks)} frames at {clip.fps:.1f} FPS, "
            f"picture {width}x{height}"
        )
        if len(windows) == 0:
            clip_lines.append(line + " -> unusable (tracking lost)")
            continue
        live_windows.append(windows)
        if engine is not None:
            line += " -> model says: " + top_three(engine, windows)
        clip_lines.append(line)
    if not live_windows:
        print("\n".join(clip_lines))
        print("Every captured sign lost hand tracking; nothing to compare.", flush=True)
        return 1

    rows = compare(
        measure_windows(np.concatenate(live_windows)), intended, confused, other_name=other
    )
    report = format_report(
        sign, other, rows,
        dataset=str(dataset_path), model=model_name, clip_lines=clip_lines,
        window_counts=(int((labels == sign_id).sum()), int((labels == other_id).sum())),
    )
    print("\n" + report, flush=True)
    with staged_outputs(report_path) as (stage,):
        stage.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
