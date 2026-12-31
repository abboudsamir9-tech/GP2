"""Turn one landmark clip into model-ready 45-frame windows.

This is the single place where a clip becomes model input.  Dataset
preparation (``scripts/preprocess_dataset.py``) and the live application both
call it, so the model sees the same kind of input in training and in use.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from asl_stereo.contracts import FEATURE_COUNT, JOINT_COUNT

from .interpolation import interpolate_short_nan_gaps
from .pipeline import PreprocessingPipeline, canonicalize_hand_presence

WINDOW_SIZE = 45
STRIDE = 8
LEFT_HAND_JOINT_SLICE = slice(0, 21)
RIGHT_HAND_JOINT_SLICE = slice(21, 42)
POSE_JOINT_SLICE = slice(42, 46)
LEFT_HAND_FEATURE_SLICE = slice(0, 63)
RIGHT_HAND_FEATURE_SLICE = slice(63, 126)
POSE_FEATURE_SLICE = slice(126, 138)


def _observed_hand_frames(
    trajectory: npt.NDArray[np.float32], hand_slice: slice
) -> npt.NDArray[np.bool_]:
    hand = trajectory[:, hand_slice, :]
    return np.isfinite(hand).all(axis=(1, 2)) & np.any(hand != 0.0, axis=(1, 2))


def active_frame_mask(trajectory: npt.NDArray[np.float32]) -> npt.NDArray[np.bool_]:
    """Mark frames with at least one tracked hand and a complete upper body."""
    return (
        _observed_hand_frames(trajectory, LEFT_HAND_JOINT_SLICE)
        | _observed_hand_frames(trajectory, RIGHT_HAND_JOINT_SLICE)
    ) & np.isfinite(trajectory[:, POSE_JOINT_SLICE]).all(axis=(1, 2))


def _hand_counts(values: np.ndarray) -> dict[str, int]:
    return {
        "left": int(_observed_hand_frames(values, LEFT_HAND_JOINT_SLICE).sum()),
        "right": int(_observed_hand_frames(values, RIGHT_HAND_JOINT_SLICE).sum()),
    }


def trim_active_span(
    trajectory: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Drop idle frames before the first and after the last active frame."""
    active = active_frame_mask(trajectory)
    if not active.any():
        return np.empty((0, JOINT_COUNT, 3), dtype=np.float32)
    indices = np.flatnonzero(active)
    return np.ascontiguousarray(trajectory[indices[0] : indices[-1] + 1])


def slice_feature_windows(
    features: npt.ArrayLike,
    *,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> npt.NDArray[np.float32]:
    """Create rolling windows, repeat-padding clips shorter than one window."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT:
        raise ValueError(f"features must have shape (T, {FEATURE_COUNT})")
    if values.shape[0] == 0:
        raise ValueError("features must contain at least one frame")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")

    if values.shape[0] < window_size:
        padding = np.repeat(values[-1:], window_size - values.shape[0], axis=0)
        padded = np.concatenate((values, padding), axis=0)
        return np.ascontiguousarray(padded[None, ...], dtype=np.float32)

    starts = range(0, values.shape[0] - window_size + 1, stride)
    return np.ascontiguousarray(
        np.stack([values[start : start + window_size] for start in starts]),
        dtype=np.float32,
    )


def prepare_feature_windows(
    trajectory: npt.ArrayLike,
    *,
    pipeline: PreprocessingPipeline | None = None,
    diagnostics: dict | None = None,
) -> tuple[npt.NDArray[np.float32], int]:
    """Trim idle edges; interpolate short gaps; keep neutral hands exactly zero."""
    values = np.asarray(trajectory, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (JOINT_COUNT, 3):
        raise ValueError(f"trajectory must have shape (T, {JOINT_COUNT}, 3)")
    if values.shape[0] == 0:
        raise ValueError("trajectory must contain at least one frame")

    original = values
    values = trim_active_span(values)
    if diagnostics is not None:
        start = int(active_frame_mask(original).argmax()) if len(values) else 0
        diagnostics.update(
            input_frames=len(original), input_observed=_hand_counts(original),
            trimmed_span=[start, start + len(values)], hand_presence="not_reached",
        )
    if len(values) == 0:
        return np.empty((0, WINDOW_SIZE, FEATURE_COUNT), dtype=np.float32), 0

    processor = pipeline or PreprocessingPipeline()
    canonical, neutral = canonicalize_hand_presence(values)
    if diagnostics is not None:
        before, after = _hand_counts(values), _hand_counts(canonical)
        diagnostics["hand_presence"] = {
            "frames": len(values), "before": before, "after": after,
            "zeroed": [side for side in before if before[side] and not after[side]],
        }
    # Interpolate on the full active take first, so a short gap straddling a
    # window edge does not become a false boundary gap in that window.
    interpolated = interpolate_short_nan_gaps(
        canonical, max_gap=processor.config.max_interpolation_gap
    )
    raw_windows = slice_feature_windows(
        interpolated.reshape(interpolated.shape[0], FEATURE_COUNT)
    ).reshape(-1, WINDOW_SIZE, JOINT_COUNT, 3)
    if len(neutral) < WINDOW_SIZE:
        neutral_windows = np.concatenate(
            (neutral, np.repeat(neutral[-1:], WINDOW_SIZE - len(neutral), axis=0))
        )[None, ...]
    else:
        neutral_windows = np.stack(
            [neutral[start : start + WINDOW_SIZE]
             for start in range(0, len(neutral) - WINDOW_SIZE + 1, STRIDE)]
        )

    accepted: list[npt.NDArray[np.float32]] = []
    rejected = 0
    for raw_window, neutral_window in zip(raw_windows, neutral_windows, strict=True):
        candidate = processor.process_sequence(raw_window)
        for hand_index, feature_slice in enumerate(
            (LEFT_HAND_FEATURE_SLICE, RIGHT_HAND_FEATURE_SLICE)
        ):
            candidate[neutral_window[:, hand_index], feature_slice] = np.float32(0.0)

        # Unresolved >=5-frame active-hand or upper-body gaps remain NaN.
        if not np.isfinite(candidate).all():
            rejected += 1
            continue
        accepted.append(np.ascontiguousarray(candidate, dtype=np.float32))

    if not accepted:
        return np.empty((0, WINDOW_SIZE, FEATURE_COUNT), dtype=np.float32), rejected
    return np.ascontiguousarray(np.stack(accepted), dtype=np.float32), rejected


def recover_tracked_segment_windows(
    trajectory: npt.ArrayLike,
    *,
    pipeline: PreprocessingPipeline | None = None,
    minimum_frames: int = 8,
    diagnostics: dict | None = None,
) -> npt.NDArray[np.float32]:
    """Recover a clean active subclip when every full window crosses a long gap.

    This does not impute a >=5-frame loss or accept a window containing one.
    Only the longest contiguous fully tracked segment is considered, and it
    must contain enough real frames before repeat-padding to 45.
    """
    values = np.asarray(trajectory, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (JOINT_COUNT, 3):
        raise ValueError(f"trajectory must have shape (T, {JOINT_COUNT}, 3)")
    if minimum_frames < 1:
        raise ValueError("minimum_frames must be positive")
    values = trim_active_span(values)
    if len(values) == 0:
        return np.empty((0, WINDOW_SIZE, FEATURE_COUNT), dtype=np.float32)
    processor = pipeline or PreprocessingPipeline()
    canonical, _ = canonicalize_hand_presence(values)
    interpolated = interpolate_short_nan_gaps(
        canonical, max_gap=processor.config.max_interpolation_gap
    )
    finite = np.isfinite(interpolated).all(axis=(1, 2))
    best_start = best_stop = 0
    start = 0
    for stop in range(len(finite) + 1):
        if stop < len(finite) and finite[stop]:
            continue
        if stop - start > best_stop - best_start:
            best_start, best_stop = start, stop
        start = stop + 1
    if diagnostics is not None:
        diagnostics["segment_span_in_trimmed_clip"] = [best_start, best_stop]
        diagnostics["minimum_frames"] = minimum_frames
    if best_stop - best_start < minimum_frames:
        return np.empty((0, WINDOW_SIZE, FEATURE_COUNT), dtype=np.float32)
    segment = interpolated[best_start:best_stop]
    recovered, _ = prepare_feature_windows(segment, pipeline=processor, diagnostics=diagnostics)
    return recovered


def clip_feature_windows(
    trajectory: npt.ArrayLike,
    *,
    pipeline: PreprocessingPipeline | None = None,
    diagnostics: dict | None = None,
) -> npt.NDArray[np.float32]:
    """Windows for one clip, using the same two steps as dataset preparation.

    First try the whole clip.  If tracking was lost for too long inside it,
    fall back to its longest cleanly tracked part.  An empty result means the
    clip cannot be used.
    """
    windows, rejected = prepare_feature_windows(trajectory, pipeline=pipeline, diagnostics=diagnostics)
    recovery = None
    if diagnostics is not None:
        diagnostics.update(primary_valid=len(windows), primary_rejected=rejected,
                           recovery_ran=not len(windows), recovered=0)
        if not len(windows):
            recovery = diagnostics["recovery"] = {}
    if len(windows) == 0:
        windows = recover_tracked_segment_windows(trajectory, pipeline=pipeline, diagnostics=recovery)
        if diagnostics is not None:
            diagnostics["recovered"] = len(windows)
    return windows


__all__ = [
    "LEFT_HAND_FEATURE_SLICE",
    "LEFT_HAND_JOINT_SLICE",
    "POSE_FEATURE_SLICE",
    "POSE_JOINT_SLICE",
    "RIGHT_HAND_FEATURE_SLICE",
    "RIGHT_HAND_JOINT_SLICE",
    "STRIDE",
    "WINDOW_SIZE",
    "active_frame_mask",
    "clip_feature_windows",
    "prepare_feature_windows",
    "recover_tracked_segment_windows",
    "slice_feature_windows",
    "trim_active_span",
]
