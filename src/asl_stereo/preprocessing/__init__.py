"""Pure preprocessing functions, sign segmentation and window building."""

from .feature_encoder import encode_feature_vector
from .gesture_segmenter import GestureSegmenter, GestureState
from .interpolation import interpolate_short_nan_gaps
from .normalization import normalize_landmarks
from .pipeline import PreprocessingConfig, PreprocessingPipeline, canonicalize_hand_presence
from .smoothing import smooth_trajectories
from .temporal_buffer import SlidingWindowBuffer, TemporalBuffer
from .windows import (
    clip_feature_windows,
    prepare_feature_windows,
    recover_tracked_segment_windows,
    slice_feature_windows,
)

__all__ = [
    "GestureSegmenter",
    "GestureState",
    "PreprocessingConfig",
    "PreprocessingPipeline",
    "SlidingWindowBuffer",
    "TemporalBuffer",
    "canonicalize_hand_presence",
    "clip_feature_windows",
    "encode_feature_vector",
    "interpolate_short_nan_gaps",
    "normalize_landmarks",
    "prepare_feature_windows",
    "recover_tracked_segment_windows",
    "slice_feature_windows",
    "smooth_trajectories",
]
