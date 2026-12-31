"""Split the live landmark stream into one clip per sign.

The model was trained on clips that hold one complete sign.  The live app
must therefore hand it one complete sign too, not a rolling slice of whatever
the camera saw in the last 45 frames.

The rule is simple: a sign starts when a hand appears and ends when the hands
have been gone for a short moment.  One raise of the hands gives one clip.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

import numpy as np
import numpy.typing as npt

from asl_stereo.contracts import JOINT_COUNT, TimestampedFrame
from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS, frame_origin_ns

from .pipeline import PreprocessingConfig
from .windows import LEFT_HAND_JOINT_SLICE, POSE_JOINT_SLICE, RIGHT_HAND_JOINT_SLICE, active_frame_mask

# Fewer active frames than this is a flicker or a hand passing by, not a sign.
# Live recordings around 20 FPS can contain valid six- or seven-frame signs.
# Keep offline recovery rules unchanged to preserve the trained dataset.
MIN_GESTURE_FRAMES = 6
# Hands gone for this many frames in a row means the sign is finished.  It is
# longer than the 4-frame gap that preprocessing can fill, so a brief tracking
# dropout in the middle of a sign does not cut the sign in two.
END_PATIENCE_FRAMES = 8
# Safety limit for hands that never leave the picture (4.5 s at 20 FPS).
MAX_GESTURE_FRAMES = 90
_MIN_SHOULDER_SPAN = PreprocessingConfig().normalization_epsilon


def _observed_hands_down(frame: npt.NDArray[np.float32]) -> bool:
    """Only the extractor's two absence encodings and a usable pose count."""
    pose = frame[POSE_JOINT_SLICE]
    if not np.isfinite(pose).all():
        return False
    shoulders = pose[:2].astype(np.float64)
    if np.linalg.norm(shoulders[0] - shoulders[1]) < _MIN_SHOULDER_SPAN:
        return False
    return all(
        np.isnan(hand).all() or (hand == 0).all()
        for hand in (frame[LEFT_HAND_JOINT_SLICE], frame[RIGHT_HAND_JOINT_SLICE])
    )


class GestureState(Enum):
    """What the segmenter is currently doing."""

    WAITING = "Waiting for hands"
    RECORDING = "Recording sign"
    LOWER_HANDS = "Lower your hands"


class GestureSegmenter:
    """Collect landmark frames and return one clip each time a sign ends."""

    def __init__(
        self,
        *,
        min_frames: int = MIN_GESTURE_FRAMES,
        end_patience: int = END_PATIENCE_FRAMES,
        max_frames: int = MAX_GESTURE_FRAMES,
        on_discard: Callable[[str, int], None] | None = None,
    ) -> None:
        if min_frames < 1 or end_patience < 1:
            raise ValueError("min_frames and end_patience must be positive")
        if max_frames < min_frames:
            raise ValueError("max_frames must be at least min_frames")
        self.min_frames = min_frames
        self.end_patience = end_patience
        self.max_frames = max_frames
        self.on_discard = on_discard
        self._state = GestureState.WAITING
        self._frames: list[npt.NDArray[np.float32]] = []
        self._active_count = 0
        self._missing_run = 0
        self._inactive_run = 0
        # Retain only capture identities, not camera images. Roles are distinct
        # even when both cameras have the same session or frame index.
        self._capture_records: dict[str, tuple[int, int | None, int, int]] = {}
        self._capture_roles: tuple[str, ...] = ()
        self._last_capture_ns: int | None = None
        self._capture_floor_ns = 0
        self._triangulated = False

    @property
    def state(self) -> GestureState:
        return self._state

    def interrupt(self, reason: str = "capture_interrupted") -> None:
        """Discard an unfinished sign; rearm only after observed hands-down."""
        was_active = self._state is not GestureState.WAITING
        if self.on_discard is not None and self._state is GestureState.RECORDING:
            self.on_discard(reason, len(self._frames))
        self.reset()
        if was_active:
            self._state = GestureState.LOWER_HANDS

    def expire_capture(self, now_ns: int) -> None:
        """A prolonged lack of usable observations is not hands-down evidence."""
        if (self._last_capture_ns is not None
                and now_ns - self._last_capture_ns >= FRAME_FRESHNESS_NS):
            self.interrupt("capture_expired")
            self._capture_floor_ns = now_ns
            self._last_capture_ns = None

    @property
    def recording_front(self) -> bool:
        return self._state is GestureState.RECORDING and not self._triangulated

    def accept_capture(
        self, *frames: TimestampedFrame, side_generation: int = 0, triangulated: bool = False,
    ) -> bool:
        """Admit ordered, already freshness-checked observations for segmentation.

        Use the existing host freshness interval as a discontinuity bound.
        Skipped frame indices alone are normal with bounded capture queues.
        """
        roles = tuple(frame.camera_id for frame in frames)
        discontinuity = bool(self._capture_roles and roles != self._capture_roles)
        records = {}
        for frame in frames:
            if frame_origin_ns(frame) < self._capture_floor_ns:
                return False
            generation = side_generation if frame.camera_id == "side" else 0
            session = frame.health_meta.get("camera_session")
            record = (generation, session, frame.frame_index, frame.timestamp_ns)
            previous = self._capture_records.get(frame.camera_id)
            if previous is not None:
                old_generation, old_session, old_index, old_stamp = previous
                if generation < old_generation or frame.timestamp_ns < old_stamp:
                    return False
                if generation == old_generation:
                    if session is not None and old_session is not None and session < old_session:
                        return False
                    if session == old_session and frame.frame_index <= old_index:
                        return False
                if ((generation, session) != (old_generation, old_session)
                        or frame.timestamp_ns - old_stamp >= FRAME_FRESHNESS_NS):
                    discontinuity = True
            records[frame.camera_id] = record
        if discontinuity or (
            self._state is GestureState.RECORDING and self._triangulated != triangulated
        ):
            self.interrupt()
        self._triangulated = triangulated
        self._capture_records.update(records)
        self._capture_roles = roles
        self._last_capture_ns = min(frame.timestamp_ns for frame in frames)
        return True

    def append(
        self, landmarks: npt.ArrayLike, *, hand_candidate: bool = False,
    ) -> npt.NDArray[np.float32] | None:
        """Add one frame; return the finished clip ``(T, 46, 3)`` or ``None``."""
        frame = np.array(landmarks, dtype=np.float32, copy=True)
        if frame.shape != (JOINT_COUNT, 3):
            raise ValueError(f"landmarks must have shape ({JOINT_COUNT}, 3)")
        # Infinity is never a real coordinate; treat it as "not tracked".
        infinite = np.isinf(frame)
        frame[infinite] = np.nan
        active = bool(active_frame_mask(frame[np.newaxis])[0])
        observed_absence = (
            self._state is not GestureState.WAITING and not active
            and not hand_candidate and not infinite.any() and _observed_hands_down(frame)
        )

        if self._state is GestureState.LOWER_HANDS:
            self._missing_run = self._missing_run + 1 if observed_absence else 0
            if self._missing_run >= self.end_patience:
                self.reset()
            return None

        if self._state is GestureState.WAITING:
            if not active:
                return None
            self._state = GestureState.RECORDING

        # At the exact cap, keep the bounded clip pending a natural end.
        # A further active frame would exceed the cap and must not classify.
        if active and len(self._frames) >= self.max_frames:
            self.interrupt("gesture_length_limit")
            return None
        self._frames.append(frame)
        if active:
            self._active_count += 1
            self._missing_run = 0
            self._inactive_run = 0
        else:
            self._inactive_run += 1
            self._missing_run = self._missing_run + 1 if observed_absence else 0

        if self._missing_run >= self.end_patience:
            clip = self._finish()
            self.reset()
            return clip
        if self._inactive_run >= self.end_patience:
            # The body was not continuously observable in this interval.
            # We cannot establish a completed sign from lost tracking.
            self.interrupt("missing_hands_down_confirmation")
        return None

    def _finish(self) -> npt.NDArray[np.float32] | None:
        if self._active_count < self.min_frames:
            if self.on_discard is not None:
                self.on_discard("insufficient_active_frames", len(self._frames))
            return None
        last_active = len(self._frames) - self._missing_run
        return np.ascontiguousarray(np.stack(self._frames[:last_active]))

    def reset(self) -> None:
        """Forget any partial sign, for example after a camera hiccup."""
        self._state = GestureState.WAITING
        self._frames = []
        self._active_count = 0
        self._missing_run = 0
        self._inactive_run = 0


__all__ = [
    "END_PATIENCE_FRAMES",
    "MAX_GESTURE_FRAMES",
    "MIN_GESTURE_FRAMES",
    "GestureSegmenter",
    "GestureState",
]
