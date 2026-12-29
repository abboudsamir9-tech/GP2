"""Per-joint stereo reconstruction with front-view fallback."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
import numpy.typing as npt

from asl_stereo.contracts import JOINT_COUNT
from asl_stereo.contracts.landmarks import LEFT_HAND_SLICE, RIGHT_HAND_SLICE
from asl_stereo.contracts.validation import readonly_view

from .calibration import StereoCalibration
from .degeneracy import is_triangulation_degenerate
from .triangulation import triangulate_dlt


class JointStatus(str, Enum):
    TRIANGULATED = "TRIANGULATED"
    FRONT_FALLBACK = "FRONT_FALLBACK"
    MISSING = "MISSING"


@dataclass(frozen=True, slots=True)
class StereoMatchResult:
    coordinates: npt.NDArray[np.float32]
    statuses: tuple[JointStatus, ...]
    reprojection_errors: npt.NDArray[np.float32]

    def __post_init__(self) -> None:
        if self.coordinates.shape != (JOINT_COUNT, 3):
            raise ValueError("coordinates must have shape (46, 3)")
        if self.coordinates.dtype != np.float32:
            raise TypeError("coordinates must have dtype float32")
        if len(self.statuses) != JOINT_COUNT:
            raise ValueError("statuses must contain exactly 46 entries")
        if self.reprojection_errors.shape != (JOINT_COUNT,):
            raise ValueError("reprojection_errors must have shape (46,)")
        if self.reprojection_errors.dtype != np.float32:
            raise TypeError("reprojection_errors must have dtype float32")
        object.__setattr__(self, "coordinates", readonly_view(self.coordinates))
        object.__setattr__(
            self, "reprojection_errors", readonly_view(self.reprojection_errors)
        )

    def __iter__(self):
        """Allow ``coordinates, statuses = matcher.match(...)`` unpacking."""
        yield self.coordinates
        yield self.statuses

    @property
    def metric_for_recognition(self) -> bool:
        """Keep one-handed signs on the verified front-only input distribution.

        Reconstruction remains available for all visible points. A pose-only
        observation can end a metric sign without changing its coordinate space.
        """
        pose = self.statuses[RIGHT_HAND_SLICE.stop:]
        hands = self.statuses[:RIGHT_HAND_SLICE.stop]
        return all(s is JointStatus.TRIANGULATED for s in pose) and (
            all(s is JointStatus.TRIANGULATED for s in hands)
            or all(s is JointStatus.MISSING for s in hands)
        )


class StereoMatcher:
    def __init__(
        self,
        calibration: StereoCalibration | None = None,
        *,
        min_ray_angle_degrees: float = 1.0,
        max_reprojection_error: float = 10.0,
        fallback_scope: Literal["joint", "frame"] = "joint",
    ) -> None:
        self.calibration = calibration or StereoCalibration()
        if not np.isfinite(min_ray_angle_degrees) or not 0 <= min_ray_angle_degrees < 180:
            raise ValueError("min_ray_angle_degrees must be in [0, 180)")
        if not np.isfinite(max_reprojection_error) or max_reprojection_error < 0.0:
            raise ValueError("max_reprojection_error must be non-negative")
        if fallback_scope not in ("joint", "frame"):
            raise ValueError("fallback_scope must be 'joint' or 'frame'")
        self.min_ray_angle_degrees = min_ray_angle_degrees
        self.max_reprojection_error = max_reprojection_error
        self.fallback_scope = fallback_scope

    def match(
        self,
        front_landmarks: npt.ArrayLike,
        side_landmarks: npt.ArrayLike,
        *,
        front_fallback: npt.ArrayLike | None = None,
    ) -> StereoMatchResult:
        front = _landmark_array("front_landmarks", front_landmarks)
        side = _landmark_array("side_landmarks", side_landmarks)
        fallback = (
            front
            if front_fallback is None
            else _landmark_array("front_fallback", front_fallback)
        )
        fused = np.full((JOINT_COUNT, 3), np.nan, dtype=np.float32)
        errors = np.full(JOINT_COUNT, np.nan, dtype=np.float32)
        statuses: list[JointStatus] = []
        front_missing = _absent_hands(front)
        side_missing = _absent_hands(side)
        shared_absence = front_missing & side_missing
        left, right = front[:, :2], side[:, :2]
        if self.calibration.image_size is not None:
            # Only measured pixels lie within the calibrated sensor area.
            size = self.calibration.image_size
            left = np.where((left >= 0) & (left < size), left, np.nan)
            right = np.where((right >= 0) & (right < size), right, np.nan)
        if self.calibration.lenses is not None:
            front_lens, side_lens = self.calibration.lenses
            left = front_lens.ideal_pixels(left)
            right = side_lens.ideal_pixels(right)

        for joint_index in range(JOINT_COUNT):
            if front_missing[joint_index]:
                # Zero means never observed. NaN retains a tracking gap.
                fused[joint_index] = front[joint_index]
                statuses.append(JointStatus.MISSING)
                continue
            front_full_valid = bool(np.isfinite(fallback[joint_index]).all())
            front_2d_valid = bool(np.isfinite(left[joint_index]).all())
            side_2d_valid = bool(np.isfinite(right[joint_index]).all())

            if (self.calibration.available and not side_missing[joint_index]
                    and front_2d_valid and side_2d_valid):
                assert self.calibration.P_front is not None
                assert self.calibration.P_side is not None
                point, error = triangulate_dlt(
                    left[joint_index],
                    right[joint_index],
                    self.calibration.P_front,
                    self.calibration.P_side,
                )
                errors[joint_index] = np.float32(error)
                degenerate = is_triangulation_degenerate(
                    point,
                    self.calibration.P_front,
                    self.calibration.P_side,
                    error,
                    min_ray_angle_degrees=self.min_ray_angle_degrees,
                    max_reprojection_error=self.max_reprojection_error,
                )
                if not degenerate and np.all(np.abs(point) <= np.finfo(np.float32).max):
                    fused[joint_index] = point.astype(np.float32)
                    statuses.append(JointStatus.TRIANGULATED)
                    continue

            if front_full_valid:
                fused[joint_index] = fallback[joint_index]
                statuses.append(JointStatus.FRONT_FALLBACK)
            else:
                statuses.append(JointStatus.MISSING)

        if self.fallback_scope == "frame" and any(
            status is not JointStatus.TRIANGULATED and not absent
            for status, absent in zip(statuses, shared_absence, strict=True)
        ):
            fallback_valid = np.isfinite(fallback).all(axis=1)
            fused[:] = np.nan
            fused[fallback_valid] = fallback[fallback_valid].astype(np.float32)
            fused[front_missing] = front[front_missing]
            fallback_valid[front_missing] = False
            statuses = [
                JointStatus.FRONT_FALLBACK if valid else JointStatus.MISSING
                for valid in fallback_valid
            ]

        return StereoMatchResult(fused, tuple(statuses), errors)


def _absent_hands(points: np.ndarray) -> np.ndarray:
    missing = np.zeros(JOINT_COUNT, dtype=bool)
    for region in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
        hand = points[region]
        missing[region] = (hand == 0).all() or np.isnan(hand).all()
    return missing


def _landmark_array(name: str, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    output = np.asarray(values)
    if output.shape != (JOINT_COUNT, 3):
        raise ValueError(f"{name} must have shape (46, 3)")
    if not np.issubdtype(output.dtype, np.floating):
        raise TypeError(f"{name} must use a floating-point dtype")
    if np.isinf(output).any():
        raise ValueError(f"{name} may contain NaN but not infinity")
    return output.astype(np.float64, copy=False)


__all__ = ["JointStatus", "StereoMatchResult", "StereoMatcher"]
