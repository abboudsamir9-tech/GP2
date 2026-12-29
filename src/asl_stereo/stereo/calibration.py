"""Validated OpenCV lens models and stereo projections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .degeneracy import camera_center


@dataclass(frozen=True, slots=True)
class Lens:
    K: npt.NDArray[np.float64]
    distortion: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        k = np.array(self.K, dtype=np.float64, copy=True)
        d = np.array(self.distortion, dtype=np.float64, copy=True)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or k[0, 1] != 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0, 0, 1])):
            raise ValueError("expected OpenCV pinhole intrinsics with positive focal lengths")
        if (d.shape not in ((d.size,), (1, d.size), (d.size, 1))
                or d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all()):
            raise ValueError("invalid OpenCV distortion vector")
        k.setflags(write=False)
        d.setflags(write=False)
        object.__setattr__(self, "K", k)
        object.__setattr__(self, "distortion", d.reshape(-1))

    def ideal_pixels(self, pixels: np.ndarray) -> np.ndarray:
        """Invert the lens once, retaining pixel units for K[R|t] and residuals."""
        import cv2

        valid = np.isfinite(pixels).all(axis=1)
        if not valid.any() or not self.distortion.any():
            return pixels
        measured = np.ascontiguousarray(pixels[valid])
        rays = cv2.undistortPointsIter(
            measured[:, None, :], self.K, self.distortion, None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10),
        ).reshape(-1, 2)
        # OpenCV may silently return an unconverged estimate. Verify the
        # inverse in sensor space before using the ray for ideal-pixel DLT.
        zero = np.zeros(3)
        check = cv2.projectPoints(
            np.c_[rays, np.ones(len(rays))], zero, zero, self.K, self.distortion,
        )[0].reshape(-1, 2)
        good = np.linalg.norm(check - measured, axis=1) <= 1e-3
        ideal = np.full_like(pixels, np.nan)
        ideal[np.flatnonzero(valid)[good]] = rays[good] * self.K[[0, 1], [0, 1]] + self.K[:2, 2]
        return ideal


def _numbers(data, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if name not in data:
        raise ValueError(f"missing calibration field {name}")
    value = data[name]
    if any(isinstance(x, bool) for x in np.asarray(value, dtype=object).flat):
        raise ValueError(f"invalid numeric field {name}")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"invalid numeric field {name}")
    if shape is not None and raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return raw.astype(np.float64, copy=False)


def _validate_geometry(data, lenses: tuple[Lens, Lens], front: np.ndarray, side: np.ndarray):
    centers = np.array([camera_center(front), camera_center(side)])
    if not np.isfinite(centers).all() or np.allclose(*centers):
        raise ValueError("projection matrices require distinct finite camera centers")
    r = _numbers(data, "R", (3, 3))
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-7, rtol=0) or np.linalg.det(r) <= 0:
        raise ValueError("R must be a proper rotation")
    t = _numbers(data, "t")
    if t.shape not in ((3,), (3, 1), (1, 3)) or np.linalg.norm(t) < 1e-6:
        raise ValueError("invalid or degenerate stereo translation")
    t = t.reshape(3)
    k1, k2 = lenses[0].K, lenses[1].K
    for actual, expected in ((front, k1 @ np.c_[np.eye(3), np.zeros(3)]),
                             (side, k2 @ np.c_[r, t])):
        if not np.allclose(actual, expected, rtol=1e-8, atol=1e-7):
            raise ValueError("projections disagree with lens or extrinsic parameters")
    x, y, z = t
    essential = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ r
    fundamental = np.linalg.inv(k2.T) @ essential @ np.linalg.inv(k1)
    for name, expected in (("E", essential), ("F", fundamental)):
        # E and F are defined up to a nonzero scalar, including sign.
        actual = _numbers(data, name, (3, 3))
        pivot = np.unravel_index(np.abs(expected).argmax(), expected.shape)
        if actual[pivot] == 0 or not np.allclose(
            actual / actual[pivot], expected / expected[pivot], atol=1e-7, rtol=1e-7,
        ):
            raise ValueError(f"inconsistent {name} matrix")


def _metadata(data: dict) -> tuple[tuple[int, int], tuple[int, int]]:
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported calibration schema")
    pair = (data.get("front_camera_index"), data.get("side_camera_index"))
    if not all(type(i) is int and i >= 0 for i in pair) or pair[0] == pair[1]:
        raise ValueError("camera indices missing or invalid")
    for field, low in (("image_size", 1), ("board_size_internal_corners", 2)):
        values = data.get(field)
        if not isinstance(values, list) or len(values) != 2 or not all(
            type(v) is int and v >= low for v in values
        ):
            raise ValueError(f"invalid {field}")
    if type(data.get("valid_pair_count")) is not int or data["valid_pair_count"] < 3:
        raise ValueError("insufficient checkerboard pairs")
    for name in ("square_size_mm", "rms_front_px", "rms_side_px", "rms_stereo_px"):
        value = _numbers(data, name, ()).item()
        if value < 0 or (name == "square_size_mm" and value == 0):
            raise ValueError(f"invalid {name}")
    return pair, tuple(data["image_size"])


@dataclass(frozen=True, slots=True)
class StereoCalibration:
    P_front: npt.NDArray[np.float64] | None = None
    P_side: npt.NDArray[np.float64] | None = None
    source_path: Path | None = None
    lenses: tuple[Lens, Lens] | None = None
    camera_pair: tuple[int, int] | None = None
    image_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if (self.P_front is None) != (self.P_side is None):
            raise ValueError("both projection matrices must be supplied together")
        if self.P_front is None:
            return
        front = _validated_projection("P_front", self.P_front)
        side = _validated_projection("P_side", self.P_side)
        object.__setattr__(self, "P_front", front)
        object.__setattr__(self, "P_side", side)

    @property
    def available(self) -> bool:
        return self.P_front is not None and self.P_side is not None

    @classmethod
    def from_file(cls, path: str | Path) -> "StereoCalibration":
        calibration_path = Path(path)
        if not calibration_path.is_file():
            return cls(source_path=calibration_path)

        suffix = calibration_path.suffix.lower()
        if suffix == ".npz":
            # The offline archive contains geometry but no camera identities.
            with np.load(calibration_path, allow_pickle=False) as data:
                return cls._from_geometry(data, calibration_path)
        if suffix == ".json":
            return cls.from_export(_read_json(calibration_path), calibration_path)
        raise ValueError("calibration file must use .json or .npz")

    @classmethod
    def _from_geometry(cls, data, path, pair=None, size=None) -> "StereoCalibration":
        lenses = (Lens(_numbers(data, "K_front"), _numbers(data, "distortion_front")),
                  Lens(_numbers(data, "K_side"), _numbers(data, "distortion_side")))
        if size is not None:
            for lens in lenses:
                if not (0 <= lens.K[0, 2] < size[0] and 0 <= lens.K[1, 2] < size[1]):
                    raise ValueError("principal point outside calibrated image")
        result = cls(_numbers(data, "P_front"), _numbers(data, "P_side"),
                     path, lenses, pair, size)
        _validate_geometry(data, lenses, result.P_front, result.P_side)
        return result

    @classmethod
    def from_export(cls, data: dict, path: Path | None = None) -> "StereoCalibration":
        pair, size = _metadata(data)
        return cls._from_geometry(data, path, pair, size)

    def check_pair(self, pair: tuple[int, int], image_size: tuple[int, int]) -> None:
        if self.camera_pair != pair:
            raise ValueError(f"calibrated for cameras {self.camera_pair}, using {pair}")
        if self.image_size != image_size:
            raise ValueError(f"calibration size does not match {image_size[0]}x{image_size[1]}")

    @classmethod
    def for_camera_pair(
        cls, path: Path, pair: tuple[int, int], image_size: tuple[int, int]
    ) -> "StereoCalibration":
        """Only use measured projections for the ordered cameras and capture size."""
        result = cls.from_export(_read_json(path), path)
        result.check_pair(pair, image_size)
        return result

    @classmethod
    def from_default(
        cls, path: str | Path = "configs/calibration_params.json"
    ) -> "StereoCalibration":
        return cls.from_file(path)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or "P_front" not in data or "P_side" not in data:
        raise ValueError("JSON calibration requires P_front and P_side")
    return data


def _validated_projection(
    name: str, matrix: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    output = np.asarray(matrix, dtype=np.float64)
    if output.shape != (3, 4):
        raise ValueError(f"{name} must have shape (3, 4)")
    if not np.isfinite(output).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.linalg.matrix_rank(output) < 3:
        raise ValueError(f"{name} must have rank 3")
    output = np.array(output, dtype=np.float64, order="C", copy=True)
    output.setflags(write=False)
    return output


__all__ = ["StereoCalibration"]
