"""The live-versus-dataset report must measure what it says it measures."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from asl_stereo.contracts import LandmarkFrame, TimestampedFrame
from scripts import compare_live_to_dataset as tool


def make_clip(
    frames: int,
    *,
    height: float = 1.0,
    step: float = 0.02,
    palm: float = 0.2,
    second_hand: bool = False,
) -> np.ndarray:
    """Raw landmarks: level shoulders one unit apart, right hand moving sideways.

    ``height`` is how far the wrist is above the shoulder line, in shoulder
    widths; ``step`` is the sideways wrist movement per frame.
    """
    clip = np.zeros((frames, 46, 3), dtype=np.float32)
    clip[:, 42] = (0.6, 0.5, 0.0)  # left shoulder (image right)
    clip[:, 43] = (0.4, 0.5, 0.0)  # right shoulder
    clip[:, 44] = (0.65, 0.7, 0.0)
    clip[:, 45] = (0.35, 0.7, 0.0)
    scale = 0.2  # shoulder width in image units
    for index in range(frames):
        wrist = np.array([0.4 - step * scale * index, 0.5 - height * scale, 0.0])
        hand = np.tile(wrist, (21, 1))
        hand[9] = wrist + (0.0, -palm * scale, 0.0)        # middle knuckle
        hand[8] = wrist + (0.0, -2.0 * palm * scale, 0.0)  # index tip
        hand[12] = wrist + (0.0, -2.0 * palm * scale, 0.0) # middle tip
        hand[4] = wrist + (palm * scale, 0.0, 0.0)         # thumb tip
        clip[index, 21:42] = hand
        if second_hand:
            clip[index, 0:21] = hand + (0.3, 0.3, 0.0)
    return clip


def windows_of(clip: np.ndarray) -> np.ndarray:
    return tool.clip_feature_windows(clip)


def test_measurements_match_the_known_geometry() -> None:
    measured = tool.measure_windows(windows_of(make_clip(20, height=1.5, step=0.03, palm=0.25)))

    assert measured["hand height"][0] == pytest.approx(1.5, abs=1e-4)
    assert measured["hand size"][0] == pytest.approx(0.25, abs=1e-4)
    assert measured["hand openness"][0] == pytest.approx(2.0, abs=1e-3)
    assert measured["movement per frame"][0] == pytest.approx(0.03, abs=1e-4)
    assert measured["total movement"][0] == pytest.approx(0.03 * 19, abs=1e-3)
    assert measured["sign length (frames)"][0] == 20
    assert measured["other hand visible"][0] == 0.0
    # The right wrist starts at the right shoulder and moves further outward.
    assert measured["hand to the side"][0] == pytest.approx(0.5 + 0.03 * 9.5, abs=1e-3)


def test_second_hand_is_reported() -> None:
    measured = tool.measure_windows(windows_of(make_clip(20, second_hand=True)))

    assert measured["other hand visible"][0] == 1.0


def test_wider_picture_shows_up_as_a_higher_hand() -> None:
    # Same pose filmed in a wider picture: y takes a larger share of the
    # normalized coordinates, so the hand seems higher above the shoulders.
    square = make_clip(20, height=1.0)
    wide = square.copy()
    wide[:, :, 1] = 0.5 + (wide[:, :, 1] - 0.5) * (16 / 9) / (4 / 3)
    wide[:, 0:21] = 0.0

    rows = tool.compare(
        tool.measure_windows(windows_of(wide)),
        tool.measure_windows(np.concatenate([windows_of(make_clip(20, height=h)) for h in (0.95, 1.0, 1.05)])),
        tool.measure_windows(np.concatenate([windows_of(make_clip(20, height=h)) for h in (1.3, 1.35)])),
        other_name="LOOK FOR",
    )
    by_name = {row.name: row for row in rows}

    assert by_name["hand height"].live == pytest.approx(4 / 3, abs=1e-3)
    assert by_name["hand height"].verdict.startswith("DIFFERENT: higher")
    assert "closer to LOOK FOR" in by_name["hand height"].verdict
    assert by_name["sign length (frames)"].verdict == "ok"
    assert any("picture shape" in hint for hint in tool.explain(rows))


def test_faster_frames_are_told_apart_from_bigger_movement() -> None:
    reference = [windows_of(make_clip(30, step=s)) for s in (0.019, 0.02, 0.021)]
    # Same path in two thirds of the frames: what a slower camera produces.
    fewer_frames = make_clip(20, step=0.03)
    rows = tool.compare(
        tool.measure_windows(windows_of(fewer_frames)),
        tool.measure_windows(np.concatenate(reference)),
        tool.measure_windows(np.concatenate(reference)),
        other_name="LOOK FOR",
    )
    by_name = {row.name: row for row in rows}

    assert by_name["movement per frame"].verdict.startswith("DIFFERENT: higher")
    assert by_name["total movement"].verdict == "ok"
    assert any("frame rate" in hint for hint in tool.explain(rows))


class FakeCamera:
    """Delivers a scripted list of frames 50 ms apart, then nothing."""

    def __init__(self, index, **kwargs) -> None:
        self.is_running = False
        self.position = 0

    def start(self, *, timeout: float) -> None:
        self.is_running = True

    def get_frame(self, *, timeout: float = 0.0):
        if self.position >= len(FakeExtractor.schedule):
            self.is_running = False
            return None
        self.position += 1
        return TimestampedFrame(
            camera_id="front", frame_index=self.position - 1,
            timestamp_ns=self.position * 50_000_000,
            frame_buffer=np.zeros((72, 128, 3), dtype=np.uint8), health_meta={},
        )

    def stop(self) -> None:
        self.is_running = False


class FakeExtractor:
    schedule: list[np.ndarray] = []

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def process(self, image, *, timestamp_ns, frame_index) -> LandmarkFrame:
        coordinates = self.schedule[frame_index]
        return LandmarkFrame(
            coordinates=coordinates,
            hand_presence=np.array([0.0, float(np.any(coordinates[21:42] != 0))], dtype=np.float32),
            joint_mask=np.isfinite(coordinates).all(axis=1).astype(np.float32),
            timestamp_ns=timestamp_ns, frame_index=frame_index,
        )


def _idle(frames: int) -> list[np.ndarray]:
    """Upper body visible, hands never seen (zeros)."""
    clip = make_clip(frames)
    clip[:, 0:42] = 0.0
    return list(clip)


def test_capture_uses_the_segmenter_and_measures_frame_rate() -> None:
    FakeExtractor.schedule = [*_idle(5), *make_clip(20), *_idle(12), *make_clip(15), *_idle(12)]

    clips = tool.capture_clips(
        2, 0, camera_factory=FakeCamera, extractor_factory=FakeExtractor, timeout_s=5
    )

    assert [len(clip.landmarks) for clip in clips] == [20, 15]
    assert clips[0].fps == pytest.approx(20.0)
    assert clips[0].frame_size == (128, 72)


def test_full_run_writes_a_report(tmp_path, capsys) -> None:
    hello = np.concatenate([windows_of(make_clip(20, height=h)) for h in (0.95, 1.0, 1.05)])
    look_for = np.concatenate([windows_of(make_clip(25, height=h)) for h in (1.3, 1.4)])
    dataset = tmp_path / "dataset.h5"
    with h5py.File(dataset, "w") as h5_file:
        h5_file["features"] = np.concatenate([hello, look_for])
        h5_file["labels"] = np.array([0, 0, 0, 1, 1], dtype=np.int64)
        h5_file.attrs["class_map"] = json.dumps({"0": "HELLO", "1": "LOOK FOR"})
    FakeExtractor.schedule = [*_idle(5), *make_clip(20, height=1.35), *_idle(12)]
    report_path = tmp_path / "report.txt"

    status = tool.main(
        ["--sign", "hello", "--dataset", str(dataset), "--repeats", "1", "--report", str(report_path)],
        camera_factory=FakeCamera, extractor_factory=FakeExtractor,
    )
    report = report_path.read_text(encoding="utf-8")

    assert status == 0
    assert "Live HELLO compared with the training videos" in report
    assert "20 frames at 20.0 FPS, picture 128x72" in report
    assert "closer to LOOK FOR" in report
    assert report in capsys.readouterr().out


def test_unknown_sign_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="unknown sign"):
        tool.class_id({0: "HELLO"}, "HELO")
