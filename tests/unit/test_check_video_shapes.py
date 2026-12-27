"""The dataset shape report must count real video files correctly."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from scripts.check_video_shapes import format_summary, summarize_videos


def _write_video(path, size: tuple[int, int], fps: float) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4 files")
    try:
        for _ in range(3):
            writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    finally:
        writer.release()


def test_summary_counts_sizes_and_frame_rates(tmp_path) -> None:
    _write_video(tmp_path / "1-HELLO.mp4", (640, 480), 30.0)
    _write_video(tmp_path / "2-HELLO.mp4", (640, 480), 30.0)
    _write_video(tmp_path / "3-NO.mp4", (320, 180), 15.0)
    (tmp_path / "notes.txt").write_text("not a video")

    summary = summarize_videos(tmp_path)
    report = format_summary(summary)

    assert summary["video_count"] == 3
    assert summary["shapes"] == {(640, 480): 2, (320, 180): 1}
    assert summary["frame_rates"] == {30: 2, 15: 1}
    assert summary["unreadable"] == []
    assert "640x480" in report and "1.33" in report and "1.78" in report


def test_broken_file_is_reported_not_counted(tmp_path) -> None:
    (tmp_path / "9-YES.mp4").write_bytes(b"not really a video")

    summary = summarize_videos(tmp_path)

    assert summary["shapes"] == {}
    assert summary["unreadable"] == ["9-YES.mp4"]


def test_missing_folder_is_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        summarize_videos(tmp_path / "missing")
