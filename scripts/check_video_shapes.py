"""Report the picture shape and frame rate of the dataset videos.

MediaPipe gives x as a fraction of the picture width and y as a fraction of
its height.  The model then measures everything in shoulder widths, so the
same pose produces different numbers in a wide picture and in a narrow one.
Frame rate matters too: 45 frames are 1.5 s at 30 FPS but 2.25 s at 20 FPS.

Run this on the training videos and compare the result with the webcam used
by the live application (1280x720, about 20-30 FPS).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEBCAM_RESOLUTION = (1280, 720)


def summarize_videos(videos_dir: str | Path) -> dict[str, object]:
    """Count the videos per picture size and per (rounded) frame rate."""
    root = Path(videos_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"video directory does not exist: {root}")
    shapes: Counter[tuple[int, int]] = Counter()
    frame_rates: Counter[int] = Counter()
    unreadable: list[str] = []
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
        if width <= 0 or height <= 0:
            unreadable.append(path.name)
            continue
        shapes[(width, height)] += 1
        frame_rates[round(fps)] += 1
    return {
        "video_count": len(paths),
        "shapes": dict(shapes),
        "frame_rates": dict(frame_rates),
        "unreadable": unreadable,
    }


def format_summary(summary: dict[str, object]) -> str:
    lines = [f"Videos found: {summary['video_count']}", "", "Picture size      Shape (w/h)   Videos"]
    for (width, height), count in sorted(summary["shapes"].items(), key=lambda item: -item[1]):
        lines.append(f"{f'{width}x{height}':<17} {width / height:<13.2f} {count}")
    lines += ["", "Frame rate (FPS)  Videos"]
    for fps, count in sorted(summary["frame_rates"].items(), key=lambda item: -item[1]):
        lines.append(f"{fps:<17} {count}")
    width, height = WEBCAM_RESOLUTION
    lines += ["", f"Live webcam for comparison: {width}x{height}, shape {width / height:.2f}"]
    if summary["unreadable"]:
        lines.append(f"Could not read: {', '.join(summary['unreadable'])}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--videos-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "videos")
    args = parser.parse_args()
    print(format_summary(summarize_videos(args.videos_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
