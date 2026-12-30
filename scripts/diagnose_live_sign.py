"""Record one isolated webcam sign and classify it like the live application.

Frames stay in memory only; nothing is written to disk.
SPACE starts and stops a recording, Q quits.
An isolated take must finish within 10 seconds and 300 observations.
"""
import argparse
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from asl_stereo.artifact_io import reading
from asl_stereo.landmarks import PoseHandsExtractor
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.preprocessing import clip_feature_windows
from asl_stereo.preprocessing.gesture_segmenter import MIN_GESTURE_FRAMES
from asl_stereo.preprocessing.windows import active_frame_mask
from asl_stereo.models.feature_alignment import align_feature_window

# Same order as the desktop application: INT8 first, then FP32.
DEPLOYED_MODELS = (ROOT / "weights" / "optimized_model.pt", ROOT / "weights" / "best_model.pth")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Model file. Default: weights/optimized_model.pt, then weights/best_model.pth.",
    )
    parser.add_argument("--class-map", type=Path, default=ROOT / "configs" / "class_map.json")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    return parser


@reading("checkpoint", "class_map_path")
def load_engine(checkpoint: Path | None, class_map_path: Path) -> InferenceEngine:
    """Load the given model, or the first deployed model that works."""
    if not class_map_path.is_file():
        raise FileNotFoundError(f"Class map not found: {class_map_path}")
    cmap = load_class_map(class_map_path)
    failures = []
    for candidate in [checkpoint] if checkpoint is not None else DEPLOYED_MODELS:
        if not candidate.is_file():
            failures.append(f"{candidate}: missing")
            continue
        try:
            engine = InferenceEngine(
                SignSequenceClassifier(len(cmap), align_features=True),
                cmap,
                checkpoint_path=candidate,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            failures.append(f"{candidate}: {error}")
            continue
        print(f"Loaded model: {candidate}", flush=True)
        return engine
    raise RuntimeError("No usable model. " + "; ".join(failures))


MAX_RECORDING_SECONDS = 10.0
MAX_RECORDING_FRAMES = 300


class RecordingLimitError(ValueError):
    """The entire take is discarded when its capture budget is exhausted."""


class LandmarkTake:
    """Keep at most 300 strict landmark frames, never a collection of images."""

    def __init__(self, extractor, *, clock=time.monotonic):
        self.extractor = extractor
        self.clock = clock
        self.started = clock()
        self.coordinates = np.empty((MAX_RECORDING_FRAMES, 46, 3), dtype=np.float32)
        self.count = 0
        self.exceeded_limit = False

    def check_duration(self):
        if self.exceeded_limit:
            raise RecordingLimitError("Recording already exceeded its supported limit")
        if self.clock() - self.started >= MAX_RECORDING_SECONDS:
            self.exceeded_limit = True
            raise RecordingLimitError("10-second recording limit exceeded")

    def append(self, image):
        self.check_duration()
        if self.count >= MAX_RECORDING_FRAMES:
            self.exceeded_limit = True
            raise RecordingLimitError("300-observation recording limit exceeded")
        observation = self.extractor.process(image, frame_index=self.count)
        self.check_duration()
        coordinates = np.asarray(observation.coordinates, dtype=np.float32)
        if coordinates.shape != (46, 3) or np.isinf(coordinates).any():
            raise ValueError("Invalid landmark observation")
        self.coordinates[self.count] = coordinates
        self.count += 1

    def windows(self):
        self.check_duration()
        trajectory = self.coordinates[:self.count]
        if self.count == 0 or int(active_frame_mask(trajectory).sum()) < MIN_GESTURE_FRAMES:
            raise ValueError("Incomplete take: at least six active observations required")
        windows = clip_feature_windows(trajectory)
        if not len(windows):
            raise ValueError("No valid windows; try again")
        return windows


def run_diagnostic(cap, engine, *, extractor_factory=None, clock=None) -> int:
    """Run the manual, explicitly isolated take workflow."""
    extractor_factory = extractor_factory or PoseHandsExtractor
    clock = clock or time.monotonic
    take = None
    with ExitStack() as resources:
        def discard():
            nonlocal take
            take = None
            resources.close()

        print("SPACE: start/stop recording (10s / 300 observations); Q: quit.", flush=True)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera stopped; any incomplete take was discarded.", file=sys.stderr)
                return 1
            canceled = False
            if take is not None:
                try:
                    take.append(frame)
                except (ValueError, RuntimeError, OSError) as error:
                    print(f"Take discarded: {error}", flush=True)
                    discard()
                    canceled = True
            preview = frame.copy()
            cv2.putText(
                preview,
                "RECORDING - SPACE to stop" if take is not None else "SPACE to record | Q to quit",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2,
            )
            cv2.imshow("Isolated sign diagnostic", preview)
            key = cv2.waitKey(1) & 255
            if key == ord("q"):
                return 0
            if key != 32 or canceled:
                continue
            if take is None:
                try:
                    extractor = resources.enter_context(extractor_factory())
                    take = LandmarkTake(extractor, clock=clock)
                    print("Recording...", flush=True)
                except (ValueError, RuntimeError, OSError) as error:
                    discard()
                    print(f"Cannot start take: {error}", flush=True)
                continue
            try:
                windows = take.windows()
                print(f"Captured {take.count} frames | windows: {len(windows)}", flush=True)
            except (ValueError, RuntimeError, OSError) as error:
                print(f"Take discarded: {error}", flush=True)
                continue
            finally:
                # Release the native tracker and raw landmark buffer before inference.
                discard()
            try:
                tensor = torch.from_numpy(windows)
                if getattr(engine, "feature_alignment_enabled", False):
                    tensor = align_feature_window(tensor)
                scores = np.mean(
                    [engine.predict(window.unsqueeze(0)).probabilities for window in tensor],
                    axis=0,
                )
                top3 = np.argsort(scores)[-3:][::-1]
                print(
                    "Top 3:", ", ".join(f"{engine.class_map[int(i)]}: {scores[i]:.1%}" for i in top3),
                    flush=True,
                )
            except (ValueError, RuntimeError, OSError) as error:
                print(f"Diagnostic failed: {error}", flush=True)


def main() -> int:
    args = build_parser().parse_args()
    torch.set_num_threads(1)
    try:
        engine = load_engine(args.checkpoint, args.class_map)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 1
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            print(f"Cannot open camera {args.camera}. Close the dashboard first.", file=sys.stderr)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30.0)
        return run_diagnostic(cap, engine)
    finally:
        try:
            cap.release()
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
