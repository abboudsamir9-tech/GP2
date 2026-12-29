"""Record one isolated webcam sign and classify it like the live application.

Frames stay in memory only; nothing is written to disk.
SPACE starts and stops a recording, Q quits.
"""
import argparse
import sys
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


def main() -> int:
    args = build_parser().parse_args()
    torch.set_num_threads(1)
    try:
        engine = load_engine(args.checkpoint, args.class_map)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 1
    cmap = engine.class_map
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}. Close the dashboard first.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30.0)
    frames = []
    recording = False
    try:
        print("SPACE: start/stop recording; Q: quit. Perform one sign per recording.", flush=True)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if recording:
                frames.append(frame.copy())
            preview = frame.copy()
            cv2.putText(
                preview,
                "RECORDING - SPACE to stop" if recording else "SPACE to record | Q to quit",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2,
            )
            cv2.imshow("Isolated sign diagnostic", preview)
            key = cv2.waitKey(1) & 255
            if key == ord("q"):
                break
            if key != 32:
                continue
            if not recording:
                frames = []
                recording = True
                print("Recording...", flush=True)
                continue
            recording = False
            if not frames:
                continue
            print(f"Captured {len(frames)} frames", flush=True)
            try:
                with PoseHandsExtractor() as extractor:
                    trajectory = np.stack([
                        extractor.process(image, frame_index=index).coordinates
                        for index, image in enumerate(frames)
                    ])
                frames.clear()
                windows = clip_feature_windows(trajectory)
                print(f"Frames: {len(trajectory)} | windows: {len(windows)}")
                if not len(windows):
                    print("No valid windows; try again.", flush=True)
                    continue
                scores = np.mean(
                    [
                        engine.predict(
                            np.ascontiguousarray(w[None], dtype=np.float32)
                        ).probabilities
                        for w in windows
                    ],
                    axis=0,
                )
                top3 = np.argsort(scores)[-3:][::-1]
                print(
                    "Top 3:", ", ".join(f"{cmap[int(i)]}: {scores[i]:.1%}" for i in top3),
                    flush=True,
                )
            except (ValueError, RuntimeError, OSError) as exc:
                print(f"Diagnostic failed: {exc}", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
