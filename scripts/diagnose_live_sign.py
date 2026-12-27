"""Record one isolated webcam sign and classify it like the live application.

Frames stay in memory only; nothing is written to disk.
SPACE starts and stops a recording, Q quits.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from asl_stereo.landmarks import PoseHandsExtractor
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.preprocessing import clip_feature_windows

torch.set_num_threads(1)
cmap = load_class_map(ROOT / "configs/class_map.json")
engine = InferenceEngine(SignSequenceClassifier(len(cmap), align_features=True),
                         cmap, checkpoint_path=ROOT / "weights/best_model.pth")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera 0. Close the dashboard first.")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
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
        cv2.putText(preview, "RECORDING - SPACE to stop" if recording else "SPACE to record | Q to quit",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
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
            scores = np.mean([engine.predict(np.ascontiguousarray(w[None], dtype=np.float32)).probabilities
                              for w in windows], axis=0)
            print("Top 3:", ", ".join(f"{cmap[int(i)]}: {scores[i]:.1%}" for i in np.argsort(scores)[-3:][::-1]), flush=True)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"Diagnostic failed: {exc}", flush=True)
finally:
    cap.release()
    cv2.destroyAllWindows()
