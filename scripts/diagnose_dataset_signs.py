"""Compare stored held-out features and fresh video extraction, without training."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.models.feature_alignment import align_feature_window
from asl_stereo.preprocessing import prepare_feature_windows, recover_tracked_segment_windows
from scripts.preprocess_dataset import extract_landmark_trajectory


def main():
    torch.set_num_threads(1)
    run = ROOT / "artifacts" / "expanded_24"
    cmap = load_class_map(run / "class_map.json")
    report = json.loads((run / "evaluation_metrics.json").read_text(encoding="utf-8"))
    heldout = set(map(str, report["split_summary"]["test"]["video_ids"]))
    engine = InferenceEngine(
        SignSequenceClassifier(len(cmap), align_features=True),
        cmap,
        checkpoint_path=run / "best_model.pth",
    )
    wanted = {"NO", "BYE", "HELLO", "PAY"}
    paths = {p.stem.partition("-")[0]: p for p in (ROOT / "data" / "raw" / "videos").glob("*.mp4")}

    def top(windows):
        if not len(windows):
            return "NO VALID WINDOWS"
        scores = np.mean(
            [
                engine.predict(
                    align_feature_window(
                        torch.from_numpy(np.ascontiguousarray(w[None], dtype=np.float32))
                    )
                ).probabilities
                for w in windows
            ],
            axis=0,
        )
        return ", ".join(f"{cmap[int(i)]} {scores[i]:.1%}" for i in np.argsort(scores)[-3:][::-1])

    with h5py.File(run / "dataset.h5", "r") as h:
        ids = h["video_ids"].asstr()[:]
        labels = h["labels"][:]
        groups = defaultdict(list)
        for i, (vid, label) in enumerate(zip(ids, labels)):
            if vid in heldout and cmap[int(label)] in wanted:
                groups[vid].append(i)
        for vid, ix in sorted(groups.items(), key=lambda kv: (int(labels[kv[1][0]]), kv[0])):
            word = cmap[int(labels[ix[0]])]
            print(f"\nActual: {word} | {vid}", flush=True)
            print("Stored FP32:", top(h["features"][ix]), flush=True)
            path = paths.get(vid)
            if path is None:
                print("Missing original video")
                continue
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            print(f"Source FPS: {fps:.2f}", flush=True)
            try:
                traj = extract_landmark_trajectory(path)
                windows, rejected = prepare_feature_windows(traj)
                if not len(windows):
                    windows = recover_tracked_segment_windows(traj)
                print(
                    f"Fresh FP32 ({len(windows)} windows, {rejected} rejected):",
                    top(windows),
                    flush=True,
                )
            except (ValueError, RuntimeError, OSError) as e:
                print("Extraction failed:", e, flush=True)
        print(f"\nCompared {len(groups)} held-out videos. No files modified.", flush=True)


if __name__ == "__main__":
    main()
