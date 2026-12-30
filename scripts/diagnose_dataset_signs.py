"""Compare stored held-out features and fresh video extraction, without training."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from asl_stereo.artifact_io import read_artifacts
from asl_stereo.artifact_validation import compact_labels, check_report, file_digest, read_json
from asl_stereo.dataset.grouped_windows import load_grouped_windows, replay_sources
from asl_stereo.dataset.comparison_protocol import verify_membership
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.models.feature_alignment import align_feature_window
from asl_stereo.preprocessing import prepare_feature_windows, recover_tracked_segment_windows
from scripts.preprocess_dataset import extract_landmark_trajectory

RUN_FILES = ("class_map.json", "evaluation_metrics.json", "best_model.pth", "dataset.h5")
DATASET_KEYS = ("video_ids", "labels", "features")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="Experiment folder holding " + ", ".join(RUN_FILES)
        + " (for example artifacts/expanded_31).",
    )
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/data.csv")
    parser.add_argument("--videos-dir", type=Path, default=ROOT / "data" / "raw" / "videos")
    parser.add_argument(
        "--signs", nargs="+", default=["NO", "BYE", "HELLO", "PAY"],
        help="Signs to compare (default: NO BYE HELLO PAY).",
    )
    return parser


def check_inputs(run: Path, cmap: dict[int, str], signs: set[str]) -> None:
    """Stop with a clear message when the dataset and class map do not belong together."""
    unknown = sorted(signs - set(cmap.values()))
    if unknown:
        raise ValueError(f"Signs not in {run / 'class_map.json'}: {', '.join(unknown)}")
    with read_artifacts(run / "dataset.h5"), h5py.File(run / "dataset.h5", "r") as h:
        missing = [key for key in DATASET_KEYS if key not in h]
        if missing:
            raise ValueError(
                f"{run / 'dataset.h5'} is not a compact dataset: missing {', '.join(missing)}"
            )
        compact_labels(h, cmap)


def main() -> int:
    args = build_parser().parse_args()
    torch.set_num_threads(1)
    run = args.run_dir
    try:
        with read_artifacts(*(run / name for name in RUN_FILES)):
            return _diagnose(args, run)
    except (OSError, ValueError) as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 1


def _diagnose(args, run):
    missing = [str(run / name) for name in RUN_FILES if not (run / name).is_file()]
    if missing:
        print("Missing experiment files:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    wanted = set(args.signs)
    try:
        cmap = load_class_map(run / "class_map.json")
        check_inputs(run, cmap, wanted)
        report = read_json(run / "evaluation_metrics.json")
        check_report(report, cmap, dataset=run / "dataset.h5", checkpoint=run / "best_model.pth")
        if "metadata_sha256" in report and file_digest(args.metadata) != report["metadata_sha256"]:
            raise ValueError("Metadata fingerprint mismatch")
        if not (report.get("dataset_sha256") or report.get("audit", {}).get("dataset_sha256_before")):
            raise ValueError("Missing experiment dataset fingerprint")
        if not report.get("protocol", {}).get("selected_checkpoint_sha256"):
            raise ValueError("Missing selected checkpoint fingerprint")
        data = load_grouped_windows(run / "dataset.h5", metadata_csv=args.metadata, class_map=cmap)
        split = verify_membership(report.get("split_summary"), data.video_ids, data.signer_ids)
        paths = replay_sources(run / "dataset.h5", args.videos_dir, data, split["test"], cmap, wanted)
        engine = InferenceEngine(
            SignSequenceClassifier(len(cmap), align_features=True),
            cmap,
            checkpoint_path=run / "best_model.pth",
        )
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"Cannot start: {error}", file=sys.stderr)
        return 1
    if not engine.feature_alignment_enabled:
        raise ValueError("Diagnostic requires an aligned model")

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
        labels = data.labels
        groups = defaultdict(list)
        for i in split["test"]:
            if cmap[labels[i]] in wanted:
                groups[data.video_ids[i]].append(i)
        for vid, ix in sorted(groups.items(), key=lambda kv: (int(labels[kv[1][0]]), kv[0])):
            word = cmap[int(labels[ix[0]])]
            print(f"\nActual: {word} | {vid}", flush=True)
            print("Stored FP32:", top(h["features"][ix]), flush=True)
            path = paths[vid]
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
