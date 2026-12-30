"""Compare stored windows, full video trajectories and the live segmenter at native/20 FPS.

Place in GP2/scripts/. Requires compare_baseline_robust_live.py (already used for live tests).
Reads existing held-out MP4s; writes a numeric text report only. Does not open a webcam,
change models/configs, or save images, videos or extracted landmarks.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2
import numpy as np
import torch

from scripts.compare_baseline_robust_live import score
from scripts.train_expanded_31_robust import frozen_split
from asl_stereo.artifact_io import read_artifacts, staged_outputs, validate_output_paths
from asl_stereo.artifact_validation import check_report, file_digest, read_json
from asl_stereo.dataset.grouped_windows import load_grouped_windows, replay_sources
from asl_stereo.landmarks import PoseHandsExtractor
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.preprocessing import GestureSegmenter, PreprocessingPipeline, clip_feature_windows
from asl_stereo.preprocessing.windows import active_frame_mask


def decode_trajectory(path, target_fps=None):
    """Replay actual frames; subsample before tracking, never duplicate source frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise OSError(f"Cannot open video: {path}")
    try:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"Video FPS unknown: {path.name}")
        rate = source_fps if target_fps is None else min(source_fps, target_fps)
        # Equal rate means exactly all decoded frames; otherwise sample by time.
        next_sample = 0.0
        decoded = 0
        shape = None
        coordinates, candidates = [], []
        with PoseHandsExtractor() as extractor:
            while True:
                good, frame = cap.read()
                if not good:
                    break
                index = decoded
                decoded += 1
                t = index / source_fps
                if rate < source_fps:
                    if t + 1e-9 < next_sample:
                        continue
                    next_sample += 1.0 / rate
                shape = (frame.shape[1], frame.shape[0])
                result = extractor.process(frame, timestamp_ns=round(t * 1e9), frame_index=index)
                candidates.append(extractor.last_hand_candidate)
                coordinates.append(np.asarray(result.coordinates, dtype=np.float32).copy())
        if not coordinates:
            raise ValueError(f"No decoded samples: {path.name}")
        return np.stack(coordinates), candidates, source_fps, rate, decoded, shape
    finally:
        cap.release()


def segmented_clips(trajectory, candidates=None):
    """Use the same segmentation rules as the dashboard, with an explicit EOF flush."""
    segmenter = GestureSegmenter()
    clips = []
    if candidates is None:
        candidates = [False] * len(trajectory)
    for frame, candidate in zip(trajectory, candidates, strict=True):
        completed = segmenter.append(frame, hand_candidate=candidate)
        if completed is not None:
            clips.append(completed)
    # A dataset video may end with the hand still visible. Simulate idle after EOF
    # only to close the final buffered sign; the synthetic frames are trimmed.
    if not len(trajectory) or not segmenter.recording_front:
        return clips
    last = trajectory[-1]
    if (np.isinf(last).any() or not np.isfinite(last[42:]).all()
            or any(not (np.isnan(h).all() or np.isfinite(h).all()) for h in (last[:21], last[21:42]))
            or (candidates[-1] and not active_frame_mask(last[None])[0])):
        return clips
    blank = last.copy()
    blank[:42] = np.nan
    for _ in range(segmenter.end_patience):
        completed = segmenter.append(blank)
        if completed is not None:
            clips.append(completed)
    return clips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--signs", nargs="+", default=["FIND", "LOOK FOR"])
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--metadata", type=Path, default=ROOT / "data/data.csv")
    p.add_argument("--dataset", type=Path, default=ROOT / "artifacts/expanded_31_v2/dataset.h5")
    p.add_argument("--videos-dir", type=Path, default=ROOT / "data/raw/videos")
    p.add_argument("--candidate-dir", type=Path, default=None, help="Optional experimental directory; otherwise use deployed robust weights and reports")
    p.add_argument("--baseline-model", type=Path, default=ROOT / "artifacts/baseline_31/optimized_model.pt")
    p.add_argument("--report", type=Path, default=ROOT / "heldout_replay_comparison.txt")
    p.add_argument("--confidence", type=float, default=0.40)
    args = p.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        p.error("--fps must be positive")
    if not 0.35 <= args.confidence <= 1:
        p.error("--confidence must be between 0.35 and 1")

    torch.set_num_threads(1)
    cmap = load_class_map(ROOT / "configs/class_map.json")
    candidate_report = args.candidate_dir / "evaluation_metrics.json" if args.candidate_dir else ROOT / "reports/evaluation_metrics.json"
    candidate_model = args.candidate_dir / "optimized_model.pt" if args.candidate_dir else ROOT / "weights/optimized_model.pt"
    experiment = read_json(candidate_report)
    if experiment.get("status") != "complete" or experiment.get("class_order") != [cmap[i] for i in range(len(cmap))]:
        raise ValueError("Expected a completed robust training report with the deployed class map.")
    wanted = {" ".join(s.upper().replace("_", " ").split()) for s in args.signs}
    if not wanted <= set(cmap.values()):
        raise ValueError(f"Unknown signs: {sorted(wanted - set(cmap.values()))}")
    with read_artifacts(args.dataset, args.metadata):
        check_report(experiment, cmap, dataset=args.dataset)
        if not experiment.get("dataset_sha256") or (
            "metadata_sha256" in experiment and file_digest(args.metadata) != experiment["metadata_sha256"]
        ):
            raise ValueError("Missing dataset fingerprint or inconsistent metadata")
        data = load_grouped_windows(args.dataset, metadata_csv=args.metadata, class_map=cmap)
        split, _ = frozen_split(data, experiment, cmap)
        paths = replay_sources(args.dataset, args.videos_dir, data, split["test"], cmap, wanted)
    validate_output_paths(args.report, inputs=[candidate_model, candidate_report, args.dataset,
                                              args.baseline_model, args.metadata, *paths.values()])

    engines = {}
    lines = ["Held-out dataset replay diagnostic", f"Signs: {', '.join(sorted(wanted))}",
             "Existing held-out videos (not new independent test data); no webcam.",
             f"Native and simulated {args.fps:g} FPS; segmentation and whole-clip comparison.",
             f"Confidence >= {args.confidence:.0%}; margin >= {InferenceEngine.MIN_MARGIN:.0%}.",
             "EOF simulates hands down with the last valid pose. No video frames are fabricated.",
             "No camera geometry change is simulated. No images or landmarks saved."]
    for name, path, key in [
        ("BASELINE", args.baseline_model, "baseline_sha256"),
        ("ROBUST", candidate_model, "candidate_sha256"),
    ]:
        with read_artifacts(path):
            digest = file_digest(path)
            if digest != experiment.get(key):
                raise ValueError(f"{name} hash differs from training report; check the model path.")
            engines[name] = InferenceEngine(SignSequenceClassifier(num_classes=len(cmap)), cmap, checkpoint_path=path)
        if not engines[name].feature_alignment_enabled:
            raise ValueError(f"{name} does not use the expected feature alignment.")
        lines.append(f"{name}: {path}; SHA256 {digest}")

    ids, labels, features = data.video_ids, data.labels, data.features
    selected = defaultdict(list)
    for i in split["test"]:
        if cmap[labels[i]] in wanted:
            selected[ids[i]].append(i)

    # Report correct-only output, any wrong output, or no output for each video.
    counts = defaultdict(lambda: [0, 0, 0])
    modes = ("stored", "native-full", "native-segmented", "slow-full", "slow-segmented")

    def add(line):
        lines.append(line)
        print(line, flush=True)

    def evaluate_variant(word, mode, windows_by_clip):
        add(f"  {mode}: {len(windows_by_clip)} clip(s), {sum(map(len, windows_by_clip))} windows")
        outcome = {name: [0, 0] for name in engines}  # accepted correct, accepted wrong
        for index, windows in enumerate(windows_by_clip, 1):
            if not len(windows):
                add(f"    clip {index}: NO VALID WINDOWS")
                continue
            for name, engine in engines.items():
                label, accepted, detail = score(engine, windows, word, args.confidence)
                add(f"    clip {index} {name}: {detail}")
                if accepted:
                    outcome[name][int(label != word)] += 1
        for name, (correct, wrong) in outcome.items():
            # A video with any erroneous accepted word counts as wrong output,
            # even if another clip was correct.
            category = 1 if wrong else 0 if correct else 2
            counts[word, mode, name][category] += 1
            add(f"    {name} outcome: {('correct-only','wrong output','no accepted output')[category]}")

    def windows(clip):
        return clip_feature_windows(clip, pipeline=PreprocessingPipeline())

    for vid, ix in sorted(selected.items(), key=lambda kv: (int(labels[kv[1][0]]), kv[0])):
        word = cmap[int(labels[ix[0]])]
        add(f"\n{word} | {vid}")
        evaluate_variant(word, "stored", [features[ix]])
        for tag, target in (("native", None), ("slow", args.fps)):
            trajectory, candidates, source_fps, actual_rate, decoded, shape = decode_trajectory(paths[vid], target)
            active = int(active_frame_mask(trajectory).sum())
            add(f"  {tag}: {shape[0]}x{shape[1]}, {source_fps:.2f} source FPS, "
                f"{actual_rate:.2f} replay target, {len(trajectory)}/{decoded} sampled, {active} active")
            evaluate_variant(word, f"{tag}-full", [windows(trajectory)])
            clips = segmented_clips(trajectory, candidates)
            add(f"  {tag} segment lengths: {[len(clip) for clip in clips]}")
            evaluate_variant(word, f"{tag}-segmented", [windows(clip) for clip in clips])

    add("\nSUMMARY: correct-only / wrong-output / no-accepted-output VIDEOS")
    for word in sorted(wanted):
        add(f"\n{word}")
        for mode in modes:
            baseline = counts[word, mode, "BASELINE"]
            robust = counts[word, mode, "ROBUST"]
            add(f"{mode:19} BASELINE {'/'.join(map(str,baseline))} | ROBUST {'/'.join(map(str,robust))}")
    lines.append("\nThese results diagnose pipeline differences on already-used test videos, not new generalization accuracy.")
    with staged_outputs(args.report) as (stage,):
        stage.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {args.report}", flush=True)


if __name__ == "__main__":
    main()
