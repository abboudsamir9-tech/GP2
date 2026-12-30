"""Compare the deployed and robust INT8 models on the same live gestures. Put this file in GP2/scripts/."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from scripts import compare_live_to_dataset as diagnostic
from asl_stereo.artifact_io import staged_outputs, validate_output_paths
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.models.feature_alignment import align_feature_window
from asl_stereo.preprocessing import PreprocessingPipeline, clip_feature_windows


def score(engine, windows, expected, threshold):
    tensor = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    if engine.feature_alignment_enabled:
        tensor = align_feature_window(tensor)
    results = [engine.predict(window.unsqueeze(0)) for window in tensor]
    probabilities = np.mean([r.probabilities for r in results], axis=0)
    first, second = np.argsort(probabilities)[-2:][::-1]
    label = engine.class_map[int(first)]
    conf = float(probabilities[first])
    margin = conf - float(probabilities[second])
    accepted = conf >= threshold and margin >= InferenceEngine.MIN_MARGIN
    status = "correct" if label == expected else "wrong"
    text = (
        f"{label} {conf:.1%}, margin {margin:.1%}, "
        f"{'ACCEPTED' if accepted else 'REJECTED'} ({status} top-1)"
    )
    return label, accepted, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signs", nargs="+", default=["NO", "BYE"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument("--report", type=Path, default=ROOT / "paired_robust_comparison.txt")
    parser.add_argument("--baseline-model", type=Path, default=ROOT / "artifacts/baseline_31/optimized_model.pt")
    parser.add_argument("--candidate-model", type=Path, default=ROOT / "weights/optimized_model.pt")
    parser.add_argument("--candidate-report", type=Path, default=ROOT / "reports/evaluation_metrics.json")
    args = parser.parse_args()
    if not 1 <= args.repeats <= diagnostic.MAX_DIAGNOSTIC_REPEATS or not 0.35 <= args.confidence <= 1:
        parser.error("Use 1–100 repetitions and confidence between 0.35 and 1.")

    validate_output_paths(args.report, inputs=(args.baseline_model, args.candidate_model,
                          args.candidate_report, ROOT / "configs/class_map.json"))
    diagnostic.CAMERA_RESOLUTION = (640, 480)
    diagnostic.CAMERA_FPS = 30.0
    torch.set_num_threads(1)
    class_map = load_class_map(ROOT / "configs" / "class_map.json")
    if len(class_map) != 31:
        raise ValueError("Expected the final 31-sign class map.")
    signs = [" ".join(s.upper().replace("_", " ").split()) for s in args.signs]
    if any(s not in class_map.values() for s in signs):
        raise ValueError("Unknown sign: " + ", ".join(s for s in signs if s not in class_map.values()))

    engines = {}
    lines = ["Paired deployed INT8 vs robust INT8 live test", "Same captured clip and feature windows for both models.",
             "Camera requested: 640x480 @ 30 FPS; actual rate and shape reported per clip.",
             f"GUI acceptance: confidence >= {args.confidence:.0%}, margin >= {InferenceEngine.MIN_MARGIN:.0%}.",
             "No images, videos or landmark arrays are written to disk."]
    experiment = json.loads(args.candidate_report.read_text(encoding="utf-8-sig"))
    if experiment.get("status") != "complete":
        raise ValueError("The training experiment is not complete.")
    if experiment.get("class_order") != [class_map[i] for i in range(len(class_map))]:
        raise ValueError("The candidate report class map does not match the deployed map.")
    for name, path, hash_key in [
        ("BASELINE", args.baseline_model, "baseline_sha256"),
        ("ROBUST", args.candidate_model, "candidate_sha256"),
    ]:
        if path.suffix.lower() != ".pt":
            raise ValueError("Both inputs must be INT8 TorchScript .pt files.")
        if not path.is_file():
            raise FileNotFoundError(f"Required model missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != experiment.get(hash_key):
            raise ValueError(f"{name} model hash does not match the completed training report. Check model paths.")
        engines[name] = InferenceEngine(
            SignSequenceClassifier(num_classes=len(class_map)), class_map, checkpoint_path=path
        )
        lines.append(f"{name}: {path}; SHA256 {digest}")
    if engines["BASELINE"].feature_alignment_enabled != engines["ROBUST"].feature_alignment_enabled:
        raise ValueError("Model alignment settings differ; check the two model artifacts first.")

    totals = {name: [0, 0, 0] for name in engines}  # correct top-1, correct accepted, wrong accepted
    total_usable = 0
    agreement = 0
    for sign in signs:
        input(f"\nPrepare to perform ONLY {sign} {args.repeats} times. Press Enter to open camera...")
        clips = diagnostic.capture_clips(args.repeats, args.camera)
        lines.append(f"\n{sign}: {len(clips)}/{args.repeats} clips captured")
        pipeline = PreprocessingPipeline()
        usable = 0
        counts = {name: [0, 0, 0] for name in engines}
        for number, clip in enumerate(clips, 1):
            windows = clip_feature_windows(clip.landmarks, pipeline=pipeline)
            prefix = (f"  {number}. {len(clip.landmarks)} frames, {clip.fps:.1f} FPS, "
                      f"{clip.frame_size[0]}x{clip.frame_size[1]}, {len(windows)} window(s)")
            if len(windows) == 0:
                lines.append(prefix + ": UNUSABLE")
                continue
            usable += 1
            total_usable += 1
            labels = []
            for name, engine in engines.items():
                label, accepted, description = score(engine, windows, sign, args.confidence)
                labels.append(label)
                delta = [int(label == sign), int(label == sign and accepted),
                         int(label != sign and accepted)]
                for index, value in enumerate(delta):
                    counts[name][index] += value
                    totals[name][index] += value
                prefix += f" | {name}: {description}"
            agreement += int(labels[0] == labels[1])
            print(prefix, flush=True)
            lines.append(prefix)
        for name, (correct, accepted_correct, accepted_wrong) in counts.items():
            lines.append(f"{sign} {name}: {correct}/{usable} usable top-1 correct; "
                         f"{accepted_correct}/{args.repeats} requested attempts correct AND accepted; "
                         f"{accepted_wrong} wrong accepted.")
    lines.append(f"\nOverall top-1 agreement: {agreement}/{total_usable} usable clips")
    for name, (correct, accepted_correct, accepted_wrong) in totals.items():
        lines.append(f"{name}: {correct}/{total_usable} usable top-1 correct; "
                     f"{accepted_correct}/{len(signs)*args.repeats} requested attempts correct AND accepted; "
                     f"{accepted_wrong} wrong accepted.")
    lines.append("Interpret only these trials, not general population accuracy. Model weights were not modified.")
    with staged_outputs(args.report) as (stage,):
        stage.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {args.report}", flush=True)


if __name__ == "__main__":
    main()
