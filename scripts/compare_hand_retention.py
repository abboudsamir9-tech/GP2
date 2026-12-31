"""Compare supporting-hand retention offline. No candidate result drives the dashboard.

Run without arguments for synthetic checks. With --capture-pairs, the regular
diagnostics dashboard first collects labeled clips in RAM. Close the dashboard
to stop the cameras and score both policies on each identical completed clip.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__" and sys.platform == "win32" and "--capture-pairs" in sys.argv:
    import mediapipe  # noqa: F401  # Load native bindings before Qt as in main.py.

import numpy as np
import torch

from asl_stereo.models.feature_alignment import (
    align_feature_window,
    dominant_left_mask,
    repeated_tail_padding_lengths,
)
from asl_stereo.models.inference import InferenceEngine, InvalidModelOutput
from asl_stereo.preprocessing import PreprocessingPipeline, windows
from asl_stereo.preprocessing.interpolation import interpolate_short_nan_gaps
from asl_stereo.translation.confidence_filter import ConfidenceFilter
from ui.attempt_diagnostics import DiagnosticWindow, Diagnostics
from ui.dashboard import GUI_MIN_CONFIDENCE, PipelineWorker, RuntimeSettings

HANDS = (windows.LEFT_HAND_JOINT_SLICE, windows.RIGHT_HAND_JOINT_SLICE)
TARGETS = {"HELP": 10, "HELLO": 5, "YES": 5}
GATE = ConfidenceFilter(
    confidence_threshold=max(RuntimeSettings().confidence_threshold, GUI_MIN_CONFIDENCE),
    margin_threshold=InferenceEngine.MIN_MARGIN,
)


def retain_contiguous(values):
    """Restore only an otherwise suppressed, unbroken, co-observed track."""
    canonical, neutral = windows.canonicalize_hand_presence(values)
    masks = [windows._observed_hand_frames(values, hand) for hand in HANDS]
    if np.count_nonzero(masks[0] & masks[1]) < 2:
        return canonical, neutral
    for side, (hand, mask) in enumerate(zip(HANDS, masks)):
        if not neutral[:, side].all():
            continue
        indices = np.flatnonzero(mask)
        if len(indices) >= 4 and indices[-1] - indices[0] + 1 == len(indices):
            canonical[mask, hand] = values[mask, hand]
            neutral[mask, side] = False
    return canonical, neutral


def candidate_builder():
    # The builder resolves its policy by module name, including during recovery.
    # Load a private copy so no production module or running worker is patched.
    spec = importlib.util.spec_from_file_location(
        f"{windows.__package__}._offline_retention", windows.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.canonicalize_hand_presence = retain_contiguous
    return module


def synthetic_cases():
    """Deterministic trajectories in detector coordinates, with no sign labels."""
    def clip(size, support, *, missing=(), reverse=False, duplicate=False):
        values = np.zeros((size, 46, 3), dtype=np.float32)
        values[:, 42:] = [[.66, .40, 0], [.34, .40, 0], [.71, .66, 0], [.29, .66, 0]]
        t = np.linspace(0, 1, size, dtype=np.float32)
        # An upward moving hand above a steadier supporting hand.
        offsets = np.zeros((21, 3), dtype=np.float32)
        for finger in range(5):
            joints = slice(1 + finger * 4, 5 + finger * 4)
            offsets[joints, 0] = (finger - 2) * .012
            offsets[joints, 1] = -np.arange(1, 5) * (.012 if finger == 0 else .019)
        moving = np.stack((.46 + .04 * t, .61 - .17 * t, -.04 * t), axis=1)
        values[:, 21:42] = moving[:, None] + offsets
        values[list(missing), 21:42] = np.nan
        indices = list(support)
        if indices:
            values[indices[0]:, :21] = np.nan
            values[indices, :21] = (values[indices, 21:42] if duplicate else
                                    moving[indices, None] + [.04, .06, 0] + offsets * .5)
        if reverse:
            values[:, :42] = np.concatenate((values[:, 21:42], values[:, :21]), axis=1)
        return values

    yield "contiguous_4_of_22", clip(22, range(8, 12))
    yield "isolated_4_of_22", clip(22, [2, 7, 12, 18])
    yield "same_counts_as_pilot_24_frames", clip(24, range(9, 13), missing=[10, 11])
    yield "false_duplicate_4_of_22", clip(22, range(8, 12), duplicate=True)
    yield "right_support_4_of_22", clip(22, range(8, 12), reverse=True)
    yield "one_hand", clip(22, [])
    yield "below_half_9_of_20", clip(20, range(4, 13))
    yield "at_half_10_of_20", clip(20, range(4, 14))
    yield "sparse_with_gap", clip(22, [3, 4, 5, 6, 13, 14])
    yield "four_frame_gap", clip(22, [*range(9), *range(13, 22)])
    yield "five_frame_gap", clip(22, [*range(9), *range(14, 22)])
    yield "repeated_gaps", clip(28, [*range(6), *range(11, 17), *range(22, 28)])


def evaluate(clip, builder, engine):
    """Measure unresolved frames before padding, and score the actual returned windows."""
    pipeline = PreprocessingPipeline()
    trace = {}
    batch = builder.clip_feature_windows(clip, pipeline=pipeline, diagnostics=trace)
    trimmed = windows.trim_active_span(clip)
    canonical, _ = builder.canonicalize_hand_presence(trimmed)
    filled = interpolate_short_nan_gaps(canonical, max_gap=pipeline.config.max_interpolation_gap)
    trace["unresolved_frames"] = int((~np.isfinite(filled).all(axis=(1, 2))).sum())
    trace["output"] = None
    if not len(batch):
        trace["reason"] = "zero_windows"
        return trace, batch

    inputs = torch.from_numpy(batch)
    if engine.feature_alignment_enabled:
        trace["mirrored"] = dominant_left_mask(inputs).tolist()
        trace["prefix_frames"] = repeated_tail_padding_lengths(inputs).tolist()
        inputs = align_feature_window(inputs)
    try:
        results = [engine.predict(item.unsqueeze(0)) for item in inputs]
    except InvalidModelOutput:
        trace["reason"] = "invalid_model_output"
        return trace, inputs.numpy()
    scores = np.mean([r.probabilities for r in results], axis=0)
    labels = tuple(engine.class_map[i] for i in range(len(scores)))
    decision = GATE.apply(scores, labels)
    trace.update(
        top1=decision.label, confidence=decision.top1_confidence,
        top2=labels[np.argsort(scores)[-2]], margin=decision.margin,
        reason=decision.rejection_reason or "accepted",
        output=decision.label if decision.accepted else None,
    )
    return trace, inputs.numpy()


def compare(clip, candidate, engine):
    trimmed = windows.trim_active_span(clip)
    left, right = (windows._observed_hand_frames(trimmed, hand) for hand in HANDS)
    runs = {}
    for side, mask in (("left", left), ("right", right)):
        edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
        runs[side] = (edges[1::2] - edges[::2]).tolist()
    baseline, original = evaluate(clip, windows, engine)
    experiment, modified = evaluate(clip, candidate, engine)
    return dict(observation_runs=runs, simultaneous_frames=int((left & right).sum()),
                baseline=baseline, candidate=experiment,
                model_input_changed=not np.array_equal(original, modified))


class CaptureWorker(PipelineWorker):
    """Keep completed, armed clips in memory while the normal dashboard runs."""

    def __init__(self, settings, clips):
        super().__init__(settings, diagnostics=Diagnostics())
        self.clips = clips

    def _classify_gesture(self, clip, preprocessor, *, timestamp_ns, attempt=None):
        if clip is not None and attempt is not None and not attempt.cancel:
            self.clips[attempt.row["id"]] = clip.copy()
        return super()._classify_gesture(
            clip, preprocessor, timestamp_ns=timestamp_ns, attempt=attempt,
        )


class PilotWindow(DiagnosticWindow):
    def __init__(self, directory):
        self.clips = {}
        super().__init__(directory)
        self._worker_factory = lambda settings: CaptureWorker(settings, self.clips)
        self.setWindowTitle("Paired pilot | Close after signing for offline scoring")

    def _refresh(self):
        super()._refresh()
        counts = Counter(r["intended"] for r in self.report.rows if r["outcome"] != "aborted")
        remaining = [sign for sign, n in TARGETS.items() if counts[sign] < n]
        self.sign.setEnabled(False)
        if not remaining:
            self.begin.setEnabled(False)
            self.prompt.setText("Pilot complete. Close the dashboard to score offline.")
        else:
            self.sign.setCurrentText(remaining[0])


def capture(directory):
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication([sys.argv[0]])
    window = PilotWindow(directory)
    window.show()
    QTimer.singleShot(0, window.start_pipeline)
    app.exec_()
    while not window.close():
        app.exec_()
    return window.report.rows, window.clips, window.report.path.name


def paired_pilot(rows, clips, candidate, engine, digest):
    """Score at the gate in both arms. Keep aborted attempts outside denominators."""
    pairs = []
    totals = {sign: {"aborted": 0, **{arm: dict(correct=0, wrong=0, missing=0)
                                      for arm in ("baseline", "candidate")}} for sign in TARGETS}
    for row in rows:
        number, intended = row["id"], row["intended"]
        pair = dict(id=number, intended=intended, dashboard_outcome=row["outcome"])
        pairs.append(pair)
        if row["outcome"] == "aborted":
            totals[intended]["aborted"] += 1
            continue
        if row["model"].get("sha256") != digest:
            raise ValueError("Capture and offline model differ. Pairing cancelled.")
        if row["segmentation"]["clip_frames"]:
            pair.update(compare(clips.pop(number), candidate, engine))
            if (pair["baseline"]["output"] != row["accepted_label"]
                    or (isinstance(row["gate"], dict)
                        and pair["baseline"]["reason"] != row["gate"]["reason"])):
                raise ValueError(f"Offline baseline disagrees with dashboard gate on attempt {number}")
        else:
            pair["no_clip_reason"] = row["reason"]
        for arm in ("baseline", "candidate"):
            output = pair.get(arm, {}).get("output")
            outcome = "missing" if output is None else "correct" if output == intended else "wrong"
            totals[intended][arm][outcome] += 1
            pair[arm + "_outcome"] = outcome
    return pairs, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-pairs", action="store_true",
                        help="Run front dashboard first, then compare in RAM after closing it")
    args = parser.parse_args()
    directory = ROOT / "diagnostics"
    mode = "pilot" if args.capture_pairs else "synthetic"
    if args.capture_pairs:
        rows, clips, source = capture(directory)
        if not rows:
            print("No armed attempts recorded.")
            return

    worker = PipelineWorker(RuntimeSettings(), diagnostics=Diagnostics())
    worker._load_default_engine()
    engine = worker.inference_engine
    model = worker.diagnostics.model
    if Path(model["artifact"]) != ROOT / "weights" / "optimized_model.pt":
        raise RuntimeError("Deployed optimized model unavailable. Refusing fallback comparison.")
    candidate = candidate_builder()
    report = dict(
        mode=mode, model=model, confidence=GATE.confidence_threshold, margin=GATE.margin_threshold,
        class_map_sha256=hashlib.sha256((ROOT / "configs/class_map.json").read_bytes()).hexdigest(),
        candidate="One unbroken run of >=4 observations with >=2 simultaneous frames",
        output="Gate acceptance before ticker debounce",
    )
    if args.capture_pairs:
        report["dashboard_report"] = source
        report["targets"] = TARGETS
        report["pairs"], report["totals"] = paired_pilot(
            rows, clips, candidate, engine, model["sha256"],
        )
    else:
        report["pairs"] = [
            dict(case=name, **compare(clip, candidate, engine)) for name, clip in synthetic_cases()
        ]
    directory.mkdir(exist_ok=True)
    path = directory / f"retention-{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(report, output, allow_nan=False, indent=2)
    print(f"Saved {len(report['pairs'])} {mode} pairs to {path}")


if __name__ == "__main__":
    main()
