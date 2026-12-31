"""Opt-in front-camera baseline. Launch with python main.py --diagnostics.

The GUI arms one attempt. The vision thread owns its counters until a terminal
event or an accepted prediction hands it back to Qt. Only Qt writes reports.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import Counter, deque
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton

from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS
from asl_stereo.models import InferenceEngine
from asl_stereo.preprocessing import GestureSegmenter, GestureState
from asl_stereo.preprocessing.windows import (
    LEFT_HAND_JOINT_SLICE,
    POSE_JOINT_SLICE,
    RIGHT_HAND_JOINT_SLICE,
    _observed_hand_frames,
    active_frame_mask,
)

from .dashboard import GUI_MIN_CONFIDENCE, PROJECT_ROOT, MainWindow, PipelineWorker

SIGNS = (
    "HELP", "CHANGE", "CREDIT CARD", "EXPENSIVE", "GIVE", "DONT WANT", "CHEAP",
    "HELLO", "YES", "PLEASE", "THANK YOU", "SORRY",
)
TIMEOUT_NS = 12_000_000_000
REPORTED = {
    "HELP": "BREAD", "CHANGE": "EXPENSIVE", "CREDIT CARD": "EXPENSIVE", "GIVE": "WAIT",
    "DONT WANT": "no_output", "CHEAP": "no_output", "EXPENSIVE": "no_output",
}


class Attempt:
    def __init__(self, number: int, intended: str, start_ns: int):
        self.start_ns = start_ns
        self.done = False
        self.cancel = False
        self.display_started_ns: int | None = None
        self.capture = dict(usable=0, active=0, left=0, right=0, upper_body_finite=0,
                            stale_or_invalid=0, capture_rejected=0)
        self.segment = dict(recording_began=False, clip_frames=0, reason="unknown")
        self.row = {
            "id": number, "intended": intended, "capture": self.capture,
            "segmentation": self.segment, "windows": "not_reached",
            "inference": "not_reached", "gate": "not_reached",
            "handler_reached": "not_reached", "ticker": "not_reached",
            "accepted_label": None, "anomalies": [],
        }

    def observe(self, coordinates: np.ndarray) -> None:
        frame = coordinates[None]
        left = bool(_observed_hand_frames(frame, LEFT_HAND_JOINT_SLICE)[0])
        right = bool(_observed_hand_frames(frame, RIGHT_HAND_JOINT_SLICE)[0])
        pose = bool(np.isfinite(coordinates[POSE_JOINT_SLICE]).all())
        active = bool(active_frame_mask(frame)[0])
        self.capture["usable"] += 1
        self.capture["active"] += int(active)
        self.capture["left"] += int(left)
        self.capture["right"] += int(right)
        self.capture["upper_body_finite"] += int(pose)
        if active:
            self.segment["recording_began"] = True

    def discard(self, reason: str, buffered: int) -> None:
        self.segment["buffered_frames"] = buffered
        self.finish("capture" if reason.startswith("capture") else "segmentation", reason)

    def completed_clip(self, length: int) -> dict:
        self.segment.update(reason="completed", clip_frames=length)
        self.row["windows"] = {}
        return self.row["windows"]

    def decision(self, result, labels, probabilities, threshold: float) -> None:
        second = labels[np.argsort(probabilities)[-2]]
        self.row["inference"] = {
            "top1": result.label, "score1": result.top1_confidence,
            "top2": second, "score2": result.top2_confidence, "margin": result.margin,
        }
        self.row["gate"] = {
            "confidence_threshold": threshold, "margin_threshold": InferenceEngine.MIN_MARGIN,
            "accepted": result.accepted, "reason": result.rejection_reason or "accepted",
        }
        if not result.accepted:
            self.finish("gate", result.rejection_reason)
            return
        self.row.update(accepted_label=result.label, handler_reached="unknown", ticker="unknown")
        self.display_started_ns = time.monotonic_ns()

    def handler_reached(self) -> None:
        if not self.done:
            self.row["handler_reached"] = True

    def displayed(self, appended: bool) -> None:
        if self.done:
            return
        self.row["ticker"] = "appended" if appended else "debounced"
        if appended:
            correct = self.row["intended"] == self.row["accepted_label"]
            self.finish(None, "appended", "correct_output" if correct else "wrong_output")
        else:
            self.finish("dashboard", "ticker_debounced")

    def finish(self, stage: str | None, reason: str, outcome: str = "no_output") -> None:
        if self.done:
            return
        if self.cancel:
            stage, reason, outcome = None, "operator_abort", "aborted"
        if self.segment["reason"] == "unknown":
            self.segment["reason"] = reason
        if stage == "inference":
            self.row["inference"] = reason
        anomalies = self.row["anomalies"]
        if self.capture["upper_body_finite"] < self.capture["usable"]:
            anomalies.append("upper_body_gap")
        for key in ("stale_or_invalid", "capture_rejected"):
            if self.capture[key]:
                anomalies.append(key)
        windows = self.row["windows"]
        if isinstance(windows, dict):
            for source in (windows, windows.get("recovery", {})):
                presence = source.get("hand_presence")
                if isinstance(presence, dict):
                    anomalies.extend(f"{side}_hand_zeroed" for side in presence["zeroed"])
            if windows.get("primary_rejected"):
                anomalies.append("primary_windows_rejected")
        self.row.update(outcome=outcome, blocking_stage=stage, reason=reason)
        self.done = True


class Diagnostics:
    """One worker per front-camera run. Match even unsolicited signals in FIFO order."""

    def __init__(self):
        self.current: Attempt | None = None
        self.observing: Attempt | None = None
        self.deliveries: deque[Attempt | None] = deque()
        self.last_usable_ns: int | None = None
        self.ready = False
        self.model = {}

    def model_loaded(self, artifact: Path, aligned: bool) -> None:
        self.model = dict(
            artifact=str(artifact), sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            feature_alignment=aligned,
        )

    def tick(self, segmenter: GestureSegmenter, now: int) -> None:
        waiting = segmenter.state is GestureState.WAITING
        fresh = self.last_usable_ns is not None and now - self.last_usable_ns < FRAME_FRESHNESS_NS
        attempt = self.current
        self.ready = waiting and fresh and attempt is None
        segmenter.on_discard = None
        if attempt is None or attempt.done or attempt.display_started_ns is not None:
            self.observing = None
            return
        if self.observing is not attempt and not waiting:
            # Never attach an existing sign to a new attempt.
            attempt.finish(None, "already_recording", "aborted")
            return
        self.observing = attempt
        if attempt.cancel:
            attempt.finish(None, "operator_abort", "aborted")
        elif not fresh and waiting:
            attempt.finish("capture", "capture_expired")
        elif now - attempt.start_ns >= TIMEOUT_NS:
            if attempt.segment["recording_began"]:
                attempt.finish("segmentation", "hands_down_timeout")
            elif not attempt.capture["upper_body_finite"] or not (
                attempt.capture["left"] or attempt.capture["right"]
            ):
                attempt.finish("tracking", "no_active_frame_timeout")
            else:
                attempt.finish("tracking", "no_joint_observation_timeout")
        else:
            segmenter.on_discard = attempt.discard

    def drop(self, reason: str) -> None:
        if self.observing is not None and not self.observing.done:
            self.observing.capture[reason] += 1

    def observe(self, timestamp_ns: int, coordinates: np.ndarray) -> Attempt | None:
        self.last_usable_ns = timestamp_ns
        attempt = self.observing
        if attempt is None or attempt.done:
            return None
        if timestamp_ns < attempt.start_ns:
            if active_frame_mask(coordinates[None])[0]:
                attempt.finish(None, "already_recording", "aborted")
            return None
        attempt.observe(coordinates)
        return attempt

    def interrupted(self) -> None:
        attempt = self.current
        if attempt is not None and not attempt.done and attempt.display_started_ns is None:
            if attempt.segment["clip_frames"]:
                attempt.finish("unknown", "pipeline_error")
            else:
                attempt.finish("capture", "capture_interrupted")


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for sign in SIGNS:
        attempts = [r for r in rows if r["intended"] == sign]
        counts = Counter(r["outcome"] for r in attempts)
        completed = len(attempts) - counts["aborted"]
        summary[sign] = dict(
            completed=completed, correct=counts["correct_output"], wrong=counts["wrong_output"],
            misses=counts["no_output"], aborted=counts["aborted"],
            blocking_stages=dict(Counter(r["blocking_stage"] for r in attempts
                                         if r["outcome"] == "no_output")),
            wrong_labels=dict(Counter(r["accepted_label"] for r in attempts
                                      if r["outcome"] == "wrong_output")),
        )
        if sign in REPORTED:
            target = REPORTED[sign]
            observed = counts["no_output"] if target == "no_output" else (
                summary[sign]["wrong_labels"].get(target, 0)
            )
            minimum = 10 if sign == "HELP" else 5
            summary[sign]["reported_result"] = target
            summary[sign]["reproduction"] = (
                "reproduced" if observed else "unreproduced" if completed >= minimum else "pending"
            )
    return summary


def next_sign(summary: dict) -> str | None:
    for sign in SIGNS:
        if summary[sign]["completed"] < 5:
            return sign
    help_results = summary["HELP"]
    if help_results["completed"] < 10 and "BREAD" not in help_results["wrong_labels"]:
        return "HELP"
    return None


class Report:
    def __init__(self, directory: Path):
        self.path = directory / f"front-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
        self.metadata = dict(commit=commit, mediapipe=version("mediapipe"),
                             timeout_seconds=TIMEOUT_NS / 1e9, mode="front_dashboard",
                             spans="zero-based, end exclusive", output="ticker append")
        self.rows: list[dict] = []

    def save(self, attempt: Attempt) -> dict:
        # Publish only complete snapshots, keeping the previous report on write failure.
        rows = [*self.rows, attempt.row]
        summary = summarize(rows)
        document = dict(run=self.metadata, summary=summary, attempts=rows)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".partial")
        temp.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(self.path)
        self.rows = rows
        return summary


class DiagnosticWindow(MainWindow):
    """Only the opt-in launcher adds controls. Camera and inference stay on the dashboard."""

    def __init__(self, directory: Path = PROJECT_ROOT / "diagnostics"):
        super().__init__(worker_factory=lambda s: PipelineWorker(s, diagnostics=Diagnostics()))
        self.report = Report(directory)
        self.report.metadata.update(
            confidence_threshold=max(self.settings.confidence_threshold, GUI_MIN_CONFIDENCE),
            margin_threshold=InferenceEngine.MIN_MARGIN,
        )
        self.settings_button.setEnabled(False)  # Keep the front-only baseline fixed.
        bar = QHBoxLayout()
        self.sign = QComboBox()
        self.sign.addItems(SIGNS)
        self.begin = QPushButton("Start attempt (F8)")
        self.begin.setObjectName("primary")
        self.begin.setShortcut("F8")
        self.begin.clicked.connect(self._begin)
        self.abort = QPushButton("Abort (F9)")
        self.abort.setShortcut("F9")
        self.abort.clicked.connect(self._abort)
        self.prompt = QLabel()
        for control in (self.sign, self.begin, self.abort, self.prompt):
            bar.addWidget(control)
        bar.addStretch()
        self.centralWidget().layout().insertLayout(1, bar)
        self.last = ""
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(100)
        self._refresh()
        print(f"Diagnostic report after first attempt: {self.report.path}", flush=True)

    def _begin(self):
        diag = self.worker.diagnostics
        if not diag.ready or diag.current is not None or self._stopping or not self.worker.isRunning():
            return
        attempt = Attempt(len(self.report.rows) + 1, self.sign.currentText(), time.monotonic_ns())
        attempt.row.update(model=diag.model, front_camera=self.settings.front_camera_index)
        diag.current = attempt
        self._refresh()

    def _abort(self):
        attempt = self.worker.diagnostics.current
        if attempt is not None and not attempt.done:
            attempt.cancel = True
        self._refresh()

    def _refresh(self):
        diag = self.worker.diagnostics if self.worker else None
        running = diag is not None and self.worker.isRunning() and not self._stopping
        attempt = diag.current if diag else None
        if attempt and not attempt.done:
            if not running and self.worker.cleanup_complete:
                attempt.finish(None, "session_stopped", "aborted")
            elif (attempt.display_started_ns is not None
                  and time.monotonic_ns() - attempt.display_started_ns >= TIMEOUT_NS):
                attempt.finish("dashboard", "handler_timeout")
        if attempt and attempt.done:
            try:
                summary = self.report.save(attempt)
            except OSError as error:
                self.prompt.setText(f"Cannot save report ({type(error).__name__}). Retrying...")
                self.begin.setEnabled(False)
                return
            diag.current = None
            sign = attempt.row["intended"]
            count = summary[sign]["completed"]
            self.last = f"{sign} ({count}) {attempt.row['outcome'].replace('_', ' ')}. "
            suggested = next_sign(summary)
            if suggested:
                self.sign.setCurrentText(suggested)
            else:
                self.last += "Baseline complete. "
            attempt = None
        ready = running and diag.ready and attempt is None
        self.sign.setEnabled(attempt is None)
        self.begin.setEnabled(ready)
        self.abort.setEnabled(bool(attempt and attempt.display_started_ns is None))
        if attempt:
            self.prompt.setText("Checking output..." if attempt.display_started_ns is not None else
                                "Sign once, then lower both hands.")
        else:
            self.prompt.setText(self.last + ("Ready" if ready else "Waiting for idle camera"))

    def _finish_shutdown(self):
        self._refresh()
        super()._finish_shutdown()

    def closeEvent(self, event):
        super().closeEvent(event)
        if event.isAccepted():
            self._refresh()
