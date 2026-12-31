"""Paired offline comparisons with synthetic landmarks and no webcam."""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from asl_stereo.models.feature_alignment import dominant_left_mask
from asl_stereo.preprocessing import windows
from scripts import compare_hand_retention as study
from tests.unit.test_attempt_diagnostics import ACTIVE, IDLE, Replay


@pytest.fixture(scope="module")
def cases():
    return dict(study.synthetic_cases())


@pytest.fixture(scope="module")
def candidate():
    return study.candidate_builder()


def test_same_counts_different_timing_and_isolation(cases, candidate):
    clip = cases["contiguous_4_of_22"]
    original = clip.copy()
    before = windows.clip_feature_windows(clip)
    after = candidate.clip_feature_windows(clip)
    assert not before[:, :, :63].any()
    assert np.count_nonzero(after[0, :, :63].any(axis=1)) == 4
    np.testing.assert_array_equal(after[:, :, 63:], before[:, :, 63:])
    np.testing.assert_array_equal(clip, original)
    np.testing.assert_array_equal(windows.clip_feature_windows(clip), before)
    isolated = cases["isolated_4_of_22"]
    np.testing.assert_array_equal(candidate.clip_feature_windows(isolated), before)
    assert candidate.canonicalize_hand_presence is not windows.canonicalize_hand_presence


def test_two_simultaneous_frames_required(cases, candidate):
    clip = cases["same_counts_as_pilot_24_frames"].copy()
    assert candidate.clip_feature_windows(clip)[0, :, :63].any()
    clip[9, 21:42] = np.nan
    assert not candidate.clip_feature_windows(clip)[0, :, :63].any()


def test_right_support_changes_mirroring(cases, candidate):
    import torch

    clip = cases["right_support_4_of_22"]
    assert dominant_left_mask(torch.from_numpy(windows.clip_feature_windows(clip))).item()
    assert not dominant_left_mask(torch.from_numpy(candidate.clip_feature_windows(clip))).item()


@pytest.mark.parametrize("name,valid,rejected,recovered", [
    ("one_hand", 1, 0, 0),
    ("at_half_10_of_20", 1, 0, 0),
    ("sparse_with_gap", 1, 0, 0),
    ("four_frame_gap", 1, 0, 0),
    ("five_frame_gap", 0, 1, 1),
    ("repeated_gaps", 0, 1, 0),
])
def test_unchanged_controls_and_gap_handling(cases, candidate, name, valid, rejected, recovered):
    trace = {}
    batch = candidate.clip_feature_windows(cases[name], diagnostics=trace)
    np.testing.assert_array_equal(batch, windows.clip_feature_windows(cases[name]))
    assert (trace["primary_valid"], trace["primary_rejected"], trace["recovered"]) == (
        valid, rejected, recovered,
    )


def test_pilot_pairs_by_id_and_scores_only_after_capture(
    cases, candidate, monkeypatch, tmp_path,
):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(study.CaptureWorker, "start", lambda self: None)
    window = study.PilotWindow(tmp_path)
    window.start_pipeline()
    run = Replay(window)
    worker = run.worker
    worker.inference_engine = None
    worker._load_default_engine()
    monkeypatch.setattr(worker, "isRunning", lambda: True)
    try:
        run.arm()
        window.abort.click()
        run.feed([IDLE] * 8)
        assert run.report()["attempts"][-1]["outcome"] == "aborted"
        run.arm()
        run.feed([ACTIVE] * 5 + [IDLE] * 8)
        assert run.report()["attempts"][-1]["outcome"] == "no_output"
        run.arm()
        clip = cases["contiguous_4_of_22"]
        run.feed([*clip, *[IDLE] * 8])
        app.processEvents()
        rows = run.report()["attempts"]
        assert list(window.clips) == [3]
        np.testing.assert_array_equal(window.clips[3], clip)
    finally:
        monkeypatch.setattr(worker, "isRunning", lambda: False)
        window.close()
    pairs, totals = study.paired_pilot(
        rows, window.clips, candidate, worker.inference_engine, run.diag.model["sha256"],
    )
    assert totals["HELP"]["aborted"] == 1
    assert pairs[1]["no_clip_reason"] == "insufficient_active_frames"
    assert pairs[1]["baseline_outcome"] == pairs[1]["candidate_outcome"] == "missing"
    assert pairs[2]["model_input_changed"]
    assert pairs[2]["baseline"]["output"] == rows[2]["accepted_label"]
    assert pairs[2]["observation_runs"] == {"left": [4], "right": [22]}
    assert not window.clips
    for arm in ("baseline", "candidate"):
        assert sum(totals["HELP"][arm].values()) == 2
    json.dumps(pairs, allow_nan=False)
