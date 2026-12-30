"""Synthetic offline/serving equivalence. No camera or model training."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from asl_stereo.dataset import BatchFeatureExtractor, HDF5SequenceDataset
from asl_stereo.dataset import batch_extractor
from asl_stereo.models.feature_alignment import align_feature_window
from asl_stereo.preprocessing import clip_feature_windows, prepare_feature_windows
from scripts.replay_heldout_signs import segmented_clips
from scripts.train_classifier import SequenceDataset
from tests.fixtures.synthetic_landmarks import make_normalized_motion


@pytest.mark.parametrize("frames", [6, 10, 45, 53, 61, 90])
@pytest.mark.parametrize("hands", ["left", "right", "both", "neither"])
def test_partition_and_aligned_training_preserve_live_layout(tmp_path, frames, hands):
    raw = make_normalized_motion(frames)
    raw[:, :, 0] += 0.6
    if hands in ("right", "neither"):
        raw[:, :21] = 0
    if hands in ("left", "neither"):
        raw[:, 21:42] = np.nan
    actual = BatchFeatureExtractor(tmp_path).feature_windows(raw)
    expected = clip_feature_windows(raw)
    np.testing.assert_array_equal(actual, expected)
    if hands == "neither":
        assert actual.shape == (0, 45, 138)
        return
    assert actual.shape == (1 + max(0, frames - 45) // 8, 45, 138)
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    if hands == "right":
        assert not actual[:, :, :63].any()
    if hands == "left":
        assert not actual[:, :, 63:126].any()
    np.testing.assert_allclose(actual[0, 0, 126:132], [-0.5, 0, 0, 0.5, 0, 0], atol=1e-6)
    if hands == "both":
        origin = np.mean(raw[0, 42:44], axis=0)
        np.testing.assert_allclose(actual[0, 0], ((raw[0] - origin) / 2).reshape(-1), atol=1e-6)
    dataset = SequenceDataset(actual, np.zeros(len(actual), np.int64), align_features=True)
    aligned = align_feature_window(torch.from_numpy(expected))
    for i in range(len(dataset)):
        torch.testing.assert_close(dataset[i][0], aligned[i], atol=0, rtol=0)
    if hands in ("left", "right"):
        assert not aligned[:, :, :63].any() and aligned[:, :, 63:126].any()


@pytest.mark.parametrize("joint", [7, 25, 42, 45])
@pytest.mark.parametrize("gap", [1, 4, 5])
def test_active_gap_and_clean_segment_recovery(tmp_path, joint, gap):
    raw = make_normalized_motion(45)
    raw[12:12 + gap, joint] = np.nan
    windows, rejected = prepare_feature_windows(raw)
    assert rejected == int(gap > 4)
    expected = windows if gap <= 4 else clip_feature_windows(raw[12 + gap:])
    actual = BatchFeatureExtractor(tmp_path).feature_windows(raw)
    assert len(actual) == 1 and np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("joint", [0, 22, 43])
def test_infinite_coordinates_rejected_by_both_paths(tmp_path, joint):
    raw = make_normalized_motion(45)
    raw[5, joint, 2] = np.inf
    for build in (BatchFeatureExtractor(tmp_path).feature_windows, clip_feature_windows):
        with pytest.raises(ValueError, match="infinity"):
            build(raw)


@pytest.mark.parametrize("side", [0, 63])
def test_noise_never_creates_hand(side):
    ds = object.__new__(HDF5SequenceDataset)
    ds.noise_std, ds.frame_dropout_probability = 0.005, 0
    values = torch.ones(45, 138)
    values[3:19, side:side + 63] = 0
    result = ds._augment(values)
    assert not result[3:19, side:side + 63].any()
    assert not torch.equal(values[:3], result[:3])
    assert not values[3:19, side:side + 63].any()


@pytest.mark.parametrize("frames,accepted", [(5, False), (6, True), (90, True), (91, False)])
def test_replay_valid_pose_flush_respects_gesture_limits(frames, accepted):
    raw = make_normalized_motion(frames)
    clips = segmented_clips(raw)
    assert len(clips) == int(accepted)
    if clips:
        np.testing.assert_array_equal(clips[0], raw)


@pytest.mark.parametrize("interruption", ["lost", "candidate", "invalid"])
def test_replay_eof_never_completes_tracking_loss(interruption):
    raw = make_normalized_motion(15)
    raw[-1, :42] = np.nan
    if interruption == "lost":
        raw[-1] = np.nan
    if interruption == "invalid":
        raw[-1, 0] = 1
    assert not segmented_clips(raw, [True] * 14 + [interruption == "candidate"])


def test_tracking_graph_per_video_and_real_extraction_path(tmp_path, monkeypatch):
    raw = make_normalized_motion(12)
    raw[:, :21] = 0
    closed, released = [], []

    class Tracker:
        def process(self, frame, **kw):
            return SimpleNamespace(coordinates=raw[kw["frame_index"]])

        def close(self):
            closed.append(self)

    class Capture:
        def __init__(self, path):
            self.frames = iter(range(len(raw)))

        def isOpened(self):
            return True

        def read(self):
            return next(self.frames, None) is not None, None

        def release(self):
            released.append(self)

    monkeypatch.setattr(batch_extractor.cv2, "VideoCapture", Capture)
    with BatchFeatureExtractor(tmp_path, holistic_factory=Tracker) as extractor:
        monkeypatch.setattr(extractor, "export_audit_csv", lambda *args: Path("unused"))
        for name in ("one", "two"):
            path = tmp_path / name
            path.touch()
            result = extractor.extract_video(name, path)
            np.testing.assert_array_equal(result.windows, clip_feature_windows(raw))
    assert len(set(closed)) == len(set(released)) == 2
