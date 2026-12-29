"""Keep missing-hand semantics and one coordinate system per sign."""
import numpy as np
import pytest

from asl_stereo.contracts import LandmarkFrame
from asl_stereo.preprocessing import GestureState
from asl_stereo.stereo import JointStatus as Status, StereoCalibration, StereoMatcher
from tests.unit.test_gesture_reliability import Stream
from tests.unit.test_stereo_lenses import observations, rig, scene, write_rig


@pytest.fixture
def inputs(tmp_path):
    data = rig()
    cal = StereoCalibration.from_file(write_rig(tmp_path / "rig.json", data))
    front, side = observations(data, scene())
    return StereoMatcher(cal, fallback_scope="frame"), front, side


@pytest.mark.parametrize("missing", [slice(0, 21), slice(21, 42), slice(0, 42)])
@pytest.mark.parametrize("values", [(0., 0.), (np.nan, np.nan), (0., np.nan), (np.nan, 0.)])
def test_common_absence_preserves_all_observed_points(inputs, missing, values):
    matcher, front, side = inputs
    front[missing], side[missing] = values
    fallback = front / [640, 480, 1]
    result = matcher.match(front, side, front_fallback=fallback)
    observed = np.ones(46, dtype=bool)
    observed[missing] = False
    np.testing.assert_allclose(result.coordinates[observed], scene()[observed], atol=.001)
    np.testing.assert_array_equal(result.coordinates[missing], fallback[missing])
    assert result.statuses.count(Status.TRIANGULATED) == observed.sum()
    assert set(result.statuses[missing]) == {Status.MISSING}
    assert np.isnan(result.reprojection_errors[missing]).all()


@pytest.mark.parametrize("fault", ["front", "side", "hole", "mismatch", "depth", "pose"])
def test_inconsistent_observations_require_one_front_frame(inputs, fault):
    matcher, front, side = inputs
    if fault == "front":
        front[:21] = 0
    elif fault == "side":
        side[21:42] = np.nan
    elif fault == "hole":
        side[18] = np.nan
    elif fault == "mismatch":
        side[20, 1] += 70
    elif fault == "depth":
        side[2, 0] += 300
    else:
        front[45] = side[45] = np.nan
    fallback = front / [640, 480, 1]
    result = matcher.match(front, side, front_fallback=fallback)
    assert Status.TRIANGULATED not in result.statuses
    np.testing.assert_allclose(result.coordinates, fallback, atol=1e-6, equal_nan=True)
    if fault == "front":
        assert result.statuses[0] is Status.MISSING


class Projected:
    last_results = None
    last_hand_candidate = False

    def __init__(self, pixels):
        self.values = (pixels / [8, 8, 1]).astype(np.float32)

    def process(self, image, *, timestamp_ns, frame_index):
        points = self.values.copy()
        if self.kind == "idle":
            points[:42] = np.nan
        if self.kind == "miss":
            points[:21] = 0
        return LandmarkFrame(points, np.array([self.kind == "active", self.kind != "idle"],
                                             dtype=np.float32),
                             np.isfinite(points).all(axis=1).astype(np.float32),
                             timestamp_ns, frame_index)


def stream_with_projection():
    data = rig()
    data["distortion_front"].fill(0)
    data["distortion_side"].fill(0)
    stream = Stream()
    stream.matcher = StereoMatcher(StereoCalibration(data["P_front"], data["P_side"]),
                                   fallback_scope="frame")
    front, side = observations(data, scene())
    stream.extractor, stream.side_extractor = Projected(front), Projected(side)
    return stream


def test_source_loss_discards_partial_sign_and_requires_full_rearm():
    stream = stream_with_projection()
    stream.send_many("active", 6, paired=True)
    stream.side_extractor.values[0, 1] += 10
    stream.send("active", paired=True)
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    stream.side_extractor.values[0, 1] -= 10
    stream.send_many("idle", 7, paired=True)
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    stream.send("idle", paired=True)
    assert not stream.clips
    stream.complete(paired=True)
    assert stream.clips == [6]


def test_front_started_sign_keeps_its_original_space_until_complete():
    stream = stream_with_projection()
    stream.side_extractor.values[0, 1] += 10
    stream.send_many("active", 3, paired=True)
    stream.side_extractor.values[0, 1] -= 10
    stream.send_many("active", 3, paired=True)
    for frame in stream.segmenter._frames:
        np.testing.assert_array_equal(frame, stream.extractor.values)
    stream.send_many("idle", 8, paired=True)
    assert stream.clips == [6]
    stream.send("active", paired=True)
    np.testing.assert_allclose(stream.segmenter._frames[0], scene(), atol=.02)


def test_side_candidate_prevents_false_completion():
    stream = stream_with_projection()
    stream.send_many("active", 6, paired=True)
    stream.side_extractor.last_hand_candidate = True
    stream.send_many("idle", 8, paired=True)
    assert not stream.clips
    assert stream.segmenter.state is GestureState.LOWER_HANDS


def test_live_resolution_change_keeps_front_and_recovers(inputs):
    from asl_stereo.capture import Synchronizer
    from asl_stereo.contracts import TimestampedFrame

    matcher, front, side = inputs
    stream = Stream()
    stream.extractor, stream.side_extractor = Projected(front), Projected(side)
    for extractor in (stream.extractor, stream.side_extractor):
        extractor.values[:, :2] *= [8 / 640, 8 / 480]
        extractor.kind = "active"
    sync = Synchronizer(monotonic_ns=lambda: stream.now)
    full = np.zeros((480, 640, 3), np.uint8)

    def send(side_image, kind="active"):
        stream.index += 1
        stream.now += 50_000_000
        stream.extractor.kind = stream.side_extractor.kind = kind
        assert sync.add_front(TimestampedFrame("front", stream.index, stream.now, full, {})) is None
        pair = sync.add_side(TimestampedFrame("side", stream.index, stream.now, side_image, {}))
        assert pair is not None
        stream.worker._process_pair(pair, stream.extractor, stream.side_extractor, matcher,
                                    stream.preprocessor, stream.segmenter, stream.watchdog,
                                    stream.index, 1.0)

    send(full)
    np.testing.assert_allclose(stream.segmenter._frames[-1], scene(), atol=.02)
    send(full[:240])
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    for _ in range(8):
        send(full[:240], "idle")
    for _ in range(6):
        send(full[:240])
    assert stream.segmenter.recording_front
    for _ in range(8):
        send(full[:240], "idle")
    assert stream.clips == [6]
    send(full)
    np.testing.assert_allclose(stream.segmenter._frames[-1], scene(), atol=.02)



@pytest.mark.parametrize("absent", [0., np.nan])
def test_single_hand_metric_points_do_not_change_live_model_distribution(absent):
    stream = stream_with_projection()
    for extractor in (stream.extractor, stream.side_extractor):
        extractor.values[:21] = absent
    stream.send_many("active", 6, paired=True)
    assert stream.segmenter.recording_front
    for frame in stream.segmenter._frames:
        np.testing.assert_array_equal(frame, stream.extractor.values)
    stream.send_many("idle", 8, paired=True)
    assert stream.clips == [6]


def test_lost_hand_cannot_splice_front_coordinates_into_stereo():
    stream = stream_with_projection()
    stream.send_many("active", 6, paired=True)
    stream.send("miss", paired=True)
    assert stream.segmenter.state is GestureState.LOWER_HANDS
    stream.send_many("idle", 8, paired=True)
    assert not stream.clips
    stream.complete(paired=True)
    assert stream.clips == [6]
