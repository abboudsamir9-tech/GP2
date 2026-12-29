"""The live stream must be cut into one clip per sign."""

from __future__ import annotations

import numpy as np
import pytest

from asl_stereo.preprocessing import (
    GestureSegmenter,
    GestureState,
    PreprocessingPipeline,
    clip_feature_windows,
    prepare_feature_windows,
)
from tests.fixtures.synthetic_landmarks import make_landmark_frame, make_normalized_motion


def idle_frame(*, hands_seen_before: bool = True) -> np.ndarray:
    """Upper body visible, no hands (NaN once a hand was seen, else zero)."""
    frame = make_landmark_frame()
    frame[:42] = np.nan if hands_seen_before else 0.0
    return frame


def feed(segmenter: GestureSegmenter, frames) -> list[np.ndarray]:
    clips = []
    for frame in frames:
        clip = segmenter.append(frame)
        if clip is not None:
            clips.append(clip)
    return clips


def test_idle_stream_never_produces_a_clip() -> None:
    segmenter = GestureSegmenter()

    assert feed(segmenter, [idle_frame(hands_seen_before=False)] * 200) == []
    assert segmenter.state is GestureState.WAITING


def test_one_sign_gives_exactly_one_clip_after_the_hands_drop() -> None:
    segmenter = GestureSegmenter()
    sign = make_normalized_motion(30)

    assert feed(segmenter, [idle_frame()] * 20) == []
    assert feed(segmenter, sign) == []  # nothing is decided while signing
    assert segmenter.state is GestureState.RECORDING
    assert feed(segmenter, [idle_frame()] * (segmenter.end_patience - 1)) == []
    clips = feed(segmenter, [idle_frame()] * 30)

    assert len(clips) == 1
    np.testing.assert_array_equal(clips[0], sign)  # idle tail is trimmed
    assert segmenter.state is GestureState.WAITING


def test_two_signs_with_a_short_pause_give_two_clips() -> None:
    # Regression: the rolling 45-frame window dropped the second sign unless
    # the signer paused for more than two seconds.
    segmenter = GestureSegmenter()
    first, second = make_normalized_motion(30), make_normalized_motion(25)

    clips = feed(
        segmenter,
        [*first, *[idle_frame()] * 10, *second, *[idle_frame()] * 10],
    )

    assert [len(clip) for clip in clips] == [30, 25]


def test_short_tracking_dropout_does_not_split_a_sign() -> None:
    segmenter = GestureSegmenter()
    sign = make_normalized_motion(30)
    sign[12:16, :42] = np.nan  # four lost frames in the middle

    clips = feed(segmenter, [*sign, *[idle_frame()] * 10])

    assert len(clips) == 1
    assert len(clips[0]) == 30


def test_flicker_shorter_than_a_sign_is_ignored() -> None:
    segmenter = GestureSegmenter()
    flicker = make_normalized_motion(segmenter.min_frames - 1)

    assert feed(segmenter, [*flicker, *[idle_frame()] * 20]) == []
    assert segmenter.state is GestureState.WAITING


def test_hands_that_stay_up_give_one_clip_then_wait_for_lowering() -> None:
    segmenter = GestureSegmenter()
    held = make_normalized_motion(segmenter.max_frames + 60)

    clips = feed(segmenter, held)

    assert clips == []  # sustained motion exceeded the cap without a natural end
    assert segmenter.state is GestureState.LOWER_HANDS
    assert feed(segmenter, [idle_frame()] * segmenter.end_patience) == []
    assert segmenter.state is GestureState.WAITING
    assert len(feed(segmenter, [*make_normalized_motion(20), *[idle_frame()] * 10])) == 1


def test_infinite_coordinates_count_as_untracked() -> None:
    segmenter = GestureSegmenter()
    broken = make_landmark_frame()
    broken[:42] = np.inf

    assert feed(segmenter, [broken] * 40) == []
    assert segmenter.state is GestureState.WAITING


def test_reset_forgets_a_partial_sign() -> None:
    segmenter = GestureSegmenter()
    feed(segmenter, make_normalized_motion(20))

    segmenter.reset()

    assert segmenter.state is GestureState.WAITING
    assert feed(segmenter, [idle_frame()] * 20) == []


def test_wrong_shape_is_rejected() -> None:
    with pytest.raises(ValueError):
        GestureSegmenter().append(np.zeros((45, 3), dtype=np.float32))


@pytest.mark.parametrize("sign_frames", [12, 30, 45, 70])
def test_live_clip_gives_the_same_model_input_as_dataset_preparation(
    sign_frames: int,
) -> None:
    # The whole point of the segmenter: whatever idle frames surround a sign,
    # the model receives exactly what dataset preparation would have produced.
    pipeline = PreprocessingPipeline()
    sign = make_normalized_motion(sign_frames)
    sign[:, 21:42] = 0.0  # one-handed sign; the right hand was never seen
    stream = [
        *[idle_frame(hands_seen_before=False)] * 50,
        *sign,
        *[idle_frame()] * 20,
    ]

    clips = feed(GestureSegmenter(), stream)
    live = clip_feature_windows(clips[0], pipeline=pipeline)
    offline, rejected = prepare_feature_windows(sign, pipeline=pipeline)

    assert len(clips) == 1 and rejected == 0
    assert live.shape == offline.shape and len(live) >= 1
    np.testing.assert_array_equal(live, offline)
