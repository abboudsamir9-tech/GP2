"""Forward-distort synthetic camera observations independently of the matcher."""
import json

import cv2
import numpy as np
import pytest

from asl_stereo.stereo import JointStatus, StereoCalibration, StereoMatcher


def rig(count=5, *, radial=-.21, tangent=.003):
    front = np.array([[510., 0, 320], [0, 520, 240], [0, 0, 1]])
    side = np.array([[535., 0, 315], [0, 530, 238], [0, 0, 1]])
    rotation = cv2.Rodrigues(np.array([.01, .05, -.015]))[0]
    t = np.array([-122., 3., -1.])
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    essential = cross @ rotation
    distortion = np.array([radial, -radial / 5, tangent, -tangent, .001, .012, .003,
                           0, .0001, .0002, -.0002, .0001, .005, -.003])[:count]
    return dict(
        schema_version=1, front_camera_index=0, side_camera_index=1, image_size=[640, 480],
        valid_pair_count=15, square_size_mm=25., board_size_internal_corners=[9, 6],
        rms_front_px=.1, rms_side_px=.1, rms_stereo_px=.2,
        K_front=front, K_side=side, R=rotation, t=t[:, None],
        distortion_front=distortion[None], distortion_side=(.6 * distortion)[:, None],
        P_front=front @ np.c_[np.eye(3), np.zeros(3)],
        P_side=side @ np.c_[rotation, t], E=essential,
        F=np.linalg.inv(side.T) @ essential @ np.linalg.inv(front),
    )


def write_rig(path, data):
    path.write_text(json.dumps(data, default=np.ndarray.tolist), encoding="utf-8")
    return path


def observations(data, xyz):
    result = []
    for name in ("front", "side"):
        r = np.eye(3) if name == "front" else data["R"]
        t = np.zeros(3) if name == "front" else data["t"]
        pixels = cv2.projectPoints(xyz, r, t, data["K_" + name], data["distortion_" + name])[0]
        result.append(np.c_[pixels.reshape(-1, 2), np.full(len(xyz), .03)])
    return result


def scene():
    depth = np.linspace(480., 4100., 46)
    return np.c_[depth * np.linspace(-.18, .56, 46),
                 depth * np.linspace(.37, -.40, 46), depth]


@pytest.mark.parametrize("count", [4, 5, 8, 12, 14])
@pytest.mark.parametrize("radial,tangent", [(0., 0.), (-.21, 0.), (0., .006), (-.21, .003)])
def test_lenses_recover_known_metric_points(tmp_path, count, radial, tangent):
    data = rig(count, radial=radial, tangent=tangent)
    if radial == tangent == 0:
        data["distortion_front"].fill(0)
        data["distortion_side"].fill(0)
    path = write_rig(tmp_path / "rig.json", data)
    cal = StereoCalibration.for_camera_pair(path, (0, 1), (640, 480))
    xyz = scene()
    front, side = observations(data, xyz)
    original = front.copy()
    result = StereoMatcher(cal, fallback_scope="frame").match(front, side)
    assert result.statuses == (JointStatus.TRIANGULATED,) * 46
    np.testing.assert_allclose(result.coordinates, xyz, atol=.001, rtol=0)
    assert result.reprojection_errors.max() < .00001
    np.testing.assert_array_equal(front, original)


def test_ideal_pixel_reprojection_and_rejection(tmp_path):
    data = rig()
    cal = StereoCalibration.from_file(write_rig(tmp_path / "rig.json", data))
    front, side = observations(data, scene())
    side[2, 1] += 30
    result = StereoMatcher(cal).match(front, side)
    assert result.statuses[2] is JointStatus.FRONT_FALLBACK
    assert result.reprojection_errors[2] > 10
    assert result.statuses[3] is JointStatus.TRIANGULATED
    assert result.reprojection_errors[3] < 1e-6


def test_invalid_inverse_never_yields_a_plausible_point(tmp_path):
    data = rig()
    front, side = observations(data, scene())
    data["distortion_front"] = np.array([-5., 0., 0., 0.])
    cal = StereoCalibration.from_file(write_rig(tmp_path / "rig.json", data))
    result = StereoMatcher(cal).match(front, side)
    assert result.statuses[-1] is JointStatus.FRONT_FALLBACK


def test_extreme_distance_fails_ray_angle_check(tmp_path):
    data = rig()
    cal = StereoCalibration.from_file(write_rig(tmp_path / "rig.json", data))
    xyz = scene()
    xyz[-1] *= 10
    result = StereoMatcher(cal).match(*observations(data, xyz))
    assert result.statuses[-1] is JointStatus.FRONT_FALLBACK
    assert result.statuses[-2] is JointStatus.TRIANGULATED


def test_sensor_boundary_and_invalid_correspondence(tmp_path):
    data = rig()
    cal = StereoCalibration.from_file(write_rig(tmp_path / "rig.json", data))
    front, side = observations(data, scene())
    side[3, 1] = -1
    front[6, 0] = 640
    side[9] = np.nan
    result = StereoMatcher(cal).match(front, side)
    assert result.statuses.count(JointStatus.FRONT_FALLBACK) == 3
    assert np.isnan(result.reprojection_errors[[3, 6, 9]]).all()


def test_reprojection_limit_and_behind_second_camera():
    from asl_stereo.stereo import is_triangulation_degenerate as reject

    data = rig()
    p, q = data["P_front"], data["P_side"]
    assert not reject(scene()[1], p, q, 10.)
    assert reject(scene()[1], p, q, np.nextafter(10., np.inf))
    assert reject(scene()[1], p, q, np.nan)
    behind = data["K_side"] @ np.c_[np.eye(3), [-122., 0., -1000.]]
    assert reject(scene()[1], p, behind, 0.)
    for limit in (np.nan, np.inf):
        with pytest.raises(ValueError):
            StereoMatcher(max_reprojection_error=limit)
