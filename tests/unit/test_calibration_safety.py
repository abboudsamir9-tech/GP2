"""Calibration files, physical compatibility gates and synchronized sampling."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from asl_stereo.contracts import TimestampedFrame
from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS
from asl_stereo.stereo import StereoCalibration, StereoMatcher
from scripts import calibrate_stereo as script
from tests.unit.test_stereo_lenses import observations, rig, scene, write_rig


@pytest.mark.parametrize("key,value", [
    ("schema_version", 2), ("schema_version", True), ("schema_version", None),
    ("front_camera_index", -1), ("side_camera_index", 0), ("side_camera_index", True),
    ("image_size", [640., 480]), ("image_size", [1280, 720]),
    ("K_front", np.eye(2)), ("K_side", np.diag([-1, 1, 1])),
    ("K_front", np.diag([np.inf, 520., 1.])), ("distortion_side", None),
    ("distortion_front", [0.] * 6), ("distortion_front", np.zeros((2, 2))),
    ("distortion_front", [0, 0, np.nan, 0]), ("distortion_side", ["0"] * 5),
    ("R", np.eye(2)), ("R", np.diag([-1., 1., 1.])), ("R", np.diag([1., 1., 1.01])),
    ("R", np.eye(3)), ("t", [0., 0., 0.]), ("t", [1e-12, 0., 0.]),
    ("t", [np.inf, 1., 2.]), ("t", [[-1], [2]]), ("t", None),
    ("P_front", np.zeros((3, 4))), ("P_side", np.ones((3, 3))),
    ("P_side", rig()["P_side"] * -1), ("P_front", None),
    ("valid_pair_count", 2), ("square_size_mm", -1), ("rms_side_px", np.nan),
    ("rms_front_px", -1), ("rms_stereo_px", None), ("F", np.eye(3)), ("E", None),
])
def test_invalid_calibration_is_ineligible(tmp_path, key, value):
    data = rig()
    if value is None:
        del data[key]
    else:
        data[key] = value
    path = write_rig(tmp_path / "bad.json", data)
    with pytest.raises(ValueError):
        StereoCalibration.for_camera_pair(path, (0, 1), (640, 480))


def test_solve_export_and_reload_synthetic_board(tmp_path):
    data = rig()
    samples = script.CalibrationSamples((9, 6), 25.)
    board = script.make_object_points(samples.board_size, samples.square_size_mm)
    for i in range(15):
        rotation = cv2.Rodrigues(np.array([.24 * np.sin(i), .32 * np.cos(i), i * .02]))[0]
        xyz = board @ rotation.T + [-120 + i * 7, -90 + (i % 4) * 19, 600 + i * 22]
        front, side = observations(data, xyz)
        samples.add(front[:, :2].astype("f").reshape(-1, 1, 2),
                    side[:, :2].astype("f").reshape(-1, 1, 2), (640, 480))
    result = script.solve_stereo_calibration(samples)
    assert result.rms_stereo_px < .01
    path = tmp_path / "synthetic.json"
    archive = tmp_path / "synthetic.npz"
    script.export_calibration(result, path, archive, board_size=(9, 6), square_size_mm=25.,
                              camera_pair=(0, 1))
    for file in (path, archive):
        loaded = StereoCalibration.from_file(file)
        assert loaded.available
        np.testing.assert_allclose(loaded.P_side, result.P_side)
        assert not loaded.lenses[0].K.flags.writeable
        obs = observations(
            {name: np.asarray(value) for name, value in json.loads(path.read_text()).items()}, scene())
        matched = StereoMatcher(loaded).match(*obs)
        np.testing.assert_allclose(matched.coordinates, scene(), atol=.001)
    with pytest.raises(ValueError):
        StereoCalibration.for_camera_pair(path, (1, 0), (640, 480))


@pytest.mark.parametrize("age,expected", [(10, 1), (FRAME_FRESHNESS_NS, 0)])
def test_space_rechecks_both_streams_after_waitkey(monkeypatch, age, expected):
    now = [1_000_000_000]
    captured = []
    args = script.build_parser().parse_args([])
    frame = np.zeros((480, 640, 3), np.uint8)

    class Camera:
        def __init__(self, index, *, camera_id, **kwargs):
            self.item = TimestampedFrame(camera_id, 1, now[0], frame, {})
            self.is_running = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_frame(self):
            item, self.item = self.item, None
            return item

    keys = iter([32, 32, ord("q")])

    def wait(_):
        now[0] += age
        return next(keys)

    monkeypatch.setattr(script, "time", SimpleNamespace(monotonic_ns=lambda: now[0]))
    monkeypatch.setattr(script, "CameraWorker", Camera)
    monkeypatch.setattr(script, "detect_checkerboard",
                        lambda *a: (True, np.zeros((54, 1, 2), np.float32)))
    monkeypatch.setattr(script.CalibrationSamples, "add", lambda *a: captured.append(1))
    monkeypatch.setattr(cv2, "waitKey", wait)
    for name in ("imshow", "drawChessboardCorners", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    assert script.run_interactive(args) == 1
    assert len(captured) == expected


@pytest.mark.parametrize("case", ["valid", "swapped", "old_size", "missing_lens", "bad_r", "archive"])
def test_dashboard_requires_compatible_file_but_keeps_preview(tmp_path, monkeypatch, case):
    from ui import dashboard

    data = rig()
    path = tmp_path / "configs/calibration_params.json"
    path.parent.mkdir()
    if case == "swapped":
        data.update(front_camera_index=1, side_camera_index=0)
    elif case == "old_size":
        data["image_size"] = [1280, 720]
    elif case == "missing_lens":
        del data["distortion_front"]
    elif case == "bad_r":
        data["R"] = np.eye(3)
    write_rig(path, data)
    injected = None
    if case == "archive":
        archive = tmp_path / "offline.npz"
        np.savez(archive, **data)
        injected = StereoCalibration.from_file(archive)
    monkeypatch.setattr(dashboard, "PROJECT_ROOT", tmp_path)
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings(stereo_enabled=True),
                                      inference_engine=object(), calibration=injected)
    camera = SimpleNamespace(is_running=True)
    image = np.zeros((480, 640, 3), np.uint8)
    front = TimestampedFrame("front", 0, 1, image, {})
    side = TimestampedFrame("side", 0, 1, image, {})
    monkeypatch.setattr(worker, "_open_camera", lambda *args: (camera, side))
    opened, _ = worker._open_side_camera(0, front)
    assert worker._side_camera is camera
    if case == "valid":
        assert worker._recognition_side is opened is camera
    else:
        assert worker._recognition_side is opened is None
        assert "Invalid stereo calibration" in worker._fallback_reason


def test_live_harness_rechecks_discovered_indices(tmp_path, monkeypatch):
    from scripts import live_test_harness as harness

    folder = tmp_path / "configs"
    folder.mkdir()
    write_rig(folder / "calibration_params.json", rig())
    image = np.zeros((480, 640, 3), np.uint8)
    released = []
    cameras = []

    def fake_open(stack, index, *, camera_id, **kwargs):
        cameras.append(object())
        record = TimestampedFrame(camera_id, 1, 1, image, {})
        return cameras[-1], (2 if camera_id == "side" else 0), record

    class Vision:
        def __init__(self, front, side, *args):
            assert front is cameras[0] and side is None

        def start(self):
            pass

        def join(self, *, timeout):
            pass

    monkeypatch.setattr(harness, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(harness, "_load_engine", lambda *a: object())
    monkeypatch.setattr(harness, "_open_camera", fake_open)
    monkeypatch.setattr(harness, "_stop_camera", released.append)
    monkeypatch.setattr(harness, "ExtractionWorker", Vision)
    monkeypatch.setattr(harness, "_display_loop", lambda *a: None)
    harness.run(False, 0, 1)
    assert released == [cameras[1]]
