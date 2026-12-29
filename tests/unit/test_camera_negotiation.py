"""A timeout must never release a device in the middle of native setup."""
import threading

import pytest

from asl_stereo.capture import CameraWorker


class SlowDevice:
    def __init__(self, block):
        self.block = block
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.released = threading.Event()
        self.calls = []
        self.releases = []
        self.producer = None

    def _observe(self, name):
        self.producer = threading.get_ident()
        self.calls.append(name)
        if name == self.block:
            self.entered.set()
            self.resume.wait(3)

    def isOpened(self):
        return True

    def getBackendName(self):
        self._observe("backend")
        return "DSHOW"

    def set(self, key, value):
        self._observe(f"set{key}")
        return True

    def get(self, key):
        self._observe(f"get{key}")
        return 30

    def read(self):
        self._observe("read")
        return False, None

    def release(self):
        self.releases.append(threading.get_ident())
        self.released.set()


def camera(device):
    return CameraWorker(
        0, camera_id="front", resolution=(640, 480), target_fps=30,
        capture_factory=lambda _: device,
    )


@pytest.mark.parametrize("operation", ["backend", "set6", "set5", "get5", "set3", "set4", "set38", "read"])
def test_cancel_during_configuration_keeps_handle_with_producer(operation):
    import cv2  # Load native bindings before starting the timed operation.

    assert cv2.CAP_PROP_FPS == 5
    device = SlowDevice(operation)
    worker = camera(device)
    errors = []

    def start():
        try:
            worker.start(timeout=1)
        except (RuntimeError, TimeoutError) as error:
            errors.append(error)

    starter = threading.Thread(target=start)
    starter.start()
    try:
        assert device.entered.wait(1)
        worker.request_stop()
        with pytest.raises(TimeoutError):
            worker.stop(timeout=.04)
        assert not device.released.wait(.04)
        assert not worker.shutdown_complete
        with pytest.raises(RuntimeError, match="stopping"):
            worker.start(timeout=.1)
    finally:
        device.resume.set()
        starter.join(2)
        worker.stop(timeout=1)
    assert errors and not starter.is_alive()
    assert device.releases == [device.producer]
    assert device.calls[-1] == operation
    assert worker.shutdown_complete


def test_start_deadline_during_fps_setup_cannot_trigger_parallel_release():
    import cv2

    device = SlowDevice(f"set{cv2.CAP_PROP_FPS}")
    worker = camera(device)
    try:
        with pytest.raises(TimeoutError):
            worker.start(timeout=.15)
        assert device.entered.is_set()
        assert not device.released.wait(.06)
        assert not worker.is_running
        assert worker.get_frame() is None
    finally:
        device.resume.set()
        worker.stop(timeout=1)
    assert device.releases == [device.producer]
    assert device.calls[-1] == device.block


def test_configuration_exception_releases_once_and_allows_clean_restart():
    device = SlowDevice(None)

    def fail(*args):
        raise RuntimeError("native open failed")

    device.getBackendName = fail
    worker = camera(device)
    for i in range(2):
        with pytest.raises(RuntimeError, match="failed to start"):
            worker.start(timeout=1)
        assert worker.shutdown_complete and not worker.is_running
        assert len(device.releases) == i + 1


@pytest.mark.parametrize("failure, attempts", [(TimeoutError, 2), (RuntimeError, 1)])
def test_warmup_precedes_bounded_open_attempts_and_failed_start_cleanup(monkeypatch, failure, attempts):
    from ui import dashboard

    events = []
    worker = dashboard.PipelineWorker(dashboard.RuntimeSettings())
    errors = []
    worker.error_occurred.connect(errors.append)
    monkeypatch.setattr(dashboard.InferenceEngine, "predict",
                        lambda self, window: events.append("warm"))

    def open_camera(index, role):
        assert (index, role) == (0, "front")
        events.append("open")
        raise failure("stalled device")

    monkeypatch.setattr(worker, "_open_camera", open_camera)
    worker.run()
    assert events == ["warm", "warm"] + ["open"] * attempts
    assert len(errors) == 1 and "No working front camera" in errors[0]
    assert worker.cleanup_complete
