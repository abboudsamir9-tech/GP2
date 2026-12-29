"""Low-latency, RAM-only OpenCV camera ingestion."""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from types import TracebackType
from typing import Any, Protocol, TypeVar

import numpy as np

from asl_stereo.contracts import TimestampedFrame
from asl_stereo.contracts.frames import frame_is_fresh

LOGGER = logging.getLogger(__name__)


class VideoCaptureLike(Protocol):
    def isOpened(self) -> bool: ...

    def read(self) -> tuple[bool, Any]: ...

    def set(self, property_id: int, value: float) -> bool: ...

    def release(self) -> None: ...


CaptureSource = int | str
CaptureFactory = Callable[[CaptureSource], VideoCaptureLike]
_CameraWorkerT = TypeVar("_CameraWorkerT", bound="CameraWorker")


class CaptureThread(threading.Thread):
    """Dedicated daemon producer; consumers never call ``VideoCapture.read``."""

    def __init__(self, worker: "CameraWorker") -> None:
        super().__init__(
            target=worker._run,
            name=f"camera-worker-{worker.camera_id}",
            daemon=True,
        )


def _open_cv_capture(source: CaptureSource) -> VideoCaptureLike:
    import cv2

    if sys.platform.startswith("win") and isinstance(source, int):
        return cv2.VideoCapture(source, cv2.CAP_DSHOW)
    return cv2.VideoCapture(source)


def _open_msmf_capture(source: CaptureSource) -> VideoCaptureLike:
    import cv2
    return cv2.VideoCapture(source, cv2.CAP_MSMF)


def _buffer_size_property() -> int:
    import cv2

    return int(cv2.CAP_PROP_BUFFERSIZE)


def _resolution_properties() -> tuple[int, int]:
    import cv2

    return int(cv2.CAP_PROP_FRAME_WIDTH), int(cv2.CAP_PROP_FRAME_HEIGHT)


def _fps_property() -> int:
    import cv2

    return int(cv2.CAP_PROP_FPS)


def _mjpg_property() -> tuple[int, int]:
    import cv2

    return int(cv2.CAP_PROP_FOURCC), int(cv2.VideoWriter_fourcc(*"MJPG"))


class CameraWorker:
    """Capture frames on a daemon thread and expose only the newest frame.

    The one-slot output queue makes consumer reads non-blocking and prevents
    backlog latency. Frames never leave process memory; this class contains no
    persistence or networking path.
    """

    def __init__(
        self,
        source: CaptureSource,
        *,
        camera_id: str,
        warmup_frames: int = 10,
        resolution: tuple[int, int] | None = None,
        target_fps: float | None = None,
        capture_factory: CaptureFactory | None = None,
        msmf_capture_factory: CaptureFactory | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        failure_backoff_s: float = 0.005,
    ) -> None:
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError("camera_id must be a non-empty string")
        if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int):
            raise TypeError("warmup_frames must be an integer")
        if warmup_frames < 0:
            raise ValueError("warmup_frames must be non-negative")
        if failure_backoff_s < 0:
            raise ValueError("failure_backoff_s must be non-negative")
        if target_fps is not None and (
            isinstance(target_fps, bool)
            or not isinstance(target_fps, (int, float))
            or not np.isfinite(target_fps)
            or target_fps <= 0
        ):
            raise ValueError("target_fps must be a positive finite number")
        if resolution is not None:
            if (
                len(resolution) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in resolution)
                or any(value <= 0 for value in resolution)
            ):
                raise ValueError("resolution must contain positive integer width and height")

        self.source = source
        self.camera_id = camera_id
        self.warmup_frames = warmup_frames
        self.resolution = resolution
        self.target_fps = None if target_fps is None else float(target_fps)
        self._capture_factory = capture_factory or _open_cv_capture
        self._msmf_capture_factory = msmf_capture_factory
        if self._msmf_capture_factory is None and sys.platform.startswith("win") and isinstance(source, int):
            self._msmf_capture_factory = _open_msmf_capture
        self._monotonic_ns = monotonic_ns
        self._failure_backoff_s = failure_backoff_s

        self._frames: queue.Queue[TimestampedFrame] = queue.Queue(maxsize=1)
        self._latest_frame: TimestampedFrame | None = None
        self._latest_lock = threading.Lock()
        self._capture_timestamps_ns: deque[int] = deque(maxlen=60)
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._state_lock = threading.RLock()
        self._release_lock = threading.Lock()
        self._thread: CaptureThread | None = None
        self._capture: VideoCaptureLike | None = None
        self._released_capture: VideoCaptureLike | None = None
        self._release_thread: threading.Thread | None = None
        self._release_error: Exception | None = None
        self._startup_error: BaseException | None = None
        self._startup_deadline = 0.0
        self._frame_index = 0
        self._session = 0
        self._capture_failures = 0
        self._backpressure_drops = 0
        self._actual_fps: float | None = None
        self._backend_name = "UNKNOWN"
        self._capture_read_ms = 0.0

    def start(self, *, timeout: float = 5.0) -> None:
        """Wait for the first successful warmup read; discard the rest in-thread."""
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        with self._state_lock:
            if (
                self._thread is not None and self._thread.is_alive()
                and self._stop_event.is_set()
            ) or (
                self._release_thread is not None and self._release_thread.is_alive()
            ) or self._release_error is not None:
                raise RuntimeError(f"camera {self.camera_id!r} is still stopping")
            if self.is_running:
                return
            self._clear_frames()
            self._session += 1
            self._stop_event.clear()
            self._ready_event.clear()
            self._startup_error = None
            self._released_capture = None
            self._release_thread = None
            self._startup_deadline = time.monotonic() + timeout
            self._thread = CaptureThread(self)
            self._thread.start()

        if not self._ready_event.wait(timeout):
            self.stop(timeout=max(0.0, self._startup_deadline - time.monotonic()))
            raise TimeoutError(f"camera {self.camera_id!r} did not become ready")
        if self._stop_event.is_set():
            self.stop(timeout=max(0.0, self._startup_deadline - time.monotonic()))
            raise RuntimeError(f"camera {self.camera_id!r} startup cancelled")
        if self._startup_error is not None:
            error = self._startup_error
            self.stop(timeout=timeout)
            raise RuntimeError(f"camera {self.camera_id!r} failed to start") from error

    def _run(self) -> None:
        capture: VideoCaptureLike | None = None
        try:
            capture = self._capture_factory(self.source)
            if self._stop_event.is_set():
                return
            if not capture.isOpened():
                # Never hold a DirectShow device handle while opening MSMF.
                capture.release()
                capture = None
                if self._msmf_capture_factory is not None and not self._stop_event.is_set():
                    capture = self._msmf_capture_factory(self.source)
                if capture is None:
                    raise RuntimeError(f"unable to open camera source {self.source!r}")
            if self._stop_event.is_set():
                return
            if not capture.isOpened():
                raise RuntimeError(f"unable to open camera source {self.source!r}")

            # Backends may report this property as unsupported. The software
            # queue remains one slot, preserving bounded consumer latency.
            self._backend_name = str(getattr(capture, "getBackendName", lambda: "UNKNOWN")())
            if self._stop_event.is_set():
                return
            if self.resolution is not None or self.target_fps is not None:
                if self._backend_name != "MSMF":
                    fourcc_property, mjpg_fourcc = _mjpg_property()
                    capture.set(fourcc_property, float(mjpg_fourcc))
                else:
                    LOGGER.info("MSMF backend selected; skipping unsupported MJPG negotiation")
            if self._stop_event.is_set():
                return
            if self.target_fps is not None:
                try:
                    capture.set(_fps_property(), self.target_fps)
                except Exception as error:
                    # Some backends reject FPS negotiation despite opening the
                    # device; software capture can continue at the native rate.
                    LOGGER.warning(
                        "Camera %r FPS negotiation failed; continuing at native rate: %s",
                        self.camera_id, error,
                    )
            if self._stop_event.is_set():
                return
            get_property = getattr(capture, "get", None)
            if callable(get_property):
                try:
                    reported_fps = float(get_property(_fps_property()))
                except Exception as error:
                    LOGGER.warning(
                        "Camera %r FPS query failed; driver rate is unknown: %s",
                        self.camera_id, error,
                    )
                    reported_fps = 0.0
                if np.isfinite(reported_fps) and reported_fps > 0:
                    self._actual_fps = reported_fps
            if self._stop_event.is_set():
                return
            if (self.target_fps is not None and self.target_fps > 30.0
                    and self._actual_fps is not None and self._actual_fps < self.target_fps - 0.5):
                capture.set(_fps_property(), 30.0)
            if self.resolution is not None:
                width_property, height_property = _resolution_properties()
                width, height = self.resolution
                capture.set(width_property, float(width))
                if self._stop_event.is_set():
                    return
                capture.set(height_property, float(height))
            if self._stop_event.is_set():
                return
            capture.set(_buffer_size_property(), 1.0)
            if self._stop_event.is_set():
                return
            if callable(get_property):
                try:
                    import cv2
                    reported_fps = float(get_property(_fps_property()))
                    self._actual_fps = reported_fps if np.isfinite(reported_fps) and reported_fps > 0 else None
                    code = int(get_property(cv2.CAP_PROP_FOURCC))
                    fourcc = "".join(chr((code >> (8 * index)) & 0xFF) for index in range(4))
                    LOGGER.info("[CAMERA] FourCC: %r | Resolution: %dx%d | Negotiated FPS: %.1f",
                                fourcc, int(get_property(cv2.CAP_PROP_FRAME_WIDTH)),
                                int(get_property(cv2.CAP_PROP_FRAME_HEIGHT)), self._actual_fps or 0.0)
                except (ValueError, TypeError, OverflowError):
                    LOGGER.warning("Camera driver did not report valid negotiated properties")

            warmed_frames = 0
            while warmed_frames < self.warmup_frames:
                if self._stop_event.is_set():
                    return
                ok, warmup_frame = capture.read()
                if (
                    ok
                    and isinstance(warmup_frame, np.ndarray)
                    and warmup_frame.size > 0
                    and warmup_frame.dtype == np.uint8
                    and warmup_frame.ndim in (2, 3)
                ):
                    warmed_frames += 1
                    self._ready_event.set()
                    continue

                self._capture_failures += 1
                if time.monotonic() >= self._startup_deadline:
                    raise TimeoutError(
                        f"camera {self.camera_id!r} warmup timed out after "
                        f"{warmed_frames}/{self.warmup_frames} frames"
                    )
                time.sleep(0.02)

            # Only streaming reads may need the emergency release helper.
            # During negotiation and warm-up the producer exclusively owns
            # the handle. A timed-out start must never race release() against
            # a native property call. The finally block handles late returns.
            with self._state_lock:
                if self._stop_event.is_set():
                    return
                self._capture = capture
            self._ready_event.set()
            if self.warmup_frames:
                del warmup_frame

            while not self._stop_event.is_set():
                read_started = time.perf_counter()
                read_started_ns = self._monotonic_ns()
                ok, raw_frame = capture.read()
                self._capture_read_ms = (time.perf_counter() - read_started) * 1000.0
                if self._stop_event.is_set():
                    break
                timestamp_ns = self._monotonic_ns()
                if not ok or not isinstance(raw_frame, np.ndarray) or raw_frame.size == 0:
                    self._capture_failures += 1
                    if self._failure_backoff_s:
                        self._stop_event.wait(self._failure_backoff_s)
                    continue
                if raw_frame.dtype != np.uint8 or raw_frame.ndim not in (2, 3):
                    self._capture_failures += 1
                    continue

                record = TimestampedFrame(
                    camera_id=self.camera_id,
                    frame_index=self._frame_index,
                    timestamp_ns=timestamp_ns,
                    frame_buffer=raw_frame,
                    health_meta={
                        "read_started_ns": read_started_ns,
                        "camera_session": self._session,
                        "capture_failures": self._capture_failures,
                        "backpressure_drops": self._backpressure_drops,
                        "capture_read_ms": self._capture_read_ms,
                    },
                )
                self._frame_index += 1
                if frame_is_fresh(record, self._monotonic_ns()):
                    self._publish_latest(record)
        except BaseException as error:
            self._startup_error = error
            self._ready_event.set()
        finally:
            if capture is not None:
                self._release_capture_once(capture)
            with self._state_lock:
                self._capture = None
            self._ready_event.set()

    def _publish_latest(self, frame: TimestampedFrame) -> None:
        with self._latest_lock:
            self._latest_frame = frame
            self._capture_timestamps_ns.append(frame.timestamp_ns)
        try:
            self._frames.put_nowait(frame)
            return
        except queue.Full:
            pass

        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass
        else:
            self._backpressure_drops += 1
        self._frames.put_nowait(frame)

    def get_frame(self, *, timeout: float = 0.0) -> TimestampedFrame | None:
        """Return one available frame; the default call never blocks."""
        if timeout < 0:
            raise ValueError("timeout must be non-negative")
        deadline = time.monotonic() + timeout
        while self.is_running:
            try:
                frame = self._frames.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if (self.is_running and frame.health_meta.get("camera_session") == self._session
                    and frame_is_fresh(frame, self._monotonic_ns())):
                return frame
            if time.monotonic() >= deadline:
                break
        return None

    def peek_latest_frame(self) -> TimestampedFrame | None:
        """Return the current RAM-only frame without draining the vision queue."""
        with self._latest_lock:
            frame = self._latest_frame
            return frame if (
                self.is_running and frame_is_fresh(frame, self._monotonic_ns())
                and frame.health_meta.get("camera_session") == self._session
            ) else None

    def _release_capture_once(self, capture: VideoCaptureLike) -> None:
        """Claim the native handle before releasing, avoiding concurrent double release."""
        with self._release_lock:
            if self._released_capture is capture:
                return
            self._released_capture = capture
        try:
            capture.release()
        except Exception as error:
            self._release_error = error
            LOGGER.exception("Camera %r handle release failed", self.camera_id)

    def stop(self, *, timeout: float = 2.0) -> None:
        """Stop within one total deadline, including an emergency handle release.

        Normal reads exit cooperatively and release in the producer's finally.
        A stuck native read is interrupted by one release helper. A hung driver
        is reported rather than blocking the caller beyond its join deadline.
        """
        if not np.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be non-negative and finite")
        deadline = time.monotonic() + timeout
        self.request_stop()
        with self._state_lock:
            thread = self._thread
        if thread is threading.current_thread():
            raise RuntimeError("a camera producer cannot join itself")
        if thread is not None:
            thread.join(min(0.5, timeout / 2.0))

        with self._state_lock:
            capture = self._capture if self._capture is not None else self._released_capture
            if capture is not None and (
                (thread is not None and thread.is_alive()) or self._release_error is not None
            ) and (self._release_thread is None or not self._release_thread.is_alive()):
                if self._release_error is not None:
                    self._released_capture = None
                    self._release_error = None
                self._release_thread = threading.Thread(
                    target=self._release_capture_once, args=(capture,),
                    name=f"camera-release-{self.camera_id}", daemon=True,
                )
                self._release_thread.start()
            release_thread = self._release_thread

        for pending in (thread, release_thread):
            if pending is not None:
                pending.join(max(0.0, deadline - time.monotonic()))
        if any(pending is not None and pending.is_alive() for pending in (thread, release_thread)):
            raise TimeoutError(f"camera {self.camera_id!r} did not stop cleanly")
        if self._release_error is not None:
            raise RuntimeError(f"camera {self.camera_id!r} handle release failed") from self._release_error
        with self._state_lock:
            self._thread = None
            self._release_thread = None
            self._released_capture = None
            self._clear_frames()

    def _clear_frames(self) -> None:
        """Discard both caches while no previous producer can publish."""
        with self._latest_lock:
            self._latest_frame = None
            self._capture_timestamps_ns.clear()
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                break

    @property
    def shutdown_complete(self) -> bool:
        """Observe late native completion without joining or attempting another release."""
        with self._state_lock:
            return (
                self._stop_event.is_set()
                and not any(t and t.is_alive() for t in (self._thread, self._release_thread))
                and self._release_error is None
            )

    def request_stop(self, *, deadline: float | None = None) -> None:
        """Signal shutdown without blocking the calling thread."""
        if deadline is not None:
            # A cancelled start() also joins the producer. Its warmup budget
            # must not extend the owning pipeline's shutdown deadline.
            self._startup_deadline = min(self._startup_deadline, deadline)
        self._stop_event.set()
        self._ready_event.set()

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop_event.is_set()

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def capture_failures(self) -> int:
        return self._capture_failures

    @property
    def backpressure_drops(self) -> int:
        return self._backpressure_drops

    @property
    def actual_fps(self) -> float | None:
        """Backend-reported FPS, or None when the driver does not report it."""
        return self._actual_fps

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def capture_read_ms(self) -> float:
        return self._capture_read_ms

    @property
    def capture_fps(self) -> float:
        """Measured acquisition rate, distinct from the driver's FPS claim."""
        with self._latest_lock:
            timestamps = self._capture_timestamps_ns
            if len(timestamps) < 2:
                return 0.0
            elapsed_ns = timestamps[-1] - timestamps[0]
            return (len(timestamps) - 1) * 1e9 / elapsed_ns if elapsed_ns > 0 else 0.0

    @property
    def last_error(self) -> BaseException | None:
        """Expose a background capture failure to the consumer loop."""
        return self._startup_error

    def __enter__(self: _CameraWorkerT) -> _CameraWorkerT:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()


__all__ = ["CameraWorker", "CaptureFactory", "CaptureSource", "CaptureThread", "VideoCaptureLike"]
