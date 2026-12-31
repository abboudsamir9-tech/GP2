"""PyQt5 dashboard and background end-to-end pipeline worker."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QCloseEvent
from PyQt5.QtWidgets import (
    QBoxLayout,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QShortcut,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from asl_stereo.capture import CameraWorker, DropReason, Synchronizer, SyncWatchdog
from asl_stereo.contracts import TimestampedFrame
from asl_stereo.contracts.frames import FRAME_FRESHNESS_NS, frame_is_fresh, frame_origin_ns
from asl_stereo.landmarks import PoseHandsExtractor, draw_asl_overlay
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import ModelArtifactError, load_class_map
from asl_stereo.models.feature_alignment import align_feature_window
from asl_stereo.models.inference import InvalidModelOutput
from asl_stereo.preprocessing import (
    GestureSegmenter,
    GestureState,
    PreprocessingPipeline,
    clip_feature_windows,
)
from asl_stereo.stereo import StereoCalibration, StereoMatcher
from asl_stereo.translation.confidence_filter import ConfidenceFilter

from .qt_messages import map_telemetry, prediction_text
from .text_ticker import TranslationTicker
from .theme import ACTIVE, DANGER, MUTED, THEME, WARNING, button, icon, label
from .video_widget import VideoWidget

if TYPE_CHECKING:
    from .attempt_diagnostics import Attempt, Diagnostics

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAMERA_INDICES = (0, 1, 2)
CAMERA_RESOLUTION = (640, 480)
CAMERA_FPS = 30.0
CAMERA_TIMEOUT_S = 5.0
SYNC_STALE_MS = 500
PAIR_FALLBACK_S = 3.0
PREVIEW_STALE_S = FRAME_FRESHNESS_NS / 1e9
SIDE_RETRY_S = 1.0
GUI_MIN_CONFIDENCE = 0.35
DISPLAY_INTERVAL_S = 1.0 / 60.0
SHUTDOWN_TIMEOUT_S = 6.0
SHUTDOWN_FAILURE = (
    "Shutdown failed: camera or vision cleanup incomplete. "
    "Start disabled. Press Stop or close again to check for release."
)

def _valid_bgr(image: np.ndarray) -> bool:
    return (
        isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
        and image.shape[2] == 3 and image.size > 0
    )


def _fresh_bgr(
    frame: TimestampedFrame | None, now_ns: int, max_age_ns: int = FRAME_FRESHNESS_NS,
) -> bool:
    return frame_is_fresh(frame, now_ns, max_age_ns) and _valid_bgr(frame.frame_buffer)


def _append_observation(
    segmenter: GestureSegmenter, coordinates: np.ndarray, extractor: PoseHandsExtractor,
    side_extractor: PoseHandsExtractor | None = None,
) -> np.ndarray | None:
    """Keep coordinate-only sources compatible and pass through detector evidence."""
    if (getattr(extractor, "last_hand_candidate", False)
            or getattr(side_extractor, "last_hand_candidate", False)):
        return segmenter.append(coordinates, hand_candidate=True)
    return segmenter.append(coordinates)


@dataclass(slots=True)
class RuntimeSettings:
    front_camera_index: int = 0
    side_camera_index: int = 1
    confidence_threshold: float = 0.75
    stereo_enabled: bool = False  # Dual-camera display requested; fusion requires calibration.


class PipelineWorker(QThread):
    """Own and run every blocking or compute-heavy pipeline component."""

    frames_ready = pyqtSignal(np.ndarray, np.ndarray)
    prediction_ready = pyqtSignal(str, float, float)
    telemetry_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        settings: RuntimeSettings,
        *,
        inference_engine: InferenceEngine | None = None,
        diagnostics: Diagnostics | None = None,
        calibration: StereoCalibration | None = None,
        camera_factory: Callable[..., CameraWorker] = CameraWorker,
        extractor_factory: Callable[..., PoseHandsExtractor] = PoseHandsExtractor,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = replace(settings)
        self.inference_engine = inference_engine
        self.diagnostics = diagnostics
        self.calibration = calibration  # Load disk calibration after front-camera discovery.
        self._provided_calibration = calibration
        self._monotonic_ns = monotonic_ns
        self._fallback_reason = ""
        self._last_sync_state: str | None = None
        self._camera_factory = camera_factory
        self._extractor_factory = extractor_factory
        self._stop_event = threading.Event()
        self._resource_lock = threading.RLock()
        self.shutdown_deadline: float | None = None
        self._pending_vision: threading.Thread | None = None
        self._recovery_thread: threading.Thread | None = None
        self._front_camera: CameraWorker | None = None
        self._side_camera: CameraWorker | None = None
        self._recognition_side: CameraWorker | None = None
        self._side_generation = 0
        self._side_initial_frame: TimestampedFrame | None = None
        self._side_preview_stale = False
        # Retain handles even while start() is negotiating a device, or after
        # a failed stop, until cleanup actually succeeds.
        self._owned_cameras: list[CameraWorker] = []
        self._threshold_lock = threading.Lock()
        self._confidence_threshold = max(settings.confidence_threshold, GUI_MIN_CONFIDENCE)
        self._frame_mailbox_lock = threading.Lock()
        self._latest_frames: tuple[np.ndarray, np.ndarray] | None = None
        self._latest_preview_sources: tuple[CameraWorker | None, CameraWorker | None] | None = None
        self._latest_preview_deadlines: tuple[int | None, int | None] = (None, None)
        self._uses_preview_mailbox = False
        self._frame_signal_pending = False
        self._overlay_lock = threading.Lock()
        self._front_overlay_results: Any = None
        self._side_overlay_results: Any = None
        self._front_overlay_deadline = 0
        self._side_overlay_deadline = 0
        self._side_overlay_camera: CameraWorker | None = None
        self._extraction_times: deque[float] = deque(maxlen=45)
        self._extraction_fps = 0.0
        self._last_telemetry_at = 0.0
        self._last_gesture_state: str | None = None
        self._last_side_available: bool | None = None
        self._last_console_at = 0.0
        self._last_confirmed_confidence = 0.0
        self._last_inference_latency_ms = 0.0

    def update_confidence_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence threshold must be in [0, 1]")
        with self._threshold_lock:
            self._confidence_threshold = max(value, GUI_MIN_CONFIDENCE)

    def consume_latest_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Consume the coalesced newest UI frame pair and acknowledge delivery."""
        preview = self.consume_preview()
        return preview[0] if preview is not None else None

    def consume_preview(self):
        """Deliver a bounded mailbox with capture deadlines and source identities."""
        with self._frame_mailbox_lock:
            frames = self._latest_frames
            sources = self._latest_preview_sources
            deadlines = self._latest_preview_deadlines
            self._latest_frames = None
            self._latest_preview_sources = None
            self._latest_preview_deadlines = (None, None)
            self._frame_signal_pending = False
        if frames is None:
            return None
        if sources is not None:
            now_ns = self._monotonic_ns()
            with self._resource_lock:
                current = (self._front_camera, self._side_camera)
            empty = np.empty((0, 0, 3), dtype=np.uint8)
            frames = tuple(
                frame if source is active and source is not None and source.is_running
                and deadline is not None and now_ns < deadline else empty
                for frame, source, active, deadline in zip(frames, sources, current, deadlines)
            )
        return frames, deadlines, sources is not None

    def _publish_frames(
        self, front: np.ndarray, side: np.ndarray, *, sources=None, deadlines=(None, None)
    ) -> None:
        """Keep at most one pending Qt frame event and one latest frame pair."""
        should_emit = False
        with self._frame_mailbox_lock:
            self._latest_frames = (front, side)
            self._latest_preview_sources = sources
            self._latest_preview_deadlines = deadlines
            if sources is not None:
                self._uses_preview_mailbox = True
            if not self._frame_signal_pending:
                self._frame_signal_pending = True
                should_emit = True
        if should_emit:
            self.frames_ready.emit(front, side)

    @pyqtSlot()
    def stop(self) -> None:
        """The first cancellation starts the single budget, including startup."""
        with self._resource_lock:
            if self.shutdown_deadline is not None:
                return
            self.shutdown_deadline = time.monotonic() + SHUTDOWN_TIMEOUT_S
            self._stop_event.set()
            cameras = tuple(self._owned_cameras)
        self.requestInterruption()
        for camera in cameras:
            request_stop = getattr(camera, "request_stop", None)
            if isinstance(camera, CameraWorker):
                camera.request_stop(deadline=self.shutdown_deadline)
            elif callable(request_stop):
                request_stop()

    def _open_camera(
        self, index: int, camera_id: str
    ) -> tuple[CameraWorker, TimestampedFrame]:
        with self._resource_lock:
            if any(getattr(item, "camera_id", None) == camera_id for item in self._owned_cameras):
                raise RuntimeError(f"Previous {camera_id} camera cleanup is incomplete")
        camera = self._camera_factory(
            index,
            camera_id=camera_id,
            resolution=CAMERA_RESOLUTION,
            target_fps=CAMERA_FPS,
        )
        with self._resource_lock:
            if self._stop_event.is_set():
                raise RuntimeError("camera startup cancelled")
            self._owned_cameras.append(camera)
        try:
            if self._stop_event.is_set():
                raise RuntimeError("camera startup cancelled")
            camera.start(timeout=CAMERA_TIMEOUT_S)
            if self._stop_event.is_set():
                camera.request_stop()
                raise RuntimeError("camera startup cancelled")
            deadline = time.monotonic() + 1.5
            first_frame = None
            while not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                candidate = camera.get_frame(timeout=min(remaining, 0.1))
                if _fresh_bgr(candidate, self._monotonic_ns()):
                    first_frame = candidate
                    break
                if not camera.is_running:
                    break
                self._stop_event.wait(0.001)
            if first_frame is None:
                raise RuntimeError("no fresh non-empty BGR frame after warmup")
            if not camera.is_running:
                raise RuntimeError(f"capture stopped: {camera.last_error!r}")
            achieved_fps = camera.actual_fps
            height, width = first_frame.frame_buffer.shape[:2]
            print(
                f"[GUI INFO] Opened {camera_id} camera at index {index} "
                f"({width}x{height}, reported {achieved_fps or 0.0:.1f} FPS)",
                flush=True,
            )
            return camera, first_frame
        except Exception:
            if not self._stop_event.is_set():
                try:
                    camera.stop()
                except Exception:
                    LOGGER.debug("Camera cleanup failed", exc_info=True)
                else:
                    with self._resource_lock:
                        self._owned_cameras.remove(camera)
            raise

    def _load_default_engine(self) -> None:
        if self.inference_engine is not None:
            return
        import torch

        # INT8 LSTM latency rises sharply when Torch oversubscribes the CPU
        # alongside MediaPipe and the independent camera producer.
        torch.set_num_threads(1)
        class_map = load_class_map(PROJECT_ROOT / "configs" / "class_map.json")
        failures: list[str] = []
        last_error: ModelArtifactError | None = None
        for artifact in (
            PROJECT_ROOT / "weights" / "optimized_model.pt",
            PROJECT_ROOT / "weights" / "best_model.pth",
        ):
            try:
                engine = InferenceEngine(
                    SignSequenceClassifier(num_classes=len(class_map)),
                    class_map,
                    checkpoint_path=artifact,
                )
                if isinstance(engine.model, torch.jit.ScriptModule):
                    # The first two scripted calls pay for profiling and graph
                    # optimization. Run them here on the loader thread, before
                    # capture starts, without entering the translation path.
                    sample = torch.zeros(1, 45, 138, dtype=torch.float32)
                    for _ in range(2):
                        if self._stop_event.is_set():
                            return
                        try:
                            engine.predict(sample)
                        except InvalidModelOutput as error:
                            raise ModelArtifactError(f"Invalid warm-up result: {error}") from error
                    engine.last_latency_ms = None
                self.inference_engine = engine
                if self.diagnostics is not None:
                    self.diagnostics.model_loaded(artifact, engine.feature_alignment_enabled)
            except ModelArtifactError as error:
                last_error = error
                failures.append(f"{artifact}: {error}")
                LOGGER.warning("Model artifact unavailable: %s (%s)", artifact, error)
                continue
            if failures:
                LOGGER.warning("Using fallback model: %s", artifact)
            print(f"[GUI INFO] Loaded model: {artifact}", flush=True)
            return
        raise RuntimeError("No usable model artifact. " + "; ".join(failures)) from last_error

    def _single_camera(
        self, reason: str, *, keep_preview: bool = False,
        expected_camera: CameraWorker | None = None,
    ) -> bool:
        with self._resource_lock:
            if expected_camera is not None and (
                self._side_camera is not None and self._side_camera is not expected_camera
            ):
                return False
            self._fallback_reason = reason
            if not keep_preview:
                self._side_camera = None
                self._recognition_side = None
                self._side_initial_frame = None
        if self.settings.stereo_enabled:
            LOGGER.warning("Single-camera fallback: %s", reason)
        self.telemetry_ready.emit({
            "single_camera": True, "side_preview_available": keep_preview,
            "fallback_reason": reason, "confidence": self._last_confirmed_confidence,
        })
        return True

    def _lose_side(self, camera: CameraWorker, reason: str, *, keep_preview: bool = False) -> None:
        if self._single_camera(reason, keep_preview=keep_preview, expected_camera=camera):
            if not keep_preview:
                camera.request_stop()

    def _open_side_camera(
        self, front_index: int, front: TimestampedFrame
    ) -> tuple[CameraWorker | None, TimestampedFrame | None]:
        """Open a dual preview independently of the calibrated recognition path."""
        side_index = self.settings.side_camera_index
        if not self.settings.stereo_enabled:
            self._single_camera("Stereo disabled")
            return None, None
        if side_index == front_index:
            self._single_camera(f"Both views use camera {front_index}. Select different cameras.")
            return None, None
        try:
            camera, frame = self._open_camera(side_index, "side")
        except Exception as error:
            self._single_camera(f"Side camera {side_index} unavailable: {error}")
            return None, None
        size = front.frame_buffer.shape[1::-1]
        calibration = self._provided_calibration
        reason = ""
        if frame.frame_buffer.shape[1::-1] != size:
            reason = f"Side camera {side_index} resolution differs from front camera"
        else:
            try:
                if calibration is None:
                    calibration = StereoCalibration.for_camera_pair(
                        PROJECT_ROOT / "configs" / "calibration_params.json",
                        (front_index, side_index), size,
                    )
                elif calibration.source_path is not None or calibration.camera_pair is not None:
                    calibration.check_pair((front_index, side_index), size)
            except FileNotFoundError:
                reason = "Stereo calibration unavailable: calibration_params.json missing"
            except (OSError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
                reason = f"Invalid stereo calibration: {error}"
        if not reason and not calibration.available:
            reason = "Stereo calibration unavailable"
        with self._resource_lock:
            if self._stop_event.is_set():
                return None, None
            self.calibration = calibration
            self._side_camera = camera
            self._side_generation += 1
            self._recognition_side = None if reason else camera
            self._side_initial_frame = None if reason else frame
            self._side_preview_stale = False
        if reason:
            self._single_camera(reason, keep_preview=True)
            return None, None
        return camera, frame

    def _recover_side_camera(self, front_index: int, first_front: TimestampedFrame) -> None:
        """Retry one side handle at a time without blocking primary recognition."""
        last_live_at = time.monotonic()
        previous = None
        while not self._stop_event.wait(SIDE_RETRY_S):
            with self._resource_lock:
                camera = self._side_camera
                front = self._front_camera
            now = time.monotonic()
            if camera is not previous:
                last_live_at = now
                previous = camera
            if camera is not None:
                if camera.is_running and _fresh_bgr(
                    camera.peek_latest_frame(), self._monotonic_ns()
                ):
                    last_live_at = now
                    continue
                if camera.is_running and now - last_live_at < PAIR_FALLBACK_S:
                    continue
                with self._resource_lock:
                    if self._side_camera is camera:
                        self._side_camera = None
                        self._recognition_side = None
                        self._side_initial_frame = None
                        self._fallback_reason = (
                            f"Side camera {self.settings.side_camera_index} stopped delivering frames"
                        )
            # Retry only after every earlier side handle is fully released.
            with self._resource_lock:
                retired = [item for item in self._owned_cameras if item is not front]
            for item in retired:
                try:
                    item.stop()
                except Exception:
                    LOGGER.debug("Side camera cleanup pending", exc_info=True)
                    break
                with self._resource_lock:
                    self._owned_cameras.remove(item)
            else:
                if self._stop_event.is_set():
                    return
                current_front = front.peek_latest_frame() if front is not None else None
                self._open_side_camera(front_index, current_front or first_front)

    def run(self) -> None:
        front_camera: CameraWorker | None = None
        side_camera: CameraWorker | None = None
        vision_thread: threading.Thread | None = None
        try:
            self._load_default_engine()
            candidates = [self.settings.front_camera_index]
            if self.settings.stereo_enabled:
                candidates = list(dict.fromkeys((*candidates, *CAMERA_INDICES)))
            camera_failures: list[str] = []
            first_front = None
            selected_front = None
            for index in candidates:
                for attempt in (1, 2):
                    if self._stop_event.is_set():
                        return
                    try:
                        front_camera, first_front = self._open_camera(index, "front")
                    except Exception as error:
                        reason = error.__cause__ or error
                        if isinstance(reason, TimeoutError) and attempt == 1:
                            print(f"[GUI WARNING] Camera index {index} timed out; retrying", flush=True)
                            continue
                        camera_failures.append(f"index {index}: {reason}")
                        print(f"[GUI WARNING] Front camera index {index}: {reason}", flush=True)
                        break
                    selected_front = index
                    break
                if front_camera is not None:
                    break
            if front_camera is None:
                raise RuntimeError("No working front camera. " + "; ".join(camera_failures))
            with self._resource_lock:
                self._front_camera = front_camera

            side_camera, first_side = self._open_side_camera(selected_front, first_front)
            with self._resource_lock:
                self._side_initial_frame = None  # Passed directly to the initial vision loop.

            if self._stop_event.is_set():
                return

            vision_thread = threading.Thread(
                target=self._vision_loop,
                args=(front_camera, side_camera, first_front, first_side),
                name="asl-vision-worker",
                daemon=True,
            )
            vision_thread.start()
            if self.settings.stereo_enabled and self.settings.side_camera_index != selected_front:
                self._recovery_thread = threading.Thread(
                    target=self._recover_side_camera, args=(selected_front, first_front),
                    name="asl-side-recovery", daemon=True,
                )
                self._recovery_thread.start()
            self._display_loop(front_camera)
        except Exception as error:
            if not self._stop_event.is_set():
                LOGGER.exception("GUI pipeline failed")
                print(f"[GUI ERROR] {type(error).__name__}: {error}", flush=True)
                self.error_occurred.emit(f"{type(error).__name__}: {error}")
        finally:
            self._shutdown_resources(vision_thread)

    @property
    def cleanup_complete(self) -> bool:
        """Only inspect retained children once the parent has actually joined."""
        if self.isRunning() or not self.wait(0):
            return False
        if self._pending_vision is not None and self._pending_vision.is_alive():
            return False
        if self._recovery_thread is not None and self._recovery_thread.is_alive():
            return False
        return all(
            isinstance(camera, CameraWorker) and camera.shutdown_complete
            for camera in self._owned_cameras
        )

    def _shutdown_resources(self, vision_thread: threading.Thread | None) -> None:
        """Join once off the UI thread. Retain unfinished children on failure."""
        self.stop()
        deadline = self.shutdown_deadline
        assert deadline is not None
        def stop_camera(camera, timeout: float) -> bool:
            try:
                if isinstance(camera, CameraWorker):
                    camera.stop(timeout=timeout)
                else:
                    camera.stop()  # Compatible injected camera adapters.
                return True
            except Exception as error:
                LOGGER.debug("Camera shutdown pending: %s", error, exc_info=True)
                return False

        # The recovery thread only opens/stops side handles. Give the primary
        # its release opportunity even if a native side open is still blocked.
        with self._resource_lock:
            front = self._front_camera
        if front is not None and stop_camera(front, max(0.0, deadline - time.monotonic())):
            with self._resource_lock:
                self._owned_cameras.remove(front)
        if self._recovery_thread is not None:
            self._recovery_thread.join(max(0.0, deadline - time.monotonic()))
        recovery_pending = self._recovery_thread is not None and self._recovery_thread.is_alive()
        with self._resource_lock:
            pending_cameras = [
                camera for camera in self._owned_cameras
                if camera is not front and not recovery_pending
            ]
        for camera in pending_cameras:
            if stop_camera(camera, max(0.0, deadline - time.monotonic())):
                with self._resource_lock:
                    self._owned_cameras.remove(camera)
        if vision_thread is not None:
            vision_thread.join(max(0.0, deadline - time.monotonic()))
        self._pending_vision = vision_thread if vision_thread and vision_thread.is_alive() else None
        with self._resource_lock:
            self._front_camera = None
            self._side_camera = None
            self._recognition_side = None
            self._side_initial_frame = None
        if self._owned_cameras or self._pending_vision is not None or recovery_pending:
            LOGGER.error("Shutdown failed: camera or vision cleanup incomplete")
            self.error_occurred.emit(SHUTDOWN_FAILURE)
        with self._frame_mailbox_lock:
            self._latest_frames = None
            self._latest_preview_sources = None
            self._latest_preview_deadlines = (None, None)
            self._frame_signal_pending = False
        with self._overlay_lock:
            self._front_overlay_results = None
            self._side_overlay_results = None
            self._side_overlay_camera = None

    def _vision_loop(
        self,
        front_camera: CameraWorker,
        side_camera: CameraWorker | None,
        first_front: TimestampedFrame,
        first_side: TimestampedFrame | None,
    ) -> None:
        front_extractor: PoseHandsExtractor | None = None
        side_extractor: PoseHandsExtractor | None = None
        try:
            front_extractor = self._extractor_factory()
            side_extractor = self._extractor_factory() if side_camera is not None else None
            synchronizer = Synchronizer(
                front_camera_id="front", side_camera_id="side", monotonic_ns=self._monotonic_ns,
            )
            watchdog = SyncWatchdog(purge_callback=synchronizer.purge)
            matcher = StereoMatcher(self.calibration, fallback_scope="frame")
            preprocessor = PreprocessingPipeline()
            segmenter = GestureSegmenter()
            diagnostics = self.diagnostics
            frame_count = 0
            fps_started = time.perf_counter()
            last_front_time = time.monotonic()
            last_pair_time = last_front_time
            last_side_time = last_front_time
            previous_sync_rejects = 0
            recovery_candidate = None

            while not self._stop_event.is_set():
                if diagnostics is not None:
                    diagnostics.tick(segmenter, self._monotonic_ns())
                segmenter.expire_capture(self._monotonic_ns())
                if not front_camera.is_running:
                    raise RuntimeError(f"front camera stopped: {front_camera.last_error!r}")
                with self._resource_lock:
                    current_side = self._side_camera
                    candidate = self._recognition_side
                if side_camera is not None and (
                    not side_camera.is_running or not self._side_is_current(side_camera)
                ):
                    self._lose_side(side_camera, f"Side camera {self.settings.side_camera_index} stopped")
                    side_camera = None
                    first_side = None
                    if side_extractor is not None:
                        side_extractor.close()
                        side_extractor = None
                    synchronizer.purge()
                    segmenter.interrupt()
                if side_camera is None:
                    if current_side is not None and not current_side.is_running:
                        self._lose_side(current_side, f"Side camera {self.settings.side_camera_index} stopped")
                    front_frame = self._take_fresh_frame(front_camera, first_front)
                    first_front = None
                    if front_frame is None:
                        if time.monotonic() - last_front_time > CAMERA_TIMEOUT_S:
                            raise RuntimeError("front camera stopped delivering frames")
                        continue
                    last_front_time = time.monotonic()
                    if candidate is not recovery_candidate:
                        synchronizer.purge()
                        recovery_candidate = candidate
                    if candidate is not None and candidate.is_running:
                        pair = synchronizer.add_front(front_frame)
                        with self._resource_lock:
                            recovered = None
                            if candidate is self._recognition_side:
                                recovered = self._side_initial_frame
                                self._side_initial_frame = None
                        recovered = self._take_fresh_frame(candidate, recovered, timeout=0.0)
                        if recovered is not None:
                            pair = synchronizer.add_side(recovered) or pair
                        if pair is not None and self._pair_fresh(pair):
                            with self._resource_lock:
                                eligible = candidate is self._recognition_side
                                calibration = self.calibration
                            if eligible:
                                side_camera = candidate
                                side_extractor = self._extractor_factory()
                                matcher = StereoMatcher(calibration, fallback_scope="frame")
                                segmenter.interrupt()
                                last_pair_time = last_side_time = time.monotonic()
                                self._process_pair(
                                    pair, front_extractor, side_extractor, matcher, preprocessor,
                                    segmenter, watchdog, frame_count, fps_started, side_camera,
                                )
                                frame_count += 1
                                continue
                    self._process_single_frame(
                        front_frame, front_extractor, preprocessor,
                        segmenter, frame_count, fps_started,
                    )
                    frame_count += 1
                    continue

                pairs = []
                front_frame = self._take_fresh_frame(front_camera, first_front)
                first_front = None
                if front_frame is not None:
                    last_front_time = time.monotonic()
                    pair = synchronizer.add_front(front_frame)
                    if pair is not None:
                        pairs.append(pair)
                side_frame = self._take_fresh_frame(side_camera, first_side)
                first_side = None
                if side_frame is not None:
                    last_side_time = time.monotonic()
                    pair = synchronizer.add_side(side_frame)
                    if pair is not None:
                        pairs.append(pair)

                new_rejects = synchronizer.sync_rejects - previous_sync_rejects
                for _ in range(max(0, new_rejects)):
                    watchdog.record_frame(DropReason.SYNC_REJECT)
                previous_sync_rejects = synchronizer.sync_rejects

                pairs = [pair for pair in pairs if self._pair_fresh(pair)]
                for pair in pairs:
                    if not self._pair_fresh(pair) or not self._side_is_current(side_camera):
                        continue
                    last_pair_time = time.monotonic()
                    watchdog.record_frame()
                    watchdog.next_pair_index()
                    self._process_pair(
                        pair, front_extractor, side_extractor, matcher,
                        preprocessor, segmenter, watchdog,
                        frame_count, fps_started, side_camera,
                    )
                    frame_count += 1

                if watchdog.should_purge():
                    watchdog.purge()
                    segmenter.interrupt()
                    previous_sync_rejects = synchronizer.sync_rejects
                if not pairs:
                    if time.monotonic() - last_front_time > CAMERA_TIMEOUT_S:
                        raise RuntimeError("front camera stopped delivering frames")
                    now = time.monotonic()
                    if now - last_pair_time >= PAIR_FALLBACK_S:
                        reason = (
                            f"Side camera {self.settings.side_camera_index} stopped delivering frames"
                            if now - last_side_time >= PAIR_FALLBACK_S
                            else f"No synchronized pairs for {PAIR_FALLBACK_S:g} seconds"
                        )
                        keep_preview = now - last_side_time < PAIR_FALLBACK_S
                        self._lose_side(side_camera, reason, keep_preview=keep_preview)
                        side_camera = None
                        if side_extractor is not None:
                            side_extractor.close()
                            side_extractor = None
                        synchronizer.purge()
                        segmenter.interrupt()
                    elif new_rejects or now - last_pair_time >= SYNC_STALE_MS / 1000:
                        # No pair means there is no measured delta to display.
                        self._publish_telemetry({
                            "sync_lost": True,
                            "fps": self._extraction_fps,
                            "confidence": self._last_confirmed_confidence,
                            "watchdog_drop_rate": watchdog.drop_rate,
                        })
        except Exception as error:
            if not self._stop_event.is_set():
                if self.diagnostics is not None:
                    self.diagnostics.interrupted()
                LOGGER.exception("Vision worker failed")
                self.error_occurred.emit(f"{type(error).__name__}: {error}")
                self._stop_event.set()
        finally:
            for extractor in (front_extractor, side_extractor):
                if extractor is not None:
                    extractor.close()

    def _take_fresh_frame(
        self, camera: CameraWorker, first: TimestampedFrame | None, *, timeout: float = 0.01,
    ) -> TimestampedFrame | None:
        record = first if _fresh_bgr(first, self._monotonic_ns()) else camera.get_frame(timeout=timeout)
        if camera.is_running and _fresh_bgr(record, self._monotonic_ns()):
            return record
        if record is not None and self.diagnostics is not None:
            self.diagnostics.drop("stale_or_invalid")
        return None

    def _display_loop(self, front_camera: CameraWorker) -> None:
        next_display_at = time.perf_counter()
        last_published = None
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        while not self._stop_event.is_set() and not self.isInterruptionRequested():
            now = time.perf_counter()
            if now < next_display_at and self._stop_event.wait(next_display_at - now):
                break
            next_display_at = max(next_display_at + DISPLAY_INTERVAL_S, time.perf_counter())
            front = front_camera.peek_latest_frame()
            with self._resource_lock:
                side_camera = self._side_camera
            side = side_camera.peek_latest_frame() if side_camera is not None else None
            now_ns = self._monotonic_ns()
            max_age_ns = int(PREVIEW_STALE_S * 1e9)
            if not getattr(front_camera, "is_running", True) or not _fresh_bgr(
                front, now_ns, max_age_ns
            ):
                front = None
            if side_camera is None or not side_camera.is_running or not _fresh_bgr(
                side, now_ns, max_age_ns
            ):
                side = None
            with self._resource_lock:
                if side_camera is not self._side_camera:
                    continue
                self._side_preview_stale = side is None
                side_generation = self._side_generation
            with self._overlay_lock:
                front_results = self._front_overlay_results if now_ns < self._front_overlay_deadline else None
                side_results = (
                    self._side_overlay_results if now_ns < self._side_overlay_deadline
                    and side_camera is self._side_overlay_camera else None
                )
            indexes = (
                (id(front_camera), front.frame_index, front.timestamp_ns) if front is not None else None,
                (side_generation, side.frame_index, side.timestamp_ns) if side is not None else None,
                id(front_results) if front is not None else None,
                id(side_results) if side is not None else None,
            )
            if indexes == last_published:
                continue
            last_published = indexes
            front_view = empty if front is None else _preview_overlay(front.frame_buffer, front_results)
            side_view = empty if side is None else _preview_overlay(side.frame_buffer, side_results)
            self._publish_frames(
                front_view, side_view, sources=(front_camera, side_camera),
                deadlines=tuple(
                    frame_origin_ns(frame) + max_age_ns if frame is not None else None
                    for frame in (front, side)
                ),
            )

    def _pair_fresh(self, pair) -> bool:
        now_ns = self._monotonic_ns()
        return _fresh_bgr(pair.front, now_ns) and _fresh_bgr(pair.side, now_ns)

    def _side_is_current(self, camera: CameraWorker) -> bool:
        with self._resource_lock:
            return camera.is_running and (
                self._front_camera is None or camera is self._recognition_side
            )

    def _process_pair(
        self,
        pair,
        front_extractor: PoseHandsExtractor,
        side_extractor: PoseHandsExtractor,
        matcher: StereoMatcher,
        preprocessor: PreprocessingPipeline,
        segmenter: GestureSegmenter,
        watchdog: SyncWatchdog,
        frame_count: int,
        fps_started: float,
        side_camera: CameraWorker | None = None,
    ) -> None:
        if not self._pair_fresh(pair) or (
            side_camera is not None and not self._side_is_current(side_camera)
        ):
            return
        with self._resource_lock:
            side_generation = self._side_generation
        size = matcher.calibration.image_size
        if size is not None and any(
            view.frame_buffer.shape[1::-1] != size for view in (pair.front, pair.side)
        ):
            # accept_capture sees the role change and interrupts once, so
            # persistent mismatches can still produce complete front signs.
            with self._resource_lock:
                changed = self._fallback_reason != "Camera resolution changed"
            if side_camera is not None and changed:
                self._lose_side(side_camera, "Camera resolution changed", keep_preview=True)
            self._process_single_frame(
                pair.front, front_extractor, preprocessor, segmenter, frame_count, fps_started,
            )
            return
        front_landmarks = front_extractor.process(
            pair.front.frame_buffer,
            timestamp_ns=pair.front.timestamp_ns,
            frame_index=pair.front.frame_index,
        )
        if not self._pair_fresh(pair) or (
            side_camera is not None and not self._side_is_current(side_camera)
        ):
            return
        side_landmarks = side_extractor.process(
            pair.side.frame_buffer,
            timestamp_ns=pair.side.timestamp_ns,
            frame_index=pair.side.frame_index,
        )
        if not self._pair_fresh(pair) or (
            side_camera is not None and not self._side_is_current(side_camera)
        ):
            return

        with self._overlay_lock:
            self._front_overlay_results = front_extractor.last_results
            self._side_overlay_results = side_extractor.last_results
            self._front_overlay_deadline = frame_origin_ns(pair.front) + FRAME_FRESHNESS_NS
            self._side_overlay_deadline = frame_origin_ns(pair.side) + FRAME_FRESHNESS_NS
            self._side_overlay_camera = side_camera

        front_pixels = _normalized_to_pixels(
            front_landmarks.coordinates, pair.front.frame_buffer.shape
        )
        side_pixels = _normalized_to_pixels(
            side_landmarks.coordinates, pair.side.frame_buffer.shape
        )
        fused = matcher.match(
            front_pixels,
            side_pixels,
            front_fallback=front_landmarks.coordinates,
        )
        if not self._pair_fresh(pair) or (
            side_camera is not None and not self._side_is_current(side_camera)
        ):
            return
        # A front-only sign can finish in its original space. Losing metric
        # coordinates mid-sign instead requires interruption and rearming.
        triangulated = fused.metric_for_recognition and not segmenter.recording_front
        if not segmenter.accept_capture(
            pair.front, pair.side, side_generation=side_generation, triangulated=triangulated,
        ):
            return
        coordinates = fused.coordinates if triangulated else front_landmarks.coordinates
        confidence = self._classify_gesture(
            _append_observation(segmenter, coordinates, front_extractor, side_extractor),
            preprocessor,
            timestamp_ns=max(pair.front.timestamp_ns, pair.side.timestamp_ns),
        )

        fps = self._record_extraction()
        tracking = bool(front_landmarks.hand_presence.any())
        self._publish_telemetry(
            {
                "fps": fps,
                "sync_delta_ms": pair.delta_t_ns / 1_000_000.0,
                "pair_deadline_ns": min(frame_origin_ns(pair.front), frame_origin_ns(pair.side))
                + FRAME_FRESHNESS_NS,
                "side_generation": side_generation if side_camera is not None else None,
                "watchdog_drop_rate": watchdog.drop_rate,
                "fusion_status": "Triangulated" if triangulated else "Fallback",
                "mediapipe_tracking": tracking,
                "confidence": confidence,
                "gesture_state": segmenter.state.value,
                "gesture_recording": segmenter.state is GestureState.RECORDING,
            }
        )

    def _process_single_frame(
        self,
        frame,
        front_extractor: PoseHandsExtractor,
        preprocessor: PreprocessingPipeline,
        segmenter: GestureSegmenter,
        frame_count: int,
        fps_started: float,
    ) -> None:
        diagnostics = self.diagnostics
        if not _fresh_bgr(frame, self._monotonic_ns()):
            if diagnostics is not None:
                diagnostics.drop("stale_or_invalid")
            return
        landmarks = front_extractor.process(
            frame.frame_buffer,
            timestamp_ns=frame.timestamp_ns,
            frame_index=frame.frame_index,
        )
        if not _fresh_bgr(frame, self._monotonic_ns()):
            if diagnostics is not None:
                diagnostics.drop("stale_or_invalid")
            return
        if not segmenter.accept_capture(frame):
            if diagnostics is not None:
                diagnostics.drop("capture_rejected")
            return
        with self._overlay_lock:
            self._front_overlay_results = front_extractor.last_results
            self._front_overlay_deadline = frame_origin_ns(frame) + FRAME_FRESHNESS_NS
            self._side_overlay_results = None
            self._side_overlay_camera = None

        attempt = None
        if diagnostics is not None:
            attempt = diagnostics.observe(frame.timestamp_ns, landmarks.coordinates)
        clip = _append_observation(segmenter, landmarks.coordinates, front_extractor)
        confidence = self._classify_gesture(
            clip, preprocessor, timestamp_ns=frame.timestamp_ns, attempt=attempt,
        )
        fps = self._record_extraction()
        with self._resource_lock:
            side_preview = self._side_camera
            stale = self._side_preview_stale and side_preview is not None
            fallback_reason = self._fallback_reason
        reason = (f"Side camera {self.settings.side_camera_index} stopped delivering frames"
                  if stale else fallback_reason)
        self._publish_telemetry(
            {
                "fps": fps,
                "sync_delta_ms": 0.0,
                "watchdog_drop_rate": 0.0,
                "fusion_status": "[SINGLE-CAMERA FALLBACK]",
                "single_camera": True,
                "side_preview_available": bool(side_preview and side_preview.is_running and not stale),
                "fallback_reason": reason,
                "mediapipe_tracking": bool(landmarks.hand_presence.any()),
                "confidence": confidence,
                "gesture_state": segmenter.state.value,
                "gesture_recording": segmenter.state is GestureState.RECORDING,
            }
        )

    def _record_extraction(self) -> float:
        now = time.perf_counter()
        self._extraction_times.append(now)
        if len(self._extraction_times) > 1:
            elapsed = self._extraction_times[-1] - self._extraction_times[0]
            if elapsed > 0:
                self._extraction_fps = (len(self._extraction_times) - 1) / elapsed
        return self._extraction_fps

    def _publish_telemetry(self, values: dict[str, Any]) -> None:
        now = time.perf_counter()
        with self._resource_lock:
            front_camera = self._front_camera
        capture_fps = front_camera.capture_fps if front_camera is not None else 0.0
        values["capture_fps"] = capture_fps
        values["extraction_fps"] = self._extraction_fps
        values["inference_latency_ms"] = self._last_inference_latency_ms
        # Loss and recovery must survive the normal 5 Hz telemetry throttle.
        state = ("single" if values.get("single_camera") else
                 "lost" if values.get("sync_lost") else "paired")
        # Preserve short waiting -> recording transitions between identical signs.
        gesture = values.get("gesture_state")
        side_available = values.get("side_preview_available")
        if (state != self._last_sync_state or gesture != self._last_gesture_state
                or side_available != self._last_side_available
                or now - self._last_telemetry_at >= 0.2):
            self.telemetry_ready.emit(values)
            self._last_sync_state = state
            self._last_gesture_state = gesture
            self._last_side_available = side_available
            self._last_telemetry_at = now
        if now - self._last_console_at >= 1.0:
            print(
                f"[Capture: {capture_fps:.1f} FPS | "
                f"Extraction: {self._extraction_fps:.1f} FPS | "
                f"Inference Latency: {self._last_inference_latency_ms:.1f} ms]",
                flush=True,
            )
            self._last_console_at = now

    def _classify_gesture(
        self,
        clip: np.ndarray | None,
        preprocessor: PreprocessingPipeline,
        *,
        timestamp_ns: int,
        attempt: Attempt | None = None,
    ) -> float:
        """Classify one finished sign and emit it if the model is sure enough.

        ``clip`` is ``None`` on every frame where no sign has just ended.  A
        finished clip goes through the same window builder as the training
        data, and the window scores are averaged exactly like the per-video
        vote used in evaluation.
        """
        if clip is None:
            return self._last_confirmed_confidence
        if self.inference_engine is None:
            raise RuntimeError("Inference engine is not initialized")
        import torch

        if attempt is None:
            windows = clip_feature_windows(clip, pipeline=preprocessor)
        else:
            windows = clip_feature_windows(
                clip, pipeline=preprocessor, diagnostics=attempt.completed_clip(len(clip)),
            )
        if len(windows) == 0:
            if attempt is not None:
                attempt.finish("windows", "zero_windows")
            print(
                "[GUI DEBUG] Sign ignored: tracking was lost for too long "
                f"({len(clip)} frames)",
                flush=True,
            )
            return self._last_confirmed_confidence
        tensor = torch.from_numpy(windows)
        if getattr(self.inference_engine, "feature_alignment_enabled", False):
            tensor = align_feature_window(tensor)
        try:
            results = [
                self.inference_engine.predict(window.unsqueeze(0)) for window in tensor
            ]
        except InvalidModelOutput as error:
            if attempt is not None:
                attempt.finish("inference", "invalid_model_output")
            LOGGER.warning("Ignoring gesture with invalid model output: %s", error)
            return self._last_confirmed_confidence
        probabilities = np.mean([result.probabilities for result in results], axis=0)
        latency_ms = float(sum(result.latency_ms for result in results))
        self._last_inference_latency_ms = latency_ms
        with self._threshold_lock:
            threshold = self._confidence_threshold
        labels = tuple(
            self.inference_engine.class_map[index]
            for index in range(len(self.inference_engine.class_map))
        )
        decision = ConfidenceFilter(
            confidence_threshold=threshold,
            margin_threshold=InferenceEngine.MIN_MARGIN,
        ).apply(
            probabilities,
            labels,
            inference_duration_ms=latency_ms,
            window_end_timestamp_ns=timestamp_ns,
        )
        if attempt is not None:
            attempt.decision(decision, labels, probabilities, threshold)
        print(
            f"[GUI DEBUG] Sign ({len(clip)} frames, {len(windows)} window(s)): "
            f"conf={decision.top1_confidence:.2f} "
            f"margin={decision.margin:.2f} latency={latency_ms:.1f}ms "
            f"status={'ACCEPTED' if decision.accepted else decision.rejection_reason}",
            flush=True,
        )
        if decision.accepted:
            self._last_confirmed_confidence = decision.top1_confidence
            if self.diagnostics is not None:
                self.diagnostics.deliveries.append(attempt)
            self.prediction_ready.emit(
                decision.label, decision.top1_confidence, latency_ms
            )
        return self._last_confirmed_confidence


class SettingsDialog(QDialog):
    def __init__(
        self,
        configuration: RuntimeSettings | MutableMapping[str, Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Runtime Settings")
        self.configuration = configuration
        self._original_values = {
            "stereo_enabled": bool(_config_get(configuration, "stereo_enabled")),
            "front_camera_index": int(_config_get(configuration, "front_camera_index")),
            "side_camera_index": int(_config_get(configuration, "side_camera_index")),
            "confidence_threshold": float(
                _config_get(configuration, "confidence_threshold")
            ),
        }

        self.front_camera_spin = QSpinBox(self)
        self.front_camera_spin.setRange(0, 32)
        self.front_camera_spin.setValue(int(_config_get(configuration, "front_camera_index")))
        self.side_camera_spin = QSpinBox(self)
        self.side_camera_spin.setRange(0, 32)
        self.side_camera_spin.setValue(int(_config_get(configuration, "side_camera_index")))
        self.camera_mode = QComboBox(self)
        self.camera_mode.addItems(["Single Camera", "Dual Cameras"])
        self.camera_mode.setCurrentIndex(int(bool(_config_get(configuration, "stereo_enabled"))))
        self.camera_mode.setAccessibleName("Camera Display Mode")
        self.confidence_slider = QSlider(Qt.Horizontal, self)
        self.confidence_slider.setRange(35, 100)
        self.confidence_slider.setValue(
            round(float(_config_get(configuration, "confidence_threshold")) * 100)
        )
        self.confidence_value = QSpinBox(self)
        self.confidence_value.setRange(self.confidence_slider.minimum(), self.confidence_slider.maximum())
        self.confidence_value.setSuffix("%")
        self.confidence_value.setValue(self.confidence_slider.value())
        self.confidence_value.setAccessibleName("Confidence threshold percentage")
        self.confidence_value.setKeyboardTracking(False)
        self.confidence_value.setMinimumWidth(88)

        form = QFormLayout(self)
        self.setStyleSheet(THEME)
        form.setContentsMargins(24, 20, 24, 20)
        form.setSpacing(16)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.addRow(label("Camera settings", "heading"))
        form.addRow("&Front camera index", self.front_camera_spin)
        form.addRow("Camera Display Mode", self.camera_mode)
        form.addRow("&Side camera index (45°)", self.side_camera_spin)
        self.side_camera_spin.setEnabled(self.camera_mode.currentIndex() == 1)
        self.camera_mode.currentIndexChanged.connect(
            lambda index: self.side_camera_spin.setEnabled(index == 1)
        )
        self.setTabOrder(self.front_camera_spin, self.camera_mode)
        self.setTabOrder(self.camera_mode, self.side_camera_spin)
        self.setTabOrder(self.side_camera_spin, self.confidence_slider)
        self.confidence_slider.setAccessibleName("Confidence threshold")
        self.setTabOrder(self.confidence_slider, self.confidence_value)
        help_text = label("Dual previews work without calibration. Stereo fusion requires calibration.")
        help_text.setWordWrap(True)
        form.addRow(help_text)
        form.addRow(label("Camera changes restart capture when running."))
        form.addRow(label("Recognition", "heading"))
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(self.confidence_slider)
        threshold_row.addWidget(self.confidence_value)
        form.addRow("Confidence threshold", threshold_row)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self
        )
        buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
        buttons.button(QDialogButtonBox.Ok).setText("Apply")
        for control in buttons.buttons():
            control.setMinimumHeight(44)
        form.addRow(buttons)

        self.front_camera_spin.valueChanged.connect(self._update_configuration)
        self.side_camera_spin.valueChanged.connect(self._update_configuration)
        self.confidence_slider.valueChanged.connect(self.confidence_value.setValue)
        self.confidence_value.valueChanged.connect(self.confidence_slider.setValue)
        self.confidence_slider.valueChanged.connect(self._update_configuration)
        self.camera_mode.currentIndexChanged.connect(self._update_configuration)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._update_configuration()

    @pyqtSlot()
    def _update_configuration(self) -> None:
        threshold = self.confidence_slider.value() / 100.0
        _config_set(self.configuration, "front_camera_index", self.front_camera_spin.value())
        _config_set(self.configuration, "side_camera_index", self.side_camera_spin.value())
        _config_set(self.configuration, "confidence_threshold", threshold)
        _config_set(self.configuration, "stereo_enabled", self.camera_mode.currentIndex() == 1)

    def reject(self) -> None:
        for key, value in self._original_values.items():
            _config_set(self.configuration, key, value)
        super().reject()


class MainWindow(QMainWindow):
    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        *,
        worker_factory: Callable[[RuntimeSettings], PipelineWorker] | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings or RuntimeSettings()
        self._worker_factory = worker_factory or (lambda value: PipelineWorker(value))
        self.worker: PipelineWorker | None = None
        self._last_confidence = 0.0
        self._display_times: deque[float] = deque(maxlen=60)
        self._display_fps = 0.0
        self._last_display_log_at = 0.0
        self._stopping = False
        self._close_requested = False
        self._restart_after_stop = False
        self._shutdown_timeout_reported = False
        self._shutdown_timer = QTimer(self)
        self._shutdown_timer.setInterval(50)
        self._shutdown_timer.timeout.connect(self._poll_shutdown)
        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setTimerType(Qt.PreciseTimer)
        self._sync_timer.timeout.connect(self._sync_expired)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setTimerType(Qt.PreciseTimer)
        self._preview_timer.timeout.connect(self._expire_previews)
        self._preview_deadlines: tuple[int | None, int | None] = (None, None)
        self._managed_preview = False
        self._pending_side_frame: np.ndarray | None = None
        self._pending_side_deadline = 0
        self._camera_telemetry: dict[str, Any] = {}
        self.setWindowTitle("GP2ASL — Real-Time ASL Translator")
        area = self.screen().availableGeometry()
        self.resize(min(1280, area.width() - 40), min(820, area.height() - 72))
        self._build_ui(compact=area.height() < 600)
        self.setStyleSheet(THEME)

    def _build_ui(self, *, compact: bool) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        inset = 4 if compact else 8
        root.setContentsMargins(inset, inset, inset, inset)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        _heading(header, "mark", "ASL Translator", 26)
        self.session_dot = QLabel()
        self.session_dot.setFixedSize(9, 9)
        header.addWidget(self.session_dot)
        self.session_label = label("Stopped", "metric")
        header.addWidget(self.session_label)
        header.addStretch()
        self.start_button = button("Start", "start", "primary")
        self.stop_button = button("Stop", "stop", "stop")
        self.settings_button = button("Settings", "settings")
        self.presentation_button = button("Presentation Mode", "present")
        self.presentation_button.setCheckable(True)
        self.presentation_button.setToolTip("Toggle full screen (F11). Press Esc to exit.")
        self.presentation_button.toggled.connect(self._set_presentation)
        shortcut = QShortcut(Qt.Key_F11, self, self.presentation_button.toggle)
        shortcut.setAutoRepeat(False)
        self.exit_shortcut = QShortcut(Qt.Key_Escape, self, self.presentation_button.click)
        self.exit_shortcut.setEnabled(False)
        self.stop_button.setEnabled(False)
        for control in (self.start_button, self.stop_button, self.settings_button,
                        self.presentation_button):
            control.setMinimumHeight(36)
            header.addWidget(control)
        root.addLayout(header)

        cameras = QHBoxLayout()
        cameras.setSpacing(6)
        self.front_view = VideoWidget("Front Camera")
        self.side_view = VideoWidget("Side Camera")
        self.front_status = label("Stopped")
        self.side_status = label("Stopped")
        self.fallback_label = QLabel()
        self.fallback_label.setTextFormat(Qt.PlainText)
        self.fallback_label.setWordWrap(True)
        self.fallback_label.setAlignment(Qt.AlignCenter)
        self.fallback_label.hide()
        self._fallback_row = QWidget()
        self._fallback_row_layout = QHBoxLayout(self._fallback_row)
        self._fallback_row_layout.setContentsMargins(0, 0, 0, 0)
        self._fallback_row_layout.addWidget(self.fallback_label)
        self._fallback_row.hide()
        self._fallback_in_header = False
        root.addWidget(self._fallback_row)
        for view, status in ((self.front_view, self.front_status),
                             (self.side_view, self.side_status)):
            panel = _panel()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(3, 3, 3, 3)
            layout.setSpacing(3)
            title = QHBoxLayout()
            title.setContentsMargins(5, 0, 5, 0)
            title.setSpacing(5)
            _heading(title, "camera", view.title, 18)
            title.addStretch()
            if view is self.side_view:
                self.side_panel = panel
            else:
                self._front_header = title
            title.addWidget(status)
            layout.addLayout(title)
            layout.addWidget(view, 1)
            cameras.addWidget(panel, 1)
        root.addLayout(cameras, 1)

        metrics = _panel()
        self.metrics = metrics
        metrics.setObjectName("metricsPanel")
        metrics.setMinimumHeight(36)
        # Let the window shrink past the inline layout's minimum width so
        # resizeEvent can switch the metrics to their compact arrangement.
        metrics.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        metrics.setMinimumWidth(570)
        strip = QHBoxLayout(metrics)
        strip.setContentsMargins(10, 2, 10, 2)
        strip.setSpacing(8)
        self._metric_layouts = []
        self.fps_label = label("—", "metric")
        self.tracking_badge = label("Idle", "metric")
        self.sync_badge = label("Idle", "metric")
        self.fusion_badge = label("Idle", "metric")
        self.confidence_label = label("—", "metric")
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setTextVisible(False)
        self.confidence_bar.setMaximumWidth(72)
        self.confidence_bar.setValue(0)
        self.confidence_bar.setAccessibleName("Prediction confidence")
        for title, value in (
            ("Display FPS", self.fps_label),
            ("Tracking", self.tracking_badge),
            ("Camera sync", self.sync_badge),
            ("Stereo fusion", self.fusion_badge),
            ("Confidence", self.confidence_label),
        ):
            if strip.count():
                divider = QFrame()
                divider.setObjectName("divider")
                divider.setFixedWidth(1)
                strip.addWidget(divider)
            group = QBoxLayout(QBoxLayout.TopToBottom)
            group.setSpacing(0)
            caption = label(title)
            caption.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            value.setObjectName("statusValue")
            value.setAccessibleName(title)
            group.addWidget(caption)
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(value)
            if value is self.confidence_label:
                value.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                row.addWidget(self.confidence_bar, 1)
            row.addStretch()
            group.addLayout(row, 1)
            self._metric_layouts.append(group)
            strip.addLayout(group, 1)
        root.addWidget(metrics)

        output = _panel()
        layout = QVBoxLayout(output)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(3)
        row = QHBoxLayout()
        row.setSpacing(12)
        _heading(row, "translation", "Translation", 18)
        self.capture_badge = label("Idle")
        row.addWidget(self.capture_badge)
        row.addStretch()
        self.clear_button = button("Clear Text", "clear")
        self.clear_button.setMinimumHeight(34)
        row.addWidget(self.clear_button)
        layout.addLayout(row)
        self.ticker = TranslationTicker(output)
        layout.addWidget(self.ticker, 1)
        self.prediction_detail = label("", "detail")
        self.prediction_detail.setTextFormat(Qt.PlainText)
        self.prediction_detail.setWordWrap(True)
        layout.addWidget(self.prediction_detail)
        output.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        root.addWidget(output)
        self._reset_session("Idle")

        self.start_button.clicked.connect(self.start_pipeline)
        self.stop_button.clicked.connect(self.stop_pipeline)
        self.clear_button.clicked.connect(self._clear_translation)
        self.settings_button.clicked.connect(self.open_settings)

    def _set_presentation(self, enabled: bool) -> None:
        self.exit_shortcut.setEnabled(enabled)
        self.presentation_button.setText("Exit Presentation" if enabled else "Presentation Mode")
        self.ticker.set_presentation(enabled)
        if enabled:
            self._standard_geometry = self.normalGeometry()
            self._was_maximized = self.isMaximized()
            self.showFullScreen()
        else:
            self.showNormal()
            self.setGeometry(self._standard_geometry)
            if self._was_maximized:
                self.showMaximized()

    def _session_status(self, text: str, color: str) -> None:
        self.session_dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        _status(self.session_label, text, color)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Keep the full labels visible on narrow windows, with inline metrics
        # on wider displays. The strip remains a single compact row.
        wide = event.size().width() >= 1100
        direction = QBoxLayout.LeftToRight if wide else QBoxLayout.TopToBottom
        for group in getattr(self, "_metric_layouts", ()):
            group.setDirection(direction)
            group.setSpacing(6 if wide else 0)

    def _set_confidence(self, percent: int) -> None:
        self.confidence_bar.setValue(percent)
        self.confidence_label.setText(f"{percent}%")

    @pyqtSlot()
    def start_pipeline(self) -> None:
        if self._stopping or self._close_requested:
            return
        if self.worker is not None and not self.worker.cleanup_complete:
            return
        self.worker = self._worker_factory(replace(self.settings))
        self._reset_session("Waiting")
        self.worker.frames_ready.connect(self._update_frames)
        self.worker.prediction_ready.connect(self._handle_prediction)
        self.worker.telemetry_ready.connect(self._update_telemetry)
        self.worker.error_occurred.connect(self._show_error)
        self.worker.finished.connect(self._worker_finished)
        self.worker.start()
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    @pyqtSlot()
    def stop_pipeline(self) -> None:
        worker = self.worker
        if worker is None:
            return
        if not self._stopping:
            self._stopping = True
            self._reset_session("Stopping")
            self._shutdown_timeout_reported = False
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            worker.stop()
        self._poll_shutdown()

    def _shutdown_failed(self) -> None:
        self._shutdown_timer.stop()
        self._stopping = True
        self._restart_after_stop = False
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        if not self._shutdown_timeout_reported:
            self._shutdown_timeout_reported = True
            LOGGER.error(SHUTDOWN_FAILURE)
        self._session_status("Shutdown failed", DANGER)
        self.prediction_detail.setText(SHUTDOWN_FAILURE)

    @pyqtSlot()
    def _poll_shutdown(self) -> None:
        worker = self.worker
        if worker is None or worker.cleanup_complete:
            self._finish_shutdown()
            return
        deadline = worker.shutdown_deadline
        if (deadline is not None and time.monotonic() >= deadline) or worker.wait(0):
            self._shutdown_failed()
            return
        if deadline is not None:
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            self._shutdown_timer.start(min(50, remaining_ms))

    @pyqtSlot()
    def open_settings(self) -> None:
        old_front = self.settings.front_camera_index
        old_side = self.settings.side_camera_index
        old_stereo = self.settings.stereo_enabled
        pending = replace(self.settings)
        dialog = SettingsDialog(pending, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        self.settings.front_camera_index = pending.front_camera_index
        self.settings.side_camera_index = pending.side_camera_index
        self.settings.stereo_enabled = pending.stereo_enabled
        self.settings.confidence_threshold = pending.confidence_threshold
        if self.start_button.isEnabled():
            self._reset_session("Idle")
        if not self._stopping and self.worker is not None and self.worker.isRunning():
            cameras_changed = (
                old_front != self.settings.front_camera_index
                or old_side != self.settings.side_camera_index
                or old_stereo != self.settings.stereo_enabled
            )
            if cameras_changed:
                self._restart_after_stop = True
                self.stop_pipeline()
            else:
                self.worker.update_confidence_threshold(
                    self.settings.confidence_threshold
                )

    @pyqtSlot(np.ndarray, np.ndarray)
    def _update_frames(self, front: np.ndarray, side: np.ndarray) -> None:
        if self.sender() is not None and self.sender() is not self.worker:
            return
        if self._stopping or (
            self.sender() is not None and self.worker._stop_event.is_set()
        ):
            return
        managed_before = self._managed_preview
        side_was_live = self.side_view.has_frame
        if self.worker is not None:
            preview = self.worker.consume_preview()
            if preview is not None:
                (front, side), self._preview_deadlines, self._managed_preview = preview
            elif self.worker._uses_preview_mailbox:
                return  # A delayed wakeup cannot bypass mailbox freshness validation.
        if _valid_bgr(front):
            if not self.front_view.has_frame:
                self._session_status("Running", ACTIVE)
                _status(self.front_status, "Live", ACTIVE)
            self.front_view.set_frame(
                front, expires_at_ns=self._preview_deadlines[0] if self._managed_preview else None,
                clock_ns=self.worker._monotonic_ns if self.worker is not None else time.monotonic_ns,
            )
        else:
            self.front_view.reset_preview("No live camera signal")
            _status(self.front_status, "No signal", WARNING)
        if self.settings.stereo_enabled and _valid_bgr(side):
            if self._managed_preview or not self._single_view:
                self.side_panel.show()
                self.side_view.set_frame(
                    side, expires_at_ns=self._preview_deadlines[1] if self._managed_preview else None,
                    clock_ns=self.worker._monotonic_ns if self.worker is not None else time.monotonic_ns,
                )
                if self.side_status.text() in ("Unavailable", "Starting", "Stopped"):
                    _status(self.side_status, "Live", ACTIVE)
            else:
                # A legacy array-only delivery can precede its availability event.
                self._pending_side_frame = side
                self._pending_side_deadline = time.monotonic_ns() + FRAME_FRESHNESS_NS
        elif self.settings.stereo_enabled:
            self._pending_side_frame = None
            self.side_view.reset_preview("No live camera signal")
            _status(self.side_status, "Unavailable", WARNING)
        if self._managed_preview:
            if not managed_before or side_was_live != self.side_view.has_frame:
                self._update_camera_layout(self._camera_telemetry)
            self._expire_previews()
            if self.settings.stereo_enabled and (
                not self.front_view.has_frame or not self.side_view.has_frame
            ) and not self._camera_telemetry.get("single_camera"):
                self._sync_expired()
        now = time.perf_counter()
        self._display_times.append(now)
        if len(self._display_times) > 1:
            elapsed = self._display_times[-1] - self._display_times[0]
            if elapsed > 0:
                self._display_fps = (len(self._display_times) - 1) / elapsed
        if now - self._last_display_log_at >= 1.0:
            print(f"[GUI Display: {self._display_fps:.1f} FPS]", flush=True)
            self._last_display_log_at = now

    def _expire_previews(self) -> None:
        """Expire the currently painted pixels even if the producer or Qt stalls."""
        if not self._managed_preview or self._stopping:
            return
        now_ns = self.worker._monotonic_ns() if self.worker is not None else time.monotonic_ns()
        remaining = []
        side_expired = False
        front_expired = False
        for index, (view, badge, deadline) in enumerate(zip(
            (self.front_view, self.side_view), (self.front_status, self.side_status),
            self._preview_deadlines,
        )):
            if not view.has_frame or deadline is None:
                continue
            if now_ns >= deadline:
                view.reset_preview("No live camera signal")
                _status(badge, "No signal" if index == 0 else "Unavailable", WARNING)
                side_expired |= index == 1
                front_expired |= index == 0
            else:
                remaining.append(deadline - now_ns)
        if side_expired:
            self._update_camera_layout(self._camera_telemetry)
        if (side_expired or front_expired) and self.settings.stereo_enabled and not (
            self._camera_telemetry.get("single_camera")
        ):
            self._sync_expired()
        if remaining:
            self._preview_timer.start(max(1, (min(remaining) + 999_999) // 1_000_000))
        else:
            self._preview_timer.stop()

    @pyqtSlot(str, float, float)
    def _handle_prediction(self, gloss: str, confidence: float, latency_ms: float) -> None:
        diagnostics = getattr(self.sender(), "diagnostics", None)
        attempt = diagnostics.deliveries.popleft() if diagnostics and diagnostics.deliveries else None
        if attempt is not None:
            attempt.handler_reached()
        if self._stopping or self._close_requested:
            return  # A late inference must not overwrite the failure status.
        if self.sender() is not None and self.sender() is not self.worker:
            return
        if self.sender() is not None and self.worker._stop_event.is_set():
            return
        self._last_confidence = confidence
        self._set_confidence(round(confidence * 100))
        self.prediction_detail.setText(
            "Last detected: " + prediction_text(gloss, confidence, latency_ms)
        )
        appended = self.ticker.add_gloss(gloss)
        if attempt is not None:
            attempt.displayed(appended)
        print(
            f"[GUI DEBUG] Translation ticker "
            f"{'updated' if appended else 'debounced'}",
            flush=True,
        )

    @pyqtSlot()
    def _clear_translation(self) -> None:
        self.ticker.clear()
        # The last prediction is also translation text. Retain error/status notices.
        if self.prediction_detail.text().startswith("Last detected: "):
            self.prediction_detail.setText("Make one sign, then lower your hands.")

    def _reset_session(self, status: str) -> None:
        self._sync_timer.stop()
        self._preview_timer.stop()
        self._managed_preview = False
        self._preview_deadlines = (None, None)
        self._pending_side_frame = None
        self._camera_telemetry = {}
        self.fallback_label.clear()
        self._place_fallback_notice(in_header=False, visible=False)
        self.fallback_label.setToolTip("")
        self._single_view = False
        self.fps_label.setAccessibleDescription("")
        session = {"Idle": "Stopped", "Waiting": "Starting", "Stopping": "Stopping"}[status]
        self.side_panel.setVisible(self.settings.stereo_enabled)
        self._session_status(session, {"Idle": DANGER, "Waiting": "#86c8c5", "Stopping": WARNING}[status])
        for badge in (self.sync_badge, self.fusion_badge, self.tracking_badge, self.capture_badge):
            _status(badge, "—" if status == "Stopping" else status)
        for view, badge in ((self.front_view, self.front_status), (self.side_view, self.side_status)):
            view.reset_preview("Camera stopped" if status == "Idle" else session + "…")
            _status(badge, session, DANGER if status == "Idle" else MUTED)
        if not self.settings.stereo_enabled:
            self.side_view.reset_preview("Enable stereo in Settings")
            _status(self.side_status, "Stereo off")
        self._display_times.clear()
        self._display_fps = 0.0
        self.fps_label.setText("—")
        self.fps_label.setToolTip("")
        self._last_confidence = 0.0
        self.confidence_bar.setValue(0)
        self.confidence_label.setText("—")
        self.prediction_detail.setText(
            "Releasing cameras…" if status == "Stopping" else "Make one sign, then lower your hands."
        )

    def _sync_expired(self) -> None:
        # The vision thread may itself be stalled, so expire stale status in Qt.
        if self._camera_telemetry.get("single_camera"):
            return
        _status(self.sync_badge, "Desynced", WARNING)
        _status(self.fusion_badge, "Waiting for sync", WARNING)
        if not self._managed_preview or self.side_view.has_frame:
            _status(self.side_status, "Out of sync", WARNING)

    def _place_fallback_notice(self, *, in_header: bool, visible: bool) -> None:
        # Reuse the camera heading during one-camera fallback to save a row
        # of vertical space. Dual-camera warnings stay above both previews.
        if in_header != self._fallback_in_header:
            self.fallback_label.hide()
            self.fallback_label.setWordWrap(not in_header)
            if in_header:
                self._fallback_row_layout.removeWidget(self.fallback_label)
                self._front_header.insertWidget(self._front_header.count() - 1, self.fallback_label)
            else:
                self._front_header.removeWidget(self.fallback_label)
                self._fallback_row_layout.addWidget(self.fallback_label)
            self._fallback_in_header = in_header
        self._fallback_row.setVisible(visible and not in_header)
        self.fallback_label.setVisible(visible)
        self.front_view.set_fallback_background(in_header)

    def _update_camera_layout(self, telemetry: dict[str, Any]) -> bool:
        """Reconcile fresh preview availability independently of recognition mode."""
        single = bool(telemetry.get("single_camera"))
        hide_side = (not self.side_view.has_frame if self._managed_preview else
                     single and not telemetry.get("side_preview_available", False))
        if hide_side and not self._single_view:
            self.side_view.reset_preview("")
        self._single_view = hide_side
        show_side = self.settings.stereo_enabled and not hide_side
        if not show_side:
            self.side_panel.hide()
        reason = str(telemetry.get("fallback_reason", ""))
        if not single:
            self.fallback_label.clear()
        self.fallback_label.setToolTip(reason)
        unavailable = single and self.settings.stereo_enabled and hide_side and reason != "Stereo disabled"
        self._place_fallback_notice(
            in_header=unavailable, visible=unavailable or (single and reason != "Stereo disabled")
        )
        if show_side:
            self.side_panel.show()
            if self._pending_side_frame is not None:
                if time.monotonic_ns() < self._pending_side_deadline:
                    self.side_view.set_frame(self._pending_side_frame)
                self._pending_side_frame = None
        if single or unavailable:
            disabled = reason == "Stereo disabled"
            message = reason or "Front camera only"
            if not hide_side:
                message = "Single-camera recognition · " + message
            if unavailable:
                message = "Second camera unavailable — single-camera mode active."
                if self.fallback_label.text() != message:
                    self.fallback_label.setText(message)
                style = (
                    f"color: {WARNING}; background: #302b24; "
                    "border: 1px solid #594b34; border-radius: 5px; "
                    "padding: 1px 8px; font-size: 10pt;"
                )
                if self.fallback_label.styleSheet() != style:
                    self.fallback_label.setStyleSheet(style)
            else:
                _status(self.fallback_label, message, MUTED if disabled else WARNING)
            tone = MUTED if disabled else WARNING
            if hide_side:
                _status(self.side_status, "Stereo off" if disabled else "Unavailable", tone)
            elif self.side_view.has_frame:
                _status(self.side_status, "Live · preview only", ACTIVE)
        return hide_side

    @pyqtSlot(dict)
    def _update_telemetry(self, telemetry: dict[str, Any]) -> None:
        if self._stopping or (self.sender() is not None and (
            self.sender() is not self.worker or self.worker._stop_event.is_set()
        )):
            return
        generation = telemetry.get("side_generation")
        if generation is not None and self.worker is not None and self.worker._front_camera is not None:
            with self.worker._resource_lock:
                if (self.worker._recognition_side is None
                        or generation != self.worker._side_generation):
                    return
        self._camera_telemetry = telemetry
        gesture = telemetry.get("gesture_state")
        self.ticker.observe_gesture(
            idle=gesture == GestureState.WAITING.value,
            recording=gesture == GestureState.RECORDING.value,
        )
        confidence = float(telemetry.get("confidence", self._last_confidence))
        display = map_telemetry(telemetry, confidence=confidence)
        single = bool(telemetry.get("single_camera"))
        hide_side = self._update_camera_layout(telemetry)
        self._sync_timer.stop()
        now_ns = self.worker._monotonic_ns() if self.worker is not None else time.monotonic_ns()
        pair_deadline = telemetry.get("pair_deadline_ns")
        if (telemetry.get("sync_lost") or (self._managed_preview and not single and (
                hide_side or not self.front_view.has_frame))
                or (pair_deadline is not None and pair_deadline <= now_ns)):
            self._sync_expired()
            return
        if display.sync_ok:
            remaining_ms = SYNC_STALE_MS if pair_deadline is None else max(
                1, (pair_deadline - now_ns + 999_999) // 1_000_000
            )
            self._sync_timer.start(min(SYNC_STALE_MS, remaining_ms))
        if single:
            disabled = display.fallback_reason == "Stereo disabled"
            tone = MUTED if disabled else WARNING
            _status(self.sync_badge, "SINGLE-CAMERA", tone)
            _status(self.fusion_badge, "Off" if disabled else "Fallback", tone)
        else:
            _status(self.side_status, "Live" if display.sync_ok else "Out of sync",
                    ACTIVE if display.sync_ok else WARNING)
            _status(self.sync_badge, display.sync_text, ACTIVE if display.sync_ok else WARNING)
            _status(self.fusion_badge, display.fusion_text, ACTIVE if display.fusion_ok else WARNING)
        _status(self.tracking_badge, display.tracking_text, ACTIVE if display.tracking_ok else MUTED)
        _status(self.capture_badge, display.capture_text, ACTIVE if display.capture_ok else MUTED)
        self.fps_label.setText(f"{self._display_fps:.1f}")
        self.fps_label.setToolTip(display.fps_text)
        self.fps_label.setAccessibleDescription(display.fps_text)
        self._set_confidence(display.confidence_percent)

    @pyqtSlot(str)
    def _show_error(self, message: str) -> None:
        if self.sender() is not None and self.sender() is not self.worker:
            return
        if message == SHUTDOWN_FAILURE:
            self._shutdown_failed()
            return
        if self._stopping or self._close_requested:
            LOGGER.error("Shutdown: %s", message)
            self.prediction_detail.setText(message)
            return
        QMessageBox.critical(self, "Pipeline Error", message)

    @pyqtSlot()
    def _worker_finished(self) -> None:
        if self.sender() is not None and self.sender() is not self.worker:
            return
        if self.worker is not None and not self.worker.cleanup_complete:
            self.stop_pipeline()
            return
        self._finish_shutdown()

    def _finish_shutdown(self) -> None:
        self._reset_session("Idle")
        if self._shutdown_timeout_reported:
            self.prediction_detail.setText("Shutdown complete")
            self._shutdown_timeout_reported = False
        self._shutdown_timer.stop()
        self._stopping = False
        self.start_button.setEnabled(not self._close_requested)
        self.stop_button.setEnabled(False)
        if self._close_requested:
            QTimer.singleShot(0, self.close)
        elif self._restart_after_stop:
            self._restart_after_stop = False
            QTimer.singleShot(0, self.start_pipeline)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._close_requested = True
        self._restart_after_stop = False
        if self.worker is not None and not self.worker.cleanup_complete:
            event.ignore()
            self.stop_pipeline()
            return
        self._shutdown_timer.stop()
        event.accept()


def _normalized_to_pixels(coordinates: np.ndarray, frame_shape: tuple[int, ...]) -> np.ndarray:
    output = np.array(coordinates, dtype=np.float32, copy=True)
    height, width = frame_shape[:2]
    output[:, 0] *= width
    output[:, 1] *= height
    return output


def _preview_overlay(frame: np.ndarray, results: Any) -> np.ndarray:
    """Annotate a full-resolution display copy without touching capture RAM."""
    return frame if results is None else draw_asl_overlay(frame.copy(), results)


def _panel() -> QFrame:
    panel = QFrame()
    panel.setObjectName("panel")
    return panel


def _heading(layout: QHBoxLayout, symbol: str, title: str, size: int = 22) -> None:
    mark = QLabel()
    pixels = size * 2
    pixmap = icon(symbol).pixmap(pixels, pixels)
    pixmap.setDevicePixelRatio(2)
    mark.setPixmap(pixmap)
    layout.addWidget(mark)
    layout.addWidget(label(title, "brand" if symbol == "mark" else "heading"))


def _status(widget: QLabel, value: str, color: str = MUTED) -> None:
    if widget.text() != value:
        widget.setText(value)
    style = f"color: {color};"
    if widget.styleSheet() != style:
        widget.setStyleSheet(style)


def _config_get(configuration: RuntimeSettings | MutableMapping[str, Any], key: str) -> Any:
    if isinstance(configuration, MutableMapping):
        defaults = RuntimeSettings()
        return configuration.get(key, getattr(defaults, key))
    return getattr(configuration, key)


def _config_set(
    configuration: RuntimeSettings | MutableMapping[str, Any], key: str, value: Any
) -> None:
    if isinstance(configuration, MutableMapping):
        configuration[key] = value
    else:
        setattr(configuration, key, value)


__all__ = ["MainWindow", "PipelineWorker", "RuntimeSettings", "SettingsDialog"]
