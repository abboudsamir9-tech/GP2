"""PyQt5 dashboard and background end-to-end pipeline worker."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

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
from asl_stereo.landmarks import PoseHandsExtractor, draw_asl_overlay
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import ModelArtifactError, load_class_map
from asl_stereo.models.feature_alignment import align_feature_window
from asl_stereo.preprocessing import (
    GestureSegmenter,
    GestureState,
    PreprocessingPipeline,
    clip_feature_windows,
)
from asl_stereo.stereo import JointStatus, StereoCalibration, StereoMatcher
from asl_stereo.translation.confidence_filter import ConfidenceFilter

from .qt_messages import map_telemetry, prediction_text
from .text_ticker import TranslationTicker
from .theme import ACTIVE, DANGER, MUTED, THEME, WARNING, button, icon, label
from .video_widget import VideoWidget

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAMERA_INDICES = (0, 1, 2)
CAMERA_RESOLUTION = (1280, 720)
CAMERA_FPS = 60.0
CAMERA_TIMEOUT_S = 5.0
SYNC_STALE_MS = 500
PAIR_FALLBACK_S = 3.0
PREVIEW_STALE_S = 1.0
GUI_MIN_CONFIDENCE = 0.35
DISPLAY_INTERVAL_S = 1.0 / 60.0
SHUTDOWN_TIMEOUT_S = 6.0
SHUTDOWN_FAILURE = (
    "Shutdown failed: camera or vision cleanup incomplete. "
    "Start disabled. Press Stop or close again to check for release."
)


@dataclass(slots=True)
class RuntimeSettings:
    front_camera_index: int = 0
    side_camera_index: int = 1
    confidence_threshold: float = 0.40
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
        calibration: StereoCalibration | None = None,
        camera_factory: Callable[..., CameraWorker] = CameraWorker,
        extractor_factory: Callable[..., PoseHandsExtractor] = PoseHandsExtractor,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = replace(settings)
        self.inference_engine = inference_engine
        self.calibration = calibration  # Load disk calibration after front-camera discovery.
        self._fallback_reason = ""
        self._last_sync_state: str | None = None
        self._camera_factory = camera_factory
        self._extractor_factory = extractor_factory
        self._stop_event = threading.Event()
        self._resource_lock = threading.RLock()
        self.shutdown_deadline: float | None = None
        self._pending_vision: threading.Thread | None = None
        self._front_camera: CameraWorker | None = None
        self._side_camera: CameraWorker | None = None
        self._side_preview_stale = False
        # Retain handles even while start() is negotiating a device, or after
        # a failed stop, until cleanup actually succeeds.
        self._owned_cameras: list[CameraWorker] = []
        self._threshold_lock = threading.Lock()
        self._confidence_threshold = max(settings.confidence_threshold, GUI_MIN_CONFIDENCE)
        self._frame_mailbox_lock = threading.Lock()
        self._latest_frames: tuple[np.ndarray, np.ndarray] | None = None
        self._frame_signal_pending = False
        self._overlay_lock = threading.Lock()
        self._front_overlay_results: Any = None
        self._side_overlay_results: Any = None
        self._extraction_times: deque[float] = deque(maxlen=45)
        self._extraction_fps = 0.0
        self._last_telemetry_at = 0.0
        self._last_gesture_state: str | None = None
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
        with self._frame_mailbox_lock:
            frames = self._latest_frames
            self._latest_frames = None
            self._frame_signal_pending = False
            return frames

    def _publish_frames(self, front: np.ndarray, side: np.ndarray) -> None:
        """Keep at most one pending Qt frame event and one latest frame pair."""
        should_emit = False
        with self._frame_mailbox_lock:
            self._latest_frames = (front, side)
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
        camera = self._camera_factory(
            index,
            camera_id=camera_id,
            resolution=CAMERA_RESOLUTION,
            target_fps=CAMERA_FPS,
        )
        with self._resource_lock:
            self._owned_cameras.append(camera)
        try:
            if self._stop_event.is_set():
                raise RuntimeError("camera startup cancelled")
            camera.start(timeout=CAMERA_TIMEOUT_S)
            if self._stop_event.is_set():
                camera.request_stop()
                raise RuntimeError("camera startup cancelled")
            first_frame = camera.get_frame(timeout=1.5)
            if (
                first_frame is None
                or first_frame.frame_buffer.size == 0
                or first_frame.frame_buffer.ndim != 3
                or first_frame.frame_buffer.shape[2] != 3
            ):
                raise RuntimeError("no non-empty BGR frame after warmup")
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
                self.inference_engine = InferenceEngine(
                    SignSequenceClassifier(num_classes=len(class_map)),
                    class_map,
                    checkpoint_path=artifact,
                )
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

    def _single_camera(self, reason: str, *, keep_preview: bool = False) -> None:
        self._fallback_reason = reason
        with self._resource_lock:
            if not keep_preview:
                self._side_camera = None
        if self.settings.stereo_enabled:
            LOGGER.warning("Single-camera fallback: %s", reason)
        self.telemetry_ready.emit({
            "single_camera": True, "side_preview_available": keep_preview,
            "fallback_reason": reason, "confidence": self._last_confirmed_confidence,
        })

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
        with self._resource_lock:
            self._side_camera = camera

        size = front.frame_buffer.shape[1::-1]
        reason = ""
        if frame.frame_buffer.shape[1::-1] != size:
            reason = f"Side camera {side_index} resolution differs from front camera"
        elif self.calibration is None:
            try:
                self.calibration = StereoCalibration.for_camera_pair(
                    PROJECT_ROOT / "configs" / "calibration_params.json",
                    (front_index, side_index), size,
                )
            except FileNotFoundError:
                reason = "Stereo calibration unavailable: calibration_params.json missing"
            except (OSError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
                reason = f"Invalid stereo calibration: {error}"
        if not reason and not self.calibration.available:
            reason = "Stereo calibration unavailable"
        if reason:
            self._single_camera(reason, keep_preview=True)
            return None, None
        return camera, frame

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

            if self._stop_event.is_set():
                return

            vision_thread = threading.Thread(
                target=self._vision_loop,
                args=(front_camera, side_camera, first_front, first_side),
                name="asl-vision-worker",
                daemon=True,
            )
            vision_thread.start()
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
        return all(
            isinstance(camera, CameraWorker) and camera.shutdown_complete
            for camera in self._owned_cameras
        )

    def _shutdown_resources(self, vision_thread: threading.Thread | None) -> None:
        """Join once off the UI thread. Retain unfinished children on failure."""
        self.stop()
        with self._resource_lock:
            pending_cameras = list(self._owned_cameras)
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

        pending_cameras = [camera for camera in pending_cameras if not stop_camera(
            camera, max(0.0, deadline - time.monotonic()),
        )]
        if vision_thread is not None:
            vision_thread.join(max(0.0, deadline - time.monotonic()))
        self._pending_vision = vision_thread if vision_thread and vision_thread.is_alive() else None
        with self._resource_lock:
            self._front_camera = None
            self._side_camera = None
            self._owned_cameras = pending_cameras
        if pending_cameras or self._pending_vision is not None:
            LOGGER.error("Shutdown failed: camera or vision cleanup incomplete")
            self.error_occurred.emit(SHUTDOWN_FAILURE)
        with self._frame_mailbox_lock:
            self._latest_frames = None
            self._frame_signal_pending = False
        with self._overlay_lock:
            self._front_overlay_results = None
            self._side_overlay_results = None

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
            synchronizer = Synchronizer(front_camera_id="front", side_camera_id="side")
            watchdog = SyncWatchdog(purge_callback=synchronizer.purge)
            matcher = StereoMatcher(self.calibration, fallback_scope="frame")
            preprocessor = PreprocessingPipeline()
            segmenter = GestureSegmenter()
            frame_count = 0
            fps_started = time.perf_counter()
            last_front_time = time.monotonic()
            last_pair_time = last_front_time
            last_side_time = last_front_time
            previous_sync_rejects = 0

            while not self._stop_event.is_set():
                if not front_camera.is_running:
                    raise RuntimeError(f"front camera stopped: {front_camera.last_error!r}")
                if side_camera is not None and not side_camera.is_running:
                    self._single_camera(f"Side camera {self.settings.side_camera_index} stopped")
                    side_camera = None
                    if side_extractor is not None:
                        side_extractor.close()
                        side_extractor = None
                    synchronizer.purge()
                    segmenter.reset()
                if side_camera is None:
                    with self._resource_lock:
                        preview_camera = self._side_camera
                    if preview_camera is not None and not preview_camera.is_running:
                        self._single_camera(f"Side camera {self.settings.side_camera_index} stopped")
                    front_frame = first_front or front_camera.get_frame(timeout=0.01)
                    first_front = None
                    if front_frame is None:
                        if time.monotonic() - last_front_time > CAMERA_TIMEOUT_S:
                            raise RuntimeError("front camera stopped delivering frames")
                        continue
                    last_front_time = time.monotonic()
                    self._process_single_frame(
                        front_frame, front_extractor, preprocessor,
                        segmenter, frame_count, fps_started,
                    )
                    frame_count += 1
                    continue

                pairs = []
                front_frame = first_front or front_camera.get_frame(timeout=0.01)
                first_front = None
                if front_frame is not None:
                    last_front_time = time.monotonic()
                    pair = synchronizer.add_front(front_frame)
                    if pair is not None:
                        pairs.append(pair)
                side_frame = first_side or side_camera.get_frame(timeout=0.01)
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

                for pair in pairs:
                    last_pair_time = time.monotonic()
                    watchdog.record_frame()
                    watchdog.next_pair_index()
                    self._process_pair(
                        pair, front_extractor, side_extractor, matcher,
                        preprocessor, segmenter, watchdog,
                        frame_count, fps_started,
                    )
                    frame_count += 1

                if watchdog.should_purge():
                    watchdog.purge()
                    segmenter.reset()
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
                        self._single_camera(reason, keep_preview=keep_preview)
                        if not keep_preview:
                            side_camera.request_stop()
                        side_camera = None
                        if side_extractor is not None:
                            side_extractor.close()
                            side_extractor = None
                        synchronizer.purge()
                        segmenter.reset()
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
                LOGGER.exception("Vision worker failed")
                self.error_occurred.emit(f"{type(error).__name__}: {error}")
                self._stop_event.set()
        finally:
            for extractor in (front_extractor, side_extractor):
                if extractor is not None:
                    extractor.close()

    def _display_loop(self, front_camera: CameraWorker) -> None:
        next_display_at = time.perf_counter()
        last_front_index = last_side_index = -1
        last_front_at = last_side_at = time.monotonic()
        last_published = None
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        while not self._stop_event.is_set() and not self.isInterruptionRequested():
            now = time.perf_counter()
            if now < next_display_at and self._stop_event.wait(next_display_at - now):
                break
            next_display_at = max(next_display_at + DISPLAY_INTERVAL_S, time.perf_counter())
            now = time.monotonic()
            front = front_camera.peek_latest_frame()
            with self._resource_lock:
                side_camera = self._side_camera
            side = side_camera.peek_latest_frame() if side_camera is not None else None
            if front is not None and front.frame_index != last_front_index:
                last_front_index = front.frame_index
                last_front_at = now
            if side is not None and side.frame_index != last_side_index:
                last_side_index = side.frame_index
                last_side_at = now
            # A cached frame is not a live preview once capture stops or stalls.
            if (not getattr(front_camera, "is_running", True)
                    or now - last_front_at >= PREVIEW_STALE_S):
                front = None
            # A driver can keep running after its last successful read.
            # Propagate that loss to the preview-only layout until frames resume.
            stale = now - last_side_at >= PREVIEW_STALE_S
            with self._resource_lock:
                self._side_preview_stale = stale
            if side_camera is None or not side_camera.is_running or stale:
                side = None
            indexes = (front.frame_index if front is not None else -1,
                       side.frame_index if side is not None else -1)
            if indexes == last_published:
                continue
            last_published = indexes
            with self._overlay_lock:
                front_results = self._front_overlay_results
                side_results = self._side_overlay_results
            front_view = empty if front is None else _preview_overlay(front.frame_buffer, front_results)
            side_view = empty if side is None else _preview_overlay(side.frame_buffer, side_results)
            self._publish_frames(front_view, side_view)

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
    ) -> None:
        front_landmarks = front_extractor.process(
            pair.front.frame_buffer,
            timestamp_ns=pair.front.timestamp_ns,
            frame_index=pair.front.frame_index,
        )
        side_landmarks = side_extractor.process(
            pair.side.frame_buffer,
            timestamp_ns=pair.side.timestamp_ns,
            frame_index=pair.side.frame_index,
        )

        with self._overlay_lock:
            self._front_overlay_results = front_extractor.last_results
            self._side_overlay_results = side_extractor.last_results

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
        confidence = self._classify_gesture(
            segmenter.append(fused.coordinates),
            preprocessor,
            timestamp_ns=max(pair.front.timestamp_ns, pair.side.timestamp_ns),
        )

        fps = self._record_extraction()
        triangulated = any(status is JointStatus.TRIANGULATED for status in fused.statuses)
        tracking = bool(front_landmarks.hand_presence.any())
        self._publish_telemetry(
            {
                "fps": fps,
                "sync_delta_ms": pair.delta_t_ns / 1_000_000.0,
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
        landmarks = front_extractor.process(
            frame.frame_buffer,
            timestamp_ns=frame.timestamp_ns,
            frame_index=frame.frame_index,
        )
        with self._overlay_lock:
            self._front_overlay_results = front_extractor.last_results
            self._side_overlay_results = None

        confidence = self._classify_gesture(
            segmenter.append(landmarks.coordinates),
            preprocessor,
            timestamp_ns=frame.timestamp_ns,
        )
        fps = self._record_extraction()
        with self._resource_lock:
            side_preview = self._side_camera
            stale = self._side_preview_stale and side_preview is not None
        reason = (f"Side camera {self.settings.side_camera_index} stopped delivering frames"
                  if stale else self._fallback_reason)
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
        if (state != self._last_sync_state or gesture != self._last_gesture_state
                or now - self._last_telemetry_at >= 0.2):
            self.telemetry_ready.emit(values)
            self._last_sync_state = state
            self._last_gesture_state = gesture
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

        windows = clip_feature_windows(clip, pipeline=preprocessor)
        if len(windows) == 0:
            print(
                "[GUI DEBUG] Sign ignored: tracking was lost for too long "
                f"({len(clip)} frames)",
                flush=True,
            )
            return self._last_confirmed_confidence
        tensor = torch.from_numpy(windows)
        if getattr(self.inference_engine, "feature_alignment_enabled", False):
            tensor = align_feature_window(tensor)
        results = [
            self.inference_engine.predict(window.unsqueeze(0)) for window in tensor
        ]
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
        print(
            f"[GUI DEBUG] Sign ({len(clip)} frames, {len(windows)} window(s)): "
            f"{decision.label} conf={decision.top1_confidence:.2f} "
            f"margin={decision.margin:.2f} latency={latency_ms:.1f}ms "
            f"status={'ACCEPTED' if decision.accepted else decision.rejection_reason}",
            flush=True,
        )
        if decision.accepted:
            self._last_confirmed_confidence = decision.top1_confidence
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
        self.clear_button.clicked.connect(self.ticker.clear)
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
        if self.worker is not None:
            latest = self.worker.consume_latest_frames()
            if latest is not None:
                front, side = latest
        if self._stopping:
            return
        if front.size:
            if not self.front_view.has_frame:
                self._session_status("Running", ACTIVE)
                _status(self.front_status, "Live", ACTIVE)
            self.front_view.set_frame(front)
        else:
            self.front_view.reset_preview("No live camera signal")
            _status(self.front_status, "No signal", WARNING)
        if self.settings.stereo_enabled and side.size and not self._single_view:
            self.side_panel.show()
            self.side_view.set_frame(side)
            if self.side_status.text() == "Unavailable":
                _status(self.side_status, "Live", ACTIVE)
        elif self.settings.stereo_enabled and not side.size:
            self.side_view.reset_preview("No live camera signal")
            _status(self.side_status, "Unavailable", WARNING)
        now = time.perf_counter()
        self._display_times.append(now)
        if len(self._display_times) > 1:
            elapsed = self._display_times[-1] - self._display_times[0]
            if elapsed > 0:
                self._display_fps = (len(self._display_times) - 1) / elapsed
        if now - self._last_display_log_at >= 1.0:
            print(f"[GUI Display: {self._display_fps:.1f} FPS]", flush=True)
            self._last_display_log_at = now

    @pyqtSlot(str, float, float)
    def _handle_prediction(self, gloss: str, confidence: float, latency_ms: float) -> None:
        if self._stopping or self._close_requested:
            return  # A late inference must not overwrite the failure status.
        if self.sender() is not None and self.sender() is not self.worker:
            return
        print(
            f"[GUI DEBUG] Received gloss signal: '{gloss}' "
            f"(conf: {confidence:.2f})",
            flush=True,
        )
        self._last_confidence = confidence
        self._set_confidence(round(confidence * 100))
        self.prediction_detail.setText(
            "Last detected: " + prediction_text(gloss, confidence, latency_ms)
        )
        appended = self.ticker.add_gloss(gloss)
        print(
            f"[GUI DEBUG] Translation ticker "
            f"{'updated' if appended else 'debounced'}: {self.ticker.text!r}",
            flush=True,
        )

    def _reset_session(self, status: str) -> None:
        self._sync_timer.stop()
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
        _status(self.sync_badge, "Desynced", WARNING)
        _status(self.fusion_badge, "Waiting for sync", WARNING)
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

    @pyqtSlot(dict)
    def _update_telemetry(self, telemetry: dict[str, Any]) -> None:
        if self._stopping or (self.sender() is not None and self.sender() is not self.worker):
            return
        gesture = telemetry.get("gesture_state")
        self.ticker.observe_gesture(
            idle=gesture == GestureState.WAITING.value,
            recording=gesture == GestureState.RECORDING.value,
        )
        confidence = float(telemetry.get("confidence", self._last_confidence))
        display = map_telemetry(telemetry, confidence=confidence)
        single = bool(telemetry.get("single_camera"))
        hide_side = single and not telemetry.get("side_preview_available", False)
        if hide_side and not self._single_view:
            self.side_view.reset_preview("")
        self._single_view = hide_side
        show_side = self.settings.stereo_enabled and not hide_side
        if not show_side:
            self.side_panel.hide()
        reason = display.fallback_reason
        if not single:
            self.fallback_label.clear()
        self.fallback_label.setToolTip(reason)
        unavailable = self.settings.stereo_enabled and hide_side and reason != "Stereo disabled"
        self._place_fallback_notice(
            in_header=unavailable, visible=single and reason != "Stereo disabled"
        )
        if show_side:
            self.side_panel.show()
        self._sync_timer.stop()
        if telemetry.get("sync_lost"):
            self._sync_expired()
            return
        if display.sync_ok:
            self._sync_timer.start(SYNC_STALE_MS)
        if single:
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
