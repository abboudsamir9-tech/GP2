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
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from asl_stereo.capture import CameraWorker, DropReason, Synchronizer, SyncWatchdog
from asl_stereo.contracts import TimestampedFrame
from asl_stereo.landmarks import PoseHandsExtractor, draw_asl_overlay
from asl_stereo.models import InferenceEngine, SignSequenceClassifier
from asl_stereo.models.checkpoint import load_class_map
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
from .video_widget import VideoWidget

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAMERA_INDICES = (0, 1, 2)
CAMERA_RESOLUTION = (1280, 720)
CAMERA_FPS = 60.0
CAMERA_TIMEOUT_S = 5.0
SYNC_STALE_MS = 500
PAIR_FALLBACK_S = 3.0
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
    stereo_enabled: bool = False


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
        for artifact in (
            PROJECT_ROOT / "weights" / "optimized_model.pt",
            PROJECT_ROOT / "weights" / "best_model.pth",
        ):
            if not artifact.is_file():
                failures.append(f"{artifact}: missing")
                continue
            try:
                self.inference_engine = InferenceEngine(
                    SignSequenceClassifier(num_classes=len(class_map)),
                    class_map,
                    checkpoint_path=artifact,
                )
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                failures.append(f"{artifact}: {error}")
                LOGGER.warning("Model artifact unavailable: %s (%s)", artifact, error)
                continue
            print(f"[GUI INFO] Loaded model: {artifact}", flush=True)
            return
        raise RuntimeError("No usable model artifact. " + "; ".join(failures))

    def _single_camera(self, reason: str) -> None:
        self._fallback_reason = reason
        with self._resource_lock:
            self._side_camera = None
        if self.settings.stereo_enabled:
            LOGGER.warning("Single-camera fallback: %s", reason)
        self.telemetry_ready.emit({"single_camera": True, "fallback_reason": reason,
                                   "confidence": self._last_confirmed_confidence})

    def _open_side_camera(
        self, front_index: int, front: TimestampedFrame
    ) -> tuple[CameraWorker | None, TimestampedFrame | None]:
        side_index = self.settings.side_camera_index
        if not self.settings.stereo_enabled:
            self._single_camera("Stereo disabled")
            return None, None
        if side_index == front_index:
            self._single_camera(f"Both views use camera {front_index}. Select different cameras.")
            return None, None
        size = front.frame_buffer.shape[1::-1]
        if self.calibration is None:
            try:
                self.calibration = StereoCalibration.for_camera_pair(
                    PROJECT_ROOT / "configs" / "calibration_params.json",
                    (front_index, side_index), size,
                )
            except FileNotFoundError:
                self._single_camera("Stereo calibration unavailable: calibration_params.json missing")
                return None, None
            except (OSError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
                self._single_camera(f"Invalid stereo calibration: {error}")
                return None, None
        if not self.calibration.available:
            self._single_camera("Stereo calibration unavailable")
            return None, None
        try:
            camera, frame = self._open_camera(side_index, "side")
        except Exception as error:
            self._single_camera(f"Side camera {side_index} unavailable: {error}")
            return None, None
        if frame.frame_buffer.shape[1::-1] != size:
            self._single_camera(f"Side camera {side_index} resolution differs from front camera")
            camera.request_stop()
            return None, None
        with self._resource_lock:
            self._side_camera = camera
        return camera, frame

    def run(self) -> None:
        front_camera: CameraWorker | None = None
        side_camera: CameraWorker | None = None
        vision_thread: threading.Thread | None = None
        try:
            self._load_default_engine()
            candidates = list(dict.fromkeys((self.settings.front_camera_index, *CAMERA_INDICES)))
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
                        self._single_camera(reason)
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
        import cv2

        next_display_at = time.perf_counter()
        last_front_index = -1
        last_side_index = -1
        while not self._stop_event.is_set() and not self.isInterruptionRequested():
            now = time.perf_counter()
            if now < next_display_at and self._stop_event.wait(next_display_at - now):
                break
            next_display_at = max(next_display_at + DISPLAY_INTERVAL_S, time.perf_counter())
            front = front_camera.peek_latest_frame()
            if front is None:
                continue
            with self._resource_lock:
                side_camera = self._side_camera
            side = side_camera.peek_latest_frame() if side_camera is not None else None
            side_index = side.frame_index if side is not None else -1
            if front.frame_index == last_front_index and side_index == last_side_index:
                continue
            last_front_index, last_side_index = front.frame_index, side_index
            with self._overlay_lock:
                front_results = self._front_overlay_results
                side_results = self._side_overlay_results
            front_view = _preview_overlay(front.frame_buffer, front_results)
            if side is None:
                side_view = np.zeros_like(front_view)
                cv2.putText(side_view, "[SINGLE-CAMERA FALLBACK]", (16, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)
            else:
                side_view = _preview_overlay(side.frame_buffer, side_results)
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
        self._publish_telemetry(
            {
                "fps": fps,
                "sync_delta_ms": 0.0,
                "watchdog_drop_rate": 0.0,
                "fusion_status": "[SINGLE-CAMERA FALLBACK]",
                "single_camera": True,
                "fallback_reason": self._fallback_reason,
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
        self.stereo_checkbox = QCheckBox("Enable calibrated dual-camera mode", self)
        self.stereo_checkbox.setChecked(bool(_config_get(configuration, "stereo_enabled")))
        self.confidence_slider = QSlider(Qt.Horizontal, self)
        self.confidence_slider.setRange(35, 100)
        self.confidence_slider.setValue(
            round(float(_config_get(configuration, "confidence_threshold")) * 100)
        )
        self.confidence_value = QLabel(self)

        form = QFormLayout(self)
        form.addRow("Front camera", self.front_camera_spin)
        form.addRow("45° side camera", self.side_camera_spin)
        form.addRow("Stereo fusion", self.stereo_checkbox)
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(self.confidence_slider)
        threshold_row.addWidget(self.confidence_value)
        form.addRow("Confidence threshold", threshold_row)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self
        )
        form.addRow(buttons)

        self.front_camera_spin.valueChanged.connect(self._update_configuration)
        self.side_camera_spin.valueChanged.connect(self._update_configuration)
        self.confidence_slider.valueChanged.connect(self._update_configuration)
        self.stereo_checkbox.toggled.connect(self._update_configuration)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._update_configuration()

    @pyqtSlot()
    def _update_configuration(self) -> None:
        threshold = self.confidence_slider.value() / 100.0
        self.confidence_value.setText(f"{threshold:.2f}")
        _config_set(self.configuration, "front_camera_index", self.front_camera_spin.value())
        _config_set(self.configuration, "side_camera_index", self.side_camera_spin.value())
        _config_set(self.configuration, "confidence_threshold", threshold)
        _config_set(self.configuration, "stereo_enabled", self.stereo_checkbox.isChecked())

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
        self.setWindowTitle("Live ASL Stereo Translator")
        self.resize(1500, 850)
        self._build_ui()
        self._apply_theme()

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        top = QHBoxLayout()
        self.front_view = _video_panel("Front Camera")
        self.side_view = _video_panel("45° Side Camera")
        top.addWidget(self.front_view, 4)
        top.addWidget(self.side_view, 4)

        status_panel = QFrame(self)
        status_panel.setObjectName("statusPanel")
        status_layout = QVBoxLayout(status_panel)
        status_layout.addWidget(QLabel("SYSTEM STATUS"))
        self.sync_badge = _status_badge("Camera Sync", "Idle")
        self.fallback_label = QLabel()
        self.fallback_label.setTextFormat(Qt.PlainText)
        self.fallback_label.setWordWrap(True)
        self.fallback_label.hide()
        self.tracking_badge = _status_badge("MediaPipe", "Idle")
        self.fusion_badge = _status_badge("Stereo Fusion", "Idle")
        self.capture_badge = _status_badge("Sign Capture", "Idle")
        self.fps_label = QLabel("0.0 FPS")
        for widget in (
            self.sync_badge,
            self.fallback_label,
            self.tracking_badge,
            self.fusion_badge,
            self.capture_badge,
            self.fps_label,
        ):
            status_layout.addWidget(widget)
        status_layout.addWidget(QLabel("Prediction confidence"))
        self.confidence_bar = QProgressBar(self)
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setValue(0)
        status_layout.addWidget(self.confidence_bar)
        self.prediction_detail = QLabel("Waiting for inference")
        self.prediction_detail.setWordWrap(True)
        status_layout.addWidget(self.prediction_detail)
        status_layout.addStretch(1)
        top.addWidget(status_panel, 2)
        root.addLayout(top, 7)

        bottom = QFrame(self)
        bottom.setObjectName("bottomPanel")
        bottom_layout = QVBoxLayout(bottom)
        self.ticker = TranslationTicker(bottom)
        bottom_layout.addWidget(self.ticker)
        controls = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.clear_button = QPushButton("Clear Text")
        self.settings_button = QPushButton("Settings")
        self.stop_button.setEnabled(False)
        for button in (
            self.start_button,
            self.stop_button,
            self.clear_button,
            self.settings_button,
        ):
            controls.addWidget(button)
        bottom_layout.addLayout(controls)
        root.addWidget(bottom, 3)
        self.setCentralWidget(central)

        self.start_button.clicked.connect(self.start_pipeline)
        self.stop_button.clicked.connect(self.stop_pipeline)
        self.clear_button.clicked.connect(self.ticker.clear)
        self.settings_button.clicked.connect(self.open_settings)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #121212; color: #F5F5F5; }
            QFrame#statusPanel, QFrame#bottomPanel {
                background: #1B1B1B; border: 1px solid #454545; border-radius: 8px;
            }
            QWidget#videoViewport {
                background: #080808; border: 2px solid #5B5B5B; border-radius: 6px;
            }
            QLabel#statusBadge {
                background: #2A2A2A; border: 1px solid #666; border-radius: 5px;
                padding: 9px;
            }
            QTextEdit#translationText {
                background: #080808; color: #FFFFFF; border: 2px solid #5B5B5B;
                border-radius: 6px; padding: 12px;
            }
            QPushButton {
                background: #292929; border: 1px solid #777; border-radius: 5px;
                padding: 9px 18px; font-weight: 600;
            }
            QPushButton:hover { background: #383838; }
            QPushButton:disabled { color: #777; border-color: #444; }
            QProgressBar { border: 1px solid #777; border-radius: 5px; text-align: center; }
            QProgressBar::chunk { background: #35C76F; }
            """
        )

    @pyqtSlot()
    def start_pipeline(self) -> None:
        if self._stopping or self._close_requested:
            return
        if self.worker is not None and not self.worker.cleanup_complete:
            return
        self.worker = self._worker_factory(replace(self.settings))
        self._reset_stereo_status("Waiting")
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
            self._reset_stereo_status("Stopping")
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
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec_() != QDialog.Accepted:
            return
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
        _set_viewport_frame(self.front_view, front)
        _set_viewport_frame(self.side_view, side)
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
        self.confidence_bar.setValue(round(confidence * 100))
        self.prediction_detail.setText(
            "Last detected: " + prediction_text(gloss, confidence, latency_ms)
        )
        appended = self.ticker.add_gloss(gloss)
        print(
            f"[GUI DEBUG] Translation ticker "
            f"{'updated' if appended else 'debounced'}: {self.ticker.text!r}",
            flush=True,
        )

    def _reset_stereo_status(self, status: str) -> None:
        self._sync_timer.stop()
        self.fallback_label.clear()
        self.fallback_label.hide()
        _set_badge(self.sync_badge, "Camera Sync", status, False)
        _set_badge(self.fusion_badge, "Stereo Fusion", status, False)

    def _sync_expired(self) -> None:
        # The vision thread may itself be stalled, so expire stale status in Qt.
        _set_badge(self.sync_badge, "Camera Sync", "Desynced", False)
        _set_badge(self.fusion_badge, "Stereo Fusion", "Waiting for sync", False)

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
        self.fallback_label.setText(display.fallback_reason)
        self.fallback_label.setVisible(bool(display.fallback_reason))
        self._sync_timer.stop()
        if telemetry.get("sync_lost"):
            self._sync_expired()
            return
        if display.sync_ok:
            self._sync_timer.start(SYNC_STALE_MS)
        _set_badge(self.sync_badge, "Camera Sync", display.sync_text, display.sync_ok)
        _set_badge(
            self.tracking_badge,
            "MediaPipe Tracking",
            display.tracking_text,
            display.tracking_ok,
        )
        _set_badge(
            self.fusion_badge,
            "Stereo Fusion",
            display.fusion_text,
            display.fusion_ok,
        )
        _set_badge(
            self.capture_badge,
            "Sign Capture",
            display.capture_text,
            display.capture_ok,
        )
        self.fps_label.setText(f"{display.fps_text} | Display {self._display_fps:.1f} FPS")
        self.confidence_bar.setValue(display.confidence_percent)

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
        self._reset_stereo_status("Idle")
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


def _video_panel(title: str) -> VideoWidget:
    return VideoWidget(title)


def _status_badge(title: str, value: str) -> QLabel:
    label = QLabel()
    label.setObjectName("statusBadge")
    _set_badge(label, title, value, False)
    return label


def _set_badge(label: QLabel, title: str, value: str, healthy: bool) -> None:
    color = "#35C76F" if healthy else "#F05B5B"
    label.setText(f"{title}: <span style='color:{color}; font-weight:700'>{value}</span>")


def _set_viewport_frame(label: VideoWidget, frame: np.ndarray) -> None:
    label.set_frame(frame)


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
