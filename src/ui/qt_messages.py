"""UI-safe mappings for pipeline telemetry and prediction records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class TelemetryDisplay:
    sync_text: str
    sync_ok: bool
    tracking_text: str
    tracking_ok: bool
    fusion_text: str
    fusion_ok: bool
    fps_text: str
    confidence_percent: int
    capture_text: str = "Waiting for hands"
    capture_ok: bool = False
    fallback_reason: str = ""


def map_telemetry(
    telemetry: Mapping[str, Any], *, confidence: float = 0.0
) -> TelemetryDisplay:
    delta_ms = abs(float(telemetry.get("sync_delta_ms", float("inf"))))
    single_camera = bool(telemetry.get("single_camera", False))
    sync_ok = not single_camera and not telemetry.get("sync_lost") and delta_ms <= 40.0
    tracking = bool(telemetry.get("mediapipe_tracking", False))
    fusion_mode = str(telemetry.get("fusion_status", "Fallback"))
    fusion_ok = sync_ok and fusion_mode.casefold() == "triangulated"
    fps = max(0.0, float(telemetry.get("fps", 0.0)))
    capture_fps = telemetry.get("capture_fps")
    latency_ms = telemetry.get("inference_latency_ms")
    confidence_percent = round(max(0.0, min(1.0, confidence)) * 100)
    return TelemetryDisplay(
        sync_text=(
            "[SINGLE-CAMERA FALLBACK]"
            if single_camera
            else "Synchronized" if sync_ok else "Desynced"
        ),
        sync_ok=sync_ok,
        tracking_text="Active" if tracking else "Lost",
        tracking_ok=tracking,
        fusion_text=(
            "[SINGLE-CAMERA FALLBACK]"
            if single_camera
            else "Triangulated" if fusion_ok else "Fallback"
        ),
        fusion_ok=fusion_ok,
        fps_text=(
            f"Capture {float(capture_fps):.1f} | Extraction {fps:.1f} FPS"
            + (f" | Inference {float(latency_ms):.1f} ms" if latency_ms is not None else "")
            if capture_fps is not None else f"{fps:.1f} FPS"
        ),
        confidence_percent=confidence_percent,
        capture_text=str(telemetry.get("gesture_state", "Waiting for hands")),
        capture_ok=bool(telemetry.get("gesture_recording", False)),
        fallback_reason=str(telemetry.get("fallback_reason", "")) if single_camera else "",
    )


def prediction_text(gloss: str, confidence: float, latency_ms: float) -> str:
    safe_gloss = " ".join(str(gloss).strip().split())
    return f"{safe_gloss} · {confidence:.0%} · {latency_ms:.1f} ms"


__all__ = ["TelemetryDisplay", "map_telemetry", "prediction_text"]
