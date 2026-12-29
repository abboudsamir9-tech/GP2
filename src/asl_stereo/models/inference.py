"""Timed CPU inference with restricted checkpoint and TorchScript loading."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from asl_stereo.artifact_io import reading
from asl_stereo.contracts import Prediction
from asl_stereo.translation.confidence_filter import ConfidenceFilter

from asl_stereo.artifact_validation import parse_json
from .checkpoint import ModelArtifactError, load_class_map, load_model_weights


class InvalidModelOutput(ValueError):
    """A window failed the model output contract and cannot participate in a vote."""


@dataclass(frozen=True, slots=True)
class InferenceResult:
    predicted_gloss: str
    class_index: int
    confidence_score: float
    probabilities: tuple[float, ...]
    latency_ms: float

    def __post_init__(self) -> None:
        if not self.predicted_gloss:
            raise ValueError("predicted_gloss must be non-empty")
        if self.class_index < 0:
            raise ValueError("class_index must be non-negative")
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError("confidence_score must be in [0, 1]")
        if self.latency_ms < 0.0:
            raise ValueError("latency_ms must be non-negative")


class InferenceEngine:
    """Own a model in evaluation mode and perform measured CPU inference."""

    MIN_CONFIDENCE = 0.65
    MIN_MARGIN = 0.15

    @reading("class_map", "checkpoint_path")
    def __init__(
        self,
        model: nn.Module,
        class_map: Mapping[int | str, str] | Sequence[str] | str | Path,
        *,
        checkpoint_path: str | Path | None = None,
        strict_weights: bool = True,
        restore_only: bool = False,
    ) -> None:
        self.restore_only = restore_only
        self.device = torch.device("cpu")
        self.feature_alignment_enabled = bool(getattr(model, "feature_alignment_enabled", False))
        self.class_map = load_class_map(class_map)
        self.model = model.to(self.device)
        if checkpoint_path is None and getattr(model, "artifact_vocabulary", self.class_map) != self.class_map:
            raise ValueError("Unverified or incompatible restored model vocabulary")
        if checkpoint_path is not None:
            self.model = self._load_artifact(
                Path(checkpoint_path), strict_weights=strict_weights
            )
        if not isinstance(self.model, torch.jit.ScriptModule):
            self.feature_alignment_enabled = bool(getattr(self.model, "feature_alignment_enabled", False))
        expected_classes = getattr(self.model, "num_classes", None)
        if expected_classes is not None and expected_classes != len(self.class_map):
            if checkpoint_path is not None:
                raise ModelArtifactError("class map size does not match model num_classes")
            raise ValueError("class map size does not match model num_classes")
        self.model.eval()
        self.last_latency_ms: float | None = None

    def _load_artifact(
        self, checkpoint_path: Path, *, strict_weights: bool
    ) -> nn.Module:
        """Load a TorchScript production artifact or a restricted state checkpoint."""
        try:
            if not checkpoint_path.is_file():
                raise ModelArtifactError(f"Model artifact missing or not a file: {checkpoint_path}")
        except OSError as error:
            raise ModelArtifactError(
                f"Cannot access model artifact: {type(error).__name__}: {error}"
            ) from error

        if checkpoint_path.suffix.lower() == ".pt":
            extra_files = {"metadata.json": ""}
            try:
                scripted = torch.jit.load(
                    str(checkpoint_path),
                    map_location=self.device,
                    _extra_files=extra_files,
                )
            except RuntimeError as script_error:
                # Some legacy state dictionaries use a .pt suffix.
                try:
                    return self._load_state_artifact(checkpoint_path, strict_weights=strict_weights)
                except ModelArtifactError as state_error:
                    raise ModelArtifactError(
                        f"TorchScript load failed ({type(script_error).__name__}: {script_error}); "
                        f"{state_error}"
                    ) from state_error
            except (OSError, ValueError) as error:
                raise ModelArtifactError(
                    f"TorchScript load failed ({type(error).__name__}: {error})"
                ) from error

            try:
                self._validate_torchscript_metadata(extra_files["metadata.json"])
            except ValueError as error:
                raise ModelArtifactError(f"TorchScript validation failed: {error}") from error
            try:
                return scripted.to(self.device)
            except RuntimeError as error:
                raise ModelArtifactError(f"TorchScript CPU placement failed: {error}") from error

        return self._load_state_artifact(checkpoint_path, strict_weights=strict_weights)

    def _load_state_artifact(self, checkpoint_path: Path, *, strict_weights: bool) -> nn.Module:
        try:
            load_model_weights(
                self.model, checkpoint_path, strict=strict_weights,
                class_map=None if self.restore_only else self.class_map,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelArtifactError(
                f"Restricted checkpoint load or validation failed "
                f"({type(error).__name__}: {error})"
            ) from error
        return self.model

    def _validate_torchscript_metadata(self, raw_metadata: str | bytes) -> None:
        if not raw_metadata:
            raise ValueError("TorchScript artifact is missing metadata.json")
        try:
            metadata = parse_json(raw_metadata)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
            raise ValueError("TorchScript artifact metadata is invalid") from exc
        if not isinstance(metadata, dict):
            raise ValueError("TorchScript metadata must be a JSON object")
        try:
            if any(type(metadata.get(key)) is not int for key in ("window_size", "feature_dim", "num_classes")):
                raise ValueError("TorchScript metadata dimensions must be integers")
            window_size = int(metadata.get("window_size", -1))
            feature_dim = int(metadata.get("feature_dim", -1))
            num_classes = int(metadata.get("num_classes", -1))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("TorchScript metadata dimensions must be integers") from error
        if window_size != 45:
            raise ValueError("TorchScript window_size must be 45")
        if feature_dim != 138:
            raise ValueError("TorchScript feature_dim must be 138")
        if num_classes != len(self.class_map):
            raise ValueError("class map size does not match TorchScript metadata")
        embedded_map = metadata.get("class_map")
        if embedded_map is None:
            raise ValueError("TorchScript class map is missing")
        if not isinstance(embedded_map, (dict, list)):
            raise ValueError("TorchScript class map must be an embedded object or list")
        try:
            normalized_map = load_class_map(embedded_map)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("TorchScript class map is invalid") from error
        if normalized_map != self.class_map:
            raise ValueError("class map does not match TorchScript metadata")
        alignment = metadata.get("feature_alignment", "none")
        if alignment not in ("none", "dominant_right_neutral_prefix_v1"):
            raise ValueError("unsupported feature alignment version")
        self.feature_alignment_enabled = alignment != "none"

    def predict(
        self, window: torch.Tensor | npt.NDArray[np.float32]
    ) -> InferenceResult:
        if self.restore_only:
            raise ValueError("Weights-only restoration does not establish a vocabulary for inference")
        tensor = self._prepare_window(window)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(tensor)
            if isinstance(output, tuple):
                logits, probabilities = output
            else:
                logits = output
                probabilities = torch.softmax(logits, dim=-1)
        latency_ms = (time.perf_counter() - started) * 1_000.0
        self.last_latency_ms = latency_ms

        expected = (1, len(self.class_map))
        if logits.shape != expected or probabilities.shape != expected:
            raise InvalidModelOutput("model logits and probabilities must have shape (1, num_classes)")
        if not torch.isfinite(logits).all():
            raise InvalidModelOutput("model logits must be finite")
        probabilities = probabilities[0].detach().to("cpu", dtype=torch.float32)
        # Invalid rows can cancel in the mean. Match the final filter's sum
        # tolerance and reject the entire gesture before averaging any votes.
        values = tuple(probabilities.tolist())
        if not all(0.0 <= p <= 1.0 for p in values) or not math.isclose(
            sum(values), 1.0, rel_tol=0.0, abs_tol=2e-5,
        ):
            raise InvalidModelOutput("expected a finite, normalized probability distribution")
        class_index = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[class_index].item())
        return InferenceResult(
            predicted_gloss=self.class_map[class_index],
            class_index=class_index,
            confidence_score=confidence,
            probabilities=values,
            latency_ms=latency_ms,
        )

    def gate_prediction(
        self,
        result: InferenceResult,
        *,
        confidence_threshold: float = MIN_CONFIDENCE,
        margin_threshold: float = MIN_MARGIN,
        window_end_timestamp_ns: int = 0,
    ) -> Prediction:
        """Apply immutable system floors before a result can be confirmed."""
        threshold = max(float(confidence_threshold), self.MIN_CONFIDENCE)
        margin = max(float(margin_threshold), self.MIN_MARGIN)
        labels = tuple(self.class_map[index] for index in range(len(self.class_map)))
        return ConfidenceFilter(
            confidence_threshold=threshold,
            margin_threshold=margin,
        ).apply(
            result.probabilities,
            labels,
            inference_duration_ms=result.latency_ms,
            window_end_timestamp_ns=window_end_timestamp_ns,
        )

    def _prepare_window(
        self, window: torch.Tensor | npt.NDArray[np.float32]
    ) -> torch.Tensor:
        if isinstance(window, np.ndarray):
            if window.dtype != np.float32 or not window.flags.c_contiguous:
                raise TypeError("NumPy windows must be contiguous float32 arrays")
            tensor = torch.from_numpy(window)
        elif isinstance(window, torch.Tensor):
            tensor = window
        else:
            raise TypeError("window must be a torch.Tensor or numpy.ndarray")
        if tuple(tensor.shape) != (1, 45, 138):
            raise ValueError("window must have shape (1, 45, 138)")
        if tensor.dtype != torch.float32:
            raise TypeError("window tensor must have dtype torch.float32")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("window must contain only finite values")
        return tensor.to(self.device, non_blocking=False)


__all__ = ["InferenceEngine", "InferenceResult", "InvalidModelOutput"]
