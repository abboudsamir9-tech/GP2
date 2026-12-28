"""Restricted model-weight and class-map loading."""

from __future__ import annotations

import json
import logging
import os
import pickle
import struct
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

CHECKPOINT_KEYS = {
    "model_state_dict",
    "num_classes",
    "window_size",
    "feature_dim",
    "model_type",
    "epoch",
    "best_val_acc",
}
LOGGER = logging.getLogger(__name__)
_REPLACE_ATTEMPTS = 5
_REPLACE_RETRY_SECONDS = 0.1


class ModelArtifactError(ValueError):
    """A model file could not be decoded or validated for inference."""


def _resolve_checkpoint_output_path(output_path: str | Path) -> tuple[Path, str]:
    """Remove CLI quoting and control characters without changing path spaces."""
    if not isinstance(output_path, (str, Path)):
        raise TypeError("output_path must be a string or Path")
    clean_path = str(output_path).strip()
    clean_path = clean_path.translate({ord(char): None for char in "\x00\r\n\t"})
    clean_path = clean_path.strip().strip("'\"“”‘’").strip()
    if not clean_path:
        raise ValueError("checkpoint output path is empty after sanitization")
    try:
        return Path(clean_path).expanduser().resolve(), clean_path
    except OSError as error:
        if error.errno == 22:
            LOGGER.error("Invalid checkpoint output path: %r", clean_path)
        raise


def _replace_checkpoint_with_retry(temporary_path: Path, output_path: Path) -> None:
    """Wait briefly for transient Windows sharing locks on the target."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(temporary_path, output_path)
            return
        except PermissionError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_RETRY_SECONDS * (attempt + 1))


def load_checkpoint(checkpoint_path: str | Path) -> Mapping[str, Any]:
    try:
        payload = torch.load(
            Path(checkpoint_path), map_location=torch.device("cpu"), weights_only=True
        )
    except (pickle.UnpicklingError, EOFError, IndexError, KeyError, TypeError, struct.error) as error:
        # The restricted PyTorch unpickler can also raise stack/memo errors
        # or type/struct errors when an opcode is malformed or truncated.
        detail = str(error) or "unexpected end of checkpoint data"
        if isinstance(error, pickle.UnpicklingError) and "WeightsUnpickler error:" in detail:
            # Keep the decoder's reason without recommending an unsafe retry.
            # The original exception remains available through __cause__.
            detail = detail.split("WeightsUnpickler error:", 1)[1].strip()
        raise ModelArtifactError(
            f"Restricted deserialization failed for {checkpoint_path}: "
            f"{type(error).__name__}: {detail}"
        ) from error
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint must contain a mapping")
    return payload


def load_model_weights(
    model: nn.Module, checkpoint_path: str | Path, *, strict: bool = True
) -> nn.Module:
    checkpoint = load_checkpoint(checkpoint_path)
    if "model_state_dict" in checkpoint:
        missing = CHECKPOINT_KEYS - set(checkpoint)
        if missing:
            raise ValueError(f"structured checkpoint is missing keys: {sorted(missing)}")
        _validate_checkpoint_schema(model, checkpoint)
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        if hasattr(model, "feature_alignment_enabled"):
            model.feature_alignment_enabled = False
    else:
        state_dict = checkpoint
        if hasattr(model, "feature_alignment_enabled"):
            model.feature_alignment_enabled = False
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint must contain a state dictionary")
    if any(not isinstance(name, str) for name in state_dict):
        raise ValueError("checkpoint parameter names must be strings")
    model.load_state_dict(state_dict, strict=strict)
    return model


def save_training_checkpoint(
    model: nn.Module,
    output_path: str | Path,
    *,
    num_classes: int,
    window_size: int,
    feature_dim: int,
    epoch: int,
    best_val_acc: float,
    model_type: str = "bilstm_attention",
) -> Path:
    if num_classes < 2 or window_size <= 0 or feature_dim <= 0 or epoch < 0:
        raise ValueError("checkpoint dimensions and epoch are invalid")
    if not 0.0 <= best_val_acc <= 1.0:
        raise ValueError("best_val_acc must be in [0, 1]")

    output, clean_path = _resolve_checkpoint_output_path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "num_classes": num_classes,
        "window_size": window_size,
        "feature_dim": feature_dim,
        "model_type": model_type,
        "epoch": epoch,
        "best_val_acc": float(best_val_acc),
    }
    if getattr(model, "model_type", None) == "bilstm_attention":
        payload["model_config"] = {
            "projection_features": model.projection_features,
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "dropout": model.dropout_probability,
            "align_features": model.feature_alignment_enabled,
        }
        payload["feature_alignment"] = (
            "dominant_right_neutral_prefix_v1" if model.feature_alignment_enabled else "none"
        )

    temporary_path: Path | None = None
    try:
        # The handle must be closed before os.replace on Windows.  Keeping the
        # temporary file beside the target also permits an atomic replacement.
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        _replace_checkpoint_with_retry(temporary_path, output)
    except OSError as error:
        if error.errno == 22:
            LOGGER.error("Invalid checkpoint output path: %r", clean_path)
        raise
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                LOGGER.warning(
                    "Could not remove temporary checkpoint: %r", str(temporary_path)
                )

    return output


def save_class_map(class_map: Mapping[int, str], output_path: str | Path) -> Path:
    normalized = load_class_map(class_map)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({str(index): label for index, label in normalized.items()}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return output


def _validate_checkpoint_schema(model: nn.Module, checkpoint: Mapping[str, Any]) -> None:
    expected_classes = getattr(model, "num_classes", None)
    try:
        num_classes = int(checkpoint["num_classes"])
        feature_dim = int(checkpoint["feature_dim"])
        window_size = int(checkpoint["window_size"])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("checkpoint dimensions must be integers") from error
    if expected_classes is not None and num_classes != expected_classes:
        raise ValueError("checkpoint num_classes does not match model")
    expected_features = getattr(model, "input_features", None)
    if expected_features is not None and feature_dim != expected_features:
        raise ValueError("checkpoint feature_dim does not match model")
    if window_size != 45:
        raise ValueError("checkpoint window_size must be 45")
    if str(checkpoint["model_type"]) != "bilstm_attention":
        raise ValueError("unsupported checkpoint model_type")
    # Legacy checkpoints predate the in-memory transform. Do not silently
    # reinterpret their trained coordinate semantics when loading them.
    config = checkpoint.get("model_config", {})
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint model_config must be a mapping")
    enabled = bool(config.get("align_features", False))
    version = checkpoint.get("feature_alignment", "none")
    if version not in ("none", "dominant_right_neutral_prefix_v1"):
        raise ValueError("unsupported checkpoint feature alignment version")
    if enabled and version == "none":
        raise ValueError("aligned checkpoint requires feature alignment version metadata")
    if hasattr(model, "feature_alignment_enabled"):
        model.feature_alignment_enabled = enabled


def load_class_map(
    source: Mapping[int | str, str] | Sequence[str] | str | Path,
) -> dict[int, str]:
    if isinstance(source, (str, Path)):
        with Path(source).open("r", encoding="utf-8") as stream:
            source = json.load(stream)

    if isinstance(source, Mapping):
        class_map = {int(index): str(label) for index, label in source.items()}
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        class_map = {index: str(label) for index, label in enumerate(source)}
    else:
        raise TypeError("class map must be a mapping, sequence, or JSON path")

    if not class_map or sorted(class_map) != list(range(len(class_map))):
        raise ValueError("class map indices must be contiguous and start at zero")
    if any(not label for label in class_map.values()):
        raise ValueError("class labels must be non-empty")
    if len(set(class_map.values())) != len(class_map):
        raise ValueError("class labels must be unique")
    return class_map


__all__ = [
    "CHECKPOINT_KEYS",
    "ModelArtifactError",
    "load_checkpoint",
    "load_class_map",
    "load_model_weights",
    "save_class_map",
    "save_training_checkpoint",
]
