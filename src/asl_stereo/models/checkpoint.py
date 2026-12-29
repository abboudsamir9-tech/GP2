"""Restricted model-weight and class-map loading."""

from __future__ import annotations

import json
import logging
import pickle
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from asl_stereo.artifact_io import reading, staged_outputs
from asl_stereo.artifact_validation import class_indices, read_json, check_checkpoint_map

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


@reading("checkpoint_path")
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


@reading("checkpoint_path")
def load_model_weights(
    model: nn.Module, checkpoint_path: str | Path, *, strict: bool = True, class_map=None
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
    if class_map is not None:
        head = state_dict.get("classification_head.weight")
        if (isinstance(head, torch.Tensor) and hasattr(model, "classification_head")
                and head.shape != model.classification_head.weight.shape):
            raise ValueError("size mismatch for classification_head.weight")
        check_checkpoint_map(checkpoint, checkpoint_path, class_indices(class_map))
    binding = class_map
    if "class_map" in checkpoint:
        binding = class_indices(checkpoint["class_map"])
    model.load_state_dict(state_dict, strict=strict)
    model.artifact_vocabulary = dict(binding) if binding is not None else None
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
    class_map: Mapping[int, str] | None = None,
) -> Path:
    if num_classes < 2 or window_size <= 0 or feature_dim <= 0 or epoch < 0:
        raise ValueError("checkpoint dimensions and epoch are invalid")
    if not 0.0 <= best_val_acc <= 1.0:
        raise ValueError("best_val_acc must be in [0, 1]")
    if getattr(model, "num_classes", num_classes) != num_classes:
        raise ValueError("checkpoint num_classes does not match model")
    if getattr(model, "input_features", feature_dim) != feature_dim:
        raise ValueError("checkpoint feature_dim does not match model")

    output, clean_path = _resolve_checkpoint_output_path(output_path)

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
    if class_map is not None:
        normalized_map = load_class_map(class_map)
        if len(normalized_map) != num_classes:
            raise ValueError("class map size does not match checkpoint num_classes")
        if getattr(model, "artifact_vocabulary", normalized_map) != normalized_map:
            raise ValueError("Cannot rebind restored weights to a different vocabulary")
        payload["class_map"] = normalized_map

    try:
        with staged_outputs(output) as (staged,):
            with staged.open("wb") as stream:
                torch.save(payload, stream)
            loaded = load_checkpoint(staged)
            if set(loaded) != set(payload) or any(
                loaded[name] != value for name, value in payload.items() if name != "model_state_dict"
            ):
                raise ValueError("Generated checkpoint metadata differs from the requested checkpoint")
            saved_state = loaded["model_state_dict"]
            if not isinstance(saved_state, Mapping) or set(saved_state) != set(payload["model_state_dict"]):
                raise ValueError("Generated checkpoint has an invalid state dictionary")
            for name, tensor in payload["model_state_dict"].items():
                saved = saved_state[name]
                if (
                    not isinstance(saved, torch.Tensor)
                    or saved.dtype != tensor.dtype
                    or not torch.isfinite(saved).all().item()
                    or not torch.equal(saved, tensor.detach().cpu())
                ):
                    raise ValueError(f"Generated checkpoint contains invalid weights: {name}")
    except OSError as error:
        if error.errno == 22:
            LOGGER.error("Invalid checkpoint output path: %r", clean_path)
        raise
    return output


def save_class_map(class_map: Mapping[int, str], output_path: str | Path) -> Path:
    normalized = load_class_map(class_map)
    output = Path(output_path)
    with staged_outputs(output) as (staged,):
        staged.write_text(
            json.dumps({str(index): label for index, label in normalized.items()}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        if load_class_map(staged) != normalized:
            raise ValueError("Generated class map differs from the requested vocabulary")
    return output


def _validate_checkpoint_schema(model: nn.Module, checkpoint: Mapping[str, Any]) -> None:
    expected_classes = getattr(model, "num_classes", None)
    try:
        if any(type(checkpoint[key]) is not int for key in ("num_classes", "feature_dim", "window_size")):
            raise ValueError("checkpoint dimensions must be integers")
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
        source = read_json(source)
    return class_indices(source)


__all__ = [
    "CHECKPOINT_KEYS",
    "ModelArtifactError",
    "load_checkpoint",
    "load_class_map",
    "load_model_weights",
    "save_class_map",
    "save_training_checkpoint",
]
