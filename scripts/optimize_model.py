"""Quantize, export, and benchmark the production ASL sequence model."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from asl_stereo.models import (  # noqa: E402
    INTERNAL_FEATURE_COUNT,
    SignSequenceClassifier,
    load_checkpoint,
    load_class_map,
    load_model_weights,
)
from asl_stereo.artifact_io import read_artifacts, reading, staged_outputs, validate_output_paths

from asl_stereo.artifact_validation import check_checkpoint_map, parse_json, file_digest

INPUT_SHAPE = (1, 45, 138)
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True, slots=True)
class BenchmarkStats:
    file_size_mb: float
    mean_ms: float
    median_ms: float
    p95_ms: float
    peak_python_alloc_mb: float


class _TraceableQuantizedWrapper(nn.Module):
    """Expose a traceable boundary around Torch 2.3 dynamic-quantized RNNs.

    Dynamic-quantized LSTM modules contain Python shape guards that reject
    tracing proxies in Torch 2.3. Scripting those internal operators first and
    tracing this fixed-shape production boundary retains INT8 execution while
    still producing a traced deployment artifact.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = torch.jit.script(model)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(inputs)


def validate_input_tensor(tensor: torch.Tensor) -> None:
    """Enforce the exact production input contract."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("representative input must be a torch.Tensor")
    if tuple(tensor.shape) != INPUT_SHAPE:
        raise ValueError(f"representative input must have shape {INPUT_SHAPE}")
    if tensor.dtype != torch.float32:
        raise TypeError("representative input must use torch.float32")
    if tensor.device.type != "cpu":
        raise ValueError("representative input must reside on CPU")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("representative input must contain only finite values")


@reading("checkpoint_path")
def load_fp32_classifier(
    checkpoint_path: str | Path,
) -> tuple[SignSequenceClassifier, dict[str, Any]]:
    """Reconstruct the production model from a safe structured checkpoint."""
    checkpoint = load_checkpoint(checkpoint_path)
    required = {
        "model_state_dict",
        "num_classes",
        "window_size",
        "feature_dim",
        "model_type",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"structured checkpoint is missing keys: {sorted(missing)}")
    if int(checkpoint["window_size"]) != INPUT_SHAPE[1]:
        raise ValueError("checkpoint window_size must be 45")
    if int(checkpoint["feature_dim"]) != INPUT_SHAPE[2]:
        raise ValueError("checkpoint feature_dim must be 138")
    if str(checkpoint["model_type"]) != "bilstm_attention":
        raise ValueError("unsupported checkpoint model_type")

    state = checkpoint["model_state_dict"]
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint model_state_dict must be a mapping")
    projection = state.get("feature_projection.0.weight")
    reduction = state.get("temporal_reduction.weight")
    if not isinstance(projection, torch.Tensor) or projection.ndim != 2:
        raise ValueError("checkpoint must contain a 2D feature projection weight")
    if projection.shape[1] != INTERNAL_FEATURE_COUNT:
        raise ValueError(
            f"checkpoint uses {projection.shape[1]} internal features; "
            f"the restored architecture requires {INTERNAL_FEATURE_COUNT} "
            "(138 positions + 138 deltas + 10 hand kinematics)"
        )
    if not isinstance(reduction, torch.Tensor) or reduction.ndim != 2:
        raise ValueError("checkpoint must contain a 2D temporal reduction weight")
    model = SignSequenceClassifier(
        num_classes=int(checkpoint["num_classes"]),
        projection_features=int(projection.shape[0]),
        hidden_size=int(reduction.shape[0]),
        num_layers=int(checkpoint.get("model_config", {}).get("num_layers", 2)),
        dropout=float(checkpoint.get("model_config", {}).get("dropout", 0.35)),
        align_features=bool(checkpoint.get("model_config", {}).get("align_features", False)),
    )
    load_model_weights(model, checkpoint_path, strict=True)
    model.cpu().eval()
    if any(not torch.isfinite(param).all().item() for param in model.parameters()):
        raise ValueError("checkpoint contains non-finite model weights")
    metadata = {
        "num_classes": int(checkpoint["num_classes"]),
        "window_size": int(checkpoint["window_size"]),
        "feature_dim": int(checkpoint["feature_dim"]),
        "internal_feature_dim": INTERNAL_FEATURE_COUNT,
        "model_type": str(checkpoint["model_type"]),
        "feature_alignment": checkpoint.get("feature_alignment", "none"),
        "model_config": checkpoint.get("model_config", {}),
    }
    if "class_map" in checkpoint:
        if not isinstance(checkpoint["class_map"], Mapping):
            raise ValueError("checkpoint class map must be an embedded mapping")
        bound_map = load_class_map(checkpoint["class_map"])
        if len(bound_map) != metadata["num_classes"]:
            raise ValueError("checkpoint class map size does not match num_classes")
        metadata["class_map"] = bound_map
    model.artifact_vocabulary = metadata.get("class_map")
    model.source_sha256 = file_digest(checkpoint_path)
    return model, metadata


def quantize_dynamic_model(model: nn.Module) -> nn.Module:
    """Return a CPU-only dynamic INT8 copy targeting Linear and LSTM layers."""
    source = copy.deepcopy(model).cpu().eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        source,
        {nn.Linear, nn.LSTM},
        dtype=torch.qint8,
        inplace=False,
    )
    return quantized.eval()


@reading("path")
def load_validated_export(
    path: str | Path, representative_input: torch.Tensor, *, class_map: Mapping[int | str, str],
    feature_alignment: str, source_sha256: str | None = None, model_type: str = "bilstm_attention_dynamic_int8",
) -> torch.jit.ScriptModule:
    """Validate the serialized serving artifact and its actual output contract."""
    validate_input_tensor(representative_input)
    normalized_map = load_class_map(class_map)
    extra_files = {METADATA_FILENAME: ""}
    scripted = torch.jit.load(str(path), map_location="cpu", _extra_files=extra_files).eval()
    metadata = parse_json(extra_files[METADATA_FILENAME])
    if not isinstance(metadata, dict) or (
        (source_sha256 is not None and metadata.get("source_sha256") != source_sha256)
        or metadata.get("num_classes") != len(normalized_map)
        or metadata.get("window_size") != INPUT_SHAPE[1]
        or metadata.get("feature_dim") != INPUT_SHAPE[2]
        or metadata.get("internal_feature_dim") != INTERNAL_FEATURE_COUNT
        or metadata.get("model_type") != model_type
        or metadata.get("feature_alignment") != feature_alignment
        or metadata.get("class_map") != {str(i): gloss for i, gloss in normalized_map.items()}
    ):
        raise ValueError("Generated INT8 model metadata does not match the requested contract")
    with torch.no_grad():
        logits, probabilities = scripted(representative_input)
    shape = (1, len(normalized_map))
    if (
        logits.shape != shape or probabilities.shape != shape
        or logits.dtype != torch.float32 or probabilities.dtype != torch.float32
        or not torch.isfinite(logits).all().item()
        or not torch.isfinite(probabilities).all().item()
        or (probabilities < 0).any().item()
        or not torch.allclose(probabilities.sum(dim=-1), torch.ones(1), atol=1e-6, rtol=1e-6)
    ):
        raise ValueError("Generated INT8 model has an invalid inference output")
    return scripted


def export_torchscript(
    model: nn.Module,
    output_path: str | Path,
    representative_input: torch.Tensor,
    *,
    class_map: Mapping[int | str, str],
    model_type: str = "bilstm_attention_dynamic_int8",
) -> torch.jit.ScriptModule:
    """Trace and save the optimized model with its inference contract embedded."""
    validate_input_tensor(representative_input)
    normalized_map = load_class_map(class_map)
    if getattr(model, "artifact_vocabulary", normalized_map) != normalized_map:
        raise ValueError("Unverified or mismatched checkpoint vocabulary for export")
    output, = validate_output_paths(output_path)
    if getattr(model, "num_classes", len(normalized_map)) != len(normalized_map):
        raise ValueError("class map size does not match model num_classes")
    metadata = {
        "schema_version": 1,
        "source_sha256": getattr(model, "source_sha256", None),
        "model_type": model_type,
        "num_classes": len(normalized_map),
        "window_size": INPUT_SHAPE[1],
        "feature_dim": INPUT_SHAPE[2],
        "internal_feature_dim": int(getattr(model, "internal_feature_dim", INTERNAL_FEATURE_COUNT)),
        "class_map": {str(index): label for index, label in normalized_map.items()},
        "feature_alignment": (
            "dominant_right_neutral_prefix_v1" if getattr(model, "feature_alignment_enabled", False) else "none"
        ),
    }
    trace_target = _TraceableQuantizedWrapper(model.cpu().eval()).eval()
    with torch.no_grad():
        traced = torch.jit.trace(
            trace_target, representative_input, check_trace=True, strict=True
        )
    with staged_outputs(output) as (staged,):
        torch.jit.save(
            traced,
            str(staged),
            _extra_files={METADATA_FILENAME: json.dumps(metadata, sort_keys=True)},
        )
        load_validated_export(
            staged, representative_input, class_map=normalized_map,
            feature_alignment=metadata["feature_alignment"], model_type=model_type,
        )
    return traced


def benchmark_model(
    model: nn.Module,
    representative_input: torch.Tensor,
    artifact_path: str | Path,
    *,
    warmup: int = 50,
    iterations: int = 200,
) -> BenchmarkStats:
    """Measure CPU latency and peak Python allocation for a model artifact."""
    validate_input_tensor(representative_input)
    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be non-negative and iterations must be positive")
    model = model.cpu().eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(representative_input)

        timings_ms: list[float] = []
        for _ in range(iterations):
            started = time.perf_counter()
            model(representative_input)
            timings_ms.append((time.perf_counter() - started) * 1_000.0)

        # Trace a separate pass so the latency measurement excludes tracing overhead.
        tracemalloc.start()
        try:
            for _ in range(iterations):
                model(representative_input)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    artifact = Path(artifact_path)
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    return BenchmarkStats(
        file_size_mb=artifact.stat().st_size / (1024.0 * 1024.0),
        mean_ms=float(statistics.fmean(timings_ms)),
        median_ms=float(statistics.median(timings_ms)),
        p95_ms=float(np.percentile(np.asarray(timings_ms), 95)),
        peak_python_alloc_mb=peak_bytes / (1024.0 * 1024.0),
    )


def format_comparison_table(
    baseline: BenchmarkStats, optimized: BenchmarkStats
) -> str:
    headers = ("Model", "Size MB", "Mean ms", "Median ms", "p95 ms", "Peak traced Python MiB")
    rows = (
        ("FP32", *(_format_stat(value) for value in asdict(baseline).values())),
        ("INT8 TorchScript", *(_format_stat(value) for value in asdict(optimized).values())),
    )
    widths = [
        max(len(headers[index]), *(len(str(row[index])) for row in rows))
        for index in range(len(headers))
    ]
    separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    def format_row(row):
        return "| " + " | ".join(
            str(value).ljust(widths[index]) for index, value in enumerate(row)
        ) + " |"

    return "\n".join((separator, format_row(headers), separator, *(format_row(row) for row in rows), separator))


def _format_stat(value: float) -> str:
    return f"{value:.3f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create and benchmark the dynamic-INT8 ASL model."
    )
    parser.add_argument(
        "--input-weights", type=Path, default=PROJECT_ROOT / "weights" / "best_model.pth"
    )
    # No default: an experiment must never silently replace the deployed model.
    parser.add_argument(
        "--output-model", type=Path, required=True,
        help="Where to save the INT8 model, for example artifacts/my_run/optimized_model.pt.",
    )
    parser.add_argument(
        "--class-map", type=Path, default=PROJECT_ROOT / "configs" / "class_map.json"
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Default: quantization_benchmark.json next to --output-model.",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=1,
                        help="CPU thread budget (default: 1, matching live serving)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.num_threads < 1:
        raise ValueError("num-threads must be at least one")
    report_path = args.report_out or args.output_model.with_name("quantization_benchmark.json")
    output, report_path = validate_output_paths(
        args.output_model, report_path, inputs=(args.input_weights, args.class_map),
    )
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    with read_artifacts(args.input_weights, args.class_map):
        return _optimize(args, output, report_path)


def _optimize(args, output, report_path):
    class_map = load_class_map(args.class_map)
    fp32_model, checkpoint_metadata = load_fp32_classifier(args.input_weights)
    if len(class_map) != checkpoint_metadata["num_classes"]:
        raise ValueError("class map size does not match checkpoint num_classes")

    check_checkpoint_map(checkpoint_metadata, args.input_weights, class_map)
    fp32_model.artifact_vocabulary = class_map
    representative_input = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
    int8_model = quantize_dynamic_model(fp32_model)
    with staged_outputs(output, report_path) as (staged_model, staged_report):
        export_torchscript(
            int8_model, staged_model, representative_input, class_map=class_map,
        )
        production_model = load_validated_export(
            staged_model, representative_input, class_map=class_map,
            feature_alignment=checkpoint_metadata["feature_alignment"], source_sha256=fp32_model.source_sha256,
        )
        baseline = benchmark_model(
            fp32_model, representative_input, args.input_weights,
            warmup=args.warmup, iterations=args.iterations,
        )
        optimized = benchmark_model(
            production_model, representative_input, staged_model,
            warmup=args.warmup, iterations=args.iterations,
        )
        report = {
            "input_contract": {"shape": list(INPUT_SHAPE), "dtype": "float32", "device": "cpu"},
            "benchmark": {"warmup": args.warmup, "iterations": args.iterations,
                          "cpu_num_threads": args.num_threads,
                          "allocation_metric": "tracemalloc peak during separate inference pass, excludes native/model memory"},
            "checkpoint_contract": checkpoint_metadata,
            "source_sha256": fp32_model.source_sha256,
            "export_sha256": file_digest(staged_model),
            "baseline_fp32": asdict(baseline),
            "optimized_int8_torchscript": asdict(optimized),
            "latency_gate_ms": 80.0,
            "latency_gate_passed": optimized.p95_ms < 80.0,
            "torch_version": torch.__version__,
        }
        print(format_comparison_table(baseline, optimized))
        if not report["latency_gate_passed"]:
            raise AssertionError(
                f"optimized p95 latency {optimized.p95_ms:.3f} ms must be < 80 ms"
            )
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        staged_report.write_text(serialized, encoding="utf-8")
        if staged_report.read_text(encoding="utf-8") != serialized:
            raise ValueError("Generated benchmark report failed read-back validation")
    print(f"PASS: INT8 TorchScript p95 {optimized.p95_ms:.3f} ms < 80 ms")
    print(f"Report: {report_path}")
    print(f"Model: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
