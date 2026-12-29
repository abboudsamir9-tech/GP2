"""Artifact boundaries shared by expanded and transfer training runs."""

from pathlib import Path

import torch

from asl_stereo.artifact_io import read_artifacts
from asl_stereo.artifact_validation import check_report, file_digest, read_json
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.models.feature_alignment import ALIGNMENT_VERSION
from scripts.optimize_model import load_validated_export


def prior_report(directory: Path, mapping, **sources):
    report = read_json(directory / "evaluation_metrics.json")
    check_report(report, mapping, **sources)
    return report


def evaluation_model(directory, mapping, report):
    model = directory / "optimized_model.pt"
    checkpoint = directory / "best_model.pth"
    benchmark = directory / "quantization_benchmark.json"
    vocabulary = directory / "class_map.json"
    with read_artifacts(model, checkpoint, benchmark, vocabulary):
        source = report["protocol"]["selected_checkpoint_sha256"]
        metrics = read_json(benchmark)
        if (file_digest(checkpoint) != source or load_class_map(vocabulary) != mapping
                or metrics.get("latency_gate_passed") is not True
                or metrics.get("source_sha256") != source
                or metrics.get("export_sha256") != file_digest(model)):
            raise ValueError("Evaluation artifacts do not match the selected checkpoint")
        return load_validated_export(
            model, torch.zeros(1, 45, 138), class_map=mapping,
            feature_alignment=ALIGNMENT_VERSION, source_sha256=source,
        )

