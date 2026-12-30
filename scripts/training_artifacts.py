"""Artifact boundaries shared by expanded and transfer training runs."""

from pathlib import Path

import torch

from asl_stereo.artifact_io import read_artifacts
from asl_stereo.artifact_validation import check_report, file_digest, read_json
from asl_stereo.models.checkpoint import load_class_map
from asl_stereo.models.feature_alignment import ALIGNMENT_VERSION
from scripts.optimize_model import load_validated_export


def training_provenance(dataset, metadata, vocabulary, epochs, script):
    """Shared 31-class BiLSTM recipe. Custom augmentation is in the run protocol."""
    from asl_stereo.dataset.provenance import environment, preprocessing
    from asl_stereo.dataset.augmentation import LandmarkAugmentor

    root = script.resolve().parents[1]
    files = [script.resolve(), Path(__file__).resolve(), root / "scripts/train_classifier.py",
             root / "scripts/optimize_model.py", root / "scripts/preprocess_dataset.py"]
    for module in ("models", "dataset", "preprocessing", "landmarks"):
        files.extend((root / "src/asl_stereo" / module).glob("*.py"))

    return {
        "dataset_sha256": file_digest(dataset), "metadata_sha256": file_digest(metadata),
        "class_map_sha256": file_digest(vocabulary), "environment": environment(),
        "preprocessing": preprocessing(), "alignment": ALIGNMENT_VERSION,
        "code_sha256": {str(p.relative_to(root)): file_digest(p) for p in sorted(files)},
        "base_augmentation": vars(LandmarkAugmentor(**(
            {"speed_range": (1.0, 1.0)} if script.stem.endswith("_robust") else {}
        ))),
        "recipe": {
            "seed": 42, "threads": 1, "device": "cpu", "workers": 0, "batch_size": 8,
            "epochs": epochs, "warmup_epochs": min(5, epochs), "scheduler": "warmup cosine",
            "patience": 20, "minimum_epochs": min(30, epochs),
            "model": "BiLSTM attention", "hidden": 256, "layers": 2, "projection": 128,
            "internal_features": 286, "dropout": 0.35, "optimizer": "AdamW", "lr": 0.001,
            "weight_decay": 0.001, "loss": "train-weighted cross entropy", "label_smoothing": 0.1,
            "quantization": "dynamic qint8 Linear + LSTM", "evaluation": "mean window probabilities by video",
        },
    }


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

