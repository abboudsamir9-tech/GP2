"""Train an expanded vocabulary on a new signer-disjoint split.
Place in GP2/scripts/. Outputs are isolated until explicitly deployed.
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import subprocess

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from asl_stereo.artifact_io import read_artifacts, require_new_model_outputs, write_report
from asl_stereo.dataset.grouped_windows import load_grouped_windows, split_grouped_windows
from asl_stereo.models import SignSequenceClassifier
from asl_stereo.models.checkpoint import (
    load_class_map,
    save_training_checkpoint,
)
from asl_stereo.artifact_validation import file_digest
from scripts.training_artifacts import evaluation_model, training_provenance
from scripts.train_classifier import (
    SequenceDataset,
    build_evaluation_report,
    build_warmup_cosine_scheduler,
    compute_class_weights,
    evaluate,
    macro_f1_from_report,
    predict_test_windows,
    run_epoch,
)

EXPECTED = sorted(
    [
        "BUY",
        "BYE",
        "DONT WANT",
        "FIND",
        "GIVE",
        "HELLO",
        "LOOK FOR",
        "NO",
        "OPEN WALLET",
        "PLEASE",
        "PRICE",
        "SORRY",
        "THANK YOU",
        "WAIT",
        "WANT",
        "WHERE",
        "YES",
        "BATHROOM",
        "CHANGE",
        "CHEAP",
        "CREDIT CARD",
        "EXPENSIVE",
        "PAY",
        "TOTAL", "BREAD", "HELP", "MILK", "ONLY ONE", "THREE", "TWO", "WATER",
    ]
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, default=ROOT / "data/data.csv")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--run-dir", type=Path, default=ROOT / "artifacts" / "expanded_31")
    args = p.parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    out = args.run_dir.resolve()
    require_new_model_outputs(out)
    with read_artifacts(out / "dataset.h5", out / "class_map.json", args.metadata):
        return _train(args, out)


def _train(args, out):
    cmap = load_class_map(out / "class_map.json")
    if list(cmap.values()) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED}, got {cmap}")
    data = load_grouped_windows(
        out / "dataset.h5", metadata_csv=args.metadata, class_map=cmap, require_manifest=True
    )
    if data.group_kind != "signer_id" or set(data.labels.tolist()) != set(cmap):
        raise ValueError("All classes need valid samples and known signer IDs")
    for i, name in sorted(cmap.items()):
        mask = data.labels == i
        print(
            name,
            "videos:",
            len(set(data.video_ids[mask])),
            "signers:",
            len(set(data.signer_ids[mask])),
        )
    split = split_grouped_windows(data.labels, data.groups, video_ids=data.video_ids, seed=42)
    for name in ("train", "val", "test"):
        ix = getattr(split, name)
        print(
            f"{name}: {len(ix)} windows, {len(set(data.video_ids[ix]))} videos, {len(set(data.signer_ids[ix]))} signers",
            flush=True,
        )
    report = {
        "status": "training",
        **training_provenance(out / "dataset.h5", args.metadata, out / "class_map.json", args.epochs, Path(__file__)),
        "split_seed": split.seed,
        "audit": {"dataset_sha256_before": file_digest(out / "dataset.h5")},
        "class_order": list(cmap.values()),
        "split_summary": {},
        "history": [],
        "protocol": {
            "selection": "validation_video_macro_f1_only",
            "split_regenerated": True,
            "previously_used_signers_possible": True,
        },
    }
    for name in ("train", "val", "test"):
        ix = getattr(split, name)
        report["split_summary"][name] = {
            "window_count": len(ix), "window_indices": ix.tolist(),
            "video_ids": sorted(set(data.video_ids[ix])),
            "signer_ids": sorted(set(data.signer_ids[ix])),
        }

    def save_report():
        write_report(out / "evaluation_metrics.json", report)

    checkpoint = out / "best_model.pth"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)

    def loader(ix, train=False):
        return DataLoader(
            SequenceDataset(data.features[ix], data.labels[ix], augment=train, align_features=True),
            batch_size=8,
            shuffle=train,
            num_workers=0,
        )

    tr, va = loader(split.train, True), loader(split.val)
    model = SignSequenceClassifier(
        len(cmap), hidden_size=256, num_layers=2, dropout=0.35, align_features=True
    ).cpu()
    loss = nn.CrossEntropyLoss(
        weight=compute_class_weights(data.labels[split.train], cmap), label_smoothing=0.1
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = build_warmup_cosine_scheduler(
        opt, max_epochs=args.epochs, warmup_epochs=min(5, args.epochs)
    )
    best, bad = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, tr, loss, opt)
        vl, _ = evaluate(model, va, loss)
        y, scores = predict_test_windows(model, va)
        metrics = build_evaluation_report(y, scores, data.video_ids[split.val], cmap)
        f1 = macro_f1_from_report(metrics)
        sched.step()
        report["history"].append(
            {
                "epoch": epoch,
                "train_loss": tl,
                "train_accuracy": ta,
                "validation_loss": vl,
                "validation_macro_f1": f1,
            }
        )
        if f1 > best:
            best, bad = f1, 0
            save_training_checkpoint(
                model,
                checkpoint,
                num_classes=len(cmap),
                window_size=45,
                feature_dim=138,
                epoch=epoch,
                best_val_acc=metrics["test_accuracy"],
                class_map=cmap,
            )
            report["protocol"]["selected_checkpoint_sha256"] = file_digest(checkpoint)
            report["best_checkpoint_epoch"] = epoch
        else:
            bad += 1
        print(f"Epoch {epoch}: validation Macro-F1={f1:.4f}", flush=True)
        save_report()
        if epoch >= min(30, args.epochs) and bad >= 20:
            break
    report["best_validation_macro_f1"] = best
    report["status"] = "selection_locked_before_test"
    save_report()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "optimize_model.py"),
            "--input-weights",
            str(checkpoint),
            "--output-model",
            str(out / "optimized_model.pt"),
            "--class-map",
            str(out / "class_map.json"),
            "--report-out",
            str(out / "quantization_benchmark.json"),
        ],
        check=True,
    )
    scripted = evaluation_model(out, cmap, report)
    y, scores = predict_test_windows(scripted, loader(split.test))
    report.update(build_evaluation_report(y, scores, data.video_ids[split.test], cmap))
    report["macro_f1"] = macro_f1_from_report(report)
    report["candidate_sha256"] = file_digest(out / "optimized_model.pt")
    report["status"] = "complete"
    save_report()
    order = report["class_order"]
    matrix = report["confusion_matrix"]
    print("\nPer-class metrics:")
    for word in order:
        print(word, report["per_class"][word])
    errors = sorted(
        (
            (int(matrix[i][j]), actual, predicted)
            for i, actual in enumerate(order)
            for j, predicted in enumerate(order)
            if i != j and matrix[i][j] > 0
        ),
        reverse=True,
    )
    print("\nAll classification confusions (actual -> predicted):")
    for count, actual, predicted in errors:
        print(f"{actual:15} -> {predicted:15} : {count} error(s)")
    print("Total incorrect predictions:", sum(count for count, _, _ in errors))
    if not errors:
        print("No classification confusions.")
    print(f"Test accuracy: {report['test_accuracy']:.2%}; Macro-F1: {report['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

