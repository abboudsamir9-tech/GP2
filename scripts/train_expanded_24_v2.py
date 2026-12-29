"""V2 experiment: fixed baseline signer split, gentler end-aligned augmentation.
Place in GP2/scripts/. Outputs are isolated until explicitly deployed.
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import math
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from asl_stereo.artifact_io import read_artifacts, require_new_model_outputs, write_report
from asl_stereo.dataset.grouped_windows import load_grouped_windows
from asl_stereo.models import SignSequenceClassifier
from asl_stereo.models.checkpoint import (
    load_class_map,
    save_class_map,
    load_model_weights,
    save_training_checkpoint,
)
from asl_stereo.artifact_validation import file_digest
from scripts.training_artifacts import evaluation_model, prior_report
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
        "TOTAL",
    ]
)


class V2Dataset(SequenceDataset):
    def __getitem__(self, index):
        x, label = super().__getitem__(index)
        if float(torch.rand(())) < 0.30:
            return x, label
        # Anchor the latest frame, preserve hand presence at interpolation boundaries.
        speed = 0.8 + 0.4 * float(torch.rand(()))
        t = 44 + (torch.arange(45, dtype=torch.float32) - 44) * speed
        lo = t.floor().long().clamp(0, 44)
        hi = (lo + 1).clamp(max=44)
        a = (t - t.floor()).clamp(0, 1)[:, None]
        y = x[lo] * (1 - a) + x[hi] * a
        nearest = t.round().long().clamp(0, 44)
        masks = []
        for block in (slice(0, 63), slice(63, 126)):
            left = (x[lo, block] != 0).any(dim=1)
            right = (x[hi, block] != 0).any(dim=1)
            boundary = left != right
            y[boundary, block] = x[nearest[boundary], block]
            absent = (x[nearest, block] == 0).all(dim=1) | (t < 0)
            masks.append(absent)
        y[t < 0, 126:] = x[0, 126:]
        joints = y.reshape(45, 46, 3)
        angle = math.radians(-8 + 16 * float(torch.rand(())))
        a, b = math.cos(angle), math.sin(angle)
        u, v = joints[..., 0].clone(), joints[..., 1].clone()
        joints[..., 0] = a * u - b * v
        joints[..., 1] = b * u + a * v
        joints.mul_(0.90 + 0.20 * float(torch.rand(())))
        joints.add_(torch.randn_like(joints) * 0.003)
        joints.sub_(((joints[:, 42] + joints[:, 43]) / 2).unsqueeze(1))
        for block, absent in zip((slice(0, 63), slice(63, 126)), masks):
            y[absent, block] = 0
        return y.contiguous(), label


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--run-dir", type=Path, default=ROOT / "artifacts" / "expanded_24_v2")
    args = p.parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    out = args.run_dir.resolve()
    require_new_model_outputs(out)
    base = ROOT / "artifacts" / "expanded_24"
    if out == base.resolve() or out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    with read_artifacts(base / "dataset.h5", base / "class_map.json", base / "evaluation_metrics.json"):
        return _train(args, out, base)


def _train(args, out, base):
    cmap = load_class_map(base / "class_map.json")
    if list(cmap.values()) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED}, got {cmap}")
    data = load_grouped_windows(
        base / "dataset.h5", metadata_csv=ROOT / "data" / "data.csv", class_map=cmap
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
    previous = prior_report(base, cmap, dataset=base / "dataset.h5")["split_summary"]
    videos = np.asarray(data.video_ids, dtype=str)
    signers = np.asarray(data.signer_ids, dtype=str)
    parts = {}
    for name in ("train", "val", "test"):
        expected = set(map(str, previous[name]["video_ids"]))
        ix = np.flatnonzero(np.isin(videos, list(expected)))
        if set(videos[ix]) != expected or set(signers[ix]) != set(
            map(str, previous[name]["signer_ids"])
        ):
            raise ValueError(f"Baseline split mismatch: {name}")
        if set(data.labels[ix].tolist()) != set(cmap):
            raise ValueError(f"Missing class in {name}")
        parts[name] = ix
    all_ix = np.concatenate(list(parts.values()))
    if len(all_ix) != len(videos) or len(set(all_ix)) != len(videos):
        raise ValueError("Split is not a complete disjoint partition")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(signers[parts[a]]) & set(signers[parts[b]]):
            raise ValueError("Signer leakage")
    split = SimpleNamespace(**parts)
    out.mkdir(parents=True, exist_ok=False)
    save_class_map(cmap, out / "class_map.json")
    for name in ("train", "val", "test"):
        ix = getattr(split, name)
        print(
            f"{name}: {len(ix)} windows, {len(set(data.video_ids[ix]))} videos, {len(set(data.signer_ids[ix]))} signers",
            flush=True,
        )
    report = {
        "status": "training",
        "audit": {"dataset_sha256_before": file_digest(base / "dataset.h5")},
        "class_order": list(cmap.values()),
        "split_summary": {},
        "history": [],
        "protocol": {
            "selection": "validation_class_coverage_then_macro_f1",
            "split_regenerated": False,
            "test_previously_examined": True,
        },
    }
    for name in ("train", "val", "test"):
        ix = getattr(split, name)
        report["split_summary"][name] = {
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
            (V2Dataset if train else SequenceDataset)(
                data.features[ix], data.labels[ix], augment=False, align_features=True
            ),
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
    best, bad = (-1, -1.0, float("-inf")), 0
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
        covered = sum(v["recall"] > 0 for v in metrics["per_class"].values())
        rank = (int(covered == len(cmap)), f1, -vl)
        if rank > best:
            best, bad = rank, 0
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
        print(
            f"Epoch {epoch}: validation Macro-F1={f1:.4f} | coverage={covered}/{len(cmap)}",
            flush=True,
        )
        save_report()
        if epoch >= min(30, args.epochs) and bad >= 20:
            break
    report["best_validation_macro_f1"] = best[1]
    report["best_validation_full_coverage"] = bool(best[0])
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
    load_model_weights(model, checkpoint, class_map=cmap)
    y, scores = predict_test_windows(model, loader(split.test))
    fp = build_evaluation_report(y, scores, data.video_ids[split.test], cmap)
    fp["macro_f1"] = macro_f1_from_report(fp)
    report["fp32_test"] = fp
    scripted = evaluation_model(out, cmap, report)
    y, scores = predict_test_windows(scripted, loader(split.test))
    report.update(build_evaluation_report(y, scores, data.video_ids[split.test], cmap))
    report["macro_f1"] = macro_f1_from_report(report)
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
