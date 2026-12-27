"""Fine-tune a five-class checkpoint on an expanded signer-disjoint split.
Place in GP2/scripts/. Outputs are isolated until explicitly deployed.
"""

import argparse
import itertools
import json
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import subprocess

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from asl_stereo.dataset.grouped_windows import load_grouped_windows
from asl_stereo.models import SignSequenceClassifier
from asl_stereo.models.checkpoint import (
    load_class_map,
    save_training_checkpoint,
)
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
        "HELLO",
        "NO",
        "PLEASE",
        "PRICE",
        "SORRY",
        "THANK YOU",
        "WANT",
        "YES",
    ]
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--run-dir", type=Path, default=ROOT / "artifacts" / "transfer_11")
    p.add_argument("--source-dir", type=Path, default=ROOT / "artifacts" / "expanded_11")
    p.add_argument("--old-dir", type=Path, default=ROOT / "backup_5_words")
    args = p.parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    out = args.run_dir.resolve()
    source = args.source_dir.resolve()
    old = args.old_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Run directory already exists: {out}; use a new --run-dir")
    cmap = load_class_map(source / "class_map.json")
    old_map = load_class_map(old / "class_map.json")
    old_report = json.loads((old / "evaluation_metrics.json").read_text(encoding="utf-8-sig"))
    old_checkpoint = old / "weights" / "best_model.pth"
    if not old_checkpoint.is_file():
        old_checkpoint = old / "best_model.pth"
    ckpt = torch.load(old_checkpoint, map_location="cpu", weights_only=True)
    if (
        ckpt["num_classes"] != len(old_map)
        or ckpt["feature_alignment"] != "dominant_right_neutral_prefix_v1"
    ):
        raise ValueError("Old checkpoint is not the expected aligned five-word model")
    if set(old_map.values()) != {"BYE", "HELLO", "NO", "THANK YOU", "YES"}:
        raise ValueError("Old vocabulary does not match the five original words")
    if list(cmap.values()) != EXPECTED and [cmap[i] for i in sorted(cmap)] != EXPECTED:
        raise ValueError(f"Expected {EXPECTED}, got {cmap}")
    data = load_grouped_windows(
        source / "dataset.h5", metadata_csv=ROOT / "data" / "data.csv", class_map=cmap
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
    # Keep old signer roles: no signer used for old training/selection enters test.
    roles = ("train", "val", "test")
    groups = set(data.signer_ids)
    prior = {name: set(old_report["split_summary"][name]["signer_ids"]) for name in roles}
    if any(prior[a] & prior[b] for a, b in itertools.combinations(roles, 2)):
        raise ValueError("Old report contains signer overlap")
    new = sorted(groups - set.union(*prior.values()))
    if len(new) > 10:
        raise ValueError(
            "Too many new signers for this exhaustive assignment; revise split strategy"
        )
    # Count unique videos, not overlapping windows. Choose only by class counts.
    _, first = np.unique(data.video_ids, return_index=True)
    best_split = None
    best_score = float("inf")
    for assignment in itertools.product(roles, repeat=len(new)):
        membership = {name: prior[name] & groups for name in roles}
        for signer, name in zip(new, assignment):
            membership[name].add(signer)
        ix = {
            name: np.flatnonzero(np.isin(data.signer_ids, sorted(membership[name])))
            for name in roles
        }
        counts = [
            np.bincount(
                data.labels[first[np.isin(data.signer_ids[first], sorted(membership[name]))]],
                minlength=len(cmap),
            )
            for name in roles
        ]
        if any(np.any(c < 1) for c in counts) or np.any(counts[2] < 3):
            continue
        total = sum(counts)
        score = sum(
            float(np.square(c / total - ratio).mean())
            for c, ratio in zip(counts, (0.70, 0.15, 0.15))
        )
        if score < best_score:
            best_score, best_split = score, ix
    if best_split is None:
        raise ValueError("Cannot create a valid split while preserving original signer roles")
    split = SimpleNamespace(**best_split)
    out.mkdir(parents=True)
    shutil.copy2(source / "class_map.json", out / "class_map.json")
    report = {
        "split_summary": {},
        "history": [],
        "protocol": {
            "selection": "validation_video_macro_f1_only",
            "split_regenerated": True,
            "previously_used_signers_possible": True,
            "old_signer_roles_preserved": True,
            "test_not_fresh": True,
            "initialization": "five_word_transfer",
        },
    }
    for name in ("train", "val", "test"):
        ix = getattr(split, name)
        report["split_summary"][name] = {
            "video_ids": sorted(set(data.video_ids[ix])),
            "signer_ids": sorted(set(data.signer_ids[ix])),
        }

    def save_report():
        (out / "evaluation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    checkpoint = out / "best_model.pth"
    if checkpoint.exists() or (out / "evaluation_metrics.json").exists():
        raise FileExistsError("Existing training run found; use a separate run directory.")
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
    # Strictly copy every shared tensor, then remap original classifier rows by gloss.
    state = model.state_dict()
    old_state = ckpt["model_state_dict"]
    if set(state) != set(old_state):
        raise ValueError("Checkpoint architecture keys differ")
    head = {"classification_head.weight", "classification_head.bias"}
    for name in state:
        if name not in head:
            if state[name].shape != old_state[name].shape:
                raise ValueError(f"Shape mismatch: {name}")
            state[name] = old_state[name].clone()
    reverse = {word: i for i, word in cmap.items()}
    for old_id, word in old_map.items():
        for name in head:
            state[name][reverse[word]].copy_(old_state[name][old_id])
    model.load_state_dict(state, strict=True)
    print("Transferred original backbone and classifier rows:", old_map, flush=True)
    for name in roles:
        ix = getattr(split, name)
        print(
            name,
            len(set(data.signer_ids[ix])),
            "signers;",
            len(set(data.video_ids[ix])),
            "videos",
            flush=True,
        )
    loss = nn.CrossEntropyLoss(
        weight=compute_class_weights(data.labels[split.train], cmap), label_smoothing=0.1
    )
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if n not in head], "lr": 1e-4},
            {"params": [p for n, p in model.named_parameters() if n in head], "lr": 5e-4},
        ],
        weight_decay=1e-3,
    )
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
            )
            report["best_checkpoint_epoch"] = epoch
            report["best_validation_per_class"] = metrics["per_class"]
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
    scripted = torch.jit.load(str(out / "optimized_model.pt"), map_location="cpu").eval()
    y, scores = predict_test_windows(scripted, loader(split.test))
    report.update(build_evaluation_report(y, scores, data.video_ids[split.test], cmap))
    report["macro_f1"] = macro_f1_from_report(report)
    report["status"] = "complete"
    save_report()
    for word in ("HELLO", "BYE"):
        print(word, report["per_class"][word])
    print(f"Test accuracy: {report['test_accuracy']:.2%}; Macro-F1: {report['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
