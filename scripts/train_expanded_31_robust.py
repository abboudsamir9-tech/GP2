"""Train an isolated 31-sign augmentation experiment with frozen signer splits.

Place in GP2/scripts/. No changes to deployed weights, configs, raw videos or HDF5.
The only written files are in a fresh experiment directory under artifacts/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "val", "test")
AUGMENTATION = {
    "cadence_speed_range": [0.75, 1.45],
    "cadence_probability": 0.65,
    "hand_wrist_relative_scale_range": [0.82, 1.35],
    "hand_scale_probability": 0.75,
    "shared_hand_translation_limits_shoulder_widths": [0.06, 0.10, 0.06],
    "shared_hand_translation_probability": 0.55,
    "vertical_axis_scale_range": [0.90, 1.15],
    "vertical_axis_scale_probability": 0.5,
    "base_augmentation": "existing rotation, noise and global scale; base temporal jitter disabled",
}


def resample_cadence(window, rng):
    """Gather actual indexed frames, keeping absent hands absent; crop/pad to 45."""
    if rng.random() >= AUGMENTATION["cadence_probability"]:
        return window.copy()
    speed = rng.uniform(*AUGMENTATION["cadence_speed_range"])
    n = max(2, round(45 / speed))
    indices = np.rint(np.linspace(0, 44, n)).astype(np.int64)
    if n >= 45:
        start = (n - 45) // 2
        indices = indices[start:start + 45]
    else:
        count = 45 - n
        indices = np.pad(indices, (count // 2, count - count // 2), mode="edge")
    return np.ascontiguousarray(window[indices], dtype=np.float32)


def augment_geometry(window, rng):
    """Change hand/body size ratio about the wrist; keep zero hand blocks zero."""
    if window.shape != (45, 138) or window.dtype != np.float32:
        raise ValueError("Expected a float32 45x138 window.")
    joints = window.copy().reshape(45, 46, 3)
    hand_blocks = (slice(0, 21), slice(21, 42))
    present = [np.any(joints[:, block] != 0, axis=(1, 2)) for block in hand_blocks]
    scale = (float(rng.uniform(*AUGMENTATION["hand_wrist_relative_scale_range"]))
             if rng.random() < AUGMENTATION["hand_scale_probability"] else 1.0)
    limits = np.asarray(AUGMENTATION["shared_hand_translation_limits_shoulder_widths"], dtype=np.float32)
    shift = (rng.uniform(-limits, limits).astype(np.float32)
             if rng.random() < AUGMENTATION["shared_hand_translation_probability"]
             else np.zeros(3, dtype=np.float32))
    # Same scale and translation throughout the clip and for both hands.
    # This preserves the motion and relative geometry of two-handed signs.
    for block, mask in zip(hand_blocks, present):
        hand = joints[:, block]
        live = hand[mask].copy()
        wrist = live[:, :1, :].copy()
        hand[mask] = wrist + (live - wrist) * scale + shift
        hand[~mask] = 0.0
    # Mild normalized-axis perturbation, not a physical 3D camera simulation.
    if rng.random() < AUGMENTATION["vertical_axis_scale_probability"]:
        joints[..., 1] *= float(rng.uniform(*AUGMENTATION["vertical_axis_scale_range"]))
    return np.ascontiguousarray(joints.reshape(45, 138), dtype=np.float32)


def frozen_split(data, previous, cmap):
    """Keep the baseline's actual signer partitions, not a regenerated split."""
    if data.group_kind != "signer_id":
        raise ValueError("Dataset has missing signer IDs. Check data/data.csv and preprocessing.")
    if previous.get("class_order") != [cmap[i] for i in sorted(cmap)]:
        raise ValueError("Baseline report class order differs from the 31-sign class map.")
    membership = previous["split_summary"]
    signers = {part: set(membership[part]["signer_ids"]) for part in PARTS}
    original_videos = {part: set(membership[part]["video_ids"]) for part in PARTS}
    for i, a in enumerate(PARTS):
        if not signers[a]:
            raise ValueError(f"Empty original signer membership: {a}")
        for b in PARTS[i + 1:]:
            if signers[a] & signers[b] or original_videos[a] & original_videos[b]:
                raise ValueError("Baseline report partitions overlap; cannot compare safely.")
    assigned = set.union(*signers.values())
    observed = set(data.signer_ids.tolist())
    unknown = sorted(observed - assigned)
    if unknown:
        raise ValueError(f"Dataset has signers outside the frozen split: {unknown}")
    indices, summary = {}, {}
    for part in PARTS:
        ix = np.flatnonzero(np.isin(data.signer_ids, sorted(signers[part])))
        if not len(ix):
            raise ValueError(f"Empty {part} partition.")
        if set(data.labels[ix].tolist()) != set(cmap):
            raise ValueError(f"Not all 31 classes are represented in {part}. Do not regenerate the split.")
        videos = set(data.video_ids[ix].tolist())
        wrong_partition = videos & set.union(*(original_videos[p] for p in PARTS if p != part))
        if wrong_partition:
            raise ValueError(f"Videos crossed baseline partitions: {sorted(wrong_partition)}")
        summary[part] = {
            "signer_ids": sorted(set(data.signer_ids[ix].tolist())),
            "video_ids": sorted(videos),
            "window_count": int(len(ix)),
            "missing_baseline_videos": sorted(original_videos[part] - videos),
            "additional_videos": sorted(videos - original_videos[part]),
        }
        indices[part] = ix
    if sum(len(ix) for ix in indices.values()) != len(data.labels):
        raise ValueError("Some windows were not assigned, or were assigned twice.")
    return indices, summary


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "artifacts/expanded_31_v2/dataset.h5")
    p.add_argument("--metadata", type=Path, default=ROOT / "data/data.csv")
    p.add_argument("--run-dir", type=Path, default=ROOT / "artifacts/expanded_31_robust")
    p.add_argument("--baseline-report", type=Path, default=ROOT / "artifacts/baseline_31/evaluation_metrics.json")
    p.add_argument("--baseline-model", type=Path, default=ROOT / "artifacts/baseline_31/optimized_model.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--check-only", action="store_true", help="Verify data, models and augmentation; write nothing.")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")

    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import h5py
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from asl_stereo.dataset.augmentation import LandmarkAugmentor
    from asl_stereo.dataset.grouped_windows import load_grouped_windows
    from asl_stereo.models import InferenceEngine, SignSequenceClassifier
    from asl_stereo.models.checkpoint import load_class_map, save_class_map, save_training_checkpoint
    from scripts.train_classifier import (
        SequenceDataset, build_evaluation_report, build_warmup_cosine_scheduler,
        compute_class_weights, evaluate, macro_f1_from_report, predict_test_windows, run_epoch,
    )

    dataset = args.dataset.resolve()
    out = args.run_dir.resolve()
    artifact_root = (ROOT / "artifacts").resolve()
    if out == artifact_root or artifact_root not in out.parents:
        raise ValueError("--run-dir must be a new folder inside artifacts/.")
    if not args.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {out}. Use a different --run-dir.")
    cmap = load_class_map(dataset.with_name("class_map.json"))
    if len(cmap) != 31 or cmap != load_class_map(ROOT / "configs/class_map.json"):
        raise ValueError("Dataset and deployed class maps must match and contain 31 signs.")
    with h5py.File(dataset, "r") as artifact:
        if "class_map" not in artifact.attrs or load_class_map(json.loads(artifact.attrs["class_map"])) != cmap:
            raise ValueError("HDF5 class map does not match its adjacent class_map.json.")

    previous = json.loads(args.baseline_report.read_text(encoding="utf-8-sig"))
    data = load_grouped_windows(dataset, metadata_csv=args.metadata, class_map=cmap)
    split, membership = frozen_split(data, previous, cmap)
    print(f"Dataset: {len(data.labels)} windows; {len(cmap)} classes; {len(set(data.video_ids))} videos.", flush=True)
    for part in PARTS:
        entry = membership[part]
        print(f"{part}: {entry['window_count']} windows, {len(entry['video_ids'])} videos, "
              f"{len(entry['signer_ids'])} signers; "
              f"{len(entry['missing_baseline_videos'])} missing / "
              f"{len(entry['additional_videos'])} additional baseline videos.", flush=True)

    class RobustAugmentor:
        def __init__(self, seed=42):
            self.rng = np.random.default_rng(seed)
            # Our cadence transform does not interpolate between present and absent hands.
            self.base = LandmarkAugmentor(speed_range=(1.0, 1.0))
        def __call__(self, window):
            values = resample_cadence(window.numpy(), self.rng)
            base = self.base(torch.from_numpy(values))
            return torch.from_numpy(augment_geometry(base.numpy(), self.rng))

    class RobustDataset(SequenceDataset):
        def __init__(self, *a, augment=False, **kw):
            super().__init__(*a, augment=False, **kw)
            if augment:
                self.augmentor = RobustAugmentor()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    baseline_path = args.baseline_model.resolve()
    baseline_engine = InferenceEngine(
        SignSequenceClassifier(num_classes=len(cmap)), cmap, checkpoint_path=baseline_path
    )
    if not baseline_engine.feature_alignment_enabled:
        raise ValueError("Expected an aligned 31-class baseline model.")
    sample = data.features[split["train"][0]].copy()
    aug = RobustAugmentor()(torch.from_numpy(sample.copy()))
    if tuple(aug.shape) != (45, 138) or aug.dtype != torch.float32 or not bool(torch.isfinite(aug).all()):
        raise ValueError("Augmentation smoke check failed.")
    synthetic = np.zeros((45, 138), dtype=np.float32)
    synthetic[:, 63:126] = 0.2
    synthetic[:, 126] = -0.5
    synthetic[:, 129] = 0.5
    aug_absent = RobustAugmentor()(torch.from_numpy(synthetic))
    if bool((aug_absent[:, :63] != 0).any()):
        raise ValueError("Augmentation invented an absent hand.")
    print("Augmentation, metadata, signer split and deployed baseline checks: PASS", flush=True)
    if args.check_only:
        print("Check-only complete. No training and no files changed.", flush=True)
        return

    # Reset the seeds after the smoke check and baseline model initialization.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    out.mkdir(parents=True, exist_ok=True)
    save_class_map(cmap, out / "class_map.json")
    report = {
        "status": "training",
        "dataset": str(dataset),
        "dataset_sha256": sha256(dataset),
        "baseline_model": str(baseline_path),
        "baseline_sha256": sha256(baseline_path),
        "baseline_report": str(args.baseline_report.resolve()),
        "baseline_report_sha256": sha256(args.baseline_report.resolve()),
        "split_summary": membership,
        "protocol": {
            "source": "frozen baseline signer memberships",
            "checkpoint_selection": "validation video macro-F1 only",
            "comparison": "same current HDF5, videos, signer split and INT8 inference",
            "test_reuse": "previously examined test set, not a fresh independent generalization test",
            "augmentation": AUGMENTATION,
            "live_evidence_required": True,
        },
        "history": [],
    }

    def save_report():
        (out / "evaluation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def loader(part, training=False):
        ix = split[part]
        return DataLoader(
            RobustDataset(data.features[ix], data.labels[ix], augment=training, align_features=True),
            batch_size=8, shuffle=training, num_workers=0,
        )

    def metrics(model, part):
        y, probs = predict_test_windows(model, loader(part))
        result = build_evaluation_report(y, probs, data.video_ids[split[part]], cmap)
        result["macro_f1"] = macro_f1_from_report(result)
        return result

    report["baseline_validation"] = metrics(baseline_engine.model, "val")
    print(f"Baseline validation macro-F1: {report['baseline_validation']['macro_f1']:.4f}", flush=True)
    tr, va = loader("train", True), loader("val")
    model = SignSequenceClassifier(len(cmap), hidden_size=256, num_layers=2, dropout=0.35,
                                   align_features=True).cpu()
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(data.labels[split["train"]], cmap),
                                    label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = build_warmup_cosine_scheduler(optimizer, max_epochs=args.epochs,
                                              warmup_epochs=min(5, args.epochs))
    checkpoint = out / "best_model.pth"
    best, bad = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, tr, criterion, optimizer)
        val_loss, _ = evaluate(model, va, criterion)
        y, probs = predict_test_windows(model, va)
        val_metrics = build_evaluation_report(y, probs, data.video_ids[split["val"]], cmap)
        f1 = macro_f1_from_report(val_metrics)
        scheduler.step()
        report["history"].append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                                  "validation_loss": val_loss, "validation_macro_f1": f1})
        if f1 > best:
            best, bad = f1, 0
            save_training_checkpoint(model, checkpoint, num_classes=len(cmap), window_size=45,
                                     feature_dim=138, epoch=epoch, best_val_acc=val_metrics["test_accuracy"], class_map=cmap)
            report["best_checkpoint_epoch"] = epoch
        else:
            bad += 1
        print(f"Epoch {epoch}/{args.epochs}: train={train_acc:.2%} | val Macro-F1={f1:.4f} | best={best:.4f}", flush=True)
        save_report()
        if epoch >= min(30, args.epochs) and bad >= 20:
            break

    report["best_validation_macro_f1"] = best
    report["status"] = "checkpoint_locked_before_test"
    save_report()
    subprocess.run([sys.executable, str(ROOT / "scripts/optimize_model.py"),
                    "--input-weights", str(checkpoint),
                    "--output-model", str(out / "optimized_model.pt"),
                    "--class-map", str(out / "class_map.json"),
                    "--report-out", str(out / "quantization_benchmark.json")], check=True)
    candidate_engine = InferenceEngine(SignSequenceClassifier(num_classes=len(cmap)), cmap,
                                       checkpoint_path=out / "optimized_model.pt")
    report["candidate_validation"] = metrics(candidate_engine.model, "val")
    report["validation_preference"] = (
        "candidate" if report["candidate_validation"]["macro_f1"] > report["baseline_validation"]["macro_f1"]
        else "baseline"
    )
    report["status"] = "validation_preference_locked_before_test"
    save_report()

    report["baseline_test"] = metrics(baseline_engine.model, "test")
    candidate_test = metrics(candidate_engine.model, "test")
    report.update(candidate_test)
    report["candidate_sha256"] = sha256(out / "optimized_model.pt")
    report["status"] = "complete"
    save_report()

    print("\nSAME-SPLIT BASELINE VS ROBUST CANDIDATE (INT8)", flush=True)
    for phase in ("validation", "test"):
        original = report[f"baseline_{phase}"]
        new = report["candidate_validation"] if phase == "validation" else candidate_test
        print(f"{phase}: accuracy {original['test_accuracy']:.2%} -> {new['test_accuracy']:.2%}; "
              f"Macro-F1 {original['macro_f1']:.4f} -> {new['macro_f1']:.4f}", flush=True)
    print("\nClass                 Baseline recall   Candidate recall   Baseline F1   Candidate F1")
    for word in candidate_test["class_order"]:
        a = report["baseline_test"]["per_class"][word]
        b = candidate_test["per_class"][word]
        print(f"{word:20} {a['recall']:15.1%} {b['recall']:18.1%} {a['f1']:13.3f} {b['f1']:14.3f}")
    order = candidate_test["class_order"]
    print("\nNO/BYE confusions (baseline -> candidate errors):")
    for actual, predicted in (("NO", "BYE"), ("BYE", "NO"), ("BYE", "FIND"), ("YES", "BATHROOM")):
        i, j = order.index(actual), order.index(predicted)
        print(f"{actual} -> {predicted}: {report['baseline_test']['confusion_matrix'][i][j]} "
              f"-> {candidate_test['confusion_matrix'][i][j]}")
    print("\nValidation preference:", report["validation_preference"])
    print("No deployed weights or config files changed. Review results and live-test before deployment.")
    print("Report:", out / "evaluation_metrics.json", flush=True)


if __name__ == "__main__":
    main()
