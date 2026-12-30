"""Source-to-window provenance for newly extracted datasets."""

from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import platform
import re

import numpy as np

from asl_stereo.artifact_validation import file_digest, label_ids, parse_json
from asl_stereo.preprocessing.pipeline import PreprocessingConfig
from asl_stereo.preprocessing.windows import STRIDE, WINDOW_SIZE


def environment():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "scipy", "pandas", "h5py", "scikit-learn", "torch",
                 "mediapipe", "opencv-python", "opencv-contrib-python"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def preprocessing():
    return dict(asdict(PreprocessingConfig()), window_size=WINDOW_SIZE, stride=STRIDE,
                feature_dim=138, normalization="shoulder-relative", neutral_hand=0)


def source_digest(path):
    # Raw recordings are outside the transactional HDF5/model store.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_record(path, video, signer, gloss, part, count, reason=None):
    return dict(filename=path.name, sha256=source_digest(path), video=video, signer=signer,
                gloss=gloss, part=part, count=count, rejection=reason)


def manifest(metadata, sources, *, seed=None):
    return dict(metadata_sha256=file_digest(metadata), sources=sources, split_seed=seed,
                environment=environment(), preprocessing=preprocessing())


def encode_manifest(record):
    return np.array([json.dumps(record, allow_nan=False, sort_keys=True)], dtype=object)


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def validate_manifest(artifact, mapping, *, metadata=None, required=False):
    """Check ordered source ranges without reading any held-out features."""
    partitioned = "train" in artifact
    if "source_manifest" not in artifact:
        if required or artifact.attrs.get("schema_version", 1) != 1:
            raise ValueError("Missing source manifest. Re-extract from verified source videos.")
        return None
    if artifact.attrs.get("schema_version") != 2 or artifact["source_manifest"].shape != (1,):
        raise ValueError("Invalid source manifest schema")
    doc = parse_json(artifact["source_manifest"][0])
    if (not isinstance(doc, dict) or not isinstance(doc.get("sources"), list)
            or not _digest(doc.get("metadata_sha256")) or not doc.get("environment")
            or doc.get("preprocessing") != preprocessing()
            or any(artifact.attrs.get(key) != value for key, value in
                   (("window_size", WINDOW_SIZE), ("feature_dim", 138), ("stride", STRIDE)))):
        raise ValueError("Invalid extraction provenance or preprocessing contract")
    if metadata is not None and file_digest(metadata) != doc["metadata_sha256"]:
        raise ValueError("Metadata fingerprint mismatch")
    parts = ("train", "val", "test") if partitioned else ("compact",)
    if partitioned and type(doc.get("split_seed")) is not int:
        raise ValueError("Missing partition seed")
    offsets = dict.fromkeys(parts, 0)
    labels = {}
    for part in parts:
        group = artifact[part] if partitioned else artifact
        labels[part] = label_ids(group["labels"][:], mapping, count=len(group["features"]))
    if not partitioned:
        ids = artifact["video_ids"].asstr()[:]
        people = artifact["signer_ids"].asstr()[:]
    videos, digests, owners, spelling = set(), set(), {}, {}
    for row in doc["sources"]:
        if not isinstance(row, dict):
            raise ValueError("Invalid source record")
        part, video, signer, gloss, n, digest = (
            row.get(k) for k in ("part", "video", "signer", "gloss", "count", "sha256"))
        if (not all(isinstance(s, str) and s.strip() == s and s
                    for s in (video, signer, gloss, row.get("filename")))
                or part not in parts or gloss not in mapping.values() or not _digest(digest)
                or type(n) is not int or n < 0 or bool(row.get("rejection")) != (n == 0)):
            raise ValueError("Invalid source record")
        if video.casefold() in videos or digest in digests:
            raise ValueError("Duplicate source video identity or content")
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", signer)
                or signer.casefold() in {"nan", "none", "null", "unknown"}
                or spelling.setdefault(signer.casefold(), signer) != signer):
            raise ValueError("Invalid source signer identity")
        if owners.setdefault(signer, part) != part:
            raise ValueError("Source signer crosses partitions")
        videos.add(video.casefold())
        digests.add(digest)
        start = offsets[part]
        end = start + n
        if end > len(labels[part]) or any(mapping[int(i)] != gloss for i in labels[part][start:end]):
            raise ValueError("Source window label or count mismatch")
        if not partitioned and (np.any(ids[start:end] != video) or np.any(people[start:end] != signer)):
            raise ValueError("Source window identity mismatch")
        offsets[part] = end
    if any(offsets[p] != len(labels[p]) or not offsets[p] for p in parts):
        raise ValueError("Sources must cover all windows exactly once")
    if partitioned:
        expected = parse_json(artifact.attrs.get("signer_ids", "{}"))
        actual = {p: sorted(s for s, role in owners.items() if role == p) for p in parts}
        if set(expected) != set(parts) or any(sorted(expected[p]) != actual[p] for p in parts):
            raise ValueError("Partition signer manifest mismatch")
    elif artifact.attrs.get("source_video_count") != sum(r["count"] > 0 for r in doc["sources"]):
        raise ValueError("Source video count mismatch")
    return doc
