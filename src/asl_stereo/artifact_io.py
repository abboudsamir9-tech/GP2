"""Safe publication of offline artifacts.

Single-file replacement is atomic on the destination filesystem. Related
offline files have rollback copies until every replacement succeeds. Live
deployment files are deliberately outside the offline publication mechanism.
"""

from __future__ import annotations

import functools
import inspect
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_owned_stages = ContextVar("owned_artifact_stages", default=frozenset())
PROTECTED_ARTIFACTS = (
    "weights/best_model.pth",
    "weights/optimized_model.pt",
    "configs/class_map.json",
    "reports/evaluation_metrics.json",
    "reports/quantization_benchmark.json",
)


def validate_output_paths(*paths: str | Path, inputs: Iterable[str | Path] = ()) -> tuple[Path, ...]:
    return _validate(paths, inputs, pending=False)


def _check_pending(output: Path) -> None:
    if output.parent.is_dir():
        prefix = os.path.normcase(f".{output.name}.")
        recovery_copies = [
            entry for entry in output.parent.iterdir()
            if entry == _marker(output) or (
                os.path.normcase(entry.name).startswith(prefix) and entry.name.endswith(".backup")
            )
        ]
        if recovery_copies:
            raise FileExistsError(
                f"Unfinished publication for {output}; inspect recovery copies "
                f"before accessing the artifact: {recovery_copies}"
            )


def _validate(paths, inputs, *, pending):
    """Reject deployment targets and ambiguous input/output destinations."""
    outputs = tuple(Path(path).expanduser().resolve() for path in paths)
    if not outputs:
        raise ValueError("Specify at least one destination")
    protected = {(PROJECT_ROOT / name).resolve() for name in PROTECTED_ARTIFACTS}
    sources = {Path(path).expanduser().resolve() for path in inputs}
    if len(set(outputs)) != len(outputs):
        raise ValueError("Artifact output paths must be distinct")
    for output in outputs:
        if output in protected:
            raise ValueError(f"Offline operations cannot replace deployed artifact {output}; use a run directory")
        if output in sources:
            raise ValueError(f"Artifact output would overwrite an input: {output}")
        if output.exists() and not output.is_file():
            raise ValueError(f"Artifact output is not a regular file: {output}")
        if output.name.lower().endswith((".gp2-txn", ".backup", ".partial")):
            raise ValueError(f"Reserved recovery path: {output}")
        if not pending:
            _check_pending(output)
        # Resolve symlinks above and detect existing hard-link aliases too.
        for other in protected | sources | (set(outputs) - {output}):
            if output.exists() and other.exists() and output.samefile(other):
                raise ValueError(f"Artifact output {output} aliases {other}")
    return outputs


def require_new_model_outputs(run_directory: Path) -> None:
    """Existing input datasets/maps may remain in a run directory."""
    outputs = validate_output_paths(*(
        run_directory / name for name in (
            "best_model.pth", "optimized_model.pt",
            "evaluation_metrics.json", "quantization_benchmark.json",
        )
    ))
    if any(path.exists() for path in outputs):
        raise FileExistsError("Existing training artifacts found; use a separate run directory.")


def replace_with_retry(source: Path, destination: Path) -> None:
    """Retry transient Windows sharing violations without truncating a target."""
    for attempt in range(5):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))


def _sibling(destination: Path, suffix: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=suffix, delete=False
    ) as stream:
        return Path(stream.name)


def _sync_file(path: Path) -> None:
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def _clean(path: Path) -> None:
    path.unlink(missing_ok=True)


def _marker(path):
    return path.with_name(f".{path.name}.gp2-txn")


@contextmanager
def _locks(paths, *, shared=False):
    """Kernel releases these locks even on hard exit. Never unlink a live lock inode."""
    directory = Path(tempfile.gettempdir()) / "gp2-artifact-locks"
    directory.mkdir(exist_ok=True)
    with ExitStack() as stack:
        for path in sorted(paths):
            key = hashlib.sha256(os.fsencode(os.path.normcase(path))).hexdigest()
            stream = stack.enter_context((directory / key).open("a+b"))
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    import ctypes
                    from ctypes import wintypes

                    # MSVCRT's read lock is exclusive too. LockFileEx with
                    # FAIL_IMMEDIATELY takes a shared byte lock on the same range.
                    handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
                    overlapped = ctypes.create_string_buffer(32)
                    flags = 1 if shared else 3
                    if not ctypes.windll.kernel32.LockFileEx(handle, flags, 0, 1, 0, overlapped):
                        raise ctypes.WinError()
                else:
                    import fcntl
                    fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except OSError as error:
                raise BlockingIOError(f"Cannot lock artifact {path}: {error}") from error
        yield


@contextmanager
def read_artifacts(*paths):
    """Hold shared locks from pending-record checks through the final file read."""
    files = {Path(p).expanduser().resolve() for p in paths if p is not None}
    with _locks(files, shared=True):
        for path in files:
            if path.suffix.lower() in {".backup", ".partial", ".gp2-txn", ".tmp"} and path not in _owned_stages.get():
                raise ValueError(f"Unpublished artifact cannot be used as input: {path}")
            _check_pending(path)
        yield


def reading(*names):
    """Guard path arguments across a workflow, including repeated opens."""
    def decorate(function):
        signature = inspect.signature(function)
        for name in names:
            if name not in signature.parameters:
                raise ValueError(f"Unknown artifact parameter: {name}")

        @functools.wraps(function)
        def guarded(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            paths = [bound.arguments[name] for name in names]
            with read_artifacts(*(p for p in paths if isinstance(p, (str, Path)))):
                return function(*args, **kwargs)
        return guarded
    return decorate


def _identity(path):
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return [path.stat().st_size, digest.hexdigest()]


def _verify(path, expected):
    if _identity(path) != expected:
        raise ValueError(f"Missing artifact or integrity mismatch: {path}")


def _encoded(record):
    return json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")


def _record(path, data):
    """Only a complete, synced record may replace the previous decision."""
    contents = _encoded(data)
    temporary = _sibling(path, ".partial")
    try:
        with temporary.open("wb") as stream:
            stream.write(hashlib.sha256(contents).hexdigest().encode() + b"\n" + contents)
            stream.flush()
            os.fsync(stream.fileno())
        if _read(temporary) != data:
            raise ValueError(f"Transaction write failed validation: {path}")
        replace_with_retry(temporary, path)
    finally:
        _clean(temporary)


def _read(path):
    try:
        checksum, data = path.read_bytes().split(b"\n", 1)
        if checksum != hashlib.sha256(data).hexdigest().encode():
            raise ValueError("checksum mismatch")
        record = json.loads(data)
        if not isinstance(record, dict):
            raise ValueError("invalid structure")
        return record
    except ValueError as error:
        raise ValueError(f"Corrupt transaction record {path}: {error}") from error


def _backup(path, transaction):
    return path.with_name(f".{path.name}.{transaction}.backup")


def _make_backup(path, backup, expected):
    partial = backup.with_suffix(".partial")
    try:
        with partial.open("xb"):
            pass
        shutil.copy2(path, partial)
        _sync_file(partial)
        _verify(partial, expected)
        replace_with_retry(partial, backup)
    finally:
        _clean(partial)


def _decide(paths, record, phase):
    updated = dict(record, phase=phase)
    _record(_marker(paths[0]), updated)
    return updated


def _finish(paths):
    """Use the coordinator's persisted decision, including after an interrupted rename."""
    coordinator = _marker(paths[0])
    record = _read(coordinator)
    phase = record.get("phase")
    transaction = record.get("id")
    if (phase not in ("preparing", "publishing", "committed", "rolled_back", "released")
            or record.get("paths") != list(map(str, paths))
            or not isinstance(transaction, str) or uuid.UUID(transaction).hex != transaction):
        raise ValueError(f"Invalid transaction or incorrect ordered destinations: {coordinator}")
    for key in ("originals", "candidates"):
        identities = record.get(key)
        if not isinstance(identities, list) or len(identities) != len(paths):
            raise ValueError(f"Incomplete {key} in transaction record: {coordinator}")
        for identity in identities:
            if key == "originals" and identity is None:
                continue
            if (not isinstance(identity, list) or len(identity) != 2
                    or not isinstance(identity[0], int) or identity[0] < 0
                    or not isinstance(identity[1], str) or len(identity[1]) != 64):
                raise ValueError(f"Invalid {key} in transaction record: {coordinator}")
    originals = record["originals"]
    candidates = record["candidates"]
    backups = [_backup(path, transaction) for path in paths]
    entries = list(zip(paths, originals, candidates, backups, strict=True))
    reserved = [paths[0]]
    for path in paths[1:]:
        marker = _marker(path)
        if not marker.exists() and phase in ("preparing", "released"):
            continue
        if _read(marker) != {"id": transaction, "coordinator": str(coordinator)}:
            if phase in ("preparing", "released"):
                # A different transaction acquired a previously unreserved path.
                continue
            raise ValueError(f"Conflicting transaction record: {marker}")
        reserved.append(path)

    if phase == "publishing":
        # Preflight every restore before touching any file. A previously restored
        # destination already has its original hash, even if its backup was consumed.
        restore = []
        for path, old, new, backup in entries:
            current = _identity(path)
            if current == old:
                continue
            if current != new:
                raise ValueError(f"Unexpected destination content: {path}")
            if old is not None:
                _verify(backup, old)
            restore.append((path, old, backup))
        for path, old, backup in reversed(restore):
            if old is None:
                path.unlink()
            else:
                replace_with_retry(backup, path)
            _verify(path, old)
        record = _decide(paths, record, "rolled_back")

    if phase != "released":
        for path, old, new, backup in entries:
            if path in reserved:
                _verify(path, new if phase == "committed" else old)
        for path, old, new, backup in entries:
            _clean(backup.with_suffix(".partial"))
            _clean(backup)
            _clean(path.with_name(f".{path.name}.{transaction}.tmp"))
        _decide(paths, record, "released")
    # Only release reservations once all data work is finished. The coordinator
    # is last so it remains discoverable throughout interrupted cleanup.
    for path in reversed(reserved):
        _clean(_marker(path))
    return record["phase"]


def recover_outputs(*paths: str | Path) -> str:
    """Recover trusted offline destinations supplied in original publication order."""
    destinations = _validate(paths, (), pending=True)
    with _locks(destinations):
        if not _marker(destinations[0]).exists():
            validate_output_paths(*destinations)
            return "no pending transaction"
        return _finish(destinations)


def _publish(paths, stages, transaction):
    coordinator = _marker(paths[0])
    record = {
        "id": transaction, "paths": list(map(str, paths)), "phase": "preparing",
        "originals": [_identity(path) for path in paths],
        "candidates": [_identity(stage) for stage in stages],
    }
    try:
        _record(coordinator, record)
        for path in paths[1:]:
            _record(_marker(path), {"id": transaction, "coordinator": str(coordinator)})
        for path, old in zip(paths, record["originals"]):
            if old is not None:
                _make_backup(path, _backup(path, transaction), old)
        for path, old in zip(paths, record["originals"]):
            _verify(path, old)
            if old is not None:
                _verify(_backup(path, transaction), old)
        record = _decide(paths, record, "publishing")
        for path, stage, new in zip(paths, stages, record["candidates"]):
            _verify(stage, new)
            replace_with_retry(stage, path)
            _verify(path, new)
        _decide(paths, record, "committed")
    except BaseException as error:
        if coordinator.exists():
            try:
                _finish(paths)
            except Exception as failure:
                raise RuntimeError(
                    f"Publication rollback was incomplete or cleanup failed: {failure}. "
                    f"Recovery copies and transaction record: {coordinator}"
                ) from error
        raise
    _finish(paths)


@contextmanager
def staged_outputs(*paths: str | Path) -> Iterator[tuple[Path, ...]]:
    """Reserve destinations through candidate creation, validation and publication."""
    destinations = validate_output_paths(*paths)
    with _locks(destinations):
        validate_output_paths(*destinations)
        transaction = uuid.uuid4().hex
        stages = []
        try:
            for destination in destinations:
                destination.parent.mkdir(parents=True, exist_ok=True)
                stage = destination.with_name(f".{destination.name}.{transaction}.tmp")
                with stage.open("xb"):
                    pass
                stages.append(stage)
            token = _owned_stages.set(_owned_stages.get().union(stages))
            try:
                yield tuple(stages)
            finally:
                _owned_stages.reset(token)
            for stage in stages:
                if not stage.is_file() or stage.stat().st_size == 0:
                    raise ValueError(f"Staged artifact is missing or empty: {stage}")
                _sync_file(stage)
            validate_output_paths(*destinations)
            if len(destinations) == 1:
                replace_with_retry(stages[0], destinations[0])
            else:
                _publish(destinations, stages, transaction)
        finally:
            for stage in stages:
                try:
                    _clean(stage)
                except OSError:
                    LOGGER.warning("Artifact cleanup failed for %s", stage, exc_info=True)


def write_report(path: Path, report: dict) -> None:
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with staged_outputs(path) as (staged,):
        staged.write_text(serialized, encoding="utf-8")
        if staged.read_text(encoding="utf-8") != serialized:
            raise ValueError("Generated training report failed read-back validation")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recover an interrupted offline artifact publication")
    parser.add_argument("destinations", nargs="+", help="All original destination paths in order")
    print(recover_outputs(*parser.parse_args().destinations))
