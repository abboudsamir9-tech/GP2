"""Hard exits bypass Python exception handlers. Use only disposable offline paths."""

import subprocess
import sys
from pathlib import Path

import pytest

from asl_stereo import artifact_io as io


CHILD = """
import sys, os
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import artifact_io as io

event = sys.argv[2]
paths = list(map(Path, sys.argv[3:]))
replace = io.replace_with_retry
copy = io.shutil.copy2
clean = io._clean
open_file = Path.open

def interrupt_record(path, mode='r', *args, **kwargs):
    if mode == 'wb' and '.gp2-txn.' in path.name and event == 'partial-record':
        with open_file(path, mode) as stream:
            stream.write(b'incomplete')
            stream.flush()
            os.fsync(stream.fileno())
        os._exit(77)
    return open_file(path, mode, *args, **kwargs)

def stop(name):
    if event == name:
        os._exit(77)

def copy_backup(source, partial):
    if event == 'copy' and source == paths[1]:
        partial.write_bytes(source.read_bytes()[:1])
        os._exit(77)
    copy(source, partial)
    stop('before-validation')

def rename(source, path):
    if path == io._marker(paths[0]):
        phase = io._read(source)['phase']
        stop('before-' + phase)
        replace(source, path)
        stop('after-' + phase)
        return
    if path in paths and source.suffix == '.tmp':
        if event == 'rollback' and path == paths[2]:
            raise OSError('injected rename failure')
        replace(source, path)
        stop('replace-' + str(paths.index(path)))
        return
    replace(source, path)
    if source.suffix == '.backup':
        stop('rollback')
        stop('recover')
    if path.suffix == '.backup':
        stop('backup')
    if path == io._marker(paths[1]):
        stop('reservation')

def cleanup(path):
    clean(path)
    if path.suffix == '.backup':
        stop('cleanup')
    if path == io._marker(paths[-1]):
        stop('release')

io._clean = cleanup
Path.open = interrupt_record
io.shutil.copy2 = copy_backup
io.replace_with_retry = rename
if event == 'recover':
    io.recover_outputs(*paths)
elif event == 'contender':
    try:
        with io.staged_outputs(paths[-1]):
            raise AssertionError('overlapping writer accepted')
    except BlockingIOError:
        os._exit(77)
else:
    with io.staged_outputs(*paths) as stages:
        for index, stage in enumerate(stages):
            stage.write_bytes(b'candidate-' + bytes([index]))
            stop('candidate')
        stop('before-record')
"""


def interrupt(paths, event):
    result = subprocess.run(
        [sys.executable, "-c", CHILD, str(Path(io.__file__).parent), event, *map(str, paths)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 77, result.stderr


@pytest.fixture
def bundle(tmp_path):
    paths = [tmp_path / "fp32.pth", tmp_path / "other/int8.pt", tmp_path / "class_map.json"]
    paths[1].parent.mkdir()
    for index, path in enumerate(paths):
        path.write_bytes(b"original-" + bytes([index]))
    return paths


def snapshot(paths):
    return [path.read_bytes() if path.exists() else None for path in paths]


@pytest.mark.parametrize("event", [
    "candidate", "before-record", "partial-record", "before-preparing", "after-preparing", "reservation",
    "copy", "before-validation", "backup", "before-publishing", "after-publishing",
    "replace-0", "replace-1", "replace-2", "before-committed", "after-committed",
    "cleanup", "before-released", "after-released", "release", "rollback",
])
def test_hard_exit_and_recovery(bundle, event):
    original = snapshot(bundle)
    interrupt(bundle, event)
    if event == "partial-record":
        assert not io._marker(bundle[0]).exists()
        assert next(bundle[0].parent.glob("*.partial")).read_bytes() == b"incomplete"
    for path, prior in zip(bundle, original):
        for backup in path.parent.glob(f".{path.name}.*.backup"):
            assert backup.read_bytes() == prior
    if event == "copy":
        assert len(list(bundle[1].parent.glob("*.partial"))) == 1
        assert not list(bundle[1].parent.glob("*.backup"))
    committed = event in {"after-committed", "cleanup", "before-released", "after-released", "release"}
    expected = [b"candidate-" + bytes([i]) for i in range(3)] if committed else original
    if io._marker(bundle[0]).exists():
        with pytest.raises(FileExistsError):
            io.validate_output_paths(*bundle)
    io.recover_outputs(*bundle)
    assert snapshot(bundle) == expected
    assert io.recover_outputs(*bundle) == "no pending transaction"
    assert snapshot(bundle) == expected
    io.validate_output_paths(*bundle)
    with io.staged_outputs(*bundle) as stages:
        for stage in stages:
            stage.write_bytes(b"complete")
    assert snapshot(bundle) == [b"complete"] * 3


def test_repeated_interrupted_recovery(bundle):
    before = snapshot(bundle)
    interrupt(bundle, "replace-2")
    for _ in range(2):
        interrupt(bundle, "recover")
        for path in bundle:
            with pytest.raises(FileExistsError):
                io.validate_output_paths(path)
    io.recover_outputs(*bundle)
    assert snapshot(bundle) == before


@pytest.mark.parametrize("absent", [(0,), (1, 2), (0, 1, 2)])
def test_recovery_removes_only_new_destinations(bundle, absent):
    for index in absent:
        bundle[index].unlink()
    before = snapshot(bundle)
    interrupt(bundle, "replace-2")
    io.recover_outputs(*bundle)
    assert snapshot(bundle) == before


@pytest.mark.parametrize("damage", [
    "truncated", "missing", "checksum", "coordinator", "reservation", "unknown-final",
])
def test_recovery_refuses_ambiguous_input_before_any_restore(bundle, damage):
    interrupt(bundle, "replace-2")
    backup = next(bundle[0].parent.glob(".fp32.pth.*.backup"))
    target = {"coordinator": io._marker(bundle[0]), "reservation": io._marker(bundle[1]),
              "unknown-final": bundle[0]}.get(damage, backup)
    saved = target.read_bytes()
    if damage == "missing":
        target.unlink()
    else:
        target.write_bytes(saved[:1] if damage == "truncated" else b"x" + saved[1:])
    current = snapshot(bundle)
    with pytest.raises(ValueError):
        io.recover_outputs(*bundle)
    assert snapshot(bundle) == current
    with pytest.raises(FileExistsError):
        io.validate_output_paths(*bundle)
    target.write_bytes(saved)
    io.recover_outputs(*bundle)
    assert snapshot(bundle) == [b"original-" + bytes([i]) for i in range(3)]


def test_overlapping_subprocess_writer(bundle):
    with io.staged_outputs(*bundle) as stages:
        interrupt(bundle, "contender")
        for stage in stages:
            stage.write_bytes(b"winner")
    assert snapshot(bundle) == [b"winner"] * 3


@pytest.mark.parametrize("failure", ["permission", "disk", "short-copy", "metadata"])
def test_prepublication_io_failures(bundle, monkeypatch, failure):
    before = snapshot(bundle)
    original = io.replace_with_retry

    def inject(source, destination):
        if failure == "metadata" and destination == io._marker(bundle[1]):
            raise OSError("record write failed")
        if failure == "permission" and destination == bundle[1]:
            raise PermissionError("locked")
        original(source, destination)

    def broken_copy(source, destination):
        destination.write_bytes(b"x")
        if failure == "disk":
            raise OSError("disk full")

    monkeypatch.setattr(io, "replace_with_retry", inject)
    if failure in ("disk", "short-copy"):
        monkeypatch.setattr(io.shutil, "copy2", broken_copy)
    with pytest.raises((OSError, ValueError)):
        with io.staged_outputs(*bundle) as stages:
            for stage in stages:
                stage.write_bytes(b"candidate")
    assert snapshot(bundle) == before
    io.validate_output_paths(*bundle)


def test_orphaned_legacy_backup_is_never_restored(bundle):
    prior = snapshot(bundle)
    bundle[0].with_name(".fp32.pth.legacy.backup").write_bytes(b"obsolete")
    with pytest.raises(FileExistsError):
        io.recover_outputs(*bundle)
    assert snapshot(bundle) == prior


@pytest.mark.parametrize("event", ["reservation", "release"])
def test_recovery_leaves_independently_reused_path_alone(bundle, event):
    interrupt(bundle, event)
    with io.staged_outputs(bundle[-1]) as (stage,):
        stage.write_bytes(b"independent")
    io.recover_outputs(*bundle)
    assert bundle[-1].read_bytes() == b"independent"


def test_committed_hash_mismatch_never_restores_obsolete_backups(bundle):
    interrupt(bundle, "after-committed")
    committed = snapshot(bundle)
    bundle[0].write_bytes(b"unexpected")
    current = snapshot(bundle)
    with pytest.raises(ValueError, match="integrity mismatch"):
        io.recover_outputs(*bundle)
    assert snapshot(bundle) == current
    bundle[0].write_bytes(committed[0])
    io.recover_outputs(*bundle)
    assert snapshot(bundle) == committed


def test_recovery_cli_requires_exact_order_and_is_repeatable(bundle):
    before = snapshot(bundle)
    interrupt(bundle, "replace-1")
    with pytest.raises(ValueError, match="ordered destinations"):
        io.recover_outputs(bundle[0], bundle[2], bundle[1])
    for expected in ("rolled_back", "no pending transaction"):
        result = subprocess.run(
            [sys.executable, io.__file__, *bundle], capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected
        assert snapshot(bundle) == before

