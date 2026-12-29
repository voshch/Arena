"""Temporary folders of launches: whose is kept, whose is deleted, with real processes and real locks."""

import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from arena_cli import launch_tmp

LAUNCH = "import os; from arena_cli import launch_tmp; launch_tmp.own(); os.execvp('bash', ['bash', '-c', 'touch $TMPDIR/file; echo $TMPDIR; read'])"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    yield tmp_path


def _start() -> tuple[subprocess.Popen[str], Path]:
    proc = subprocess.Popen([sys.executable, "-c", LAUNCH], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    return proc, Path(proc.stdout.readline().strip())


def _end(proc: subprocess.Popen[str], kill: bool = False) -> None:
    if kill:
        proc.kill()
    proc.communicate("\n")


def test_a_launch_deletes_the_folders_of_ended_and_killed_launches_only(root: Path) -> None:
    (root / "kept.txt").write_text("x")
    (root / "arena-launch-foreign").mkdir()
    ended, ended_dir = _start()
    killed, killed_dir = _start()
    running, running_dir = _start()
    assert ended_dir.is_dir() and ended_dir.parent == root
    _end(ended)
    _end(killed, kill=True)
    last, last_dir = _start()
    assert not ended_dir.exists() and not killed_dir.exists()
    assert (running_dir / "file").is_file() and last_dir.is_dir()
    assert (root / "kept.txt").is_file() and (root / "arena-launch-foreign").is_dir()
    _end(running)
    _end(last)


def test_a_folder_stays_while_the_isaac_container_still_holds_it(root: Path) -> None:
    launch, folder = _start()
    isaac = subprocess.Popen(["bash", "-c", f'exec 9< "{folder}/.lock" && flock -s 9 && echo held && read'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert isaac.stdout is not None and isaac.stdout.readline() == "held\n"
    _end(launch, kill=True)
    second, _ = _start()
    assert folder.is_dir()
    _end(isaac)
    _end(second)
    third, _ = _start()
    assert not folder.exists()
    _end(third)


def test_a_launch_inside_a_launch_keeps_its_folder(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = root / "arena-launch-x"
    folder.mkdir()
    monkeypatch.setenv("TMPDIR", str(folder))
    monkeypatch.setattr(tempfile, "tempdir", None)
    launch_tmp.own()
    assert tempfile.gettempdir() == str(folder)
    assert [path.name for path in root.iterdir()] == ["arena-launch-x"]
