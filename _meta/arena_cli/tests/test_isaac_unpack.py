"""Tests for unpacking the Isaac Sim download on a host without the container."""

import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("unzip") is None, reason="unzip not installed")

_RUN = "import sys; from arena_cli.features.isaac import _unpack; sys.exit(_unpack(*sys.argv[1:]))"
_FILES = {f"kit/{i}.bin": 1000 + i for i in range(20)}
_STUCK_UNZIP = """#!/bin/sh
mkdir -p "$4/kit" && echo half > "$4/kit/1.bin" && exec sleep 60
"""


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    path = tmp_path / "isaac.zip"
    with zipfile.ZipFile(path, "w") as f:
        for name, size in _FILES.items():
            f.writestr(name, os.urandom(size))
    return path


def _unpack(archive: Path, target: Path, path: str = "") -> subprocess.Popen[bytes]:
    env = {**os.environ, "PATH": path + os.environ["PATH"]}
    return subprocess.Popen([sys.executable, "-c", _RUN, str(archive), str(target)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def test_an_unpacking_that_was_killed_leaves_no_install_and_goes_on(tmp_path: Path, archive: Path) -> None:
    target = tmp_path / "isaacsim"
    stub = tmp_path / "bin" / "unzip"
    stub.parent.mkdir()
    stub.write_text(_STUCK_UNZIP)
    stub.chmod(0o755)
    first = _unpack(archive, target, f"{stub.parent}{os.pathsep}")
    deadline = time.monotonic() + 20
    while not (tmp_path / "isaacsim.part" / "kit" / "1.bin").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    os.killpg(first.pid, signal.SIGKILL)
    first.wait(timeout=20)
    assert (tmp_path / "isaacsim.part" / "kit" / "1.bin").exists()
    assert not target.exists()

    assert _unpack(archive, target).wait(timeout=60) == 0
    assert {p.relative_to(target).as_posix(): p.stat().st_size for p in target.rglob("*.bin")} == _FILES
    assert not (tmp_path / "isaacsim.part").exists()


def test_a_broken_download_is_no_install(tmp_path: Path, archive: Path) -> None:
    archive.write_bytes(archive.read_bytes()[:-1000])
    assert _unpack(archive, tmp_path / "isaacsim").wait(timeout=60) != 0
    assert not (tmp_path / "isaacsim").exists()
