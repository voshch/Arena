"""Tests for `arena feature docker commit` against a stand-in engine."""

import os
import subprocess
import sys
from pathlib import Path

META = Path(__file__).resolve().parents[2]
LIB = META / "docker" / "lib"

ENGINE = """#!/bin/sh
case "$1" in
    ps) echo c0ffee arena-arena_ws-arena-1 ;;
    inspect) printf 'com.docker.compose.project\\ncom.docker.compose.service\\norg.opencontainers.image.version\\n' ;;
    commit) printf '%s\\n' "$@" > "$ENGINE_LOG" ;;
esac
exit 0
"""


def test_commit_empties_the_compose_labels_and_keeps_the_others(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(ENGINE)
    (bin_dir / "docker").chmod(0o755)
    log = tmp_path / "commit.argv"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "ARENA_WS_DIR": str(tmp_path / "arena_ws"),
        "PYTHONPATH": str(META),
        "ENGINE_LOG": str(log),
    }
    script = 'source "$0" && "$1" -c "from arena_cli.features import docker; docker.commit([])"'
    result = subprocess.run(["bash", "-c", script, str(LIB), sys.executable], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == [
        "commit",
        "--no-pause",
        "--change",
        "LABEL com.docker.compose.project=",
        "--change",
        "LABEL com.docker.compose.service=",
        "c0ffee",
        "arena:arena-arena_ws",
    ]
