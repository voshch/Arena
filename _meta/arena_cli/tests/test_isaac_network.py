"""The isaac launch replaces a container that is on another network than the arena container."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

META = Path(__file__).resolve().parents[2]

ENGINE = """#!/bin/sh
case "$1 $*" in
    ps*service=isaac*) echo "c3 arena-arena_ws-isaac-1" ;;
    ps*service=arena*) echo "a1 arena-arena_ws-arena-1" ;;
    inspect*a1) echo "$ARENA_CONTAINER_NET" ;;
    inspect*c3) echo "$ISAAC_CONTAINER_NET" ;;
esac
"""


@pytest.mark.parametrize(
    ("arena", "joined", "lost"),
    [("bridge", "container:a1ff", False), ("bridge", "container:b2ff", True), ("bridge", "host", True), ("host", "host", False)],
)
def test_isaac_lost_the_network_of_the_arena_container(tmp_path: Path, arena: str, joined: str, lost: bool) -> None:
    (tmp_path / "docker").write_text(ENGINE)
    (tmp_path / "docker").chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "ARENA_WS_DIR": str(tmp_path / "arena_ws"),
        "PYTHONPATH": str(META),
        "ARENA_CONTAINER_NET": arena,
        "ISAAC_CONTAINER_NET": joined,
    }
    code = "from arena_cli.features import isaac; print(isaac._lost_network())"
    result = subprocess.run(["bash", "-c", 'source "$0" && "$1" -c "$2"', str(META / "docker" / "lib"), sys.executable, code], env=env, capture_output=True, text=True, check=False)
    assert result.stdout.strip() == str(lost), result.stderr
