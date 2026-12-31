import os
import shutil
import subprocess
from pathlib import Path

ARENA = Path(__file__).resolve().parents[3]

ENGINE = """#!/usr/bin/env bash
case "$*" in
    compose*" up "*)
        mkdir "$ENGINE_DIR/up" || { echo "container name is already in use" >&2; exit 1; }
        sleep 0.5
        rmdir "$ENGINE_DIR/up"
        echo up >> "$ENGINE_DIR/ups"
        ;;
    compose*" exec "*) echo entered ;;
    ps*com.docker.compose.service=arena*) echo "abc arena-ws-arena-1" ;;
    inspect*State.Health*) echo "healthy running" ;;
esac
"""


def test_two_shells_that_enter_at_once_start_the_container_one_after_the_other(tmp_path: Path) -> None:
    workspace, engine = tmp_path / "ws", tmp_path / "engine"
    arena = workspace / "src" / "Arena"
    shutil.copytree(ARENA / "_meta" / "docker", arena / "_meta" / "docker")
    shutil.copy(ARENA / ".ros-distro", arena)
    engine.mkdir()
    (engine / "docker").write_text(ENGINE)
    (engine / "docker").chmod(0o755)
    env = {"PATH": f"{engine}:{os.environ['PATH']}", "HOME": str(tmp_path), "ENGINE_DIR": str(engine), "ARENA_WS_DIR": str(workspace)}
    shells = [subprocess.Popen(["bash", str(arena / "_meta" / "docker" / "source")], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
    outputs = [shell.communicate(timeout=60)[0] for shell in shells]
    assert [shell.returncode for shell in shells] == [0, 0], outputs
    assert [output.splitlines()[-1] for output in outputs] == ["entered", "entered"]
    assert "already in use" not in "".join(outputs)
    assert (engine / "ups").read_text().splitlines() == ["up", "up"]
