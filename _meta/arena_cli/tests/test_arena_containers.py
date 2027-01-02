"""Tests for the container helpers in _meta/docker/lib under every shell that sources it."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

META = Path(__file__).resolve().parents[2]
LIB = META / "docker" / "lib"

SHELLS = [pytest.param(shell, marks=pytest.mark.skipif(shutil.which(shell) is None, reason=f"{shell} not installed")) for shell in ("bash", "zsh")]

ENGINE = """#!/bin/sh
case "$1" in
    ps) printf '%s\\n' "$@" > "$ENGINE_LOG.ps"; printf 'a1 arena-arena_ws-arena-1\\nb2 humanfit-e1\\nc3 arena-arena_ws-isaac-1\\n' ;;
    inspect) case "$4" in a1|b2) echo arena ;; c3) echo isaac ;; esac ;;
    run) printf '%s\\n' "$@" > "$ENGINE_LOG.run" ;;
esac
exit 0
"""


def _env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "docker").write_text(ENGINE)
    (bin_dir / "docker").chmod(0o755)
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "ARENA_WS_DIR": str(tmp_path / "arena_ws"),
        "ARENA_DIR": str(tmp_path / "arena_ws" / "src" / "Arena"),
        "PYTHONPATH": str(META),
        "ENGINE_LOG": str(tmp_path / "engine"),
    }


def _lib(tmp_path: Path, shell: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([shell, "-c", 'source "$0" && "$@"', str(LIB), *args], env=_env(tmp_path), capture_output=True, text=True, check=False)


@pytest.mark.parametrize("shell", SHELLS)
def test_containers_filter_running_by_default(tmp_path: Path, shell: str) -> None:
    result = _lib(tmp_path, shell, "arena_containers", "arena")
    assert (result.returncode, result.stderr) == (0, "")
    assert (tmp_path / "engine.ps").read_text().splitlines() == [
        "ps",
        "-a",
        "--filter=status=running",
        "--filter",
        "label=com.docker.compose.project=arena-arena_ws",
        "--filter",
        "label=com.docker.compose.service=arena",
        "--format",
        "{{.ID}} {{.Names}}",
    ]


@pytest.mark.parametrize("shell", SHELLS)
def test_all_flag_drops_running_filter(tmp_path: Path, shell: str) -> None:
    result = _lib(tmp_path, shell, "arena_containers", "-a", "arena")
    assert (result.returncode, result.stderr) == (0, "")
    assert "--filter=status=running" not in (tmp_path / "engine.ps").read_text().splitlines()


@pytest.mark.parametrize("shell", SHELLS)
def test_containers_keep_only_the_ones_compose_named(tmp_path: Path, shell: str) -> None:
    result = _lib(tmp_path, shell, "arena_containers", "arena")
    assert result.stdout.split() == ["a1"]


@pytest.mark.parametrize("shell", SHELLS)
def test_project_containers_tell_own_from_inherited_labels(tmp_path: Path, shell: str) -> None:
    result = _lib(tmp_path, shell, "arena_project_containers")
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout.splitlines() == ["a1 arena-arena_ws-arena-1 own", "b2 humanfit-e1 foreign", "c3 arena-arena_ws-isaac-1 own"]


@pytest.mark.parametrize("verb", ["up", "down", "stop"])
def test_compose_refuses_a_mutating_verb_while_a_foreign_container_carries_the_project(tmp_path: Path, verb: str) -> None:
    result = _lib(tmp_path, "bash", "arena_docker_compose", "--progress", "quiet", verb, "arena")
    assert result.returncode == 1
    assert "humanfit-e1" in result.stderr
    assert f"'compose {verb}' is refused" in result.stderr


def test_docker_down_removes_only_the_containers_compose_started(tmp_path: Path) -> None:
    script = 'source "$0" && "$1" -c "from arena_cli.features import docker; docker.down([])"'
    result = subprocess.run(["bash", "-c", script, str(LIB), sys.executable], env=_env(tmp_path), capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    run = (tmp_path / "engine.run").read_text().splitlines()
    assert "for id in c3 a1; do docker rm --force $id" in run[-1]
    assert "b2" not in run[-1]


FOLLOWED_ENGINE = """#!/bin/sh
events=file
case "$1" in --events-backend) events=$2 ; shift 2 ;; esac
case "$1" in
    --version) echo "$ENGINE version 5.7.0" ;;
    inspect) echo "$LOG_DRIVER" ;;
    logs)
        if [ "$ENGINE $LOG_DRIVER $events" = "podman journald file" ]; then
            echo "Error: using --follow with the journald --log-driver but without the journald --events-backend (file) is not supported" >&2
            exit 125
        fi
        echo "Running initial setup..."
        ;;
esac
"""


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize(("engine", "driver"), [("podman", "journald"), ("podman", "k8s-file"), ("docker", "json-file"), ("docker", "journald")])
def test_follow_shows_the_container_log(tmp_path: Path, shell: str, engine: str, driver: str) -> None:
    env = _env(tmp_path) | {"ENGINE": engine, "LOG_DRIVER": driver}
    for tool in ("docker", "podman") if engine == "podman" else ("docker",):
        (tmp_path / "bin" / tool).write_text(FOLLOWED_ENGINE)
        (tmp_path / "bin" / tool).chmod(0o755)
    result = subprocess.run([shell, "-c", 'source "$0" && arena_container_follow a1', str(LIB)], env=env, capture_output=True, text=True, check=False)
    assert (result.returncode, result.stdout, result.stderr) == (0, "Running initial setup...\n", "")
