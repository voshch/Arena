"""Tests for the compose overlays arena_docker_compose in _meta/docker/lib picks from the host."""

import os
import subprocess
from pathlib import Path

import pytest

ARENA_DIR = Path(__file__).resolve().parents[3]
LIB = ARENA_DIR / "_meta" / "docker" / "lib"
GCLOUD_OVERLAY = str(ARENA_DIR / "_meta" / "docker" / "docker-compose.gcloud.yaml")
RENDER_OVERLAY = str(ARENA_DIR / "_meta" / "docker" / "docker-compose.dri-render.yaml")
RAM_OVERLAY = str(ARENA_DIR / "_meta" / "docker" / "docker-compose.ram.yaml")
SOUND_OVERLAY = str(ARENA_DIR / "_meta" / "docker" / "docker-compose.snd.yaml")


ENGINE = '#!/bin/sh\n[ "$1" = compose ] && printf \'%s\\n\' "$COMPOSE_FILE"\nexit 0\n'


def _compose_files(tmp_path: Path, engine: str = ENGINE, verb: str = "config", **host: str) -> list[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(engine)
    docker.chmod(0o755)
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "ARENA_WS_DIR": str(tmp_path), "ARENA_DIR": str(ARENA_DIR), **host}
    result = subprocess.run(["bash", "-c", 'source "$0" && arena_docker_compose "$1"', str(LIB), verb], env=env, capture_output=True, text=True, check=True)
    return result.stdout.strip().split(":")


def test_gcloud_config_on_the_host_mounts_it(tmp_path: Path) -> None:
    (tmp_path / "gcloud").mkdir()
    assert GCLOUD_OVERLAY in _compose_files(tmp_path, HOST_GCLOUD_CONFIG=str(tmp_path / "gcloud"))


def test_no_gcloud_config_leaves_the_overlay_out(tmp_path: Path) -> None:
    assert GCLOUD_OVERLAY not in _compose_files(tmp_path)


def test_a_render_group_of_its_own_is_added_where_the_host_has_dri_devices(tmp_path: Path) -> None:
    files = _compose_files(tmp_path, ARENA_HOST_HELPER="1", HOST_VIDEO_GID="44", HOST_RENDER_GID="990")
    assert (RENDER_OVERLAY in files) == Path("/dev/dri").is_dir()


def test_a_render_group_equal_to_the_video_group_is_added_once(tmp_path: Path) -> None:
    assert RENDER_OVERLAY not in _compose_files(tmp_path, ARENA_HOST_HELPER="1", HOST_VIDEO_GID="44", HOST_RENDER_GID="44")


def test_sound_devices_are_passed_where_the_host_has_them(tmp_path: Path) -> None:
    assert (SOUND_OVERLAY in _compose_files(tmp_path)) == Path("/dev/snd").is_dir()


ISOLATED_OVERLAY = str(ARENA_DIR / "_meta" / "docker" / "docker-compose.isolated.yaml")

NETWORK_ENGINE = """#!/bin/sh
case "$1 $2" in
    "ps -a") [ -n "$NETWORK" ] && echo "1 $ARENA_PROJECT_NAME-arena-1" ;;
    "inspect --format") echo "$NETWORK" ;;
    compose*) printf '%s\\n' "$COMPOSE_FILE" ;;
esac
"""


@pytest.mark.parametrize(
    ("setting", "network", "isolated"),
    [("", "", True), ("", "host", False), ("", "arena-ws", True), ("isolated", "host", True), ("local", "", False), ("lan", "arena-ws", False)],
)
def test_the_dev_container_follows_arena_net_else_the_container_that_exists(tmp_path: Path, setting: str, network: str, isolated: bool) -> None:
    (tmp_path / ".env").write_text(f"ARENA_NET={setting}\n" if setting else "")
    assert (ISOLATED_OVERLAY in _compose_files(tmp_path, engine=NETWORK_ENGINE, NETWORK=network)) == isolated


@pytest.mark.parametrize(("record", "isolated"), [({"ARENA_FORK_NET": "isolated"}, True), ({"ARENA_FORK_NET": "host"}, False), ({}, False)])
def test_a_fork_follows_its_record_and_one_without_stays_on_the_host(tmp_path: Path, record: dict[str, str], isolated: bool) -> None:
    (tmp_path / ".env").write_text("ARENA_NET=isolated\n")
    assert (ISOLATED_OVERLAY in _compose_files(tmp_path, ARENA_FORK="a", ARENA_RELEASE="r", **record)) == isolated


JOINED_ENGINE = """#!/bin/sh
case "$*" in
    --version) echo "$ENGINE version 5" ;;
    "ps -a"*) echo "a1 $ARENA_PROJECT_NAME-arena-1"; echo "i1 $ARENA_PROJECT_NAME-isaac-1"; echo "o1 $ARENA_PROJECT_NAME-other-1" ;;
    inspect*service*a1) echo arena ;;
    inspect*service*i1) echo isaac ;;
    inspect*service*o1) echo other ;;
    inspect*NetworkMode*i1) echo container:a1full ;;
    inspect*NetworkMode*) echo host ;;
    inspect*Id*arena-1) echo a1full ;;
    *--dry-run*--progress*plain*) printf ' Container %s-arena-1 %s \\n' "$ARENA_PROJECT_NAME" "$PLAN" >&2 ;;
    rm*) echo "$*" >> "$REMOVED" ;;
esac
"""


@pytest.mark.parametrize(("engine", "plan", "removed"), [("podman", "Recreate", "rm -f i1\n"), ("podman", "Running", ""), ("Docker", "Recreate", "")])
def test_podman_gets_the_containers_in_a_replaced_ones_network_out_of_the_way(tmp_path: Path, engine: str, plan: str, removed: str) -> None:
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(JOINED_ENGINE)
    docker.chmod(0o755)
    log = tmp_path / "removed"
    log.touch()
    env = {"PATH": f"{docker.parent}{os.pathsep}{os.environ['PATH']}", "ARENA_WS_DIR": str(tmp_path), "ARENA_DIR": str(ARENA_DIR), "ENGINE": engine, "PLAN": plan, "REMOVED": str(log)}
    result = subprocess.run(["bash", "-c", 'trap "" PIPE; source "$0" && arena_docker_compose --progress quiet up -d arena', str(LIB)], env=env, capture_output=True, text=True, check=True)
    assert log.read_text() == removed
    assert "write error" not in result.stderr


VOLUME_ENGINE = """#!/bin/sh
case "$1 $2" in
    "volume inspect") cat "$VOLUME" 2>/dev/null ;;
    "volume rm") [ ! -e "$VOLUME.used" ] && rm "$VOLUME" ;;
    compose*) printf '%s\\n' "$COMPOSE_FILE" ;;
esac
"""


@pytest.mark.parametrize(
    ("kind", "used", "verb", "in_ram"),
    [
        ("tmpfs", True, "up", True),
        ("tmpfs", True, "exec", True),
        ("tmpfs", False, "exec", True),
        ("tmpfs", False, "up", False),
        ("", True, "up", False),
        (None, False, "up", False),
    ],
)
def test_temporary_files_stay_in_ram_only_for_a_container_created_so(tmp_path: Path, kind: str | None, used: bool, verb: str, in_ram: bool) -> None:
    volume = tmp_path / "volume"
    if kind is not None:
        volume.write_text(f"{kind}\n")
    if used:
        (tmp_path / "volume.used").touch()
    assert (RAM_OVERLAY in _compose_files(tmp_path, engine=VOLUME_ENGINE, verb=verb, VOLUME=str(volume))) == in_ram
