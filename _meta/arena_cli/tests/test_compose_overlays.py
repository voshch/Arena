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
