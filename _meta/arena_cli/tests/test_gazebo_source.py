"""Tests for the shell init code and the system packages of the gazebo feature."""

import subprocess
from pathlib import Path

import pytest

from arena_cli.features.gazebo import _install_system_packages, _shell_source

OGRE_NEXT = "/opt/ros/jazzy/opt/gz_ogre_next_vendor/lib/pkgconfig"


def _sourced(monkeypatch: pytest.MonkeyPatch, times: int, pkg_config_path: str) -> str:
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    monkeypatch.setenv("ARENA_ROS_DISTRO", "jazzy")
    script = "\n".join([_shell_source()] * times) + '\nprintf %s "$PKG_CONFIG_PATH"'
    return subprocess.run(["bash", "-c", script], env={"PKG_CONFIG_PATH": pkg_config_path}, capture_output=True, text=True, check=True).stdout


def test_container_source_puts_ogre_next_on_the_pkg_config_path(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _sourced(monkeypatch, 1, "/usr/lib/pkgconfig") == f"{OGRE_NEXT}:/usr/lib/pkgconfig"
    assert _sourced(monkeypatch, 1, "") == OGRE_NEXT


def test_sourcing_twice_adds_ogre_next_once(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _sourced(monkeypatch, 2, "/usr/lib/pkgconfig") == f"{OGRE_NEXT}:/usr/lib/pkgconfig"


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        (["tools/gz-rendering", "tools/gz-sim", "gazebo/arena_gz_plugins"], ["sudo apt-get update", "rosdep install --ignore-src -r -y --rosdistro jazzy --from-paths src/tools/gz-rendering src/tools/gz-sim src/gazebo/arena_gz_plugins"]),
        ([], []),
    ],
)
def test_the_feature_installs_the_system_packages_of_the_sources_it_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sources: list[str], expected: list[str]) -> None:
    calls = tmp_path / "calls"
    calls.touch()
    for tool in ("sudo", "rosdep"):
        (tmp_path / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >> "{calls}"\n')
        (tmp_path / tool).chmod(0o755)
    for source in sources:
        (tmp_path / "src" / source).mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_ROS_DISTRO", "jazzy")
    assert _install_system_packages() == 0
    assert calls.read_text().splitlines() == expected
