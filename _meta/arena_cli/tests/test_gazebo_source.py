"""Tests for the shell init code and the system packages of the gazebo feature."""

import subprocess
from pathlib import Path

import pytest

from arena_cli.features import gazebo
from arena_cli.features.gazebo import _shell_source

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


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sources: list[str]) -> Path:
    calls = tmp_path / "calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("sudo", "rosdep"):
        (bin_dir / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >> "{calls}"\n')
        (bin_dir / tool).chmod(0o755)
    for source in sources:
        (tmp_path / "src" / source).mkdir(parents=True)
    (tmp_path / "source").write_text(f'export SOURCED_AGAIN=1\narena() {{ echo "arena $* sourced=$SOURCED_AGAIN base=$BASE_PATHS pkg=$PKG_CONFIG_PATH" >> "{calls}"; }}\n')
    monkeypatch.setenv("SOURCE_FILE", str(tmp_path / "source"))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.delenv("PKG_CONFIG_PATH", raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_ROS_DISTRO", "lyrical")
    return calls


def test_install_runs_rosdep_over_the_overlay_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _workspace(tmp_path, monkeypatch, ["tools/gz-rendering", "tools/gz-sim", "gazebo/arena_gz_plugins"])
    assert gazebo._install_system_packages() == 0
    assert calls.read_text().splitlines() == ["sudo apt-get update", "rosdep install --ignore-src -r -y --rosdistro lyrical --from-paths src/tools/gz-rendering src/tools/gz-sim src/gazebo/arena_gz_plugins"]


def test_install_without_overlay_sources_installs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _workspace(tmp_path, monkeypatch, [])
    assert gazebo._install_system_packages() == 0
    assert not calls.exists()


def test_overlays_build_in_a_freshly_sourced_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _workspace(tmp_path, monkeypatch, ["tools/gz-rendering", "tools/gz-sim"])
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    assert gazebo._prepare() == 0
    assert gazebo._finish() == 0
    assert calls.read_text().splitlines() == [
        "arena build --cmake-args -DBUILD_TESTING=OFF sourced=1 base=src/tools/gz-rendering pkg=/opt/ros/lyrical/opt/gz_ogre_next_vendor/lib/pkgconfig",
        "arena build --cmake-args -DBUILD_TESTING=OFF -DSKIP_PYBIND11=ON sourced=1 base=src/tools/gz-sim pkg=",
        "arena rebuild arena_gz_plugins sourced=1 base= pkg=",
    ]
