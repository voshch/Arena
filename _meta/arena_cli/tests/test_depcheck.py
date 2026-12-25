"""Tests for the rosdep and venv checks of arena healthcheck and arena update against a stand-in rosdep and the real venv check."""

import os
import shutil
import sys
from pathlib import Path

import pytest
from arena_cli import depcheck, pull
from arena_cli.common import CLIError

TOOL = Path(__file__).resolve().parents[2] / "tools" / "uv_workspace.py"

ROSDEP = """#!/bin/sh
case "$1" in
    check)
        if [ -f "$ROSDEP_STATE/broken" ]; then echo 'Invalid email "x" for person "x"' >&2; exit 1; fi
        if [ -f "$ROSDEP_STATE/uninitialized" ]; then echo "ERROR: your rosdep installation has not been initialized yet" >&2; exit 1; fi
        echo "ERROR[pkg]: Cannot locate rosdep definition for [ament_python]" >&2
        if [ -s "$ROSDEP_STATE/missing" ]; then echo "System dependencies have not been satisfied:"; cat "$ROSDEP_STATE/missing"; exit 1; fi
        echo "All system dependencies have been satisfied"
        exit 1 ;;
    install)
        printf '%s\\n' "$@" > "$ROSDEP_STATE/install.argv"
        cp "$ROSDEP_STATE/left" "$ROSDEP_STATE/missing" 2>/dev/null || : > "$ROSDEP_STATE/missing" ;;
esac
"""


UV = """#!/bin/sh
printf '%s\\n' "$@" > "$ROSDEP_STATE/uv.argv"
echo "$VIRTUAL_ENV" > "$ROSDEP_STATE/uv.venv"
if [ -s "$ROSDEP_STATE/drift" ]; then echo "Would install 1 package"; cat "$ROSDEP_STATE/drift"; echo "error: The environment is outdated; run uv sync to update the environment" >&2; exit 1; fi
echo "Would make no changes"
"""


DPKG_QUERY = """#!/bin/sh
for last; do :; done
[ -f "$ROSDEP_STATE/$last" ] && printf 'ii %s' "$(cat "$ROSDEP_STATE/$last")"
"""


SUDO = """#!/bin/sh
printf '%s\\n' "$@" > "$ROSDEP_STATE/sudo.argv"
for last; do :; done
[ -f "$ROSDEP_STATE/candidate" ] && cp "$ROSDEP_STATE/candidate" "$ROSDEP_STATE/$last"
exit 0
"""


@pytest.fixture
def lyrical(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, body in (("dpkg-query", DPKG_QUERY), ("sudo", SUDO)):
        (tmp_path / "bin" / name).write_text(body)
        (tmp_path / "bin" / name).chmod(0o755)
    monkeypatch.setenv("ARENA_ROS_DISTRO", "lyrical")
    return state


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rosdep").write_text(ROSDEP)
    (bin_dir / "rosdep").chmod(0o755)
    (bin_dir / "uv").write_text(UV)
    (bin_dir / "uv").chmod(0o755)
    folder = tmp_path / "state"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path(sys.executable).parent}:/usr/bin:/bin")
    monkeypatch.setenv("ROSDEP_STATE", str(folder))
    monkeypatch.setenv("ARENA_ROS_DISTRO", "jazzy")
    monkeypatch.delenv("ARENA_FORK", raising=False)
    monkeypatch.delenv("ROSDEP_EXCLUDES", raising=False)
    return folder


def test_rosdep_passes_with_every_package_installed_despite_unresolvable_keys(state: Path, tmp_path: Path) -> None:
    assert depcheck.rosdep(tmp_path) == (True, "ok")


def test_rosdep_lists_missing_packages_and_names_arena_deps_and_the_commit(state: Path, tmp_path: Path) -> None:
    (state / "missing").write_text("apt\tros-jazzy-nav2-controller\napt\tros-jazzy-nav2-bringup\n")
    assert depcheck.rosdep(tmp_path) == (
        False,
        "2 system package(s) missing: apt ros-jazzy-nav2-controller, apt ros-jazzy-nav2-bringup, run 'arena deps', then 'arena feature docker commit' to keep them in the image",
    )


def test_rosdep_in_a_fork_names_the_fork_lifetime(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_FORK", "f1")
    (state / "missing").write_text("apt\tros-jazzy-nav2-controller\n")
    ok, detail = depcheck.rosdep(tmp_path)
    assert not ok
    assert detail.endswith("run 'arena deps', fork f1 keeps them until 'arena fork down f1'")


def test_rosdep_that_cannot_check_names_rosdep_update(state: Path, tmp_path: Path) -> None:
    (state / "uninitialized").touch()
    assert depcheck.rosdep(tmp_path) == (False, "rosdep check failed (ERROR: your rosdep installation has not been initialized yet), run 'rosdep update --rosdistro jazzy'")


def test_install_reports_what_is_still_missing(state: Path, tmp_path: Path) -> None:
    (state / "missing").write_text("apt\tros-jazzy-a\napt\tros-jazzy-b\n")
    (state / "left").write_text("apt\tros-jazzy-b\n")
    assert pull.install_system_deps(tmp_path, dict(os.environ)) == "1 still missing after rosdep install: apt ros-jazzy-b"
    argv = (state / "install.argv").read_text().split()
    assert argv[:2] == ["install", "--ignore-src"]
    assert "-r" in argv and "-y" in argv and argv[argv.index("--skip-keys") + 1] == "libignition-gazebo6-dev"


def test_install_that_leaves_nothing_missing_succeeds(state: Path, tmp_path: Path) -> None:
    (state / "missing").write_text("apt\tros-jazzy-a\n")
    assert pull.install_system_deps(tmp_path, dict(os.environ)) == ""


def test_rosdep_that_cannot_read_a_package_names_only_the_reason(state: Path, tmp_path: Path) -> None:
    (state / "broken").touch()
    assert depcheck.rosdep(tmp_path) == (False, "rosdep check failed (Invalid email \"x\" for person \"x\")")


def test_install_without_a_rosdep_index_reports_the_failed_check(state: Path, tmp_path: Path) -> None:
    (state / "uninitialized").touch()
    assert pull.install_system_deps(tmp_path, dict(os.environ)).startswith("rosdep check failed")


def test_dpkg_packages_lists_installed_packages_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "dpkg-query").write_text("#!/bin/sh\nprintf 'ii ros-jazzy-a\\nrc ros-jazzy-gone\\nii libfoo:amd64\\n'\n")
    (bin_dir / "dpkg-query").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    assert depcheck.dpkg_packages() == {"ros-jazzy-a", "libfoo:amd64"}


def test_persist_in_a_fork_never_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_FORK", "f1")
    assert pull.persist(["apt ros-jazzy-a"], commit=True) == "not committed, fork f1 keeps them until 'arena fork down f1'"
    assert pull.persist([], commit=False) == "unchanged"


def test_persist_without_commit_names_the_commit_after_an_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARENA_FORK", raising=False)
    assert pull.persist(["apt ros-jazzy-a"], commit=False) == "not committed, run 'arena feature docker commit' to keep the system packages in the image"
    assert pull.persist([], commit=False) == "unchanged"


def test_update_rejects_unknown_arguments_naming_commit() -> None:
    assert pull.parse_args(["--commit"]) is True
    assert pull.parse_args([]) is False
    with pytest.raises(CLIError, match="expected --commit"):
        pull.parse_args(["--force"])


def tree(tmp_path: Path, dependencies: str, setup_requires: str = "") -> tuple[Path, Path]:
    """An Arena dir carrying the real venv check, one member with the given dependencies, and a venv dir running this interpreter."""
    arena = tmp_path / "arena"
    (arena / "_meta" / "tools").mkdir(parents=True)
    shutil.copy(TOOL, arena / "_meta" / "tools" / "uv_workspace.py")
    (arena / "pyproject.toml").write_text('[project]\nname = "root"\nversion = "0.1.0"\ndependencies = []\n\n[tool.uv]\npackage = false\n')
    member = arena / "pkg_a"
    member.mkdir()
    (member / "package.xml").write_text('<?xml version="1.0"?>\n<package format="3"><name>pkg_a</name></package>\n')
    (member / "pyproject.toml").write_text(f'[project]\nname = "pkg_a"\nversion = "0.1.0"\ndependencies = [{dependencies}]\n\n[tool.uv]\npackage = false\n')
    if setup_requires:
        ros = arena / "ros_pkg"
        ros.mkdir()
        (ros / "package.xml").write_text('<?xml version="1.0"?>\n<package format="3"><name>ros_pkg</name></package>\n')
        (ros / "setup.py").write_text(f'from setuptools import setup\nsetup(name="ros_pkg", install_requires=[{setup_requires}])\n')
    (arena / ".uv-workspace").mkdir()
    (arena / ".uv-workspace" / "uv.lock").write_text("version = 1\n")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python3").symlink_to(sys.executable)
    return arena, venv


def test_python_passes_when_the_venv_meets_every_requirement_and_the_lock(state: Path, tmp_path: Path) -> None:
    arena, venv = tree(tmp_path, '"pytest>=1"')
    assert depcheck.python(arena, venv) == (True, "ok")
    assert (state / "uv.argv").read_text().split() == ["sync", "--inexact", "--all-packages", "--active", "--project", str(arena / ".uv-workspace"), "--check", "--frozen"]
    assert (state / "uv.venv").read_text().strip() == str(venv)


def test_python_lists_what_uv_sync_would_change(state: Path, tmp_path: Path) -> None:
    (state / "drift").write_text(" - aiomonitor==0.7.0\n + aiomonitor==0.7.1\n")
    assert depcheck.python(*tree(tmp_path, "")) == (False, "the venv differs from the composed lock: - aiomonitor==0.7.0, + aiomonitor==0.7.1, run 'arena update'")


def test_python_without_a_composed_lock_names_arena_update(state: Path, tmp_path: Path) -> None:
    arena, venv = tree(tmp_path, "")
    (arena / ".uv-workspace" / "uv.lock").unlink()
    assert depcheck.python(arena, venv) == (False, "no composed lock in .uv-workspace, run 'arena update'")


def test_python_names_arena_update_for_unmet_workspace_requirements(state: Path, tmp_path: Path) -> None:
    assert depcheck.python(*tree(tmp_path, '"arena-absent-dist>=1"')) == (False, "1 requirement(s) not met: arena-absent-dist>=1 (pkg_a, not installed), run 'arena update'")


def test_python_names_the_manifest_fix_for_requirements_outside_the_workspace(state: Path, tmp_path: Path) -> None:
    ok, detail = depcheck.python(*tree(tmp_path, "", '"arena-absent-dist"'))
    assert not ok
    assert detail == ("1 requirement(s) declared outside the uv workspace and not met: arena-absent-dist (ros_pkg, not installed), move them into [project].dependencies of the package's pyproject.toml, then run 'arena update'")


def test_python_reports_a_venv_check_that_cannot_run(state: Path, tmp_path: Path) -> None:
    arena, venv = tree(tmp_path, "")
    (arena / "pyproject.toml").unlink()
    ok, detail = depcheck.python(arena, venv)
    assert not ok
    assert detail.startswith("the venv check failed (error: ") and "pyproject.toml not found" in detail


def test_installed_version_is_the_upstream_part_of_the_package_version(lyrical: Path) -> None:
    (lyrical / "ros-lyrical-fastdds").write_text("3.6.3-2resolute.20261215.211722")
    assert depcheck.installed_version("ros-lyrical-fastdds") == "3.6.3"


def test_installed_version_of_a_package_that_is_not_installed_is_none(lyrical: Path) -> None:
    assert depcheck.installed_version("ros-lyrical-fastdds") is None


@pytest.mark.parametrize("version", ["3.6.3", "3.6.10", "3.7.0", None])
def test_fastdds_at_its_floor_or_not_installed_is_not_below_it(version: str | None) -> None:
    assert depcheck.fastdds_below_floor(version) == ""


def test_fastdds_below_the_floor_names_both_releases() -> None:
    assert depcheck.fastdds_below_floor("3.6.2") == "Fast DDS 3.6.2 is older than 3.6.3"


def test_fastdds_check_names_arena_update_and_the_commit(lyrical: Path) -> None:
    (lyrical / "ros-lyrical-fastdds").write_text("3.6.2-1resolute.20260728.174239")
    assert depcheck.fastdds("lyrical") == (False, "Fast DDS 3.6.2 is older than 3.6.3, run 'arena update', then 'arena feature docker commit' to keep them in the image")


def test_fastdds_check_passes_without_fastdds(lyrical: Path) -> None:
    assert depcheck.fastdds("lyrical") == (True, "ok")


def test_install_system_deps_upgrades_a_fastdds_below_its_floor(lyrical: Path, tmp_path: Path) -> None:
    (lyrical / "ros-lyrical-fastdds").write_text("3.6.2-1resolute.20260728.174239")
    (lyrical / "candidate").write_text("3.6.3-2resolute.20261215.211722")
    assert pull.install_system_deps(tmp_path, dict(os.environ)) == ""
    assert (lyrical / "sudo.argv").read_text().split() == ["apt-get", "install", "-y", "--only-upgrade", "ros-lyrical-fastdds"]


def test_install_system_deps_leaves_a_fastdds_at_its_floor_alone(lyrical: Path, tmp_path: Path) -> None:
    (lyrical / "ros-lyrical-fastdds").write_text("3.6.3-2resolute.20261215.211722")
    assert pull.install_system_deps(tmp_path, dict(os.environ)) == ""
    assert not (lyrical / "sudo.argv").exists()


def test_install_system_deps_reports_a_fastdds_the_upgrade_did_not_raise(lyrical: Path, tmp_path: Path) -> None:
    (lyrical / "ros-lyrical-fastdds").write_text("3.6.2-1resolute.20260728.174239")
    assert pull.install_system_deps(tmp_path, dict(os.environ)) == "Fast DDS 3.6.2 is older than 3.6.3 after 'sudo apt-get install -y --only-upgrade ros-lyrical-fastdds'"


def test_keys_without_a_release_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROSDEP_EXCLUDES", raising=False)
    assert "interactive_marker_twist_server" in depcheck.skip_keys().split()


def test_named_excludes_replace_the_skipped_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROSDEP_EXCLUDES", "only_this")
    assert depcheck.skip_keys() == "only_this"
