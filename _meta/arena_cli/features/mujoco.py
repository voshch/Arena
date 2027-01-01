"""mujoco feature: MuJoCo simulator backend."""

import os
import sys

from arena_cli import common
from arena_cli.common import Verb, make_verb
from arena_cli.complete import LaunchArgs
from arena_cli.features import Health, _install_virtualgl, default_install, fetched, lifecycle_verbs, source_verb

NAME = "mujoco"

DESCRIPTION = "MuJoCo simulator backend (arena_mujoco).\n\nThis enables:\n\n\b\n- sim:=mujoco (CPU physics, ray-cast lidar, offscreen cameras, kinematic pedestrians)\n- sim.physics:=mujoco under sim:=gazebo and sim:=isaac, which install it and keep it from being uninstalled"

_FORMATS_SOURCE = 'for f in sdf obj; do case "$ARENA_MODELS_FORMATS" in *$f*) ;; *) export ARENA_MODELS_FORMATS="${ARENA_MODELS_FORMATS},$f" ;; esac; done'


def _update() -> int:
    """Pull the arena_mujoco submodule, install its rosdep deps, VirtualGL and its python deps, and rebuild."""
    import subprocess

    arena_dir = common._env("ARENA_DIR")

    rc = subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "arena_mujoco"],
        cwd=arena_dir,
        check=False,
    ).returncode
    if rc:
        return rc

    rc = subprocess.run(["sudo", "apt-get", "update"], check=False).returncode
    if rc:
        return rc
    rc = subprocess.run(
        ["rosdep", "install", "--ignore-src", "-r", "-y", "--rosdistro", common._env("ARENA_ROS_DISTRO"), "--from-paths", os.path.join(arena_dir, "arena_mujoco")],
        check=False,
    ).returncode
    if rc:
        return rc

    rc = _install_virtualgl()
    if rc:
        return rc

    rc = subprocess.run([sys.executable, os.path.join(arena_dir, "_meta", "tools", "uv_workspace.py"), "compose"], check=False).returncode
    if rc:
        return rc
    rc = subprocess.run(
        ["uv", "sync", "--inexact", "--all-packages", "--project", os.path.join(arena_dir, ".uv-workspace")],
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": common._env("ARENA_VENV_DIR")},
        check=False,
    ).returncode
    if rc:
        return rc

    return common._resourced("arena build")


@common._reg_lock(NAME)
def install() -> int:
    """Install MuJoCo, the default physics under sim:=isaac and sim:=gazebo."""
    return default_install(NAME, _update)


def launch(argv: list[str]) -> None:
    """Launch the MuJoCo server (run_mujoco.launch.py args: headless:=, anon:=, log_level:=)."""
    common._reg_require(NAME)
    from arena_cli.settings import take_anon

    anon, rest = take_anon(argv)
    common._exec_launch("ros2", "launch", "arena_mujoco", "run_mujoco.launch.py", f"anon:={str(anon).lower()}", *rest)


def health() -> Health:
    return fetched(NAME, "arena_mujoco")


COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        *lifecycle_verbs(NAME, _update, deinit="arena_mujoco", required_by=("gazebo", "isaac")),
        make_verb("launch", launch, passthrough=True, complete=LaunchArgs("arena_mujoco", "run_mujoco.launch.py")),
        source_verb(lambda: _FORMATS_SOURCE),
    ]
}
