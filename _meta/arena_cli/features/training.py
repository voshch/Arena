"""training feature: arena_training + rosnav_rl for DRL navigation."""

import os
import sys
from pathlib import Path

from arena_cli import common
from arena_cli.build import require_built_interfaces
from arena_cli.common import Verb, make_verb
from arena_cli.complete import Files, LaunchArgs
from arena_cli.features import Health, fetched, lifecycle_verbs

NAME = "training"

DESCRIPTION = "arena_training + rosnav_rl for DRL-based navigation.\n\nThis enables:\n\n\b\n- Training RL agents with Stable Baselines 3 and DreamerV3\n- Deploying trained agents as nav2 local planners\n- Action server for real-time model inference"


def _link_rosnav_rl() -> None:
    """Link the packages of deps/rosnav_rl into src/deps, colcon finds no package inside arena_training."""
    deps = Path(common._env("ARENA_WS_DIR"), "src", "deps")
    deps.mkdir(parents=True, exist_ok=True)
    for name in ("rosnav_rl", "rosnav_rl_msgs"):
        link = deps / name
        if not link.exists():
            link.unlink(missing_ok=True)
            link.symlink_to(Path(common._env("ARENA_DIR"), "arena_training", "deps", "rosnav_rl", name))


def _update() -> int:
    """Pull arena_training and rosnav_rl submodules, sync python deps, and rebuild."""
    import subprocess

    arena_dir = common._env("ARENA_DIR")
    arena_training_dir = os.path.join(arena_dir, "arena_training")

    rc = subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "arena_training"],
        cwd=arena_dir,
        check=False,
    ).returncode
    if rc:
        return rc

    rc = subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "deps/rosnav_rl"],
        cwd=arena_training_dir,
        check=False,
    ).returncode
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

    _link_rosnav_rl()
    return common._resourced("arena build")


def launch(argv: list[str]) -> None:
    """launch training (ros2 launch arena_training training.launch.py)"""
    common._reg_require(NAME)
    require_built_interfaces("arena_training")
    common._exec_launch("ros2", "launch", "arena_training", "training.launch.py", *argv)


def health() -> Health:
    return fetched(NAME, "arena_training", "arena_training/deps/rosnav_rl")


COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        *lifecycle_verbs(NAME, _update, deinit="arena_training"),
        make_verb("launch", launch, passthrough=True, complete=LaunchArgs("arena_training", "training.launch.py", {"train_config": Files()})),
    ]
}
