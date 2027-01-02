"""flatsim feature: the flatsim 2D simulator behind sim:=flatsim."""

from arena_cli import common
from arena_cli.common import Verb, make_verb
from arena_cli.complete import LaunchArgs
from arena_cli.features import Health, Steps, fetched, install_needs, lifecycle_verbs

NAME = "flatsim"

DESCRIPTION = "flatsim, a 2D simulator on Box2D or Warp with no renderer.\n\nThis enables:\n\n\b\n- sim:=flatsim (one server for every env: odom, tf, laserscans, point clouds, IMU and contacts from geometry, no camera images)\n- sim.flatsim.dynamics:=rigid|kinematic\n- sim.flatsim.physics:=auto|box2d|warp|batch"


def _fetch() -> int:
    """Pull the flatsim submodule."""
    import subprocess

    return subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "flatsim"],
        cwd=common._env("ARENA_DIR"),
        check=False,
    ).returncode


def _update() -> int:
    """Pull the flatsim submodule, install its rosdep and python deps, and rebuild."""
    return _fetch() or install_needs("flatsim") or common._resourced("arena build")


def launch(argv: list[str]) -> None:
    """Launch the flatsim server."""
    common._reg_require(NAME)
    common._exec_launch("ros2", "launch", "flatsim", "flatsim.launch.py", *argv)


def health() -> Health:
    return fetched(NAME, "flatsim")


STEPS = Steps(_fetch)

COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        *lifecycle_verbs(NAME, _update, deinit="flatsim"),
        make_verb("launch", launch, passthrough=True, complete=LaunchArgs("flatsim", "flatsim.launch.py")),
    ]
}
