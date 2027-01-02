"""mujoco feature: MuJoCo simulator backend."""

from arena_cli import common
from arena_cli.common import Verb, make_verb
from arena_cli.complete import LaunchArgs
from arena_cli.features import Health, Steps, _install_virtualgl, default_install, fetched, install_needs, lifecycle_verbs, source_verb

NAME = "mujoco"

DESCRIPTION = "MuJoCo simulator backend (arena_mujoco).\n\nThis enables:\n\n\b\n- sim:=mujoco (CPU physics, ray-cast lidar, offscreen cameras, kinematic pedestrians)\n- sim.physics:=mujoco under sim:=gazebo and sim:=isaac, which install it and keep it from being uninstalled"

_FORMATS_SOURCE = 'for f in sdf obj; do case "$ARENA_MODELS_FORMATS" in *$f*) ;; *) export ARENA_MODELS_FORMATS="${ARENA_MODELS_FORMATS},$f" ;; esac; done'


def _fetch() -> int:
    """Pull the arena_mujoco submodule and install VirtualGL."""
    import subprocess

    rc = subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "arena_mujoco"],
        cwd=common._env("ARENA_DIR"),
        check=False,
    ).returncode
    return rc or _install_virtualgl()


def _update() -> int:
    """Pull the arena_mujoco submodule, install its rosdep deps, VirtualGL and its python deps, and rebuild."""
    return _fetch() or install_needs("arena_mujoco") or common._resourced("arena build")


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


STEPS = Steps(_fetch)

COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        *lifecycle_verbs(NAME, _update, deinit="arena_mujoco", required_by=("gazebo", "isaac")),
        make_verb("launch", launch, passthrough=True, complete=LaunchArgs("arena_mujoco", "run_mujoco.launch.py")),
        source_verb(lambda: _FORMATS_SOURCE),
    ]
}
