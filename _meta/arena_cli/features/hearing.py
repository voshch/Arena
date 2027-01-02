"""hearing feature: robot hearing front-ends, belief grid and speed-filter policy."""

from arena_cli import common
from arena_cli.common import Verb
from arena_cli.features import Health, Steps, fetched, install_needs, lifecycle_verbs

NAME = "hearing"

DESCRIPTION = "arena_hearing for robot hearing.\n\nThis enables:\n\n\b\n- robot.hearing:=bus|srp|seld (srp and SELDnet front-ends, belief grid, Nav2 speed-filter mask)\n- the audio comes from acoustics:=arena, installed by the auditory feature"


def _fetch() -> int:
    """Pull the arena_hearing submodule."""
    import subprocess

    return subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "arena_hearing"],
        cwd=common._env("ARENA_DIR"),
        check=False,
    ).returncode


def _update() -> int:
    """Pull the arena_hearing submodule, install its rosdep and python deps, and rebuild."""
    return _fetch() or install_needs("arena_hearing") or common._resourced("arena build")


def health() -> Health:
    return fetched(NAME, "arena_hearing")


STEPS = Steps(_fetch)

COMMANDS: dict[str, Verb] = {v.name: v for v in lifecycle_verbs(NAME, _update, deinit="arena_hearing")}
