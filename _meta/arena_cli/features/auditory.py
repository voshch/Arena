"""auditory feature: sound simulation."""

from arena_cli import common
from arena_cli.common import Verb
from arena_cli.features import Health, Steps, fetched, install_needs, lifecycle_verbs

NAME = "auditory"

DESCRIPTION = "arena_auditory for sound simulation.\n\nThis enables:\n\n\b\n- acoustics:=arena (sound propagation, microphones, robot and human sound emission, playback)\n- the simulator bus detections behind robot.hearing:=bus (robot hearing itself is the hearing feature)\n- audible auditory.static_sounds and runtime-spawned sounds"


def _fetch() -> int:
    """Pull the arena_auditory submodule."""
    import subprocess

    return subprocess.run(
        ["git", "submodule", "update", "--init", "--rebase", "--depth", "1", "arena_auditory"],
        cwd=common._env("ARENA_DIR"),
        check=False,
    ).returncode


def _update() -> int:
    """Pull the arena_auditory submodule, install its rosdep and python deps, and rebuild."""
    return _fetch() or install_needs("arena_auditory") or common._resourced("arena build")


def health() -> Health:
    return fetched(NAME, "arena_auditory")


STEPS = Steps(_fetch)

COMMANDS: dict[str, Verb] = {v.name: v for v in lifecycle_verbs(NAME, _update, deinit="arena_auditory")}
