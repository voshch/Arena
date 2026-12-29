"""`generate_usar <manifest>`: rooms worlds with their hidden-caller search tasks, split into tuning and test worlds, and an index of what came out."""

from __future__ import annotations

import random
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pydantic

from arena_simulation_setup.generative.core.generated import Generated, Rejected
from arena_simulation_setup.generative.study import cli
from arena_simulation_setup.generative.study.runner import Place, Placer, Report
from arena_simulation_setup.generative.study.runner import run as run_study
from arena_simulation_setup.generative.world.layout import Layout
from arena_simulation_setup.tree import imported_root
from arena_simulation_setup.tree.World import World

from . import bundle
from .manifest import Manifest, Suite
from .placement import Hideout, hide
from .sampler import TEST, TUNE, Task, held_out, tasks
from .scenario import build


def _placer(manifest: Manifest, split: Callable[[str], str]) -> Placer[Task]:
    def placer(key: str, world: World, _layout: Layout | None) -> Place[Task]:
        hideouts: dict[tuple[str, int], tuple[Hideout, ...] | Rejected] = {}

        def place(task: Task) -> Generated | Rejected:
            spot = task.spot_key, task.people
            if spot not in hideouts:
                hideouts[spot] = hide(world, task.corners, task.hiding, random.Random(f"{key}:{task.spot_key}"), task.people)
            people = hideouts[spot]
            return people if isinstance(people, Rejected) else build(manifest, task, people, split(key))

        return place

    return placer


def run(manifest: Manifest, *, out: Path | None = None, limit: int = 0, write: bool = False) -> Report[Task]:
    """Generate every task, one world per world configuration and seed, writing only with `write`."""
    items = tasks(manifest)
    if limit:
        items = items[: limit * manifest.tasks_per_spot]
    test = held_out(manifest)

    def split(key: str) -> str:
        return TEST if key in test else TUNE

    return run_study(items, _placer(manifest, split), label="task", out=out, write=write, split=split, splits=(TUNE, TEST))


SUITE_NAME = re.compile(r"[a-z0-9_]+")
SUITES = "suites"


def _suite(manifest: Manifest, report: Report[Task], name: str, write: bool) -> int:
    """Write the bundles of a fully placed report, or name them on a dry run."""
    root = imported_root() / SUITES
    try:
        planned = bundle.write(manifest, report, root, name) if write else bundle.plan(manifest, report, root, name)
    except ValueError as error:
        print(f"{error}, nothing written")
        return 1
    for path, outcomes in planned.items():
        if outcomes:
            print(f"{'bundle written to' if write else 'would write'} {path} ({len({o.item.world_key for o in outcomes})} worlds, {len(outcomes)} stages)")
    if not write:
        print("dry run, pass --write to save")
    return 0


def with_suite(manifest: Manifest, overrides: Mapping[str, str | int]) -> Manifest:
    """The manifest with the given suite settings in place of its own, checked like the manifest's."""
    return manifest.model_copy(update={"suite": Suite.model_validate({**manifest.suite.model_dump(), **overrides})})


def main(argv: Sequence[str] | None = None) -> int:
    parser = cli.parser("generate_usar", __doc__, "generate only the first N spots, each at every call level, caller count and answer delay")
    parser.add_argument("--suite", help="write one benchmark suite bundle <SUITE>_<split> per split into the imported suites root instead of bare worlds")
    parser.add_argument("--robot", help="robot of every stage, in place of the manifest's suite.robot")
    parser.add_argument("--episodes", type=int, help="episodes per stage, in place of the manifest's suite.episodes")
    parser.add_argument("--timeout", help="sim-time budget per episode such as 300s, in place of the manifest's suite.timeout")
    args = parser.parse_args(argv)
    overrides = {key: value for key, value in {"robot": args.robot, "episodes": args.episodes, "timeout": args.timeout}.items() if value is not None}
    if args.suite is not None:
        if SUITE_NAME.fullmatch(args.suite) is None:
            parser.error(f"a suite name is lowercase letters, digits and underscores, got {args.suite!r}")
        if args.out is not None:
            parser.error("--suite takes no --out, its bundles go to the imported suites root")
        if args.limit:
            parser.error("--suite takes no --limit, a bundle holds every task of its split")
    elif overrides:
        parser.error(f"--{next(iter(overrides))} sets the stages of a bundle and needs --suite")

    manifest = Manifest.load(args.manifest)
    try:
        manifest = with_suite(manifest, overrides)
    except pydantic.ValidationError as error:
        parser.error(f"suite settings: {error.errors()[0]['loc'][0]} {error.errors()[0]['msg']}")
    report = run(manifest, out=args.out, limit=args.limit, write=args.write and args.suite is None)
    cli.summarize(report, "scenarios")
    if args.suite is not None:
        return _suite(manifest, report, args.suite, args.write)
    return cli.finish(report, manifest.name, args.out, args.write)


if __name__ == "__main__":
    sys.exit(main())
