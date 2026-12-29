"""Tasks of a USAR manifest: every world on the grid with its spots cycling through the spot axes, each spot once per call level, caller count and answer delay."""

from __future__ import annotations

import itertools

import attrs

from arena_simulation_setup.generative.core.axes import Scalar
from arena_simulation_setup.generative.world import WorldGenerator, WorldGeneratorType

from .manifest import AnswerDelay, CallLevel, Hiding, Manifest, world_key

TEST = "test"
TUNE = "tune"


@attrs.frozen
class Task:
    world: dict[str, Scalar]
    world_seed: int
    index: int
    corners: int
    call_level: CallLevel
    hiding: Hiding
    callers: int | None = None  # None = one person who is no caller of the scenario
    answer_delay_s: AnswerDelay | None = None  # None = never answers

    @property
    def people(self) -> int:
        return self.callers or 1

    @property
    def generator(self) -> WorldGeneratorType:
        return WorldGeneratorType.ROOMS

    @property
    def world_key(self) -> str:
        """Name shared by every task on the same generated world."""
        return world_key(self.world, self.world_seed)

    @property
    def spot_key(self) -> str:
        """Name shared by every task on one hiding spot."""
        return f"t{self.index:02d}__c{self.corners}__{self.hiding.value}"

    @property
    def scenario_key(self) -> str:
        delay = self.answer_delay_s
        parts = [self.spot_key, self.call_level.value]
        if self.callers is not None:
            parts.append(f"n{self.callers}")
        if delay is not None:
            parts.append(f"a{delay if isinstance(delay, str) else format(delay, 'g').replace('.', 'p')}")
        return "__".join(parts)

    def to_dict(self) -> dict[str, Scalar | dict[str, Scalar]]:
        out: dict[str, Scalar | dict[str, Scalar]] = {
            "world": dict(self.world),
            "world_seed": self.world_seed,
            "index": self.index,
            "spot": self.spot_key,
            "corners": self.corners,
            "call_level": self.call_level.value,
            "hiding": self.hiding.value,
        }
        if self.callers is not None:
            out["callers"] = self.callers
        if self.answer_delay_s is not None:
            out["answer_delay_s"] = self.answer_delay_s
        return out


def tasks(manifest: Manifest) -> list[Task]:
    """Every task of the manifest: `spots_per_world` spots per world, each group taking its spot axes in turn across its worlds, corners fastest, each spot once per call level, caller count and answer delay."""
    calls = list(itertools.product(manifest.caller_counts or [None], manifest.answer_delays or [None], manifest.call_levels))
    out: list[Task] = []
    for group in manifest.worlds:
        turn = itertools.cycle([(corners, hiding) for hiding, corners in itertools.product(manifest.hiding, group.corners)])
        for world in group.configurations():
            WorldGenerator.config_model(WorldGeneratorType.ROOMS).model_validate(world)
            for variant in range(group.world_variants):
                for index in range(manifest.spots_per_world):
                    corners, hiding = next(turn)
                    out.extend(Task(world=world, world_seed=manifest.world_seed(variant), index=index, corners=corners, call_level=level, hiding=hiding, callers=callers, answer_delay_s=delay) for callers, delay, level in calls)
    return out


def held_out(manifest: Manifest) -> set[str]:
    """The world keys held out for testing: of each group its first `test_worlds` in key order, so the split follows from the keys alone."""
    return {key for group in manifest.worlds for key in sorted(manifest.keys(group))[: group.test_worlds]}
