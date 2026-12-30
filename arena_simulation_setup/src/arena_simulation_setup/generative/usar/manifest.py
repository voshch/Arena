"""USAR manifest: the rooms worlds of a study, the hiding spots placed on each and how the person calls."""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping
from typing import Annotated, Literal

import pydantic

from arena_simulation_setup.generative.core.axes import Axis, Scalar, Span
from arena_simulation_setup.generative.core.profiles import PROFILES
from arena_simulation_setup.generative.study.manifest import VARIANTS, StudyManifest, check_world_fields, configurations, digest
from arena_simulation_setup.generative.world import WorldGeneratorType


class CallLevel(enum.Enum):
    WEAK = "weak"
    LOUD = "loud"


class Hiding(enum.Enum):
    """How the person's spot is picked among those at the requested corner count."""

    RANDOM = "random"
    ADVERSARIAL = "adversarial"  # the call comes from where the route does not lead first


type AnswerDelay = Annotated[float, pydantic.Field(ge=0, allow_inf_nan=False)] | Literal["random"]  # s from the end of a call-out

SHORT_FORM = ("world", "world_variants", "corners", "test_worlds")


def world_key(world: Mapping[str, Scalar], world_seed: int) -> str:
    """Name of the world generated from one rooms configuration and seed."""
    return f"usar_rooms_{digest(dict(world), world_seed)}"


class Group(pydantic.BaseModel):
    """One grid of rooms worlds with the corner counts asked of them and how many of them are held out."""

    model_config = pydantic.ConfigDict(extra="forbid")

    world: dict[str, Axis]  # rooms generator configuration axes
    world_variants: int = pydantic.Field(1, ge=1, le=VARIANTS)  # world seeds per world configuration
    corners: list[int] = pydantic.Field(min_length=1)  # turns on the route from the robot to the person
    test_worlds: int = pydantic.Field(0, ge=0)  # worlds held out from tuning and training

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> Group:
        check_world_fields(WorldGeneratorType.ROOMS, self.world)
        for name, axis in self.world.items():
            if isinstance(axis, Span) and axis.step is None:
                raise ValueError(f"world axis {name} needs a step on span [{axis.min}, {axis.max}]")
        if any(count < 0 for count in self.corners):
            raise ValueError(f"corner counts are 0 or more, got {self.corners}")
        if self.test_worlds > self.world_count:
            raise ValueError(f"{self.test_worlds} test worlds exceed the {self.world_count} worlds of the group")
        return self

    def configurations(self) -> list[dict[str, Scalar]]:
        """Every rooms configuration on the grid of the axes, the last axis fastest."""
        return configurations(self.world)

    @property
    def world_count(self) -> int:
        return len(self.configurations()) * self.world_variants


class Search(pydantic.BaseModel):
    """The find test of every stage, passed to the `search` robots mode."""

    model_config = pydantic.ConfigDict(extra="forbid")

    radius: float = pydantic.Field(default=1.0, gt=0)
    line_of_sight: bool = True
    dwell_s: float = pydantic.Field(default=0.0, ge=0)


class Suite(pydantic.BaseModel):
    """What every stage of a suite bundle runs."""

    model_config = pydantic.ConfigDict(extra="forbid")

    robot: str = "auto"  # auto = the robot the contestant's planner asks for
    episodes: int = pydantic.Field(default=3, ge=1)
    timeout: str = "300s"
    search: Search = pydantic.Field(default_factory=Search)
    callout_every_s: float = pydantic.Field(default=0.0, ge=0)  # fixed call-outs of the robots, 0 = none


class Manifest(StudyManifest):
    """The dimensions of one USAR study; world axes are a value, a list of values or a stepped span."""

    worlds: list[Group] = pydantic.Field(min_length=1)
    spots_per_world: int = pydantic.Field(5, ge=1)
    call_levels: list[CallLevel] = pydantic.Field(default_factory=lambda: [CallLevel.WEAK, CallLevel.LOUD], min_length=1)
    hiding: list[Hiding] = pydantic.Field(default_factory=lambda: [Hiding.RANDOM], min_length=1)
    callers: list[Annotated[int, pydantic.Field(ge=1)]] = pydantic.Field(default_factory=list)  # people hidden per spot, empty = one on a timer who is no caller of the scenario
    answer_delays: list[AnswerDelay] = pydantic.Field(default_factory=list)  # empty = nobody answers
    call_db: dict[CallLevel, float] = pydantic.Field(default_factory=lambda: {CallLevel.WEAK: 50.0, CallLevel.LOUD: 70.0})
    call_asset: str = "greeting"
    call_period_s: float = pydantic.Field(8.0, gt=0)
    call_on_s: float = pydantic.Field(2.0, gt=0)
    agent_type: str = "adult"
    suite: Suite = pydantic.Field(default_factory=Suite)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _short_form(cls, data: object) -> object:
        """A manifest that gives one group's fields at the top level is that one group."""
        if not isinstance(data, dict):
            return data
        short = {key: data[key] for key in SHORT_FORM if key in data}
        if not short:
            return data
        if "worlds" in data:
            raise ValueError("give the worlds either as the short form world or as the list worlds, not both")
        return {**{key: value for key, value in data.items() if key not in SHORT_FORM}, "worlds": [short]}

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> Manifest:
        if len(set(self.call_levels)) != len(self.call_levels):
            raise ValueError(f"call_levels repeats a level, got {', '.join(level.value for level in self.call_levels)}")
        for name, axis in (("callers", self.callers), ("answer_delays", self.answer_delays)):
            if len(set(axis)) != len(axis):
                raise ValueError(f"{name} repeats a value, got {', '.join(str(value) for value in axis)}")
        if self.suite.callout_every_s and not self.caller_counts:
            raise ValueError("suite.callout_every_s needs callers or answer_delays, nobody hears a call-out otherwise")
        if self.suite.callout_every_s and math.isclose(math.remainder(self.suite.callout_every_s, self.call_period_s), 0.0, abs_tol=1e-6):
            raise ValueError(f"suite.callout_every_s {self.suite.callout_every_s:g} is a multiple of call_period_s {self.call_period_s:g}, so every call-out meets a person at the same moment of their own calls")
        missing = sorted(level.value for level in self.call_levels if level not in self.call_db)
        if missing:
            raise ValueError(f"call_db has no level for {', '.join(missing)}")
        if self.call_on_s >= self.call_period_s:
            raise ValueError(f"call_on_s {self.call_on_s} must be shorter than call_period_s {self.call_period_s}")
        if self.agent_type not in PROFILES:
            raise ValueError(f"no pedestrian profile {self.agent_type}, there are {', '.join(PROFILES)}")
        seen: set[str] = set()
        for group in self.worlds:
            listed = self.keys(group)
            keys = set(listed)
            if len(keys) < len(listed):
                raise ValueError(f"world {sorted(key for key in keys if listed.count(key) > 1)[0]} is twice in a group, an axis repeats a value")
            repeated = sorted(seen & keys)
            if repeated:
                raise ValueError(f"world {repeated[0]} is in two groups")
            seen |= keys
        return self

    @property
    def caller_counts(self) -> list[int]:
        """People hidden per spot, empty when the scenarios declare no callers."""
        return self.callers or ([1] if self.answer_delays else [])

    @property
    def tasks_per_spot(self) -> int:
        return len(self.call_levels) * max(1, len(self.caller_counts)) * max(1, len(self.answer_delays))

    def keys(self, group: Group) -> list[str]:
        """The world keys of a group, configurations in grid order and each at every variant."""
        return [world_key(world, self.world_seed(variant)) for world in group.configurations() for variant in range(group.world_variants)]
