"""EgoBench manifest: the dimensions a dataset spans, their value ranges and how they are sampled."""

from __future__ import annotations

import enum
import math
import typing

import pydantic

from arena_simulation_setup.generative.core.axes import Axis, Span, axis_values
from arena_simulation_setup.generative.core.profiles import PROFILES
from arena_simulation_setup.generative.study.manifest import VARIANTS, StudyManifest, check_world_fields
from arena_simulation_setup.generative.world import WorldGeneratorType

from .cameras import FOV, robot_camera


class Space(enum.Enum):
    """World type a sample is generated in, named after its world generator."""

    CORRIDOR = "corridor"
    OPEN = "open"
    ROOMS = "rooms"

    @property
    def generator(self) -> WorldGeneratorType:
        return WorldGeneratorType(self.value)


class Encounter(enum.Enum):
    """Relative motion of the pedestrian with respect to the robot."""

    ONCOMING = "oncoming"
    CROSSING_LEFT = "crossing_left"
    CROSSING_RIGHT = "crossing_right"
    OVERTAKE = "overtake"  # robot passes a pedestrian walking its way
    OVERTAKEN = "overtaken"  # pedestrian passes the robot from behind
    FOLLOW = "follow"  # robot walks behind the pedestrian
    LEAD = "lead"  # pedestrian walks behind the robot
    STANDING = "standing"


class Pedestrian(enum.Enum):
    """How the pedestrian walks its route."""

    FIXED = "fixed"  # ignores the robot and starts as the robot nears, the same route under every planner
    REACTIVE = "reactive"  # avoids the robot under the social force model and starts as the robot nears


class Manifest(StudyManifest):
    """The dimensions of one dataset; every axis is a value, a list of values or a span."""

    sampling: typing.Literal["grid", "random"] = "grid"
    samples: int = pydantic.Field(0, ge=0)  # 0 = the whole grid, required above 0 for random
    world_variants: int = pydantic.Field(1, ge=1, le=VARIANTS)  # world seeds per world configuration
    worlds: dict[Space, dict[str, Axis]]
    encounters: list[Encounter] = pydantic.Field(min_length=1)
    pedestrians: list[Pedestrian] = pydantic.Field(default_factory=lambda: [Pedestrian.FIXED], min_length=1)
    lateral_offset: Axis = 1.2  # m between the robot's route and the pedestrian's lane
    robot_speed: Axis = 0.5  # m/s
    ped_speed: Axis = 1.2  # m/s
    agent_type: Axis = "adult"
    robot: str | None = None  # the robot the rig films from and the pedestrian looks at, None = generic mount and no gaze
    ped_fov: float = pydantic.Field(FOV, gt=0, lt=math.pi)  # rad, horizontal, of the pedestrian's view

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> Manifest:
        if not self.worlds:
            raise ValueError("a manifest needs at least one world type")
        robot_camera(self.robot)
        if self.sampling == "random" and self.samples == 0:
            raise ValueError("random sampling needs a sample count above 0")
        for space, axes in self.worlds.items():
            check_world_fields(space.generator, axes)
        for label, axis in (("robot_speed", self.robot_speed), ("ped_speed", self.ped_speed)):
            lowest = axis.min if isinstance(axis, Span) else min(float(v) for v in axis_values(axis))
            if lowest <= 0:
                raise ValueError(f"{label} must be above 0, got {lowest}")
        if isinstance(self.agent_type, Span):
            raise ValueError("agent_type names profiles, it cannot be a span")
        unknown_types = sorted({str(t) for t in axis_values(self.agent_type)} - set(PROFILES))
        if unknown_types:
            raise ValueError(f"no pedestrian profile {', '.join(unknown_types)}, there are {', '.join(PROFILES)}")
        if self.sampling == "grid":
            for axis in self._axes():
                if isinstance(axis, Span) and axis.step is None:
                    raise ValueError(f"grid sampling needs a step on span [{axis.min}, {axis.max}]")
        return self

    def _axes(self) -> list[Axis]:
        return [*(axis for axes in self.worlds.values() for axis in axes.values()), self.lateral_offset, self.robot_speed, self.ped_speed, self.agent_type]
