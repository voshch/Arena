"""A simulator that only draws the cameras of robots another simulator moves."""

from __future__ import annotations

import typing

from arena_rclpy_mixins.shared import Namespace

from arena_runtime.shared import Obstacle, Pose, Robot
from arena_runtime.sim import BaseSim


class Renderer(BaseSim):
    """Mixin of a simulator adapter whose robots are visual only and whose scene follows pose packets on `/<sim>/render/poses`."""

    SENSORS: typing.ClassVar[frozenset[str]]

    if typing.TYPE_CHECKING:
        _NS_ROBOT: Namespace

        async def setup(self) -> None: ...

        def _placement(self, obstacle: Obstacle) -> tuple[str, Pose]: ...

    def robot_entity(self, robot: Robot) -> str:
        """Name of the robot in pose packets."""
        return str(self._NS_ROBOT(robot.name))

    def link_entity(self, link: str) -> str:
        """Name of a URDF link in pose packets."""
        return link.replace('-', '_')
