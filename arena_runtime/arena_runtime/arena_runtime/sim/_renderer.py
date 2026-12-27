"""A simulator that only shows what another simulator moves."""

from __future__ import annotations

import typing
import xml.etree.ElementTree as ET

from arena_rclpy_mixins.shared import Namespace

from arena_runtime.shared import Obstacle, Pose, Robot
from arena_runtime.sim import BaseSim


def moving_links(urdf: str) -> tuple[tuple[str, str], ...]:
    """(parent, child) links of every joint of a URDF that is not fixed."""
    return tuple((parent.attrib['link'], child.attrib['link']) for joint in ET.fromstring(urdf).iter('joint') if joint.attrib.get('type') != 'fixed' and (parent := joint.find('parent')) is not None and (child := joint.find('child')) is not None)


WINDOW_PERIOD_S = 1 / 30


class Renderer(BaseSim):
    """Mixin of a simulator adapter whose robots are visual only and whose scene follows pose packets on `/<sim>/render/poses`."""

    SENSORS: typing.ClassVar[frozenset[str]]

    if typing.TYPE_CHECKING:
        _NS_ROBOT: Namespace

        async def setup(self) -> None: ...

        def _placement(self, obstacle: Obstacle) -> tuple[str, Pose]: ...

    def render_cap(self) -> float:
        """The longest frame period of an env with a camera or lidar."""
        return WINDOW_PERIOD_S

    async def _loose_mass(self, obstacle: Obstacle) -> float | None:
        del obstacle
        return None

    @property
    def cameras_topic(self) -> str:
        """Latched JSON list of the cameras this simulator draws."""
        return f'/{self.SIM_NAME}/render/cameras'

    def robot_frames(self, urdf: str, base_frame: str) -> tuple[str, tuple[tuple[str, str], ...]]:
        """The URDF link a robot is placed by and the (reference, link) pairs placed in the robot."""
        return base_frame, moving_links(urdf)

    def robot_entity(self, robot: Robot) -> str:
        """Name of the robot in pose packets."""
        return str(self._NS_ROBOT(robot.name))

    def link_entity(self, link: str) -> str:
        """Name of a URDF link in pose packets."""
        return link.replace('-', '_')
