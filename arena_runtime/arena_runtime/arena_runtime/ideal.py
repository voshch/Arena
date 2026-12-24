"""Launch args that each remove one imperfection of the simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from arena_rclpy_mixins.launch_argument import forwarded
from arena_rclpy_mixins.params import Param, ParamGroup, declare
from arena_robots.served_urdf import SENSOR_KINDS

if TYPE_CHECKING:
    import launch
    import rclpy.node

IDEAL = Param[bool]('ideal', False, 'true = turn on every ideal.* part that is not set itself.')


class IdealParams(ParamGroup):
    LIDAR = Param[bool]('ideal.sensors.lidar', False, 'true = no noise on the lidars of every robot.')
    IMU = Param[bool]('ideal.sensors.imu', False, 'true = no noise, bias or drift on the IMUs of every robot.')
    CAMERA = Param[bool]('ideal.sensors.camera', False, 'true = no noise on the color, depth and infrared cameras of every robot.')
    GPS = Param[bool]('ideal.sensors.gps', False, 'true = no noise or drift on the GPS of every robot.')
    ODOM = Param[bool]('ideal.odom', False, "true = odom gives the true pose and speed of every robot instead of the wheel controller's reading.")


def resolve(context: launch.LaunchContext) -> dict[str, object]:
    """Every ideal part by parameter name, its own launch argument over `ideal`."""
    params = IdealParams.by_name()
    every = IDEAL.coerce(context.launch_configurations[IDEAL.name])
    return {**dict.fromkeys(params, every), **forwarded(context, params.values())}


def active_parts(node: rclpy.node.Node) -> list[str]:
    """Names of the ideal parts that are on."""
    return [name for name, param in IdealParams.by_name().items() if declare(node, param).value]


class Ideal(NamedTuple):
    """The ideal parts of an env, as its simulator reads them."""

    lidar: bool
    imu: bool
    camera: bool
    gps: bool
    odom: bool

    @classmethod
    def of(cls, node: rclpy.node.Node) -> Ideal:
        """The parts set on the env node."""
        return cls(*(bool(declare(node, param).value) for param in (IdealParams.LIDAR, IdealParams.IMU, IdealParams.CAMERA, IdealParams.GPS, IdealParams.ODOM)))

    @property
    def noiseless(self) -> list[str]:
        """Sensor kinds served without noise."""
        return [kind for kind in SENSOR_KINDS if getattr(self, kind)]
