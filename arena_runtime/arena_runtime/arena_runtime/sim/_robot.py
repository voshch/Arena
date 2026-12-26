"""Shared robot URDF serving for the simulators."""

import xml.etree.ElementTree as ET
from collections.abc import Collection, Mapping

import arena_robots.Robot
import arena_robots.Sensor
import attrs
from arena_robots.served_urdf import ServedURDF, serve

from arena_runtime.shared import Robot


def robot_xacro_args(robot: Robot) -> dict[str, object]:
    """The xacro arguments every simulator passes: the robot's extra entries and attributes."""
    args: dict[str, object] = {
        **robot.extra,
        **attrs.asdict(robot, filter=lambda attribute, _: attribute.name != 'extra'),
    }
    args.pop('resolved_assembly', None)
    args.pop('policy', None)
    args.pop('limits', None)
    return args


def rendered_sensors(urdf: str, types: Collection[str]) -> set[str]:
    """Names of the URDF sensors of the given types, which a renderer draws in place of the physics simulator."""
    return {name for sensor in ET.fromstring(urdf).iter('sensor') if sensor.attrib.get('type') in types and (name := sensor.attrib.get('name'))}


def without_rendered_sensors(served: ServedURDF, types: Collection[str]) -> ServedURDF:
    """`served` without the sensors of the given types, written beside it."""
    if not types:
        return served
    root = ET.fromstring(served.description)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'sensor' and child.attrib.get('type') in types:
                parent.remove(child)
    description = ET.tostring(root, encoding='unicode')
    path = served.path.with_name(f'{served.path.stem}.physics{served.path.suffix}')
    path.write_text(description)
    return ServedURDF(description=description, path=path)


def render_robot(
    robot: Robot,
    view: arena_robots.Robot.RobotView,
    *,
    optim: str,
    noiseless: Collection[str],
    sensor_prefix: str,
    xacro_args: Mapping[str, object] | None = None,
    effort: bool = True,
    limits: bool | list[str] = False,
) -> ServedURDF:
    """The URDF a simulator loads for ``robot``, its ``noiseless`` sensor kinds without noise, its sensor topics under ``sensor_prefix``, its drives commanded by position unless ``effort``, only the joints a ``limits`` list names keeping command limits."""
    return serve(
        view,
        robot.resolved_request,
        robot.frames,
        xacro_args={**robot_xacro_args(robot), **(xacro_args or {})},
        optim=[token for raw in optim.split(',') if (token := raw.strip())],
        noiseless=noiseless,
        sensor_topic_patches=arena_robots.Sensor.topic_elements(view.effective_sensors(robot.resolved_request, frames=robot.frames), sensor_prefix),
        drives=robot.drives_of(view, effort=effort),
        policy=robot.policy,
        limited_joints=limits if isinstance(limits, list) else None,
    )
