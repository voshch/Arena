"""render:=isaac: the robot joints mirrored per packet, the cameras an env claims, and the sensors the physics simulator hands over."""

from __future__ import annotations

import asyncio
import typing
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from arena_robots.served_urdf import ServedURDF

from arena_runtime.sim import SimKwargs, SimUnavailable
from arena_runtime.sim._robot import rendered_sensors, without_rendered_sensors
from arena_runtime.sim.render import camera_channel, create, moving_links, owned_cameras

URDF = """<robot name="r">
  <link name="base"/><link name="wheel"/><link name="arm"/><link name="mount"/>
  <joint name="wheel_joint" type="continuous"><parent link="base"/><child link="wheel"/></joint>
  <joint name="arm_joint" type="revolute"><parent link="base"/><child link="arm"/></joint>
  <joint name="mount_joint" type="fixed"><parent link="base"/><child link="mount"/></joint>
  <gazebo reference="mount">
    <sensor name="front_camera" type="camera"/>
    <sensor name="front_depth" type="depth"/>
    <sensor name="lidar" type="gpu_lidar"/>
  </gazebo>
</robot>"""


def _camera(topic: str, period: float = 1 / 15, depth: int = 2) -> dict[str, object]:
    return {'topic': topic, 'info_topic': topic.replace('/image', '/camera_info'), 'period': period, 'depth': depth}


def test_moving_links_skip_fixed_joints() -> None:
    assert moving_links(URDF) == (('base', 'wheel'), ('base', 'arm'))


def test_owned_cameras_match_whole_namespace_segments() -> None:
    manifest = [_camera('/arena/env_0/jackal/cam/image'), _camera('/arena/env_0/jackal2/cam/image'), _camera('/arena/env_1/jackal/cam/image')]
    assert owned_cameras(manifest, ['/arena/env_0/jackal']) == [manifest[0]]
    assert owned_cameras(manifest, ['/arena/env_0/jackal/', '/arena/env_1/jackal']) == [manifest[0], manifest[2]]
    assert owned_cameras(manifest, []) == []


def test_camera_channel_is_hard_and_covers_the_pipeline_depth() -> None:
    channel = camera_channel(_camera('/arena/env_0/jackal/cam/image', period=0.1, depth=2))
    assert channel.name == 'render/arena/env_0/jackal/cam/image'
    assert channel.topic == '/arena/env_0/jackal/cam/image'
    assert channel.type == 'sensor_msgs/msg/Image'
    assert channel.period_s == pytest.approx(0.2)
    assert channel.hard


def test_rendered_sensors_are_the_color_cameras() -> None:
    assert rendered_sensors(URDF) == {'front_camera'}


def test_physics_urdf_drops_only_the_rendered_sensors(tmp_path: Path) -> None:
    served = ServedURDF(description=URDF, path=tmp_path / 'robot.urdf')
    physics = without_rendered_sensors(served)
    assert physics.path == tmp_path / 'robot.physics.urdf'
    assert physics.path.read_text() == physics.description
    sensors = {sensor.attrib['name'] for sensor in ET.fromstring(physics.description).iter('sensor')}
    assert sensors == {'front_depth', 'lidar'}
    assert len(list(ET.fromstring(physics.description).iter('joint'))) == 3


@pytest.mark.parametrize('sim', ['isaac', 'mujoco', 'dummy'])
def test_create_refuses_simulators_without_a_render_split(sim: str) -> None:
    with pytest.raises(SimUnavailable, match=f'sim:={sim}'):
        asyncio.run(create(sim, **typing.cast(SimKwargs, {})))
