"""sim:= over another sim.physics: the robot joints mirrored per packet, the cameras an env claims, and the sensors the physics simulator hands over."""

from __future__ import annotations

import asyncio
import math
import typing
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from arena_bringup.constants import SimSimulator
from arena_robots.served_urdf import ServedURDF
from builtin_interfaces.msg import Time

from arena_runtime.shared import Orientation, Pose, Position
from arena_runtime.sim import SimKwargs, SimUnavailable
from arena_runtime.sim._renderer import moving_links
from arena_runtime.sim._robot import rendered_sensors, without_rendered_sensors
from arena_runtime.sim.render import MovingBox, camera_channel, create, frame_period, late_scans, next_frame, owned_cameras, resend, rests, scan_period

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


def test_resend_keeps_a_static_pose_for_its_count_of_packets() -> None:
    pose = Pose(position=Position(1.0, 2.0, 0.0), orientation=Orientation(1.0, 0.0, 0.0, 0.0))
    poses = {'door': (pose, 3), 'box': (pose, 1)}
    assert resend(poses) == {'door': (pose, 2)}
    assert resend(resend(poses)) == {'door': (pose, 1)}
    assert resend(resend(resend(poses))) == {}


def test_next_frame_waits_out_the_render_period() -> None:
    assert next_frame(0.5, 0.0, 0.1) == pytest.approx(0.6)
    assert next_frame(0.55, 0.6, 0.1) is None
    assert next_frame(0.6, 0.6, 0.1) == pytest.approx(0.7)


def test_next_frame_follows_a_clock_that_goes_back() -> None:
    assert next_frame(0.02, 5.0, 0.1) == pytest.approx(0.1)


def test_a_standing_clock_gets_one_packet() -> None:
    held = Time(sec=1, nanosec=32_000_000)
    assert rests(held, Time(sec=1, nanosec=32_000_000), Time(sec=1))
    assert not rests(held, Time(sec=1, nanosec=30_000_000), Time(sec=1))
    assert not rests(held, held, held)
    assert not rests(None, None, None)


def test_frame_period_is_the_fastest_camera_up_to_the_cap() -> None:
    assert frame_period([_camera('/a/image', period=0.1), _camera('/b/image', period=0.02)], 1 / 30) == pytest.approx(0.02)
    assert frame_period([_camera('/a/image', period=0.1)], 1 / 30) == pytest.approx(1 / 30)
    assert frame_period([], math.inf) == pytest.approx(1 / 30)


def test_a_camera_drawn_every_step_leaves_a_frame_period_the_clock_can_divide_by() -> None:
    period = frame_period([_camera('/a/image', period=0.0), _camera('/b/image', period=0.1)], 1 / 30)
    assert period == pytest.approx(1 / 30)
    assert next_frame(0.5, 0.0, period) == pytest.approx(16 / 30)
    assert camera_channel(_camera('/a/image', period=0.0, depth=3), period).period_s == pytest.approx(0.1)


def _lidar(rate: float) -> dict[str, object]:
    return {'topic': f'/a/scan{rate:g}', 'type': 'sensor_msgs/msg/LaserScan', 'period': 1 / rate, 'depth': 3}


@pytest.mark.parametrize(
    ('rates', 'shown', 'period'),
    [
        ([25], 1 / 30, 1 / 50),
        ([25, 25], 1 / 25, 1 / 25),
        ([10], 1 / 30, 1 / 30),
        ([12.5], 1 / 30, 1 / 37.5),
        ([12.5, 25], 1 / 30, 1 / 50),
        ([12, 25], 1 / 30, 1 / 50),
        ([40], 1 / 40, 1 / 40),
        ([], 1 / 30, 1 / 30),
    ],
)
def test_the_render_period_is_shortened_until_every_scan_is_on_time(rates: list[float], shown: float, period: float) -> None:
    cameras = [_camera('/a/image', period=1 / 30), *map(_lidar, rates)]
    assert scan_period(cameras, shown, 0.02) == pytest.approx(period)
    assert late_scans(cameras, period, 0.02) == []


def test_every_scan_is_stamped_at_the_first_clock_tick_at_or_after_its_due_time() -> None:
    period, step, due, scan, stamps = scan_period([_lidar(25)], 1 / 30, 0.02), 0.02, 0.0, 1 / 25, []
    for tick in range(1, 500):
        frame = next_frame(tick * step, due, period)
        if frame is not None:
            due = frame
            if tick * step >= (len(stamps) + 1) * scan - 1e-6:
                stamps.append(tick * step)
    assert stamps == pytest.approx([(count + 1) * scan for count in range(len(stamps))])


def test_owned_cameras_match_whole_namespace_segments() -> None:
    manifest = [_camera('/arena/env_0/jackal/cam/image'), _camera('/arena/env_0/jackal2/cam/image'), _camera('/arena/env_1/jackal/cam/image')]
    assert owned_cameras(manifest, ['/arena/env_0/jackal']) == [manifest[0]]
    assert owned_cameras(manifest, ['/arena/env_0/jackal/', '/arena/env_1/jackal']) == [manifest[0], manifest[2]]
    assert owned_cameras(manifest, []) == []


def test_camera_channel_is_hard_and_covers_the_pipeline_depth() -> None:
    channel = camera_channel(_camera('/arena/env_0/jackal/cam/image', period=0.1, depth=2), render_period=0.02)
    assert channel.name == 'render/arena/env_0/jackal/cam/image'
    assert channel.topic == '/arena/env_0/jackal/cam/image'
    assert channel.type == 'sensor_msgs/msg/Image'
    assert channel.period_s == pytest.approx(0.2)
    assert channel.hard


def test_a_rendered_lidar_channel_waits_on_its_scans() -> None:
    lidar = {'topic': '/arena/env_0/jackal/scan', 'type': 'sensor_msgs/msg/LaserScan', 'period': 0.1, 'depth': 2}
    channel = camera_channel(lidar, render_period=1 / 15)
    assert channel.type == 'sensor_msgs/msg/LaserScan'
    assert channel.period_s == pytest.approx(0.2)


def test_camera_channel_waits_no_less_than_the_render_frames() -> None:
    assert camera_channel(_camera('/r/cam/image', period=0.1, depth=2), render_period=0.5).period_s == pytest.approx(1.0)


@pytest.mark.parametrize(('types', 'names'), [({'camera'}, {'front_camera'}), ({'camera', 'depth'}, {'front_camera', 'front_depth'}), (set(), set())])
def test_rendered_sensors_are_those_of_the_drawn_types(types: set[str], names: set[str]) -> None:
    assert rendered_sensors(URDF, types) == names


def test_a_moving_box_is_shown_where_its_velocity_carries_it() -> None:
    turned = Orientation(w=0.0, x=0.0, y=0.0, z=1.0)
    moved = MovingBox(Pose(Position(1.0, 2.0, 3.0), turned), (0.5, 0.0, -1.0), since=10.0).at(12.0)
    assert tuple(moved.position) == pytest.approx((2.0, 2.0, 1.0))
    assert moved.orientation == turned


def test_physics_urdf_drops_only_the_rendered_sensors(tmp_path: Path) -> None:
    served = ServedURDF(description=URDF, path=tmp_path / 'robot.urdf')
    physics = without_rendered_sensors(served, {'camera'})
    assert physics.path == tmp_path / 'robot.physics.urdf'
    assert physics.path.read_text() == physics.description
    sensors = {sensor.attrib['name'] for sensor in ET.fromstring(physics.description).iter('sensor')}
    assert sensors == {'front_depth', 'lidar'}
    assert len(list(ET.fromstring(physics.description).iter('joint'))) == 3


def test_physics_urdf_stays_the_same_file_without_rendered_sensors(tmp_path: Path) -> None:
    served = ServedURDF(description=URDF, path=tmp_path / 'robot.urdf')
    assert without_rendered_sensors(served, set()) is served


@pytest.mark.parametrize('sim', [SimSimulator.FLATSIM, SimSimulator.DUMMY])
def test_create_refuses_a_simulator_that_shows_nothing(sim: SimSimulator) -> None:
    with pytest.raises(SimUnavailable, match=f'sim:={sim.value}'):
        asyncio.run(create(sim, SimSimulator.MUJOCO, **typing.cast(SimKwargs, {})))


def test_create_refuses_a_simulator_without_physics() -> None:
    with pytest.raises(SimUnavailable, match='sim.physics:=dummy'):
        asyncio.run(create(SimSimulator.MUJOCO, SimSimulator.DUMMY, **typing.cast(SimKwargs, {})))
