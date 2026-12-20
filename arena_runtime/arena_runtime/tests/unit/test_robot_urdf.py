from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
from arena_robots.Robot import RobotIdentifier
from arena_runtime.shared import Pose, Robot
from arena_runtime.sim._robot import render_robot

GO1 = RobotIdentifier('go1')


@pytest.mark.parametrize(
    ('optim', 'types'),
    [
        ('', {'gpu_lidar', 'rgbd_camera'}),
        ('no_camera', {'gpu_lidar'}),
        ('no_lidar', {'rgbd_camera'}),
        ('no_camera, no_lidar', set()),
    ],
)
def test_render_robot_strips_the_sensors_of_each_optim_token(optim: str, types: set[str]):
    served = render_robot(Robot(name='go1', pose=Pose(), model=GO1, extra={}), GO1.resolve_sync(), optim=optim, noiseless=(), sensor_prefix='')
    assert {sensor.get('type') for sensor in ET.fromstring(served.description).iter('sensor')} == types
