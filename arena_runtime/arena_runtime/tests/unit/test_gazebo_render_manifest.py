"""Outputs a render-only Gazebo registers with lockstep."""

import pytest
from arena_robots.Sensor import SensorSpec

from arena_runtime.sim.gazebo_simulator.gazebo_simulator import render_manifest, sensor_cap

SENSORS = [
    SensorSpec(name='front_camera', type='image', topic='${namespace}/front/image', sensor='front'),
    SensorSpec(name='front_info', type='camera_info', topic='${namespace}/front/camera_info', sensor='front'),
    SensorSpec(name='scan', type='laserscan', topic='${namespace}/scan', sensor='lidar'),
    SensorSpec(name='cloud', type='pointcloud', topic='${namespace}/points', sensor='lidar'),
    SensorSpec(name='imu', type='imu', topic='${namespace}/imu', sensor='imu'),
]
RATES = {'front': 15.0, 'lidar': 10.0, 'imu': 100.0}


def test_the_camera_image_and_the_lidar_scan_are_gated():
    rows = render_manifest(SENSORS, RATES, '/arena/env_0/jackal')
    assert [(row['topic'], row['type']) for row in rows] == [('/arena/env_0/jackal/front/image', 'sensor_msgs/msg/Image'), ('/arena/env_0/jackal/scan', 'sensor_msgs/msg/LaserScan')]
    assert [row['period'] for row in rows] == [1.0 / 15.0, 1.0 / 10.0]


def test_a_sensor_without_a_backing_element_is_not_gated():
    assert render_manifest([SensorSpec(name='scan', type='laserscan', topic='${namespace}/scan')], RATES, '/arena/env_0/jackal') == []


def test_a_sensor_drawn_every_step_gets_period_zero():
    assert render_manifest(SENSORS[2:3], {'lidar': 0.0}, '/arena/env_0/jackal')[0]['period'] == 0.0


@pytest.mark.parametrize(
    ('rates', 'period'),
    [
        ({10.0}, 1 / 10),
        ({10.0, 30.0, 5.0}, 1 / 30),
        ({10.0, 15.0}, 1 / 30),
        ({10.0, 0.0}, 1 / 30),
        (set(), 1 / 30),
    ],
)
def test_frames_follow_the_fastest_sensor_unless_it_would_skew_a_slower_one(rates, period):
    assert sensor_cap(rates) == pytest.approx(period)
