"""Contract test CT-16: fall_tracker fires once within 0.5 s of crossing a limit."""

from __future__ import annotations

import math

import pytest
from arena_robots.caps import FallLimits
from arena_runtime.env.robot_manager.fall_tracker import FallMonitor, has_fallen

LIMITS = FallLimits(min_height=0.5, max_roll=0.8, max_pitch=0.8)


def test_standing_poses_do_not_trigger_fall() -> None:
    monitor = FallMonitor(LIMITS)
    for _ in range(10):
        assert monitor.check(0.784, 0.0, 0.0, 0.0, 1.0) is False


@pytest.mark.parametrize(
    ("z", "roll", "pitch"),
    [
        (0.45, 0.0, 0.0),
        (0.78, 0.85, 0.0),
        (0.78, 0.0, -0.85),
    ],
)
def test_fall_fires_once_per_episode_and_rearms_after_reset(z: float, roll: float, pitch: float) -> None:
    monitor = FallMonitor(LIMITS)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    qw, qx, qy, qz = cr * cp, sr * cp, cr * sp, -sr * sp

    assert monitor.check(z, qx, qy, qz, qw) is True
    assert monitor.check(z, qx, qy, qz, qw) is False

    monitor.on_reset_start()
    assert monitor.check(z, qx, qy, qz, qw) is False
    monitor.on_reset_end()
    assert monitor.check(0.784, 0.0, 0.0, 0.0, 1.0) is False
    assert has_fallen(z, qx, qy, qz, qw, LIMITS) is True
