"""A VLA adapter binds its sensors with the call the DRL adapter makes when its planner starts."""

from __future__ import annotations

import asyncio

from pathlib import Path

from planner_rig import VLA_KIND, planner_robot

from arena_runtime.env.adapters.mobile.vla import VlaAdapter

SCAN_PERIOD_S = 0.1
MANIFEST = {
    "goal_inputs": ["pose"],
    "rate_hz": 10.0,
    "observations": {
        "datasources": {
            "scan": {"type": "sensor_msgs/LaserScan", "params": {"sensor": "laserscan"}},
            "image": {"type": "sensor_msgs/Image", "params": {"sensor": "image"}},
        }
    },
}


def test_vla_binds_its_camera_and_the_scan_period(tmp_path: Path, rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario() -> None:
        async with planner_robot(tmp_path / "planner", MANIFEST, kind=VLA_KIND, model="rbsummit") as rig:
            assert isinstance(rig.adapter, VlaAdapter)
            robot = rig.manager
            sensors = robot._config.effective_sensors(robot._robot.resolved_request, frames=robot._robot.frames)
            manifest = rig.adapter._bind_sensor_topics(sensors, str(robot.namespace), robot.node.get_logger(), urdf=robot.caps.rendered_urdf, base_frame=robot.body.base_frame, scan_period=SCAN_PERIOD_S)
            datasources = manifest["observations"]["datasources"]
            assert datasources["scan"]["params"]["period_s"] == SCAN_PERIOD_S
            assert datasources["image"]["params"]["topic"]

    asyncio.run(scenario())
