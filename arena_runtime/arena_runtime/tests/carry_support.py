"""A simulator on a spinning node whose TF frames the test publishes, with a tiago registered for tracking."""

from __future__ import annotations

import asyncio
import contextlib
import math
import typing
from collections.abc import AsyncIterator

import pytest
import tf2_ros
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.shared import Namespace
from arena_rclpy_mixins.spin import create_executor
from arena_robots.Robot import RobotIdentifier
from geometry_msgs.msg import TransformStamped

from arena_runtime.env.realizer import Realizer
from arena_runtime.shared import Pose, Robot
from arena_runtime.sim.dummy_simulator import DummySimulator

HAND = "env_0/tiago/arm_tool_link"
UNPLUGGED = "unplugged"


class Tracking:
    """Registers every robot the simulator spawns for TF tracking, as the simulators do on spawn."""

    async def robot_spawn(self, robots: typing.Sequence[Robot]) -> typing.Sequence[bool]:
        spawned = await super().robot_spawn(robots)  # pyright: ignore[reportAttributeAccessIssue]
        for robot in robots:
            self._register_agent_robot(robot, robot.model.resolve_sync())  # pyright: ignore[reportAttributeAccessIssue]
        return spawned


class Frames:
    def __init__(self, sim: DummySimulator) -> None:
        self._sim = sim
        self._broadcaster = tf2_ros.TransformBroadcaster(sim.node)
        self._stamp = 0
        self._transforms: dict[str, TransformStamped] = {}

    async def set(self, child: str, parent: str, x: float, y: float, z: float, yaw: float = 0.0, expect: tuple[float, float, float] | None = None) -> None:
        transform = TransformStamped()
        transform.header.frame_id, transform.child_frame_id = parent, child
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = x, y, z
        transform.transform.rotation.z, transform.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self._stamp += 1
        self._transforms[child] = transform
        for each in self._transforms.values():
            each.header.stamp.sec = self._stamp
        expected = expect if expect is not None else (x, y, z) if parent == "map" else None

        def seen() -> bool:
            pose = self._sim.frame_transform(child)
            if parent == UNPLUGGED:
                return pose is None
            return pose is not None and (expected is None or tuple(pose.position) == pytest.approx(expected))

        deadline = asyncio.get_running_loop().time() + 10.0
        self._broadcaster.sendTransform(list(self._transforms.values()))
        while not seen():
            assert asyncio.get_running_loop().time() < deadline, f"frame {child!r} never reached the simulator"
            await asyncio.sleep(0.05)
            self._broadcaster.sendTransform(list(self._transforms.values()))

    async def hand_at(self, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        await self.set(HAND, "map", x, y, z, yaw)

    async def hand_unplugged(self) -> None:
        await self.set(HAND, UNPLUGGED, 0.0, 0.0, 0.0)

    async def fingertip(self, ahead: float) -> None:
        await self.set("env_0/tiago/gripper_grasping_frame", HAND, ahead, 0.0, 0.0)


class Carrying(typing.NamedTuple):
    sim: typing.Any
    frames: Frames
    robot: Robot


def tiago() -> Robot:
    robot = Robot(name="tiago", pose=Pose(), model=RobotIdentifier.parse("tiago"), extra={})
    robot.sim_path = "env_0/tiago"
    return robot


@contextlib.asynccontextmanager
async def carrying(simulator: type[DummySimulator] = DummySimulator, name: str = "carry_unit") -> AsyncIterator[Carrying]:
    if not issubclass(simulator, Tracking):
        simulator = type(f"Tracking{simulator.__name__}", (Tracking, simulator), {})
    executor = create_executor()
    node = ArenaMixinNode(name, namespace=f"/{name}")
    executor.add_node(node)
    spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
    sim = simulator(node=node, namespace=Namespace(f"/{name}"), realizer=Realizer(), env_id=0)
    robot = tiago()
    try:
        await sim.robot_spawn([robot])
        yield Carrying(sim, Frames(sim), robot)
    finally:
        await sim.stop_mechanisms()
        executor.shutdown()
        with contextlib.suppress(Exception):
            await spin
        executor.remove_node(node)
        node.destroy_node()
