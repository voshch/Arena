"""A real RobotManager in a running EpisodeNode on the dummy simulator, and a scripted ParallelGripperCommand server for it."""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
import time
import typing
import uuid
from collections.abc import AsyncIterator, Callable, Mapping

import control_msgs.action
import geometry_msgs.msg
import pytest
import rclpy.action
import rclpy.executors
import rclpy.task
from action_msgs.msg import GoalStatus
from arena_rclpy_mixins.shared import Namespace
from arena_robots.Robot import RobotIdentifier
from arena_robots.task_kinds import TaskKind, endpoint
from arena_robots_msgs.action import GotoPose
from arena_runtime.env.environment_manager import EnvironmentManager
from arena_runtime.env.realizer import Realizer
from arena_runtime.env.robot_manager.robot_manager import RobotManager
from arena_runtime.humans.noop import NoopHumanSimulator
from arena_runtime.shared import Pose, Robot
from arena_runtime.testing.env_host import FakeTaskLayer, episode_on_dummy, register_as_ros_future
from arena_runtime_msgs.srv import SpawnRobot
from diagnostic_msgs.msg import KeyValue
from rclpy.callback_groups import ReentrantCallbackGroup


class RobotRig:
    def __init__(self, env: typing.Any, arena: typing.Any, layer: FakeTaskLayer, manager: RobotManager) -> None:
        self.env = env
        self.probe = arena.probe
        self.simulator = layer.ctx.simulator  # pyright: ignore[reportOptionalMemberAccess]
        self.world = layer.ctx.world_manager  # pyright: ignore[reportOptionalMemberAccess]
        self.manager = manager
        self._arena = arena

    async def another(self, model: str = "jackal", args: Mapping[str, str] | None = None) -> RobotManager:
        return await _spawn(self.env, self._arena, model, args or {})


def place(manager: RobotManager, x: float, y: float, yaw: float = 0.0, frame: str | None = None) -> None:
    """Put a frame of the robot, its base frame by default, at a map pose in the node's TF buffer."""
    transform = geometry_msgs.msg.TransformStamped()
    transform.header.stamp.sec = 1
    transform.header.frame_id = "map"
    transform.child_frame_id = frame or manager.base_frame
    transform.transform.translation.x = x
    transform.transform.translation.y = y
    transform.transform.rotation.z = math.sin(yaw / 2.0)
    transform.transform.rotation.w = math.cos(yaw / 2.0)
    manager.node.tf_buffer.set_transform(transform, "test")


class GripperServer:
    """A ParallelGripperCommand action server whose goals end when the test says so."""

    def __init__(self, probe: typing.Any, endpoint: str) -> None:
        self.goals: list[control_msgs.action.ParallelGripperCommand.Goal] = []
        self.cancelled: list[int] = []
        self._ends: list[rclpy.task.Future] = []
        self._server = rclpy.action.ActionServer(probe, control_msgs.action.ParallelGripperCommand, endpoint, self._execute, cancel_callback=self._cancel, callback_group=ReentrantCallbackGroup())

    def _cancel(self, handle: typing.Any) -> rclpy.action.CancelResponse:
        self.cancelled.append(next(index for index, goal in enumerate(self.goals) if goal is handle.request))
        return rclpy.action.CancelResponse.ACCEPT

    async def _execute(self, handle: typing.Any) -> control_msgs.action.ParallelGripperCommand.Result:
        end = rclpy.task.Future()
        self.goals.append(handle.request)
        self._ends.append(end)
        status, fields = await end
        if status == GoalStatus.STATUS_SUCCEEDED:
            handle.succeed()
        elif handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        return control_msgs.action.ParallelGripperCommand.Result(**fields)

    def finish(self, goal: int, status: int, **result: typing.Any) -> None:
        self._ends[goal].set_result((status, result))


async def _spawn(env: typing.Any, arena: typing.Any, model: str, args: Mapping[str, str]) -> RobotManager:
    name = f"{model}_{uuid.uuid4().hex[:6]}"
    client = arena.probe.create_client(SpawnRobot, f"{env.get_fully_qualified_name()}/runtime/spawn_robot")
    assert await asyncio.to_thread(client.wait_for_service, 10.0)
    request = SpawnRobot.Request(model=model, name=name, args=[KeyValue(key=key, value=value) for key, value in args.items()])
    response = await asyncio.wrap_future(register_as_ros_future(client.call_async(request)))
    assert response.success, response.error_msg
    await env.robots_manager.set_up()
    return env.robots_manager.managers[name]


class PlannerServer:
    """A GotoPose action server on a probe node that records its goals and succeeds at once."""

    def __init__(self, probe: typing.Any, namespace: str) -> None:
        self.goals: list[GotoPose.Goal] = []
        self._server = rclpy.action.ActionServer(probe, GotoPose, endpoint(namespace, TaskKind.GOTO_POSE), self._execute, callback_group=ReentrantCallbackGroup())

    def _execute(self, handle: typing.Any) -> GotoPose.Result:
        self.goals.append(handle.request)
        handle.succeed()
        return GotoPose.Result()


class TrajectoryServer:
    """A FollowJointTrajectory action server on its own executor thread whose first `lost` goal requests are answered only after `delay` seconds."""

    def __init__(self, endpoint: str, lost: int = 0, delay: float = 2.5) -> None:
        self.requests = 0
        self.goals: list[control_msgs.action.FollowJointTrajectory.Goal] = []
        self._lost = lost
        self._delay = delay
        self._node = rclpy.create_node(f"trajectory_server_{uuid.uuid4().hex[:8]}")
        self._executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(self._node)
        group = ReentrantCallbackGroup()
        rclpy.action.ActionServer(self._node, control_msgs.action.FollowJointTrajectory, endpoint, self._execute, goal_callback=self._goal, callback_group=group)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def _goal(self, request: control_msgs.action.FollowJointTrajectory.Goal) -> rclpy.action.GoalResponse:
        index = self.requests
        self.requests += 1
        if index < self._lost:
            time.sleep(self._delay)
        self.goals.append(request)
        return rclpy.action.GoalResponse.ACCEPT

    def _execute(self, handle: typing.Any) -> control_msgs.action.FollowJointTrajectory.Result:
        handle.succeed()
        return control_msgs.action.FollowJointTrajectory.Result()

    def shutdown(self) -> None:
        self._executor.shutdown()
        self._thread.join(timeout=5.0)
        self._node.destroy_node()


async def _offset_manager(env: typing.Any, layer: FakeTaskLayer, model: str, offset: tuple[float, float]) -> RobotManager:
    ctx = layer.ctx
    assert ctx is not None
    namespace = Namespace(env.get_namespace())(env.get_name())
    realizer = Realizer(Realizer._Configuration(x=offset[0], y=offset[1], prefix="env_0"), level_origins={"0": (0.0, 0.0)})
    human = NoopHumanSimulator(node=env, namespace=namespace, simulator=ctx.simulator, realizer=realizer, acoustics=ctx.acoustics_simulator)
    environment = EnvironmentManager(node=env, simulator=ctx.simulator, human_simulator=human, realizer=realizer)
    robot = Robot(name=model, pose=Pose(), model=RobotIdentifier.parse(model), adapters={}, extra={})
    manager = RobotManager(node=env, namespace=namespace, environment_manager=environment, robot=robot)
    await manager.set_up_robot()
    return manager


@contextlib.asynccontextmanager
async def on_robot(layer: FakeTaskLayer, model: str = "tiago", adapters: Mapping[str, str] | None = None, args: Mapping[str, str] | None = None, offset: tuple[float, float] | None = None, params: Mapping[str, object] | None = None) -> AsyncIterator[RobotRig]:
    """The manager of a `model` robot spawned into a running EpisodeNode on the dummy simulator, its cap adapters the given kinds."""
    kinds = {"mobile": "none", "arm": "none", "lift": "none", "gripper": "none", **(adapters or {})}
    overrides = {f"robot.{cap}_adapter": kind for cap, kind in kinds.items()} | dict(params or {})
    async with episode_on_dummy(overrides, on_taken=pytest.skip) as (env, arena):
        assert layer.ctx is not None
        manager = await _spawn(env, arena, model, args or {}) if offset is None else await _offset_manager(env, layer, model, offset)
        yield RobotRig(env, arena, layer, manager)


async def until(predicate: Callable[[], bool], what: str, timeout: float = 20.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.02)
