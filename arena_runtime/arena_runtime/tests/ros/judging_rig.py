from __future__ import annotations

import asyncio
import contextlib
import math
import random
import typing
import uuid
from collections.abc import AsyncIterator

from arena_robots.bringup.mobile.none import NoneBringup
from arena_robots.clients.goto_pose import GotoPoseClient

from arena_runtime.env.adapters import ADAPTERS, AdapterMeta
from arena_runtime.env.adapters.mobile.none import NoneAdapter

FRAME = "probe"
DRIVERLESS = "driverless"
TICK_RECORDING = "tick-recording"


@AdapterMeta.attach(accepts=set(), bringup=NoneBringup, client=GotoPoseClient, cap="mobile")
class DriverlessAdapter(NoneAdapter):
    kind: typing.ClassVar[str] = DRIVERLESS


class TickRecordingAdapter(NoneAdapter):
    kind: typing.ClassVar[str] = TICK_RECORDING
    ticked: typing.ClassVar[list[typing.Any]] = []

    def on_phase_tick(self, phase: typing.Any, robot: typing.Any) -> None:
        self.ticked.append(phase)


@ADAPTERS["mobile"].register(TICK_RECORDING)
def _load_tick_recording() -> type[TickRecordingAdapter]:
    return TickRecordingAdapter


@ADAPTERS["mobile"].register(DRIVERLESS)
def _load_driverless() -> type[DriverlessAdapter]:
    return DriverlessAdapter


class Planners:
    """Real GotoPose and ReachPose action servers on a probe node, holding each goal until it is canceled or answering at once with `answer`."""

    def __init__(self, node: typing.Any, namespace: str) -> None:
        import rclpy.action
        from arena_robots.task_kinds import TaskKind, endpoint
        from arena_robots_msgs.action import GotoPose, ReachPose
        from rclpy.callback_groups import ReentrantCallbackGroup

        self.goals: dict[str, list[typing.Any]] = {"goto": [], "reach": []}
        self.cancels = 0
        self.active = 0
        self.answer: int | None = None
        self._held: dict[bytes, typing.Any] = {}
        self._servers = []
        group = ReentrantCallbackGroup()
        for key, action, kind in (("goto", GotoPose, TaskKind.GOTO_POSE), ("reach", ReachPose, TaskKind.REACH_POSE)):
            self._servers.append(
                rclpy.action.ActionServer(
                    node,
                    action,
                    endpoint(namespace, kind),
                    self._executor(key, action),
                    cancel_callback=self._cancel,
                    callback_group=group,
                )
            )

    def _executor(self, key: str, action: typing.Any) -> typing.Callable[[typing.Any], typing.Any]:
        import rclpy.task

        async def execute(handle: typing.Any) -> typing.Any:
            self.goals[key].append(handle.request)
            self.active += 1
            try:
                if self.answer is None:
                    release = rclpy.task.Future()
                    self._held[bytes(handle.goal_id.uuid)] = release
                    await release
                    handle.canceled()
                    return action.Result(status=action.Result.STATUS_CANCELED, reason="canceled")
                handle.succeed()
                return action.Result(status=self.answer, reason="stale")
            finally:
                self.active -= 1

        return execute

    def _cancel(self, handle: typing.Any) -> typing.Any:
        from rclpy.action import CancelResponse

        self.cancels += 1
        release = self._held.pop(bytes(handle.goal_id.uuid), None)
        if release is not None:
            release.set_result(True)
        return CancelResponse.ACCEPT


class JudgingRig:
    def __init__(self, manager: typing.Any, node: typing.Any, probe: typing.Any) -> None:
        self.manager = manager
        self.node = node
        self._probe = probe
        self.planners: Planners | None = None

    def serve(self) -> Planners:
        self.planners = Planners(self._probe, str(self.manager.namespace))
        return self.planners


def set_pose(manager: typing.Any, x: float, y: float, qz: float = 0.0, qw: float = 1.0) -> None:
    import geometry_msgs.msg

    transform = geometry_msgs.msg.TransformStamped()
    transform.header.stamp.sec = 1
    transform.header.frame_id = "map"
    transform.child_frame_id = manager.frame("base_link").raw()
    transform.transform.translation.x = x
    transform.transform.translation.y = y
    transform.transform.rotation.z = qz
    transform.transform.rotation.w = qw
    manager.node.tf_buffer.set_transform(transform, "test")


def reset_context(start_pose: object = None) -> typing.Any:
    from arena_runtime.env.adapters import ResetContext

    return ResetContext(rng=random.Random(0), start_pose=start_pose)


async def until(pred: typing.Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        if loop.time() >= deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.01)


def yaw_of(pose: typing.Any) -> float:
    return 2.0 * math.atan2(pose.orientation.z, pose.orientation.w)


@contextlib.asynccontextmanager
async def judged_robot(model: str = "jackal", adapters: dict[str, str] | None = None, name: str = FRAME, serve: bool = True) -> AsyncIterator[JudgingRig]:
    """A real RobotManager of `model` on a real EpisodeNode that was never set up, its goal planners real action servers."""
    import rclpy
    from arena_rclpy_mixins.shared import Namespace
    from arena_rclpy_mixins.spin import create_executor
    from arena_robots.Robot import RobotIdentifier

    from arena_runtime.acoustics import AcousticsSimulatorRegistry
    from arena_runtime.env.constants import Constants
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.shared import Pose, Robot
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.testing.env_host import stop_executor

    suffix = uuid.uuid4().hex[:8]
    executor = create_executor()
    node = EpisodeNode(namespace=f"/judging_{suffix}")
    probe = rclpy.create_node(f"judging_probe_{suffix}")
    executor.add_node(node)
    executor.add_node(probe)
    spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
    manager = None
    rig = None
    try:
        realizer = Realizer(level_origins={"0": (0.0, 0.0)})
        sim = DummySimulator(node=node, namespace=node._namespace, realizer=realizer)
        acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=node, namespace=node._namespace)
        human = NoopHumanSimulator(node=node, namespace=node._namespace, simulator=sim, realizer=realizer, acoustics=acoustics)
        environment = EnvironmentManager(node=node, simulator=sim, human_simulator=human, realizer=realizer)
        robot = Robot(name=name, pose=Pose(), model=RobotIdentifier.parse(model), adapters={"mobile": "none"} if adapters is None else adapters, extra={})
        manager = RobotManager(node=node, namespace=Namespace(node.get_namespace())(node.get_name()), environment_manager=environment, robot=robot)
        await manager.set_up_robot()
        manager.begin_episode()
        rig = JudgingRig(manager, node, probe)
        if serve:
            rig.serve()
        yield rig
    finally:
        node._heartbeat_stop.set()
        await stop_executor(executor, spin)
