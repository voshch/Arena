"""An EnvHost node with a real EnvironmentManager on the dummy simulator."""

from __future__ import annotations

import asyncio
import contextlib
import typing
import uuid
from collections.abc import AsyncIterator, Sequence

from arena_runtime.sim import SimKwargs
from arena_runtime.sim._semantics import SemanticEntitySnapshot
from arena_runtime.sim.dummy_simulator import DummySimulator
from arena_runtime.testing.env_host import EnvHost, ManagerHost, env_host, release_node, stop_executor

if typing.TYPE_CHECKING:
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.world_manager.world_manager import WorldManager
    from rclpy.parameter import Parameter


_nodes: list[EnvHost] = []


def destroy_nodes() -> None:
    while _nodes:
        release_node(_nodes.pop())


def new_world_manager(seed: int = 0) -> WorldManager:
    """A real WorldManager on an env host, its episode RNG seeded."""

    from arena_runtime.env.world_manager.world_manager import WorldManager

    async def build() -> EnvHost:
        return env_host()

    node = asyncio.run(build())
    _nodes.append(node)
    node.conf.General.RNG.reseed(seed)
    return WorldManager(node=node)


async def environment_on_dummy(node: ManagerHost, simulator: DummySimulator | None = None, realizer: Realizer | None = None) -> EnvironmentManager:
    from arena_runtime.acoustics import AcousticsSimulatorRegistry
    from arena_runtime.env.constants import Constants
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.sim.dummy_simulator import DummySimulator

    realizer = realizer or Realizer(level_origins={"0": (0.0, 0.0)})
    sim = simulator or DummySimulator(node=node, namespace=node._namespace, realizer=realizer)
    acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=node, namespace=node._namespace)
    human = NoopHumanSimulator(node=node, namespace=node._namespace, simulator=sim, realizer=realizer, acoustics=acoustics)
    node.host(realizer=realizer, simulator=sim, human_simulator=human)
    return EnvironmentManager(node=node, simulator=sim, human_simulator=human, realizer=realizer)


class RobotOnDummy(typing.NamedTuple):
    node: EnvHost
    environment: EnvironmentManager
    manager: RobotManager


@contextlib.asynccontextmanager
async def robot_on_dummy(model: str = "jackal", adapters: dict[str, str] | None = None, parameters: Sequence[Parameter] = ()) -> AsyncIterator[RobotOnDummy]:
    """A real RobotManager of `model` on a spinning env host and the dummy simulator."""
    from arena_rclpy_mixins.shared import Namespace
    from arena_rclpy_mixins.spin import create_executor
    from arena_robots.Robot import RobotIdentifier
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.shared import Pose, Robot

    executor = create_executor()
    node = EnvHost(f"robot_host_{uuid.uuid4().hex[:8]}", automatically_declare_parameters_from_overrides=True, parameter_overrides=list(parameters))
    executor.add_node(node)
    spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
    try:
        environment = await environment_on_dummy(node)
        robot = Robot(name=model, pose=Pose(), model=RobotIdentifier.parse(model), adapters=dict(adapters or {}), extra={})
        manager = RobotManager(node=node, namespace=Namespace(node.get_namespace())(node.get_name()), environment_manager=environment, robot=robot)
        yield RobotOnDummy(node, environment, manager)
    finally:
        node._heartbeat_stop.set()
        await stop_executor(executor, spin)


class Planner:
    """The external goto planner of one robot: records its goals and ends each with `auto_result` when set, else when told."""

    def __init__(self, node: EnvHost, namespace: str) -> None:
        import rclpy.action
        from arena_robots.task_kinds import TaskKind, endpoint
        from arena_robots_msgs.action import GotoPose

        self.goals: list[GotoPose.Goal] = []
        self.auto_result: tuple[int, str] | None = None
        self._ends: list[typing.Any] = []
        self._result_type = GotoPose.Result
        self._server = rclpy.action.ActionServer(node, GotoPose, endpoint(namespace, TaskKind.GOTO_POSE), self._execute)

    async def _execute(self, handle: typing.Any) -> typing.Any:
        import rclpy.task

        self.goals.append(handle.request)
        if self.auto_result is None:
            end = rclpy.task.Future()
            self._ends.append(end)
            status, reason = await end
        else:
            status, reason = self.auto_result
        handle.succeed()
        return self._result_type(status=status, reason=reason)

    def release(self) -> None:
        for end in self._ends:
            if not end.done():
                end.set_result((self._result_type.STATUS_CANCELED, "planner stopped"))


class SemanticsSimulator(DummySimulator):
    """The dummy simulator with elevator door states the test sets and every semantic write recorded."""

    def __init__(self, **kwargs: typing.Unpack[SimKwargs]) -> None:
        super().__init__(**kwargs)
        self.doors: dict[str, str] = {}
        self.writes: list[tuple[str, str, str]] = []

    def semantics_snapshot(self) -> list[SemanticEntitySnapshot]:
        return [SemanticEntitySnapshot(entity, "elevator", {"cabin_door": state}, {}, {}) for entity, state in self.doors.items()]

    def set_semantic_value(self, entity: str, field: str, value: str) -> bool:
        self.writes.append((entity, field, value))
        return True


class RobotInWorld(typing.NamedTuple):
    node: EpisodeNode
    manager: RobotManager
    environment: EnvironmentManager
    simulator: SemanticsSimulator
    planner: Planner
    realizer: Realizer
    world: WorldManager

    def entity(self, name: str) -> str:
        return str(self.realizer.prefix(name))

    def set_door(self, name: str, state: str) -> None:
        self.simulator.doors[self.entity(name)] = state

    def place(self, x: float, y: float) -> None:
        import geometry_msgs.msg

        stamped = geometry_msgs.msg.TransformStamped()
        stamped.header.frame_id = "map"
        stamped.child_frame_id = self.manager.base_frame
        stamped.transform.translation.x = x
        stamped.transform.translation.y = y
        stamped.transform.rotation.w = 1.0
        self.node.tf_buffer.set_transform(stamped, "test")


@contextlib.asynccontextmanager
async def robot_in_world(world_manager: WorldManager, model: str = "jackal", adapter: str = "none", offset: tuple[float, float] = (100.0, 0.0)) -> AsyncIterator[RobotInWorld]:
    """A real RobotManager of `model` on an episode node hosting `world_manager`, a semantics simulator, and a goto planner server."""
    import math

    import rclpy.parameter
    from arena_rclpy_mixins.shared import Namespace
    from arena_rclpy_mixins.spin import create_executor
    from arena_robots.Robot import RobotIdentifier
    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.shared import Pose, Robot

    executor = create_executor()

    class EpisodeHost(ManagerHost, EpisodeNode):
        pass

    node = EpisodeHost(parameter_overrides=[rclpy.parameter.Parameter("task.episode.goto_pose.tolerance.angle", value=math.pi)])
    executor.add_node(node)
    spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
    planner = None
    try:
        realizer = Realizer(Realizer._Configuration(x=offset[0], y=offset[1], prefix="env_0"))
        simulator = SemanticsSimulator(node=node, namespace=node._namespace, realizer=realizer)
        environment = await environment_on_dummy(node, simulator, realizer)
        node.host(world_manager=world_manager)
        robot = Robot(name=model, pose=Pose(), model=RobotIdentifier.parse(model), adapters={"mobile": adapter}, extra={})
        manager = RobotManager(node=node, namespace=Namespace(node.get_namespace())(node.get_name()), environment_manager=environment, robot=robot)
        await manager.set_up_robot()
        planner = Planner(node, str(manager.namespace))
        yield RobotInWorld(node, manager, environment, simulator, planner, realizer, world_manager)
    finally:
        node._heartbeat_stop.set()
        if planner is not None:
            planner.release()
        await stop_executor(executor, spin)


class LocalCostmap:
    """The local costmap services of a navigation stack, counting its clears."""

    def __init__(self, node: EnvHost, namespace: str) -> None:
        import lifecycle_msgs.msg
        import lifecycle_msgs.srv
        from nav2_msgs.srv import ClearEntireCostmap

        self.clears = 0
        self._active = lifecycle_msgs.msg.State.PRIMARY_STATE_ACTIVE
        node.create_service(lifecycle_msgs.srv.GetState, f"{namespace}/local_costmap/local_costmap/get_state", self._get_state)
        node.create_service(ClearEntireCostmap, f"{namespace}/local_costmap/clear_entirely_local_costmap", self._clear)

    def _get_state(self, request: typing.Any, response: typing.Any) -> typing.Any:
        response.current_state.id = self._active
        return response

    def _clear(self, request: typing.Any, response: typing.Any) -> typing.Any:
        self.clears += 1
        return response
