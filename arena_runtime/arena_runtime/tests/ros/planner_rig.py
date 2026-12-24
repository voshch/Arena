"""A real robot on the dummy simulator whose mobile adapter is a DRL or VLA adapter on a stub planner, with a stand-in planner edge node and goto server."""

from __future__ import annotations

import contextlib
import typing
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest
import rclpy.action
import rclpy.task
import tf2_ros
import yaml
from arena_robots.task_kinds import TaskKind, endpoint
from arena_robots_msgs.action import GotoPose
from geometry_msgs.msg import TransformStamped
from rclpy.callback_groups import ReentrantCallbackGroup

from arena_runtime.env.adapters import ADAPTERS
from arena_runtime.env.adapters.mobile.drl import DrlAdapter
from arena_runtime.env.adapters.mobile.vla import VlaAdapter
from arena_runtime.testing.env_host import episode_on_dummy, spawn_robot

if typing.TYPE_CHECKING:
    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.shared import Pose

PACKAGE = "stub_planner"
DRL_KIND = "stub_drl"
VLA_KIND = "stub_vla"


class EdgeDouble(rclpy.node.Node):
    """The planner edge node of the adapter: logs the resets and cancels it is sent."""

    signal = ""
    lost_inputs: frozenset[str] = frozenset()

    def __init__(self, events: list[tuple[str, object]]) -> None:
        super().__init__("planner_edge_double")
        self.events = events

    async def request_reset(self, episode_id: str, initial_state: dict | None, at: object = None, seed: int | None = None) -> None:
        self.events.append(("reset", initial_state))

    async def request_cancel(self) -> None:
        self.events.append(("cancel", None))

    async def on_beat(self, t: object) -> bool:
        return True

    def hold_ticks(self) -> None:
        self.events.append(("hold_ticks", None))

    async def restart_ticks(self, t: object) -> None:
        self.events.append(("restart_ticks", t))

    async def teardown(self) -> None:
        return None


class _StubPlanner:
    """The planner registry and the planner subprocess of a DRL adapter, answered by a manifest directory and an edge node double."""

    planner_dir: typing.ClassVar[Path]
    edge: typing.ClassVar[EdgeDouble | None] = None
    instances: typing.ClassVar[list[DrlAdapter]] = []

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        type(self).instances.append(self)

    def _registry_planner(self, planner: str) -> tuple[str, Path]:
        return PACKAGE, type(self).planner_dir

    async def wait_until_ready(self, robot: RobotManager, node_paths: set[str]) -> None:
        self._edge_node = type(self).edge


class StubDrl(_StubPlanner, DrlAdapter):
    kind = DRL_KIND
    instances: typing.ClassVar[list[DrlAdapter]] = []


class StubVla(_StubPlanner, VlaAdapter):
    kind = VLA_KIND
    instances: typing.ClassVar[list[DrlAdapter]] = []


if DRL_KIND not in ADAPTERS["mobile"]:
    ADAPTERS["mobile"].register(DRL_KIND)(lambda: StubDrl)
    ADAPTERS["mobile"].register(VLA_KIND)(lambda: StubVla)


def write_planner(directory: Path, manifest: Mapping[str, object]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "planner.yaml").write_text(yaml.safe_dump(dict(manifest)))
    (directory / "planner.py").write_text("")
    return directory


class GotoServer:
    """A GotoPose action server whose goals run until they are cancelled, logging the goals it accepts."""

    def __init__(self, probe: typing.Any, manager: RobotManager, events: list[tuple[str, object]]) -> None:
        self._events = events
        self._ends: dict[bytes, rclpy.task.Future] = {}
        self._server = rclpy.action.ActionServer(probe, GotoPose, endpoint(str(manager.namespace), TaskKind.GOTO_POSE), self._execute, goal_callback=self._accept, cancel_callback=self._cancel, callback_group=ReentrantCallbackGroup())

    def _accept(self, goal: GotoPose.Goal) -> rclpy.action.GoalResponse:
        self._events.append(("goal", (goal.target.pose.position.x, goal.target.pose.position.y)))
        return rclpy.action.GoalResponse.ACCEPT

    def _cancel(self, handle: typing.Any) -> rclpy.action.CancelResponse:
        self._ends[bytes(handle.goal_id.uuid)].set_result(None)
        return rclpy.action.CancelResponse.ACCEPT

    async def _execute(self, handle: typing.Any) -> GotoPose.Result:
        end = rclpy.task.Future()
        self._ends[bytes(handle.goal_id.uuid)] = end
        await end
        handle.canceled()
        return GotoPose.Result(status=GotoPose.Result.STATUS_CANCELED)


class PlannerRig(typing.NamedTuple):
    env: EpisodeNode
    probe: typing.Any
    manager: RobotManager
    adapter: DrlAdapter
    events: list[tuple[str, object]]


@contextlib.asynccontextmanager
async def planner_robot(directory: Path, manifest: Mapping[str, object], *, kind: str = DRL_KIND, edge: bool = True, world: str = "map_empty", params: Mapping[str, object] | None = None, model: str = "jackal") -> AsyncIterator[PlannerRig]:
    """A `model` robot on the dummy simulator whose mobile adapter is the stub planner adapter `kind`, its planner edge a double unless `edge` is false."""
    events: list[tuple[str, object]] = []
    adapter_class = StubDrl if kind == DRL_KIND else StubVla
    adapter_class.planner_dir = write_planner(directory, manifest)
    adapter_class.edge = EdgeDouble(events) if edge else None
    overrides = {"world": world, "robot.mobile_adapter": kind, "robot.mobile.planner": "stub", **(params or {})}
    async with episode_on_dummy(overrides, on_taken=pytest.skip) as (env, rig):
        manager = await spawn_robot(env, rig, model, "jackal")
        GotoServer(rig.probe, manager, events)
        adapter = adapter_class.instances.pop()
        await adapter.wait_until_ready(manager, set())
        yield PlannerRig(env, rig.probe, manager, adapter, events)


def place(probe: typing.Any, manager: RobotManager, pose: Pose) -> None:
    """Publish the base frame of `manager` at the map-frame `pose`, as the simulator's body would."""
    transform = TransformStamped()
    transform.header.stamp = manager.node.sim_time.to_msg()
    transform.header.frame_id = "map"
    transform.child_frame_id = manager.base_frame
    transform.transform.translation.x, transform.transform.translation.y = pose.position.x, pose.position.y
    transform.transform.rotation.z, transform.transform.rotation.w = pose.orientation.z, pose.orientation.w
    tf2_ros.StaticTransformBroadcaster(probe).sendTransform(transform)
