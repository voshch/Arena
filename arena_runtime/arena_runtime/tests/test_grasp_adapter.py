from __future__ import annotations

import asyncio
import random
import typing

import pytest
from action_msgs.msg import GoalStatus
from arena_robots.task_kinds import TaskKind
from arena_simulation_setup.shared.task import TaskRequest
from clocks import Clock, skew_wall_time
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from robot_rig import GripperServer, on_robot, until

from arena_runtime.env.adapters import ADAPTERS, ResetContext
from arena_runtime.env.request import GoToPhase, GraspPhase, kind_of
from arena_runtime.testing.env_host import FakeTaskLayer

_LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Hands:
    """The simulator's attach and detach of one gripper, holding what is within reach."""

    def __init__(self, server: GripperServer | None, hand: str) -> None:
        self.reachable: set[str] = {"cup_1"}
        self.held: dict[str, str] = {}
        self.goals_when_detached: list[int] = []
        self._server = server
        self._hand = hand

    async def attach(self, robot: object, joint: str, obj: str, hand: str) -> bool:
        if obj not in self.reachable or hand != self._hand:
            return False
        self.held[joint] = obj
        return True

    async def detach(self, robot: object, joint: str) -> None:
        self.goals_when_detached.append(0 if self._server is None else len(self._server.goals))
        self.held.pop(joint, None)


class Grasping(typing.NamedTuple):
    adapter: typing.Any
    manager: typing.Any
    probe: typing.Any
    server: typing.Any
    hands: Hands
    joint: str


def _on_grasp(layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch, body: typing.Callable[[Grasping], typing.Awaitable[None]], kind: str = "direct", native: str = "none", serve: bool = True) -> None:
    async def main() -> None:
        async with on_robot(layer, adapters={"gripper": native}) as rig:
            manager = rig.manager
            spec = manager.caps.gripper["gripper"]
            server = GripperServer(rig.probe, str(manager.namespace(spec.controller, "gripper_cmd"))) if serve else None
            hands = Hands(server, manager.robot.frame.tf(manager.caps.arm["arm"].tip_link))
            monkeypatch.setattr(rig.simulator, "grasp_attach", hands.attach)
            monkeypatch.setattr(rig.simulator, "grasp_detach", hands.detach)
            adapter = ADAPTERS["gripper"].get(kind)(robot_manager=manager)
            await body(Grasping(adapter, manager, rig.probe, server, hands, spec.joint))

    asyncio.run(main())


async def _settle() -> None:
    await asyncio.sleep(0.5)


def test_grasp_kind_routes_to_the_direct_gripper_adapter(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        assert grasp.adapter.accepts == frozenset({TaskKind.GRASP})
        assert kind_of(GraspPhase(action="close")) is TaskKind.GRASP
        assert grasp.adapter.client_for(TaskKind.GRASP).task_kind is TaskKind.GRASP

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_none_adapter_refuses_grasp_phases(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        assert TaskKind.GRASP not in grasp.adapter.accepts
        with pytest.raises(RuntimeError, match="accepts no task phases"):
            await grasp.adapter.dispatch_phase(GraspPhase(action="close"), grasp.manager)
        await _settle()
        assert grasp.server.goals == []

    _on_grasp(fake_task_layer, monkeypatch, body, kind="none")


@pytest.mark.parametrize(("action", "position"), [("close", 0.0), ("open", 0.044)])
def test_grasp_sends_the_specs_position_to_the_controller(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch, action: str, position: float):
    async def body(grasp: Grasping) -> None:
        import control_msgs.msg

        applied: list = []
        grasp.probe.create_subscription(control_msgs.msg.GripperCommand, f"{grasp.manager.namespace}/gripper/gripper/applied", applied.append, _LATCHED)
        await grasp.adapter.dispatch_phase(GraspPhase(action=action), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1 and len(applied) == 1, "the goal and the applied command")
        goal = grasp.server.goals[0]
        assert (list(goal.command.name), list(goal.command.position), list(goal.command.effort)) == ([grasp.manager.caps.gripper["gripper"].joint], [position], [16.0])
        assert (applied[0].position, applied[0].max_effort) == (position, 16.0)
        assert grasp.adapter.client_for(TaskKind.GRASP).is_done() is False

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_grasp_phase_is_done_when_the_action_returns(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close", object="cup_1"), grasp.manager)
        client = grasp.adapter.client_for(TaskKind.GRASP)
        assert (client.is_done(), client.status) == (False, None)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        await until(lambda: client.is_done() is True, "the result")
        assert (client.status, client.reason) == (0, None)

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_a_close_that_stalls_on_an_object_counts_as_done(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close", object="cup_1"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_ABORTED, stalled=True)
        client = grasp.adapter.client_for(TaskKind.GRASP)
        await until(lambda: client.is_done() is True, "the result")
        assert client.status == 0

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_an_aborted_action_without_a_stall_fails_the_phase(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_ABORTED)
        client = grasp.adapter.client_for(TaskKind.GRASP)
        await until(lambda: client.is_done() is True, "the result")
        assert client.status == 2
        assert "status" in (client.reason or "")

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_a_new_grasp_resets_the_client_and_ignores_the_previous_result(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close"), grasp.manager)
        await grasp.adapter.dispatch_phase(GraspPhase(action="open"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 2, "both goals")
        grasp.server.finish(0, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        await _settle()
        client = grasp.adapter.client_for(TaskKind.GRASP)
        assert (client.is_done(), client.status) == (False, None)
        grasp.server.finish(1, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        await until(lambda: client.is_done() is True, "the second result")
        assert client.status == 0

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_cancel_goals_cancels_the_running_grasp(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.adapter.cancel_goals()
        await until(lambda: grasp.server.cancelled == [0], "the cancel request")

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_grasp_names_an_unknown_instance(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        with pytest.raises(ValueError, match="left"):
            await grasp.adapter.dispatch_phase(GraspPhase(action="close", instance="left"), grasp.manager)
        await _settle()
        assert grasp.server.goals == []

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_direct_adapter_accepts_only_grasp_phases(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        with pytest.raises(RuntimeError, match="only grasp phases"):
            await grasp.adapter.dispatch_phase(GoToPhase(), grasp.manager)

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_readiness_does_not_wait_on_the_controller_server(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await asyncio.wait_for(grasp.adapter.wait_until_ready(grasp.manager, set()), timeout=1.0)

    _on_grasp(fake_task_layer, monkeypatch, body, serve=False)


def test_grasp_names_the_controller_server_that_is_down(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    from arena_runtime.env.episode_node import EpisodeNode

    clock = Clock()
    skew_wall_time(monkeypatch, EpisodeNode, clock)

    async def body(grasp: Grasping) -> None:
        endpoint = str(grasp.manager.namespace(grasp.manager.caps.gripper["gripper"].controller, "gripper_cmd"))
        dispatch = asyncio.ensure_future(grasp.adapter.dispatch_phase(GraspPhase(action="close"), grasp.manager))
        await clock.run_until(dispatch.done, 1.0)
        with pytest.raises(RuntimeError, match=endpoint):
            await dispatch

    _on_grasp(fake_task_layer, monkeypatch, body, serve=False)


def test_a_close_on_an_object_attaches_it_once_the_goal_succeeds(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close", object="cup_1"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        await _settle()
        assert grasp.hands.held == {}
        grasp.server.finish(0, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        await until(lambda: grasp.hands.held == {grasp.joint: "cup_1"}, "the object held")

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_a_close_that_stalls_on_an_object_attaches_it(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close", object="cup_1"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_ABORTED, stalled=True)
        await until(lambda: grasp.hands.held == {grasp.joint: "cup_1"}, "the object held")

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_an_aborted_close_attaches_nothing(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close", object="cup_1"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_ABORTED)
        client = grasp.adapter.client_for(TaskKind.GRASP)
        await until(lambda: client.is_done() is True, "the result")
        await _settle()
        assert grasp.hands.held == {}

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_a_close_on_an_object_out_of_reach_holds_nothing(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        grasp.hands.reachable.clear()
        manager = grasp.manager
        await manager.submit_task(TaskRequest.parse([{"grasp": "close", "object": "cup_1"}]))
        await manager.reset(ResetContext(rng=random.Random(0)))
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        [phase] = manager.runner.phases
        await until(lambda: phase.outcome != "pending", "the phase outcome")
        assert grasp.hands.held == {}
        assert (phase.outcome, phase.reason) == ("failed", f"gripper joint {grasp.joint!r} holds no 'cup_1' after closing")

    _on_grasp(fake_task_layer, monkeypatch, body, native="direct")


def test_a_close_without_an_object_attaches_nothing(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 1, "the goal")
        grasp.server.finish(0, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        client = grasp.adapter.client_for(TaskKind.GRASP)
        await until(lambda: client.is_done() is True, "the result")
        await _settle()
        assert grasp.hands.held == {}

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_an_open_releases_the_held_object_before_the_goal_goes_out(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        grasp.hands.held[grasp.joint] = "cup_1"
        await grasp.adapter.dispatch_phase(GraspPhase(action="open"), grasp.manager)
        assert grasp.hands.held == {}
        assert grasp.hands.goals_when_detached == [0]
        await until(lambda: len(grasp.server.goals) == 1, "the goal")

    _on_grasp(fake_task_layer, monkeypatch, body)


def test_a_new_grasp_drops_the_attach_waiting_on_the_previous_close(fake_task_layer: FakeTaskLayer, monkeypatch: pytest.MonkeyPatch):
    async def body(grasp: Grasping) -> None:
        await grasp.adapter.dispatch_phase(GraspPhase(action="close", object="cup_1"), grasp.manager)
        await grasp.adapter.dispatch_phase(GraspPhase(action="open"), grasp.manager)
        await until(lambda: len(grasp.server.goals) == 2, "both goals")
        grasp.server.finish(0, GoalStatus.STATUS_SUCCEEDED, reached_goal=True)
        await _settle()
        assert grasp.hands.held == {}

    _on_grasp(fake_task_layer, monkeypatch, body)
