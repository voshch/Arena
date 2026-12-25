from __future__ import annotations

import asyncio
import typing

import control_msgs.action
import control_msgs.msg
import pytest
import std_msgs.msg
from arena_robots.Robot import RobotIdentifier
from arena_robots.task_kinds import TaskKind
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from robot_rig import GripperServer, RobotRig, on_robot, until

from arena_runtime.env.adapters import ADAPTERS
from arena_runtime.testing.env_host import FakeTaskLayer

_LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Adapting(typing.NamedTuple):
    adapter: typing.Any
    rig: RobotRig
    namespace: str


def _on_adapter(layer: FakeTaskLayer, cap: str, kind: str, body: typing.Callable[[Adapting], typing.Awaitable[None]]) -> None:
    async def main() -> None:
        async with on_robot(layer) as rig:
            await body(Adapting(ADAPTERS[cap].get(kind)(robot_manager=rig.manager), rig, str(rig.manager.namespace)))

    asyncio.run(main())


def _bound(adapting: Adapting, cap: str) -> set[str]:
    node = adapting.rig.env
    probe = adapting.rig.probe
    names = {name for name, _ in probe.get_publisher_names_and_types_by_node(node.get_name(), node.get_namespace())}
    names |= {name for name, _ in probe.get_subscriber_names_and_types_by_node(node.get_name(), node.get_namespace())}
    import rclpy.action

    names |= {name for name, _ in rclpy.action.get_action_client_names_and_types_by_node(probe, node.get_name(), node.get_namespace())}
    return {name for name in names if name.startswith(adapting.namespace) and (f"/{cap}/" in name or f"/{cap}_controller/" in name or name.endswith(("torso_controller/commands",)))}


@pytest.mark.parametrize("cap", ["lift", "gripper"])
def test_cap_registers_direct_none_and_scripted(cap: str):
    assert sorted(ADAPTERS[cap].keys()) == ["direct", "none", "scripted"]


@pytest.mark.parametrize(("cap", "kind"), [(cap, kind) for cap in ("lift", "gripper") for kind in ("direct", "none")])
def test_adapter_is_selectable_for_a_robot_advertising_the_cap(cap: str, kind: str):
    cls = ADAPTERS[cap].get(kind)
    available = RobotIdentifier("tiago").resolve_sync().effective_caps({}).available
    assert cls.kind == kind
    assert cls._meta().cap == cap
    assert cls._meta().accepts == (frozenset({TaskKind.GRASP}) if (cap, kind) == ("gripper", "direct") else frozenset())
    assert cls._meta().bringup._bringup_meta.requires <= available


@pytest.mark.parametrize("cap", ["lift", "gripper"])
def test_none_binds_nothing(fake_task_layer: FakeTaskLayer, cap: str):
    async def body(adapting: Adapting) -> None:
        await asyncio.sleep(1.0)
        assert _bound(adapting, cap) == set()
        assert adapting.adapter.accepts == frozenset()

    _on_adapter(fake_task_layer, cap, "none", body)


def test_direct_lift_forwards_a_clamped_height_to_the_controller(fake_task_layer: FakeTaskLayer):
    async def body(adapting: Adapting) -> None:
        commands: list = []
        applied: list = []
        probe = adapting.rig.probe
        probe.create_subscription(std_msgs.msg.Float64MultiArray, f"{adapting.namespace}/torso_controller/commands", commands.append, 10)
        probe.create_subscription(std_msgs.msg.Float64, f"{adapting.namespace}/lift/torso/applied", applied.append, _LATCHED)
        publisher = probe.create_publisher(std_msgs.msg.Float64, f"{adapting.namespace}/lift/torso/command", 10)
        await until(lambda: publisher.get_subscription_count() == 1, "the adapter subscription")
        publisher.publish(std_msgs.msg.Float64(data=2.0))
        await until(lambda: commands and applied, "the command and the applied height")
        assert list(commands[0].data) == [0.35]
        assert applied[0].data == 0.35

    _on_adapter(fake_task_layer, "lift", "direct", body)


def test_direct_lift_passes_a_height_inside_the_limits(fake_task_layer: FakeTaskLayer):
    async def body(adapting: Adapting) -> None:
        commands: list = []
        probe = adapting.rig.probe
        probe.create_subscription(std_msgs.msg.Float64MultiArray, f"{adapting.namespace}/torso_controller/commands", commands.append, 10)
        publisher = probe.create_publisher(std_msgs.msg.Float64, f"{adapting.namespace}/lift/torso/command", 10)
        await until(lambda: publisher.get_subscription_count() == 1, "the adapter subscription")
        publisher.publish(std_msgs.msg.Float64(data=0.1))
        await until(lambda: bool(commands), "the command")
        assert list(commands[0].data) == [0.1]

    _on_adapter(fake_task_layer, "lift", "direct", body)


def _gripper(adapting: Adapting) -> tuple[GripperServer, typing.Any, list]:
    probe = adapting.rig.probe
    spec = adapting.rig.manager.caps.gripper["gripper"]
    server = GripperServer(probe, f"{adapting.namespace}/{spec.controller}/gripper_cmd")
    applied: list = []
    probe.create_subscription(control_msgs.msg.GripperCommand, f"{adapting.namespace}/gripper/gripper/applied", applied.append, _LATCHED)
    publisher = probe.create_publisher(control_msgs.msg.GripperCommand, f"{adapting.namespace}/gripper/gripper/command", 10)
    return server, publisher, applied


def test_direct_gripper_sends_a_clamped_goal_to_the_controller_action(fake_task_layer: FakeTaskLayer):
    async def body(adapting: Adapting) -> None:
        server, publisher, applied = _gripper(adapting)
        await until(lambda: publisher.get_subscription_count() == 1, "the adapter subscription")
        publisher.publish(control_msgs.msg.GripperCommand(position=0.5, max_effort=100.0))
        await until(lambda: len(server.goals) == 1 and applied, "the goal and the applied command")
        goal = server.goals[0]
        assert isinstance(goal, control_msgs.action.ParallelGripperCommand.Goal)
        assert (list(goal.command.name), list(goal.command.position), list(goal.command.effort)) == ([adapting.rig.manager.caps.gripper["gripper"].joint], [0.044], [16.0])
        assert (applied[0].position, applied[0].max_effort) == (0.044, 16.0)

    _on_adapter(fake_task_layer, "gripper", "direct", body)


def test_direct_gripper_survives_a_rejected_command(fake_task_layer: FakeTaskLayer):
    async def body(adapting: Adapting) -> None:
        server, publisher, _ = _gripper(adapting)
        await until(lambda: publisher.get_subscription_count() == 1, "the adapter subscription")
        publisher.publish(control_msgs.msg.GripperCommand(position=float("nan"), max_effort=1.0))
        await asyncio.sleep(1.0)
        assert server.goals == []
        publisher.publish(control_msgs.msg.GripperCommand(position=0.0, max_effort=1.0))
        await until(lambda: len(server.goals) == 1, "the goal of the next command")

    _on_adapter(fake_task_layer, "gripper", "direct", body)


@pytest.mark.parametrize(("cap", "mount"), [("lift", "torso"), ("gripper", "gripper")])
def test_scripted_adapter_records_the_status_of_its_sole_instance(fake_task_layer: FakeTaskLayer, cap: str, mount: str):
    async def body(adapting: Adapting) -> None:
        adapter = adapting.adapter
        assert list(getattr(adapter.bringup.caps, cap)) == [mount]
        rows = adapter.recorded_topics()
        assert [(row.key, row.topic) for row in rows] == [(f"script_status_{cap}", f"{{ns}}/script/{cap}/status")]
        assert all((row.msg_type, row.robot_scoped, row.throttled, row.qos_transient_local, row.reliable, row.recorded) == ("std_msgs/msg/String", True, False, True, True, True) for row in rows)

    _on_adapter(fake_task_layer, cap, "scripted", body)


@pytest.mark.parametrize("cap", ["lift", "gripper"])
def test_direct_adapter_records_nothing(fake_task_layer: FakeTaskLayer, cap: str):
    async def body(adapting: Adapting) -> None:
        assert adapting.adapter.recorded_topics() == ()

    _on_adapter(fake_task_layer, cap, "direct", body)
