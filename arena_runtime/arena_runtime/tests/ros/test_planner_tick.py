"""The planner bridge's tick against the loop periods a real ArenaRuntimeNode exposes."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import math
import os
import signal
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_planners")

from clocks import Clock
from conftest import DT, Rig

RATE_HZ = 9.0


async def _snapped(rig: Rig) -> None:
    import rclpy.parameter
    from arena_planners.bridge.edge_node import PlannerEdgeNode

    edge = PlannerEdgeNode("planner_edge", {}, [], "cmd_vel", parameter_overrides=[rclpy.parameter.Parameter("planner_rate_hz", value=RATE_HZ)])
    rig.add_node(edge)
    interval, follow = await edge._snap_intervals()
    assert interval == pytest.approx(6 * DT)
    assert follow == pytest.approx(2 * DT)


def test_planner_tick_snaps_to_the_runtime_step(arena_rig):
    arena_rig(_snapped)


async def _late_step(rig: Rig) -> None:
    import rclpy.parameter
    from arena_planners.bridge.edge_node import PlannerEdgeNode

    step = rig.arena._params.LOOP_PHYSICS.value
    rig.arena._params.LOOP_PHYSICS.value = math.nan
    edge = PlannerEdgeNode("planner_edge", {}, [], "cmd_vel", parameter_overrides=[rclpy.parameter.Parameter("planner_rate_hz", value=RATE_HZ)])
    rig.add_node(edge)
    snapping = asyncio.ensure_future(edge._snap_intervals())
    await asyncio.sleep(2.0)
    assert not snapping.done()
    rig.arena._params.LOOP_PHYSICS.value = step
    interval, _ = await snapping
    assert interval == pytest.approx(6 * DT)


def test_planner_tick_waits_for_the_runtime_step(arena_rig):
    arena_rig(_late_step)


async def _standing_twist(rig: Rig) -> None:
    import geometry_msgs.msg
    import rclpy.parameter
    from arena_planners.bridge.edge_node import PlannerEdgeNode

    edge = PlannerEdgeNode("planner_edge", {}, [], "cmd_vel", parameter_overrides=[rclpy.parameter.Parameter("planner_rate_hz", value=1.0)])
    edge._cmd_vel_pub = edge.create_publisher(geometry_msgs.msg.Twist, "cmd_vel", 10)
    speeds: list[float] = []
    edge.create_subscription(geometry_msgs.msg.Twist, "cmd_vel", lambda msg: speeds.append(msg.linear.x), 10)
    rig.add_node(edge)
    await rig.until(lambda: edge._cmd_vel_pub.get_subscription_count() == 1 and edge.sim_time.to_seconds() > 0.0, 10.0, "the command topic and the clock")

    edge._publish_twist(0.5, 0.0)
    edge._repeat_standing()
    await rig.until(lambda: speeds == [0.5, 0.5], 5.0, "the repeated twist")

    due = edge.sim_time.to_seconds() + 1.0
    await rig.until(lambda: edge.sim_time.to_seconds() >= due, 30.0, "the next tick")
    edge._repeat_standing()
    edge._publish_twist(0.4, 0.0)
    edge._stop_execution()
    edge._repeat_standing()
    await rig.until(lambda: len(speeds) >= 4, 5.0, "the stop")
    await asyncio.sleep(0.3)
    assert speeds == [0.5, 0.5, 0.4, 0.0]


def test_a_twist_is_repeated_until_the_next_tick_is_due_or_the_robot_is_stopped(arena_rig):
    arena_rig(_standing_twist)


PLANNER = """from arena_planners.sdk import main_loop

main_loop(lambda features: [0.3, 0.0], manifest={"action_type": "differential_drive", "observations": {}})
"""


GOAL_READER = {"action_type": "differential_drive", "observations": {"datasources": {"goal_pose": {"type": "geometry_msgs/PoseStamped", "params": {"topic": "goal_pose"}}}}}


async def _standstill_without_goal(rig: Rig) -> None:
    import geometry_msgs.msg
    import rclpy.parameter
    from arena_planners.bridge.edge_node import PlannerEdgeNode

    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "planner.py"
        script.write_text(PLANNER.replace('{"action_type": "differential_drive", "observations": {}}', repr(GOAL_READER)))
        edge = PlannerEdgeNode("planner_edge", GOAL_READER, [sys.executable, str(script)], "cmd_vel", parameter_overrides=[rclpy.parameter.Parameter("planner_rate_hz", value=RATE_HZ)])
        rig.add_node(edge)
        sent: list[float] = []
        edge.create_subscription(geometry_msgs.msg.Twist, "cmd_vel", lambda msg: sent.append(msg.linear.x), 10)
        goals = edge.create_publisher(geometry_msgs.msg.PoseStamped, "goal_pose", 10)
        await edge.setup()
        loop = asyncio.ensure_future(edge.run_loop())
        try:
            await edge.request_reset(episode_id="first")
            await rig.until(lambda: len(sent) >= 5, 60.0, "five commands without a goal")
            assert set(sent) == {0.0}
            goal = geometry_msgs.msg.PoseStamped()
            goal.header.frame_id = "map"
            goal.header.stamp = edge.sim_time.to_msg()
            goals.publish(goal)
            await rig.until(lambda: 0.3 in sent, 30.0, "a command with a goal")
        finally:
            loop.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loop
            await edge.teardown()


def test_a_planner_that_reads_a_goal_stands_until_it_has_one(arena_rig):
    arena_rig(_standstill_without_goal)


async def _held_ticks(rig: Rig) -> None:
    import geometry_msgs.msg
    import rclpy.parameter
    from arena_planners.bridge.edge_node import PlannerEdgeNode

    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "planner.py"
        script.write_text(PLANNER)
        edge = PlannerEdgeNode("planner_edge", {"action_type": "differential_drive", "observations": {}}, [sys.executable, str(script)], "cmd_vel", parameter_overrides=[rclpy.parameter.Parameter("planner_rate_hz", value=RATE_HZ)])
        rig.add_node(edge)
        sent: list[float] = []
        edge.create_subscription(geometry_msgs.msg.Twist, "cmd_vel", lambda msg: sent.append(msg.linear.x), 10)
        await edge.setup()
        loop = asyncio.ensure_future(edge.run_loop())
        try:
            await edge.request_reset(episode_id="first")
            await rig.until(lambda: 0.3 in sent, 30.0, "the first command")

            edge.hold_ticks()
            await edge.request_reset(episode_id="second")
            await asyncio.sleep(0.2)
            sent.clear()
            held = edge.sim_time.to_seconds()
            await rig.until(lambda: edge.sim_time.to_seconds() >= held + 10 * edge._interval, 30.0, "ten held ticks")
            assert 0.3 not in sent

            await edge.restart_ticks(edge.sim_time)
            await rig.until(lambda: 0.3 in sent, 30.0, "a command after the start")
        finally:
            loop.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loop
            await edge.teardown()


def test_a_held_planner_lets_its_ticks_pass_without_a_command_until_the_start(arena_rig):
    arena_rig(_held_ticks)


async def _frozen_reset(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from arena_planners.bridge import edge_node
    from arena_planners.bridge.activity import is_running, process_tree
    from arena_planners.bridge.edge_node import PlannerEdgeNode

    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "planner.py"
        script.write_text(PLANNER)
        edge = PlannerEdgeNode("planner_edge", {"action_type": "differential_drive", "observations": {}}, ["bash", "-c", '"$0" "$1"; true', sys.executable, str(script)], "cmd_vel")
        rig.add_node(edge)
        await edge.setup()
        await edge.request_reset(episode_id="first")
        assert edge._proc is not None
        launcher, planner = process_tree(edge._proc.pid)
        os.kill(planner.pid, signal.SIGSTOP)
        clock = Clock()
        monkeypatch.setattr(edge_node, "time", clock)
        reset = asyncio.ensure_future(edge.request_reset(episode_id="second"))
        await clock.run_until(reset.done, 1.0, patience=120.0)
        with pytest.raises(RuntimeError, match=f"frozen: no reset reply, .* {planner.pid} "):
            await reset
        await edge.teardown()
        assert not is_running(launcher) and not is_running(planner)


def test_a_reset_fails_on_a_frozen_planner_and_teardown_ends_it(arena_rig, monkeypatch: pytest.MonkeyPatch):
    arena_rig(functools.partial(_frozen_reset, monkeypatch=monkeypatch))
