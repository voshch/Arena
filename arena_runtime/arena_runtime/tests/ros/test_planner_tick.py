"""The planner bridge's tick against the loop periods a real ArenaRuntimeNode exposes."""

from __future__ import annotations

import asyncio
import math

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_planners")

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
