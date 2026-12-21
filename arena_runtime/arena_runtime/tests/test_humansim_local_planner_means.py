"""The `humansim.local_planner.<key>` means on their way to scenario pedestrians."""

from __future__ import annotations

import pytest

pytest.importorskip("rclpy")

from humansim_bridge_rig import BridgeRig

from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
from arena_runtime.shared import DynamicObstacle


def _walker(name: str) -> DynamicObstacle:
    walker = DynamicObstacle.parse({"name": name, "model": "arenian", "pose": [0.0, 0.0, 0.0], "agent": "adult"})
    walker.sim_path = f"env_0/{name}"
    return walker


def _spawned(rig: BridgeRig, name: str) -> tuple[float, float, float, float]:
    rig.node.conf.General.RNG.reseed(7)
    assert rig.run(rig.bridge._spawn_dynamic_obstacles_impl([_walker(name)]))
    agent = rig.engine[ArenaHumanSimulator.SERVICE_SPAWN_AGENTS][-1].agents[0]
    return agent.desired_velocity, agent.relaxation_time, agent.repulsion_strength, agent.repulsion_range


def test_configured_planner_mean_shifts_a_scenario_pedestrian_and_keeps_its_draw() -> None:
    with BridgeRig() as rig:
        unset = _spawned(rig, "walker")
    with BridgeRig() as rig, rig.engine_params(local_planner__repulsion_strength=4.0, local_planner__relaxation_time=0.0):
        rig.run(rig.bridge.configure([]))
        configured = _spawned(rig, "walker")
    speed, relaxation, strength, reach = unset
    assert configured == pytest.approx((speed, relaxation, strength + 4.0 - 2.1, reach))
