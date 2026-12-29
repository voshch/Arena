"""Engine agent ids of spawned pedestrians by name or sim path."""

from __future__ import annotations

import typing

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_humansim_msgs")

from humansim_bridge_rig import BridgeRig
from arena_runtime.shared import DynamicObstacle, Pose, Position
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator


@pytest.fixture
def adapter() -> typing.Iterator[ArenaHumanSimulator]:
    with BridgeRig() as rig:
        pedestrians = []
        for name in ("edge_0", "flow_9"):
            pedestrian = DynamicObstacle(name=name, model="arenian", pose=Pose(Position(1.0, 1.0)), waypoints=[])
            pedestrian.sim_path = f"env_0/{name}"
            pedestrians.append(pedestrian)
        rig.run(rig.bridge.spawn_dynamic_obstacles(pedestrians))
        yield rig.bridge


def test_agent_id_resolves_a_spawned_name_through_its_sim_path(adapter: ArenaHumanSimulator) -> None:
    assert adapter._agent_id("edge_0") == 1


def test_agent_id_resolves_a_sim_path_directly(adapter: ArenaHumanSimulator) -> None:
    assert adapter._agent_id("env_0/edge_0") == 1
    assert adapter._agent_id("env_0/flow_9") == 2


def test_agent_id_of_an_unknown_agent_is_none(adapter: ArenaHumanSimulator) -> None:
    assert adapter._agent_id("edge_1") is None


def test_agent_id_reads_a_given_id_table_instead_of_the_spawned_agents(adapter: ArenaHumanSimulator) -> None:
    ids = adapter._agent_ids()
    assert ids == {"env_0/edge_0": 1, "env_0/flow_9": 2}
    assert adapter._agent_id("edge_0", ids) == 1
    assert adapter._agent_id("env_0/flow_9", ids) == 2
    assert adapter._agent_id("edge_0", {"env_0/edge_0": 7}) == 7
    assert adapter._agent_id("edge_1", ids) is None


def test_agent_name_is_the_authored_name_of_the_engine_id(adapter: ArenaHumanSimulator) -> None:
    assert adapter.agent_name(1) == adapter.authored_name("env_0/edge_0")
    assert adapter.agent_name(99) is None
