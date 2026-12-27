"""Agent type lookup shared by the scripted and the flow spawn paths of the arena_humansim bridge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from arena_humansim.core.agents import sample_agent_type

from arena_runtime.humans.arena_humansim.agent import ArenaHumanDynamicObstacle, agent_type_def, entry_velocity, flow_agent_template, known_agent_types, resolve_agent_type_path, scenario_agent_type_paths


def test_agent_type_def_resolves_builtin_names_and_yaml_paths(tmp_path: Path) -> None:
    chair = agent_type_def("wheelchair_manual")
    assert chair is not None and chair.assets == ("human::mobility::wheelchair",)
    adult = agent_type_def("adult")
    assert adult is not None and adult.assets == ()
    local = tmp_path / "scooter.yaml"
    local.write_text("name: scooter\nextends: adult\nassets: [human::mobility::scooter]\n")
    scooter = agent_type_def(str(local))
    assert scooter is not None and scooter.assets == ("human::mobility::scooter",)
    assert scooter.perception == adult.perception
    assert agent_type_def("ghost") is None
    assert agent_type_def(str(tmp_path / "missing.yaml")) is None


def test_sample_params_overrides_speed_and_radius_of_the_resolved_type() -> None:
    obstacle = ArenaHumanDynamicObstacle(agent_type="wheelchair_manual", desired_velocity_min=0.9, desired_velocity_max=0.9, agent_radius=0.325)
    params = obstacle.sample_params(np.random.default_rng(3))
    assert params is not None
    assert (params.desired_velocity, params.agent_radius) == (0.9, 0.325)
    assert params.locomotion.active and params.interaction_class == "wheelchair"
    assert ArenaHumanDynamicObstacle(agent_type="ghost").sample_params(np.random.default_rng(3)) is None


def test_sample_params_keeps_the_type_sample_without_overrides() -> None:
    definition = agent_type_def("wheelchair_manual")
    assert definition is not None
    expected = sample_agent_type(definition, np.random.default_rng(3))
    params = ArenaHumanDynamicObstacle(agent_type="wheelchair_manual").sample_params(np.random.default_rng(3))
    assert params is not None
    assert (params.desired_velocity, params.agent_radius) == (expected.desired_velocity, expected.agent_radius)


def test_agent_block_without_speed_or_radius_leaves_both_unset() -> None:
    from arena_runtime.shared import DynamicObstacle

    for agent in ("adult", {"agent_type": "adult"}):
        human = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [0.0, 0.0, 0.0], "agent": agent})
        parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(human)
        assert parsed is not None
        assert (parsed.desired_velocity_min, parsed.desired_velocity_max, parsed.agent_radius) == (None, None, None)


def test_scenario_human_agent_block_and_waypoint_mode_drive_the_spawn(tmp_path: Path) -> None:
    from arena_humansim_msgs.msg import Waypoints as WaypointsMsg

    from arena_runtime.shared import DynamicObstacle

    human = DynamicObstacle.parse(
        {
            "name": "nurse_1",
            "model": "arenian",
            "pose": [1.0, 2.0, 0.0],
            "waypoints": [[3.0, 4.0]],
            "waypoint_mode": "once",
            "agent": {"agent_type": "./doctor.yaml", "desired_velocity": {"min": 0.6, "max": 0.9}, "radius": 0.3},
        }
    )
    human.included_from = tmp_path
    parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(human)
    assert parsed is not None
    assert parsed.agent_type == str((tmp_path / "doctor.yaml").resolve())
    assert (parsed.desired_velocity_min, parsed.desired_velocity_max, parsed.agent_radius) == (0.6, 0.9, 0.3)
    assert parsed.waypoint_mode == WaypointsMsg.MODE_ONCE
    assert [(waypoint.x, waypoint.y) for waypoint in parsed._waypoints] == [(3.0, 4.0)]


def test_scenario_human_without_agent_block_walks_as_an_adult() -> None:
    from arena_runtime.shared import DynamicObstacle

    human = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [0.0, 0.0, 0.0]})
    parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(human)
    assert parsed is not None
    assert parsed.agent_type == resolve_agent_type_path("adult", human.included_from)
    adult = agent_type_def("adult")
    assert adult is not None
    expected = sample_agent_type(adult, np.random.default_rng(3))
    params = parsed.sample_params(np.random.default_rng(3))
    assert params is not None
    assert (params.desired_velocity, params.agent_radius) == (expected.desired_velocity, expected.agent_radius)


def test_scenario_human_without_agent_block_keeps_the_velocity_it_states() -> None:
    from arena_runtime.shared import DynamicObstacle

    human = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [0.0, 0.0, 0.0], "velocity": 1.0})
    parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(human)
    assert parsed is not None
    assert parsed.agent_type == resolve_agent_type_path("adult", human.included_from)
    params = parsed.sample_params(np.random.default_rng(3))
    assert params is not None
    assert params.desired_velocity == 1.0


def test_flow_agent_template_leaves_speed_and_radius_to_the_type_unless_set() -> None:
    unset = flow_agent_template({"agent_type": "adult"}, None)
    assert (unset.desired_velocity_min, unset.desired_velocity_max, unset.agent_radius) == (0.0, 0.0, 0.0)
    pinned = flow_agent_template({"agent_type": "adult", "desired_velocity": {"min": 0.9, "max": 1.2}, "agent_radius": 0.3}, None)
    assert (pinned.desired_velocity_min, pinned.desired_velocity_max, pinned.agent_radius) == (0.9, 1.2, 0.3)
    scalar = flow_agent_template({"desired_velocity": 1.1}, None)
    assert (scalar.desired_velocity_min, scalar.desired_velocity_max, scalar.agent_type) == (1.1, 1.1, "adult")


def test_bare_type_name_resolves_to_the_yaml_beside_the_scenario_for_humans_and_flows(tmp_path: Path) -> None:
    from arena_runtime.shared import DynamicObstacle

    (tmp_path / "walker.yaml").write_text("extends: adult\nname: redteam_walker\nlocomotion:\n  recovery:\n    stall_after_s: 3.0\n    reverse_m: 0.3\n")
    (tmp_path / "scenario.yaml").write_text("format: arena-scenario/2\nname: ghost\nhumans: []\n")
    walker = str((tmp_path / "walker.yaml").resolve())

    human = DynamicObstacle.parse({"name": "adversary_1", "model": "arenian", "pose": [0.0, 0.0, 0.0], "agent": {"agent_type": "redteam_walker"}})
    human.included_from = tmp_path
    parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(human)
    assert parsed is not None and parsed.agent_type == walker
    params = parsed.sample_params(np.random.default_rng(3))
    assert params is not None
    assert (params.name, params.locomotion.recovery_stall_after_s, params.locomotion.recovery_reverse_m) == ("redteam_walker", 3.0, 0.3)

    assert flow_agent_template({"agent_type": "redteam_walker"}, tmp_path).agent_type == walker
    assert resolve_agent_type_path("adult", tmp_path) == "adult"
    assert resolve_agent_type_path("ghost", tmp_path) == "ghost"
    assert resolve_agent_type_path("redteam_walker", None) == "redteam_walker"
    known = known_agent_types(tmp_path)
    assert "redteam_walker" in known and "adult" in known and "ghost" not in known


def test_unknown_agent_type_spawns_as_the_adult_it_logs() -> None:
    pytest.importorskip("rclpy")
    from humansim_bridge_rig import BridgeRig

    from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
    from arena_runtime.shared import DynamicObstacle

    def spawned(agent: str) -> object:
        human = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [0.0, 0.0, 0.0], "agent": agent})
        human.sim_path = "env_0/walker"
        with BridgeRig() as rig:
            rig.node.conf.General.RNG.reseed(7)
            assert rig.run(rig.bridge._spawn_dynamic_obstacles_impl([human]))
            return rig.engine[ArenaHumanSimulator.SERVICE_SPAWN_AGENTS][-1].agents[0]

    ghost, adult = spawned("ghost"), spawned("adult")
    assert ghost.agent_type == adult.agent_type
    assert (ghost.radius, ghost.desired_velocity, ghost.repulsion_strength) == (adult.radius, adult.desired_velocity, adult.repulsion_strength)


def test_scenario_human_enters_with_its_first_stay_velocity_and_at_rest_without_stays() -> None:
    from arena_runtime.shared import DynamicObstacle

    stays = [
        {"start": 2.5, "pose": [1.0, 2.0, 0.3], "velocity": [0.9, -0.2], "legs": [[3.0, 2.0, 1.1, 0.0]]},
        {"start": 9.0, "pose": [4.0, 2.0, 0.0], "velocity": [0.0, 0.7], "legs": []},
    ]
    walker = DynamicObstacle.parse({"name": "walker", "model": "arenian", "pose": [1.0, 2.0, 0.3], "spawn_delay": 2.5, "stays": stays})
    assert entry_velocity(walker) == (0.9, -0.2)
    still = DynamicObstacle.parse({"name": "still", "model": "arenian", "pose": [0.0, 0.0, 0.0]})
    assert entry_velocity(still) == (0.0, 0.0)


def test_an_edited_agent_type_file_is_read_again(tmp_path: Path) -> None:
    path = tmp_path / "walker.yaml"
    path.write_text("name: walker\nextends: adult\n")
    first = agent_type_def(str(path))
    assert first is not None
    assert agent_type_def(str(path)) is first
    assert scenario_agent_type_paths(tmp_path) == {"walker": str(path)}
    path.write_text("name: slow_walker\nextends: adult\n")
    second = agent_type_def(str(path))
    assert second is not None
    assert (first.name, second.name) == ("walker", "slow_walker")
    assert scenario_agent_type_paths(tmp_path) == {"slow_walker": str(path)}
