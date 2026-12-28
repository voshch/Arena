"""Arena humansim adapter, world-mechanism side: teleports, mechanism walls, semantic stimuli, delayed spawns, itineraries."""

from __future__ import annotations

import math
import typing
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rclpy")

from arena_humansim.params import RESERVED_AGENT_ID_FLOOR
from arena_humansim_msgs.msg import AgentFrame
from arena_humansim_msgs.msg import Waypoints as WaypointsMsg
from humansim_bridge_rig import BridgeRig
from arena_runtime.humans.dummy import DummyHumanSimulator
from arena_runtime.shared import Door, DynamicObstacle, Obstacle, Pose, Position
from arena_runtime.humans.utils import ObstacleLayer

ENV_X, ENV_Y = 100.0, 50.0
BOX = "bounding_box: [[-0.5, 0.5], [-0.5, 0.5], [0.0, 1.0]]\n"


@pytest.fixture
def rig() -> typing.Iterator[BridgeRig]:
    with BridgeRig() as rig:
        yield rig


def _states(*agents: tuple[int, float, float], sec: int = 1) -> AgentFrame:
    msg = AgentFrame()
    msg.header.stamp.sec = sec
    msg.agent_id = [aid for aid, _, _ in agents]
    msg.x = [x for _, x, _ in agents]
    msg.y = [y for _, _, y in agents]
    msg.theta = [0.7] * len(agents)
    msg.vx = [0.0] * len(agents)
    msg.vy = [0.0] * len(agents)
    msg.radius = [0.27] * len(agents)
    msg.animation_state = [0] * len(agents)
    return msg


def _ped(name: str, waypoints: list[tuple[float, float]], itinerary: list[dict] | None = None, **fields: typing.Any) -> DynamicObstacle:
    extra = {"itinerary": itinerary} if itinerary is not None else {}
    obs = DynamicObstacle(name=name, model="arenian", pose=Pose(Position(ENV_X, ENV_Y, 0.0)), waypoints=[Position(x + ENV_X, y + ENV_Y, 0.0) for x, y in waypoints], extra=extra, **fields)
    obs.sim_path = f"env_0/{name}"
    return obs


def _spawn(rig: BridgeRig, *peds: DynamicObstacle) -> None:
    rig.run(rig.bridge._spawn_dynamic_obstacles_impl(list(peds)))


def _settled(rig: BridgeRig) -> None:
    rig.wait_for(lambda: not rig.bridge._mech_walls_syncing, "the mechanism walls to sync")


# teleport


def test_teleport_moves_the_engine_agents_and_pulses_teleported(rig: BridgeRig) -> None:
    _spawn(rig, _ped("rider", [(1.0, 0.0)]), _ped("walker", [(1.0, 0.0)]))
    rig.set_clock(2)

    assert rig.run(rig.bridge.pedestrian_teleport({"env_0/rider": (130.0, 55.0), "env_0/walker": (131.0, 55.0)}))
    (request,) = rig.engine["teleport_agents"]
    assert list(request.agent_id) == [1, 2]
    assert np.array([(p.x, p.y) for p in request.pose]) == pytest.approx(np.array([(30.0, 5.0), (31.0, 5.0)]))
    assert rig.engine.stimuli == [(1, "teleported", 1.0), (2, "teleported", 1.0)]

    rig.bridge._agent_states_callback(_states((1, 0.0, 0.0), (2, 0.0, 0.0), sec=1))
    rig.bridge._agent_states_callback(_states((1, 10.0, 0.0), (2, 10.0, 0.0), sec=3))
    snapped = rig.bridge._interpolate_agent_states(int(2.0e9))
    assert list(snapped.x) == [10.0, 10.0]


def test_teleport_reports_unknown_peds(rig: BridgeRig) -> None:
    assert not rig.run(rig.bridge.pedestrian_teleport({"ghost": (1.0, 1.0)}))
    assert rig.engine["teleport_agents"] == []
    assert rig.engine.stimuli == []


def test_teleport_hands_an_itinerary_ped_its_next_leg(rig: BridgeRig) -> None:
    _spawn(rig, _ped("rider", [(5.0, 0.0), (30.0, 0.0)], itinerary=[{"ride": True}, {}], waypoint_mode="once"))
    rig.run(rig.bridge.pedestrian_teleport({"env_0/rider": (121.0, 50.0)}))
    (leg,) = rig.engine["set_waypoints"]
    assert leg.agent_id == 1
    assert leg.waypoints.mode == WaypointsMsg.MODE_ONCE
    assert [(p.pose.x, p.pose.y) for p in leg.waypoints.points] == [(30.0, 0.0)]


# itinerary stepping and delayed spawns


def test_spawn_sends_the_first_leg_and_defers_delayed_peds(rig: BridgeRig) -> None:
    itinerary = [{"dwell": 3.0}, {}]
    plain = _ped("plain", [(1.0, 0.0), (2.0, 0.0)])
    held = _ped("held", [(1.0, 0.0), (2.0, 0.0)], itinerary=itinerary, waypoint_mode="repeat")
    late = _ped("late", [(4.0, 0.0)], spawn_delay=5.0, semantic_alias={"elevator": "elev_a"})
    _spawn(rig, plain, held, late)

    (request,) = rig.engine["spawn_agents"]
    sent = {a.name: a for a in request.agents}
    assert set(sent) == {"env_0/plain", "env_0/held"}
    assert len(sent["env_0/plain"].waypoints.points) == 2
    assert sent["env_0/plain"].waypoints.mode == WaypointsMsg.MODE_REPEAT
    assert [(p.pose.x, p.pose.y) for p in sent["env_0/held"].waypoints.points] == [(1.0, 0.0)]
    assert sent["env_0/held"].waypoints.mode == WaypointsMsg.MODE_ONCE
    assert [a.agent_id for a in request.agents] == [RESERVED_AGENT_ID_FLOOR, RESERVED_AGENT_ID_FLOOR + 1]

    rig.run(rig.bridge._step_peds(4.9))
    assert len(rig.engine["spawn_agents"]) == 1
    rig.bridge._agent_states_callback(_states((RESERVED_AGENT_ID_FLOOR, 1.0, 0.0), (RESERVED_AGENT_ID_FLOOR + 1, 1.0, 0.0)))
    rig.run(rig.bridge._step_peds(5.0))
    (_, delayed) = rig.engine["spawn_agents"]
    assert [(a.name, a.agent_id) for a in delayed.agents] == [("env_0/late", RESERVED_AGENT_ID_FLOOR + 2)]


def test_a_spawn_without_delays_leaves_the_numbering_to_the_engine(rig: BridgeRig) -> None:
    _spawn(rig, _ped("a", [(1.0, 0.0)]), _ped("b", [(2.0, 0.0)]))
    (request,) = rig.engine["spawn_agents"]
    assert [a.agent_id for a in request.agents] == [0, 0]


def test_a_reset_numbers_the_next_delayed_scenario_from_the_floor_again(rig: BridgeRig) -> None:
    for _ in range(2):
        _spawn(rig, _ped("a", [(1.0, 0.0)], spawn_delay=1.0), _ped("b", [(2.0, 0.0)]))
        assert [a.agent_id for a in rig.engine["spawn_agents"][-1].agents] == [RESERVED_AGENT_ID_FLOOR + 1]
        assert rig.run(rig.bridge._remove_pedestrians_impl())


def test_delayed_ped_appears_when_due_and_gets_its_aliases(rig: BridgeRig) -> None:
    rig.call(rig.bridge.notify_semantic_change, "elev_a", "cabin_door", "open")
    rig.call(rig.bridge.notify_semantic_change, "elev_b", "cabin_door", "closed")
    rig.wait_for(lambda: len(rig.engine.stimuli) >= 2, "the semantic broadcasts")
    before = len(rig.engine.stimuli)
    _spawn(rig, _ped("late", [(4.0, 0.0)], spawn_delay=5.0, semantic_alias={"elevator": "elev_a"}))
    assert rig.engine["spawn_agents"] == []
    rig.run(rig.bridge._step_peds(4.9))
    assert rig.engine["spawn_agents"] == []
    rig.run(rig.bridge._step_peds(5.0))
    (request,) = rig.engine["spawn_agents"]
    assert [a.agent_id for a in request.agents] == [RESERVED_AGENT_ID_FLOOR]
    assert rig.engine.stimuli[before:] == [(RESERVED_AGENT_ID_FLOOR, "elevator.cabin_door==open", 1.0)]
    rig.run(rig.bridge._step_peds(6.0))
    assert len(rig.engine["spawn_agents"]) == 1


def test_peds_leave_when_their_lifetime_from_their_own_spawn_runs_out(rig: BridgeRig) -> None:
    _spawn(rig, _ped("brief", [(1.0, 0.0)], lifetime=4.0), _ped("late", [(4.0, 0.0)], spawn_delay=5.0, lifetime=2.0), _ped("keep", [(2.0, 0.0)]))
    (request,) = rig.engine["spawn_agents"]
    assert [a.name for a in request.agents] == ["env_0/brief", "env_0/keep"]
    removals = rig.engine["remove_agents"]
    rig.run(rig.bridge._step_peds(3.9))
    assert removals == []
    rig.run(rig.bridge._step_peds(4.0))
    assert [list(r.agent_ids) for r in removals] == [[RESERVED_AGENT_ID_FLOOR]]
    rig.run(rig.bridge._step_peds(5.0))
    rig.run(rig.bridge._step_peds(6.9))
    assert len(removals) == 1
    rig.run(rig.bridge._step_peds(7.0))
    rig.run(rig.bridge._step_peds(30.0))
    assert [list(r.agent_ids) for r in removals] == [[RESERVED_AGENT_ID_FLOOR], [RESERVED_AGENT_ID_FLOOR + 1]]


def test_a_reset_drops_the_lifetimes_of_the_peds_it_removed(rig: BridgeRig) -> None:
    _spawn(rig, _ped("brief", [(1.0, 0.0)], lifetime=4.0), _ped("late", [(4.0, 0.0)], spawn_delay=1.0, lifetime=2.0))
    assert rig.run(rig.bridge._remove_pedestrians_impl())
    rig.run(rig.bridge._step_peds(30.0))
    assert [list(r.agent_ids) for r in rig.engine["remove_agents"]] == [[]]
    assert len(rig.engine["spawn_agents"]) == 1


def test_step_advances_itineraries_and_presses_the_elevator_button(rig: BridgeRig) -> None:
    _spawn(rig, _ped("rider", [(0.0, 0.0), (5.0, 0.0), (9.0, 0.0)], itinerary=[{"dwell": 1.0}, {"ride": True, "elevator": "elev_a", "target": "2.elev_c"}, {}]))
    rig.bridge._agent_states_callback(_states((1, 0.1, 0.0), sec=1))
    rig.run(rig.bridge._step_peds(0.0))
    assert rig.engine["set_waypoints"] == []
    rig.run(rig.bridge._step_peds(1.0))
    (leg,) = rig.engine["set_waypoints"]
    assert [(p.pose.x, p.pose.y) for p in leg.waypoints.points] == [(5.0, 0.0)]
    rig.bridge._agent_states_callback(_states((1, 5.0, 0.2), sec=2))
    rig.run(rig.bridge._step_peds(2.0))
    assert rig.node.semantic_writes == [("elev_a", "target", "2.elev_c")]


# semantic stimuli


def test_semantic_change_broadcasts_old_off_new_on_and_aliases(rig: BridgeRig) -> None:
    _spawn(rig, _ped("a", [(1.0, 0.0)], semantic_alias={"elevator": "elev_a"}), _ped("b", [(1.0, 0.0)], semantic_alias={"elevator": "elev_b"}))

    rig.call(rig.bridge.notify_semantic_change, "elev_a", "cabin_door", "opening")
    rig.call(rig.bridge.notify_semantic_change, "elev_a", "cabin_door", "open")
    rig.wait_for(lambda: len(rig.engine.stimuli) >= 6, "the semantic broadcasts")
    assert rig.engine.stimuli == [
        (-1, "elev_a.cabin_door==opening", 1.0),
        (1, "elevator.cabin_door==opening", 1.0),
        (-1, "elev_a.cabin_door==opening", 0.0),
        (-1, "elev_a.cabin_door==open", 1.0),
        (1, "elevator.cabin_door==opening", 0.0),
        (1, "elevator.cabin_door==open", 1.0),
    ]


def test_base_semantic_change_is_inert_without_stimuli(rig: BridgeRig) -> None:
    sent: list[tuple[int, str, float]] = []

    class Recording(DummyHumanSimulator):
        async def notify_stimulus(self, agent: int | str, stimulus: str, intensity: float) -> bool:
            sent.append((typing.cast(int, agent), stimulus, intensity))
            return True

    human = rig.build(Recording)
    rig.call(human.notify_semantic_change, "door_a", "state", "closed")
    rig.call(human.notify_semantic_change, "door_a", "state", "closed")
    rig.wait_for(lambda: len(sent) >= 2, "the semantic broadcasts")
    assert sent == [(-1, "door_a.state==closed", 1.0), (-1, "door_a.state==closed", 1.0)]


def test_authored_name_strips_env_and_level() -> None:
    with BridgeRig(level_origins={"1": (0.0, 0.0), "2": (20.0, 0.0)}) as rig:
        assert rig.bridge.authored_name("env_0/door_a") == "door_a"
        assert rig.bridge.authored_name("env_0/elev_a/2") == "elev_a"
        assert rig.bridge.authored_name("env_0/zone/sub") == "zone/sub"
        assert rig.bridge.authored_name("other") == "other"


# mechanism walls and world objects


def _segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [((100.0, 50.0), (100.0, 52.0)), ((100.0, 52.0), (102.0, 52.0)), ((100.0, 50.0), (102.0, 50.0))]


def _sync(rig: BridgeRig, key: str, segments: list | None) -> None:
    rig.call(rig.bridge.set_mechanism_walls, key, segments)
    _settled(rig)


def test_elevator_walls_and_objects(rig: BridgeRig) -> None:
    _sync(rig, "elevator:env_0/elev_a", _segments())
    (walls,) = rig.engine["add_walls"]
    assert list(walls.names) == ["__mech/elevator:env_0/elev_a/0", "__mech/elevator:env_0/elev_a/1", "__mech/elevator:env_0/elev_a/2"]
    assert (walls.starts[0].x, walls.starts[0].y) == pytest.approx((0.0, 0.0))
    (objects,) = rig.engine["add_world_objects"]
    cabin, queue = objects.objects
    assert (cabin.object_id, cabin.type) == ("elev_a", "elevator")
    assert (cabin.pose.x, cabin.pose.y, cabin.pose.theta) == pytest.approx((1.0, 1.0, 0.0))
    assert (queue.object_id, queue.type, queue.formation_type) == ("elev_a/queue", "elevator_queue", "line")
    assert (queue.pose.x, queue.pose.y) == pytest.approx((2.0, 1.0))
    assert math.cos(queue.pose.theta) == pytest.approx(-1.0)

    _sync(rig, "elevator:env_0/elev_a", None)
    (removed,) = rig.engine["remove_walls"]
    assert list(removed.names) == list(walls.names)
    (gone,) = rig.engine["remove_world_objects"]
    assert list(gone.object_ids) == ["elev_a", "elev_a/queue"]


def test_door_wall_toggles_replace_the_named_set(rig: BridgeRig) -> None:
    door = [((104.0, 50.0), (104.0, 51.0))]
    _sync(rig, "door:env_0/d1", door)
    _sync(rig, "door:env_0/d1", door)
    _sync(rig, "door:env_0/d1", None)
    assert len(rig.engine["add_walls"]) == 2
    assert [list(r.names) for r in rig.engine["remove_walls"]] == [["__mech/door:env_0/d1/0"], ["__mech/door:env_0/d1/0"]]
    assert rig.engine["add_world_objects"] == []


def test_latest_wall_state_wins_and_world_teardown_clears(rig: BridgeRig) -> None:
    async def go() -> None:
        rig.bridge.set_mechanism_walls("door:env_0/d1", [((0.0, 0.0), (1.0, 0.0))])
        rig.bridge.set_mechanism_walls("door:env_0/d1", None)
        rig.bridge.set_mechanism_walls("elevator:env_0/e", _segments())

    rig.run(go())
    _settled(rig)
    rig.run(rig.bridge._clear_mechanism_walls())
    assert [list(r.names) for r in rig.engine["add_walls"]] == [[f"__mech/elevator:env_0/e/{i}" for i in range(3)]]
    assert list(rig.engine["remove_walls"][-1].names) == [f"__mech/elevator:env_0/e/{i}" for i in range(3)]
    assert list(rig.engine["remove_world_objects"][-1].object_ids) == ["e", "e/queue"]
    rig.run(rig.bridge._clear_mechanism_walls())
    assert len(rig.engine["remove_walls"]) == 1


def test_doors_become_world_objects(rig: BridgeRig) -> None:
    door = Door(name="env_0/door_a", start=Position(104.0, 50.0, 0.0), end=Position(104.0, 52.0, 0.0))
    rig.run(rig.bridge._spawn_doors_impl({door.name: door}))
    (request,) = rig.engine["add_world_objects"]
    (obj,) = request.objects
    assert (obj.object_id, obj.type) == ("door_a", "door")
    assert (obj.pose.x, obj.pose.y) == pytest.approx((4.0, 1.0))
    assert len(rig.engine["remove_world_objects"]) == 1
    rig.run(rig.bridge._remove_doors_impl([door.name]))
    assert list(rig.engine["remove_world_objects"][1].object_ids) == ["door_a"]
    rig.run(rig.bridge._remove_doors_impl([door.name]))
    assert len(rig.engine["remove_world_objects"]) == 2, "an empty id list would remove every world object"


def _chairs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *names: str) -> list[Obstacle]:
    chairs = []
    for name in names:
        chair = Obstacle(name=name, model="chair", pose=Pose(Position(1.0, 1.0)))
        chair.sim_path = f"env_0/{name}"
        chairs.append(chair)
    bundle = tmp_path / "chair"
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text(BOX)

    async def resolve_path(_self: object) -> Path:
        return bundle

    monkeypatch.setattr(type(chairs[0].model), "resolve_path", resolve_path)
    return chairs


def test_removed_static_obstacles_leave_the_engine_by_sim_path(rig: BridgeRig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rig.run(rig.bridge.spawn_obstacles(_chairs(monkeypatch, tmp_path, "chair_1", "chair_2"), layer=ObstacleLayer.UNUSED))
    rig.engine["remove_world_objects"].clear()
    rig.run(rig.bridge.remove_obstacles(ObstacleLayer.UNUSED))
    (removed,) = rig.engine["remove_obstacles"]
    assert list(removed.names) == ["env_0/chair_1", "env_0/chair_2"]
    (gone,) = rig.engine["remove_world_objects"]
    assert list(gone.object_ids) == ["env_0/chair_1", "env_0/chair_2"]
    rig.run(rig.bridge.remove_obstacles(ObstacleLayer.UNUSED))
    assert len(rig.engine["remove_obstacles"]) == 1


def test_unused_static_obstacles_leave_the_engine_by_sim_path(rig: BridgeRig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rig.run(rig.bridge.spawn_obstacles(_chairs(monkeypatch, tmp_path, "chair_1"), layer=ObstacleLayer.UNUSED))
    rig.engine["remove_world_objects"].clear()
    rig.run(rig.bridge.unuse_obstacles())
    (removed,) = rig.engine["remove_obstacles"]
    assert list(removed.names) == ["env_0/chair_1"]
    (gone,) = rig.engine["remove_world_objects"]
    assert list(gone.object_ids) == ["env_0/chair_1"]


def test_removing_no_static_obstacle_sends_no_filter(rig: BridgeRig) -> None:
    rig.run(rig.bridge.remove_obstacles(ObstacleLayer.UNUSED))
    assert rig.engine["remove_obstacles"] == []
    assert rig.engine["remove_world_objects"] == []
