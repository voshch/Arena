"""Elevator cabins and stair halves as teleport zones, door states as zone access and teleports the arena_humansim bridge hands to the engine."""

from __future__ import annotations

import itertools
import math
import typing

import numpy as np
import pytest

pytest.importorskip("rclpy")

from arena_humansim_msgs.msg import AgentFrame
from arena_simulation_setup.shared import Elevator, Stairs
from arena_simulation_setup.shared.world import STAIRS_SEAM_INSET
from arena_simulation_setup.tree.World.model import Level, World
from arena_simulation_setup.tree.World.view import _ring_free_cabins
from arena_simulation_setup.utils.geometry import Position
from arena_runtime.env.realizer import Realizer
from arena_runtime.humans import stair_height, stair_running
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
from arena_runtime.shared import DynamicObstacle, Pose
from humansim_bridge_rig import BridgeRig

ENV_OFFSET = (100.0, 50.0)
LEVEL_ORIGINS = {"0": (0.0, 0.0), "1": (30.0, 0.0), "2": (60.0, 0.0)}


def _realizer() -> Realizer:
    return Realizer(Realizer._Configuration(x=ENV_OFFSET[0], y=ENV_OFFSET[1], prefix="env_0"), level_origins=dict(LEVEL_ORIGINS))


@pytest.fixture
def rig() -> typing.Iterator[BridgeRig]:
    with BridgeRig(level_origins=LEVEL_ORIGINS, x=ENV_OFFSET[0], y=ENV_OFFSET[1]) as rig:
        yield rig


@pytest.mark.parametrize(
    ("door_side", "doorway", "facing_in"),
    [
        ("+x", (1.45, 0.0), math.pi),
        ("-x", (-1.45, 0.0), 0.0),
        ("+y", (0.0, 1.95), -math.pi / 2),
        ("-y", (0.0, -1.95), math.pi / 2),
    ],
)
def test_cabin_doorway_waits_outside_its_door_side_facing_the_cabin(rig: BridgeRig, door_side: str, doorway: tuple[float, float], facing_in: float) -> None:
    elevator = rig.realizer.realize(Elevator(name="lift", position=Position(4.0, 2.0), size=[2.0, 3.0, 2.5], door_side=door_side), "1")
    msg = rig.bridge._zone_msg(elevator)

    assert (msg.entry.x, msg.entry.y) == pytest.approx((34.0 + doorway[0], 2.0 + doorway[1]))
    assert math.remainder(msg.entry.theta - facing_in, math.tau) == pytest.approx(0.0)
    assert math.remainder(msg.hold.theta - facing_in - math.pi, math.tau) == pytest.approx(0.0)


def test_cabin_goes_to_the_engine_in_the_laid_out_frame(rig: BridgeRig) -> None:
    realizer = rig.realizer
    elevator = realizer.realize(Elevator(name="lift", position=Position(4.0, 2.0), size=[2.0, 3.0, 2.5], door_side="+y"), "1")
    msg = rig.bridge._zone_msg(elevator)

    assert msg.name == realizer.prefix("lift", "1")
    assert (msg.hold.x, msg.hold.y) == pytest.approx((34.0, 2.0))
    assert np.array([(p.x, p.y) for p in msg.footprint]) == pytest.approx(np.array([(33.0, 0.5), (35.0, 0.5), (35.0, 3.125), (33.0, 3.125)]))
    assert msg.open is False
    assert msg.delay < 0.0


def test_linked_levels_ring_names_each_next_realized_cabin_as_destination(rig: BridgeRig) -> None:
    world = World(levels={level_id: Level(id=level_id, source="floor", elevators=[Elevator(name=f"lift_{level_id}", position=Position(1.0, 1.0), door_side="+x")]) for level_id in LEVEL_ORIGINS})
    _ring_free_cabins(world)
    realizer = rig.realizer
    realizer.reset_elevator_levels(world.elevator_levels())
    adapter = rig.bridge
    msgs = [adapter._zone_msg(realizer.realize(elevator, level_id)) for level_id, level in world.levels.items() for elevator in level.elevators]

    assert [list(msg.destinations) for msg in msgs] == [[msgs[1].name], [msgs[2].name], [msgs[0].name]]
    assert [msg.hold.x for msg in msgs] == pytest.approx([1.0, 31.0, 61.0])


def test_teleport_reaches_the_engine_by_agent_id_in_the_engine_frame(rig: BridgeRig) -> None:
    from arena_people_msgs.msg import Pedestrian
    from arena_runtime.humans.wire import pedestrian_frame
    from std_msgs.msg import Header

    walker = DynamicObstacle(name="walker", model="arenian", pose=Pose(Position(0.0, 0.0)), waypoints=[])
    walker.sim_path = "/env_0/walker"
    rig.engine.ids = itertools.count(7)
    rig.run(rig.bridge.spawn_dynamic_obstacles([walker]))
    rig.set_clock(2)
    ped = Pedestrian(name="/env_0/walker")
    ped.pose.orientation.z = math.sin(math.pi / 4)
    ped.pose.orientation.w = math.cos(math.pi / 4)
    rig.bridge._on_arena_peds(pedestrian_frame([ped], Header()))

    assert rig.run(rig.bridge.pedestrian_teleport({"/env_0/walker": (131.0, 52.0), "12": (100.5, 49.0)}))

    (request,) = rig.engine["teleport_agents"]
    assert list(request.agent_id) == [7, 12]
    assert np.array([(pose.x, pose.y) for pose in request.pose]) == pytest.approx(np.array([(31.0, 2.0), (0.5, -1.0)]))
    assert [pose.theta for pose in request.pose] == pytest.approx([math.pi / 2, 0.0])
    assert rig.engine.stimuli == [(7, "teleported", 1.0), (12, "teleported", 1.0)]

    frame = AgentFrame(agent_id=[7, 12], x=[0.0, 0.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[0.0, 0.0], vy=[0.0, 0.0], animation_state=[0, 0])
    frame.header.stamp.sec = 1
    rig.bridge._agent_states_callback(frame)
    later = AgentFrame(agent_id=[7, 12], x=[10.0, 10.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[0.0, 0.0], vy=[0.0, 0.0], animation_state=[0, 0])
    later.header.stamp.sec = 3
    rig.bridge._agent_states_callback(later)
    assert list(rig.bridge._interpolate_agent_states(int(2.0e9)).x) == [10.0, 10.0]


def test_teleport_of_an_unknown_pedestrian_fails_but_moves_the_known_ones(rig: BridgeRig) -> None:
    walker = DynamicObstacle(name="walker", model="arenian", pose=Pose(Position(0.0, 0.0)), waypoints=[])
    walker.sim_path = "/env_0/walker"
    rig.engine.ids = itertools.count(7)
    rig.run(rig.bridge.spawn_dynamic_obstacles([walker]))

    assert not rig.run(rig.bridge.pedestrian_teleport({"/env_0/walker": (131.0, 52.0), "/env_0/ghost": (100.0, 50.0)}))
    assert [list(request.agent_id) for request in rig.engine["teleport_agents"]] == [[7]]


def test_world_cabins_reach_the_engine_and_leave_with_the_world(rig: BridgeRig) -> None:
    from arena_runtime.humans.utils import ObstacleLayer

    realizer = rig.realizer
    cabins = [realizer.realize(Elevator(name=f"lift_{level_id}", position=Position(1.0, 1.0), door_side="+x"), level_id) for level_id in ("0", "1")]

    assert rig.run(rig.bridge.spawn_elevators(cabins))
    rig.run(rig.bridge.remove_obstacles(purge=ObstacleLayer.WORLD))
    rig.run(rig.bridge.remove_obstacles(purge=ObstacleLayer.WORLD))
    assert rig.run(rig.bridge.spawn_elevators([]))

    assert _zones(rig) == [[cabin.name for cabin in cabins], []]


def _zones(rig: BridgeRig) -> list[list[str]]:
    return [[zone.name for zone in request.zones] for request in rig.engine["set_teleport_zones"]]


def test_door_changes_reach_the_engine_by_cabin_name(rig: BridgeRig) -> None:
    rig.run(rig.bridge.elevator_doors_changed({"env_0/0/lift_0": True, "env_0/1/lift_1": False}))

    assert [dict(zip(request.name, request.open, strict=True)) for request in rig.engine["set_zone_access"]] == [{"env_0/0/lift_0": True, "env_0/1/lift_1": False}]


def _escalator(realizer: Realizer) -> tuple[Stairs, Stairs]:
    """An up escalator from level 0 to level 1, realized: the boarding half and its exit half."""
    realizer.reset_stair_levels({"esc_up_low": "0", "esc_up_high": "1"})
    low = Stairs(name="esc_up_low", position=Position(10.3, 5.0), kind="escalator", size=[2.6, 1.0], mouth_side="-x", to="esc_up_high")
    high = Stairs(name="esc_up_high", position=Position(3.7, 5.0), kind="escalator", size=[2.6, 1.0], mouth_side="+x", top=True)
    return realizer.realize(low, "0"), realizer.realize(high, "1")


def _stair_adapter(rig: BridgeRig, stairs: tuple[Stairs, ...], running: dict[str, bool]) -> ArenaHumanSimulator:
    rig.bridge.spawn_stairs(stairs)
    rig.run(rig.bridge.stairs_changed(running))
    return rig.bridge


def test_stair_half_goes_to_the_engine_walked_from_the_mouth_to_the_seam(rig: BridgeRig) -> None:
    realizer = rig.realizer
    low, high = _escalator(realizer)
    adapter = _stair_adapter(rig, (low, high), {})
    board, exit_half = adapter._stair_zone_msg(low), adapter._stair_zone_msg(high)

    assert (board.name, list(board.destinations), board.kind) == (realizer.prefix("esc_up_low", "0"), [realizer.prefix("esc_up_high", "1")], "escalator")
    assert (board.entry.x, board.entry.y, board.entry.theta) == pytest.approx((9.0, 5.0, 0.0))
    assert (board.hold.x, board.hold.y) == pytest.approx((9.0 + 2.6 - STAIRS_SEAM_INSET, 5.0))
    assert [c for p in board.footprint for c in (p.x, p.y)] == pytest.approx([9.0, 4.5, 11.6, 4.5, 11.6, 5.5, 9.0, 5.5])
    assert (board.open, board.belt) == (True, pytest.approx(0.5))
    assert (list(exit_half.destinations), exit_half.open, exit_half.belt) == ([], True, pytest.approx(-0.5))
    assert (exit_half.entry.x, exit_half.entry.y) == pytest.approx((35.0, 5.0))


def test_half_whose_partner_level_is_not_loaded_has_no_destination(rig: BridgeRig) -> None:
    low, _high = _escalator(rig.realizer)
    msg = _stair_adapter(rig, (low,), {})._stair_zone_msg(low)

    assert (list(msg.destinations), msg.open) == ([], True)


@pytest.mark.parametrize("stopped", ["esc_up_low", "esc_up_high"])
def test_stopped_escalator_stills_both_halves_and_closes_its_boarding_half(rig: BridgeRig, stopped: str) -> None:
    realizer = rig.realizer
    low, high = _escalator(realizer)
    adapter = _stair_adapter(rig, (low, high), {realizer.prefix(stopped, "0" if stopped == "esc_up_low" else "1"): False})
    board, exit_half = adapter._stair_zone_msg(low), adapter._stair_zone_msg(high)

    assert (board.open, board.belt) == (False, 0.0)
    assert (exit_half.open, exit_half.belt) == (True, 0.0)


def test_stairs_are_open_and_still_whatever_is_reported(rig: BridgeRig) -> None:
    realizer = rig.realizer
    realizer.reset_stair_levels({"up": "0", "down": "1"})
    up = realizer.realize(Stairs(name="up", position=Position(10.3, 2.0), mouth_side="-x", to="down"), "0")
    down = realizer.realize(Stairs(name="down", position=Position(3.7, 2.0), mouth_side="+x", to="up", top=True), "1")
    for running in ({}, {up.name: True}):
        msgs = [_stair_adapter(rig, (up, down), running)._stair_zone_msg(stair) for stair in (up, down)]
        assert [(m.kind, m.open, m.belt, list(m.destinations)) for m in msgs] == [("stairs", True, 0.0, [down.name]), ("stairs", True, 0.0, [up.name])]


def test_stair_running_follows_both_halves_of_an_escalator() -> None:
    low, high = _escalator(_realizer())
    other = Stairs(name="other", position=Position(0.0, 0.0), kind="escalator")
    assert stair_running(low, (low, high, other), {}) is True
    assert stair_running(low, (low, high, other), {high.name: False}) is False
    assert stair_running(high, (low, high, other), {low.name: False}) is False
    assert stair_running(high, (low, high, other), {low.name: True, "other": False}) is True


def test_pedestrian_height_follows_the_tread_tops_of_the_half_it_stands_on() -> None:
    low, high = _escalator(_realizer())
    assert stair_height((low, high), 109.0 + 0.5, 55.0) == 0.0
    assert stair_height((low, high), 109.0 + 1.3, 55.0) == pytest.approx(0.509630, abs=1e-6)
    assert stair_height((low, high), 109.0 + 2.6, 55.2) == pytest.approx(1.262907, abs=1e-6)
    assert stair_height((low, high), 135.0 - 1.3, 55.0) == pytest.approx(-0.274537, abs=1e-6)
    assert stair_height((low, high), 120.0, 55.0) == 0.0
    assert stair_height((low, high), 110.3, 56.0) == 0.0


def test_pedestrian_height_rides_the_treads_where_they_have_moved() -> None:
    low, high = _escalator(_realizer())
    moved = {low.name: low.pitch / 2.0, high.name: high.pitch / 2.0}
    assert stair_height((low, high), 109.0 + 1.3, 55.0, moved) == pytest.approx(0.627176, abs=1e-6)
    assert stair_height((low, high), 135.0 - 1.3, 55.0, moved) == pytest.approx(-0.392083, abs=1e-6)


def test_pedestrian_height_on_a_ramp_rises_from_its_base() -> None:
    realizer = _realizer()
    ramp = realizer.realize(Stairs(name="ramp", kind="ramp", position=Position(22.0, 5.0, -1.0), size=[24.0, 8.0], rise=1.0), "0")
    mouth = ramp.mouth
    assert stair_height((ramp,), mouth.x, mouth.y) == pytest.approx(-1.0)
    assert stair_height((ramp,), mouth.x + 12.0, mouth.y) == pytest.approx(-0.5)
    assert stair_height((ramp,), mouth.x - 1.0, mouth.y) == 0.0


def test_ramps_send_no_teleport_zone(rig: BridgeRig) -> None:
    low, high = _escalator(rig.realizer)
    ramp = rig.realizer.realize(Stairs(name="ramp", kind="ramp", position=Position(22.0, 5.0), size=[24.0, 8.0], rise=1.0), "0")
    rig.bridge.spawn_stairs([low, high, ramp])
    assert rig.run(rig.bridge.spawn_elevators([]))
    assert _zones(rig)[0] == [low.name, high.name]


def test_escalator_running_changes_resend_every_zone(rig: BridgeRig) -> None:
    from arena_runtime.humans.utils import ObstacleLayer

    low, high = _escalator(rig.realizer)
    rig.bridge.spawn_stairs([low, high])
    assert rig.run(rig.bridge.spawn_elevators([]))
    rig.run(rig.bridge.stairs_changed({low.name: False}))
    rig.run(rig.bridge.stairs_changed({low.name: True}))
    rig.run(rig.bridge.remove_obstacles(purge=ObstacleLayer.WORLD))

    assert [[(zone.name, zone.open, round(zone.belt, 3)) for zone in request.zones] for request in rig.engine["set_teleport_zones"]] == [
        [(low.name, True, 0.5), (high.name, True, -0.5)],
        [(low.name, False, 0.0), (high.name, True, 0.0)],
        [(low.name, True, 0.5), (high.name, True, -0.5)],
        [],
    ]
