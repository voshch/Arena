"""Interpolation and pedestrian conversion of the engine's AgentFrame."""

from __future__ import annotations

import contextlib
import itertools
import math
import typing
from pathlib import Path

import pytest

pytest.importorskip("rclpy")

from arena_humansim.core.interaction_kinds import InteractionType, MembershipRole
from arena_humansim.utils.types import InteractionOutcome
from arena_humansim_msgs.msg import AgentFrame, AgentGestures, AgentMeta, AgentState, Gesture, InteractionFrame
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from humansim_bridge_rig import BridgeRig, call_on, run_on
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator, held_seats, seat_holds
from arena_runtime.humans.profile import default_profile
from arena_runtime.shared import DynamicObstacle, Obstacle, Pose, Position
from arena_runtime.humans.support import Support

INTERPOLATED = {"header", "x", "y", "theta", "vx", "vy", "gait_phase"}


def _frame(sec: int, nanosec: int = 0, **columns: list) -> AgentFrame:
    msg = AgentFrame(**{"animation_state": [0] * len(columns["agent_id"])} | columns)
    msg.header.frame_id = "env_0/map"
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nanosec
    return msg


AdapterAt = typing.Callable[..., ArenaHumanSimulator]


@pytest.fixture
def adapter_at() -> typing.Iterator[AdapterAt]:
    with contextlib.ExitStack() as stack:

        def make(
            prev: AgentFrame | None = None,
            curr: AgentFrame | None = None,
            origin: tuple[float, float] = (0.0, 0.0),
            teleported: dict[int, float] | None = None,
            older: AgentFrame | None = None,
            named: dict[int, str] | None = None,
        ) -> ArenaHumanSimulator:
            rig = stack.enter_context(BridgeRig(x=origin[0], y=origin[1]))
            if named:
                rig.engine.ids = itertools.count(min(named))
                rig.run(rig.bridge._spawn_dynamic_obstacles_impl([_walker(name) for _, name in sorted(named.items())]))
            for agent_id, seconds in (teleported or {}).items():
                rig.set_clock(seconds)
                assert rig.run(rig.bridge.pedestrian_teleport({str(agent_id): (origin[0], origin[1])}))
            for frame in (older, prev, curr):
                if frame is not None:
                    rig.bridge._agent_states_callback(frame)
            return rig.bridge

        yield make


def _walker(name: str) -> DynamicObstacle:
    walker = DynamicObstacle(name=name, model="arenian", pose=Pose(Position(0.0, 0.0)), waypoints=[])
    walker.sim_path = f"env_0/{name}"
    return walker


def test_lerp_preserves_every_uninterpolated_field(adapter_at: AdapterAt) -> None:
    filled = {
        "agent_id": [7],
        "desired_velocity": [1.4],
        "radius": [0.37],
        "kind": [AgentState.KIND_HUMAN],
        "animation_state": [2],
        "policy_idx": [3],
        "gait_cadence": [1.3],
    }
    prev = _frame(0, x=[0.0], y=[0.0], theta=[0.0], vx=[1.0], vy=[0.0], gait_phase=[1.0], **filled)
    curr = _frame(1, x=[2.0], y=[0.0], theta=[0.0], vx=[1.0], vy=[0.0], gait_phase=[3.0], **filled)
    lerped = adapter_at(prev, curr)._interpolate_agent_states(int(0.5e9))

    for field in AgentFrame.get_fields_and_field_types():
        if field in INTERPOLATED:
            continue
        assert getattr(lerped, field) == getattr(curr, field), f"{field} was dropped by the lerp"
    assert lerped.x[0] == pytest.approx(1.0)
    assert lerped.gait_phase[0] == pytest.approx(2.0)


def test_lerp_gait_phase_by_id_and_passes_cadence_from_curr(adapter_at: AdapterAt) -> None:
    prev = _frame(0, agent_id=[3, 1], x=[0.0, 0.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[0.0, 0.0], vy=[0.0, 0.0], gait_phase=[6.0, 1.0], gait_cadence=[0.9, 0.8])
    curr = _frame(1, agent_id=[1, 2, 3], x=[0.0, 0.0, 0.0], y=[0.0, 0.0, 0.0], theta=[0.0, 0.0, 0.0], vx=[0.0, 0.0, 0.0], vy=[0.0, 0.0, 0.0], gait_phase=[2.0, 5.0, 8.0], gait_cadence=[1.1, 1.2, 1.3])
    lerped = adapter_at(prev, curr)._interpolate_agent_states(int(0.25e9))

    assert list(lerped.gait_phase) == pytest.approx([1.25, 5.0, 6.5])
    assert list(lerped.gait_cadence) == pytest.approx([1.1, 1.2, 1.3])


def test_lerp_leaves_gait_phase_alone_when_a_frame_lacks_it(adapter_at: AdapterAt) -> None:
    prev = _frame(0, agent_id=[1], x=[0.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0])
    curr = _frame(1, agent_id=[1], x=[2.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0], gait_phase=[4.0], gait_cadence=[1.0])
    lerped = adapter_at(prev, curr)._interpolate_agent_states(int(0.5e9))

    assert list(lerped.gait_phase) == [4.0]
    assert list(lerped.gait_cadence) == [1.0]
    assert lerped.x[0] == pytest.approx(1.0)


def test_lerp_aligns_by_id_and_passes_new_agents_through(adapter_at: AdapterAt) -> None:
    prev = _frame(0, agent_id=[3, 1], x=[30.0, 10.0], y=[-3.0, -1.0], theta=[0.3, 0.1], vx=[3.0, 1.0], vy=[0.0, 0.0])
    curr = _frame(1, agent_id=[1, 2, 3], x=[12.0, 20.0, 34.0], y=[-1.0, -2.0, -5.0], theta=[0.1, 0.2, 0.3], vx=[2.0, 5.0, 4.0], vy=[1.0, 6.0, 2.0])
    lerped = adapter_at(prev, curr)._interpolate_agent_states(int(0.25e9))

    assert list(lerped.agent_id) == [1, 2, 3]
    assert list(lerped.x) == pytest.approx([10.5, 20.0, 31.0])
    assert list(lerped.y) == pytest.approx([-1.0, -2.0, -3.5])
    assert list(lerped.vx) == pytest.approx([1.25, 5.0, 3.25])
    assert list(lerped.vy) == pytest.approx([0.25, 6.0, 0.5])
    assert list(lerped.theta) == pytest.approx([0.1, 0.2, 0.3])


def test_lerp_snaps_an_agent_teleported_after_the_prev_frame(adapter_at: AdapterAt) -> None:
    prev = _frame(0, agent_id=[1, 2], x=[10.0, 0.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[0.0, 0.0], vy=[0.0, 0.0])
    curr = _frame(1, agent_id=[1, 2], x=[40.0, 2.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[0.0, 0.0], vy=[0.0, 0.0])
    adapter = adapter_at(prev, curr, teleported={1: 0.5})
    lerped = adapter._interpolate_agent_states(int(0.5e9))

    assert list(lerped.x) == pytest.approx([40.0, 1.0])
    assert list(adapter._interpolate_agent_states(int(0.5e9)).x) == pytest.approx([40.0, 1.0])


def test_lerp_forgets_a_teleport_once_the_prev_frame_is_past_it(adapter_at: AdapterAt) -> None:
    prev = _frame(1, agent_id=[1], x=[40.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0])
    curr = _frame(2, agent_id=[1], x=[42.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0])
    adapter = adapter_at(prev, curr, teleported={1: 0.5})
    lerped = adapter._interpolate_agent_states(int(1.5e9))

    assert list(lerped.x) == pytest.approx([41.0])
    assert adapter._teleport_stamps == {}


def test_lerp_takes_the_short_way_across_pi(adapter_at: AdapterAt) -> None:
    prev = _frame(0, agent_id=[1, 2], x=[0.0, 0.0], y=[0.0, 0.0], theta=[3.0, -3.0], vx=[0.0, 0.0], vy=[0.0, 0.0])
    curr = _frame(1, agent_id=[1, 2], x=[0.0, 0.0], y=[0.0, 0.0], theta=[-3.0, 3.0], vx=[0.0, 0.0], vy=[0.0, 0.0])
    lerped = adapter_at(prev, curr)._interpolate_agent_states(int(0.5e9))

    step = 2.0 * math.pi - 6.0
    assert list(lerped.theta) == pytest.approx([3.0 + 0.5 * step, -3.0 - 0.5 * step])


def test_lerp_stamps_the_lerped_pose_time(adapter_at: AdapterAt) -> None:
    columns = {"agent_id": [1], "x": [0.0], "y": [0.0], "theta": [0.0], "vx": [0.0], "vy": [0.0]}
    adapter = adapter_at(_frame(4, 950_000_000, **columns), _frame(5, 50_000_000, **columns))

    lerped = adapter._interpolate_agent_states(5 * 10**9)
    assert (lerped.header.stamp.sec, lerped.header.stamp.nanosec) == (5, 0)
    assert lerped.header.frame_id == "env_0/map"

    clamped = adapter._interpolate_agent_states(6 * 10**9)
    assert (clamped.header.stamp.sec, clamped.header.stamp.nanosec) == (5, 50_000_000)


def test_render_time_trails_now_by_two_engine_dt_so_every_sample_advances(adapter_at: AdapterAt) -> None:
    columns = {"agent_id": [1], "y": [0.0], "theta": [0.0], "vx": [1.0], "vy": [0.0]}
    older = _frame(10, 0, x=[0.0], **columns)
    prev = _frame(10, 50_000_000, x=[0.05], **columns)
    curr = _frame(10, 100_000_000, x=[0.1], **columns)
    adapter = adapter_at(prev, curr, older=older)

    xs = []
    for now_ns in range(10 * 10**9 + 100_000_000, 10 * 10**9 + 200_000_000, 20_000_000):
        lerped = adapter._interpolate_agent_states(adapter._render_ns(now_ns))
        xs.append(lerped.x[0])

    assert xs == pytest.approx([0.0, 0.02, 0.04, 0.06, 0.08])


def test_render_time_trails_a_coalesced_frame_by_the_same_lag(adapter_at: AdapterAt) -> None:
    columns = {"agent_id": [1], "y": [0.0], "theta": [0.0], "vx": [1.0], "vy": [0.0]}
    prev = _frame(10, 0, x=[0.0], **columns)
    curr = _frame(10, 100_000_000, x=[0.1], **columns)
    adapter = adapter_at(prev, curr)

    render_ns = adapter._render_ns(10 * 10**9 + 150_000_000)

    assert render_ns == 10 * 10**9 + 50_000_000
    assert adapter._interpolate_agent_states(render_ns).x[0] == pytest.approx(0.05)


def test_rosters_step_with_the_clock_while_engine_frames_land_late(adapter_at: AdapterAt) -> None:
    """Engine frames every 50 ms land on the first 30 Hz clock tick after their stamp, after that tick's roster, and on every landing a roster goes out again."""
    columns = {"agent_id": [1], "y": [0.0], "theta": [0.0], "vx": [1.0], "vy": [0.0]}
    adapter = adapter_at()
    tick_ns, frame_ns = 33_333_333, 50_000_000
    frames = [k * frame_ns for k in range(40)]
    stamps: list[int] = []
    landed = 0
    for tick in range(1, 60):
        now_ns = tick * tick_ns
        lerped = adapter._interpolate_agent_states(adapter._render_ns(now_ns))
        if tick > 6:
            stamps.append(lerped.header.stamp.sec * 10**9 + lerped.header.stamp.nanosec)
            assert lerped.x[0] == pytest.approx(stamps[-1] / 1e9)
        while landed < len(frames) and frames[landed] < now_ns:
            stamp = frames[landed]
            adapter._agent_states_callback(_frame(stamp // 10**9, stamp % 10**9, x=[stamp / 1e9], **columns))
            landed += 1
            lerped = adapter._interpolate_agent_states(adapter._render_ns(now_ns))
            if tick > 6:
                stamps.append(lerped.header.stamp.sec * 10**9 + lerped.header.stamp.nanosec)

    assert sorted({round(stamp, -3) for stamp in stamps}) == [round(tick * tick_ns - 2 * frame_ns, -3) for tick in range(7, 60)]


def test_a_render_time_before_prev_lerps_between_the_older_pair(adapter_at: AdapterAt) -> None:
    columns = {"agent_id": [1], "y": [0.0], "theta": [0.0], "vx": [1.0], "vy": [0.0]}
    older, prev, curr = _frame(1, x=[0.0], **columns), _frame(2, x=[1.0], **columns), _frame(3, x=[2.0], **columns)
    lerped = adapter_at(prev, curr, older=older)._interpolate_agent_states(int(1.25e9))

    assert lerped.x[0] == pytest.approx(0.25)
    assert (lerped.header.stamp.sec, lerped.header.stamp.nanosec) == (1, 250_000_000)


def test_render_time_without_two_frames_is_now(adapter_at: AdapterAt) -> None:
    curr = _frame(1, agent_id=[1], x=[1.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0])
    assert adapter_at(None, curr)._render_ns(123) == 123


def test_lerp_without_prev_returns_curr(adapter_at: AdapterAt) -> None:
    curr = _frame(1, agent_id=[1], x=[1.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0])
    assert adapter_at(None, curr)._interpolate_agent_states(0) is curr


def test_gestures_attach_to_their_owner_in_env_frame(adapter_at: AdapterAt) -> None:
    adapter = adapter_at(origin=(100.0, 50.0), named={2: "ped_2"})
    adapter._agent_gestures_callback(
        AgentGestures(
            agent_id=[2, 1, 2],
            gestures=[
                Gesture(slot="head", at=Point(x=1.0, y=2.0, z=1.6)),
                Gesture(slot="arm", at=Point(x=3.0, y=4.0, z=1.0), hand="l"),
                Gesture(slot="body", at=Point(x=5.0, y=6.0), clip="hug", render_pose_override=True),
            ],
        )
    )
    frame = _frame(1, agent_id=[1, 2, 3], x=[0.0, 1.0, 2.0], y=[0.0, 1.0, 2.0], theta=[0.0, math.pi / 2, 0.0], vx=[0.5, 0.0, 0.0], vy=[0.0, 0.25, 0.0], animation_state=[1, 2, 0])
    peds = {ped.id: ped for ped in adapter._agent_states_to_pedestrians(frame).pedestrians}

    assert [(g.slot, g.at.x, g.at.y, g.hand) for g in peds[1].gestures] == [("arm", 103.0, 54.0, "l")]
    assert [(g.slot, g.at.x, g.at.y, g.at.z, g.clip) for g in peds[2].gestures] == [("head", 101.0, 52.0, 1.6, ""), ("body", 105.0, 56.0, 0.0, "hug")]
    assert peds[3].gestures == []

    assert (peds[1].pose.position.x, peds[1].pose.position.y) == (100.0, 50.0)
    assert (peds[2].pose.position.x, peds[2].pose.position.y) == (105.0, 56.0)
    assert (peds[3].pose.position.x, peds[3].pose.position.y) == (102.0, 52.0)
    assert peds[2].pose.orientation.z == pytest.approx(math.sin(math.pi / 4))
    assert (peds[1].twist.linear.x, peds[2].twist.linear.y) == (0.5, 0.25)
    assert [peds[i].animation_state for i in (1, 2, 3)] == [1, 2, 0]
    assert [peds[i].name for i in (1, 2, 3)] == ["1", "env_0/ped_2", "3"]


def test_pedestrians_from_the_engine_frame_are_stamped_in_the_global_map(adapter_at: AdapterAt) -> None:
    frame = _frame(7, 25, agent_id=[1], x=[1.0], y=[2.0], theta=[0.0], vx=[0.0], vy=[0.0], animation_state=[0])
    peds = adapter_at(origin=(100.0, 50.0))._agent_states_to_pedestrians(frame)

    assert peds.header.frame_id == "map"
    assert (peds.header.stamp.sec, peds.header.stamp.nanosec) == (7, 25)
    assert (peds.pedestrians[0].pose.position.x, peds.pedestrians[0].pose.position.y) == (101.0, 52.0)


def test_engine_markers_are_shifted_into_the_global_map(adapter_at: AdapterAt) -> None:
    marker = Marker()
    marker.header.frame_id = "env_0/map"
    marker.pose.position.x, marker.pose.position.y = 1.0, 2.0
    out = adapter_at(origin=(100.0, 50.0))._markers_from_engine(MarkerArray(markers=[marker]))

    assert [(m.header.frame_id, m.pose.position.x, m.pose.position.y) for m in out.markers] == [("map", 101.0, 52.0)]


def test_gestures_replace_on_each_update(adapter_at: AdapterAt) -> None:
    adapter = adapter_at()
    adapter._agent_gestures_callback(AgentGestures(agent_id=[1], gestures=[Gesture(slot="head")]))
    adapter._agent_gestures_callback(AgentGestures())
    frame = _frame(1, agent_id=[1], x=[0.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0], animation_state=[0])
    assert adapter._agent_states_to_pedestrians(frame).pedestrians[0].gestures == []


def test_flow_obstacle_reads_pose_and_desired_velocity(adapter_at: AdapterAt) -> None:
    adapter = adapter_at(origin=(10.0, -5.0))
    frame = _frame(1, agent_id=[4, 9], x=[1.0, 2.0], y=[3.0, 4.0], desired_velocity=[1.1, 1.3])
    obs = adapter._make_flow_dynamic_obstacle(frame, 1, "Hospital/nurse_female_caucasian_young")

    assert obs.name == "flow_9"
    assert (obs.model.domain, obs.model.name) == ("Hospital", "nurse_female_caucasian_young")
    assert obs.sim_path == "env_0/flow_9"
    assert (obs.pose.position.x, obs.pose.position.y) == (12.0, -1.0)
    assert obs.velocity == 1.3


def test_pedestrians_carry_gait_phase_cadence_and_agent_type(adapter_at: AdapterAt) -> None:
    adapter = adapter_at()
    adapter._agent_meta_callback(AgentMeta(agent_id=[1, 2], name=["a", "b"], handedness=["", "l"], agent_type=["elder", ""]))
    frame = _frame(1, agent_id=[1, 2, 3], x=[0.0, 0.0, 0.0], y=[0.0, 0.0, 0.0], theta=[0.0, 0.0, 0.0], vx=[0.0, 0.0, 0.0], vy=[0.0, 0.0, 0.0], animation_state=[1, 1, 0], gait_phase=[2.5, 0.0, 7.0], gait_cadence=[1.2, 0.0, 1.9])
    peds = {ped.id: ped for ped in adapter._agent_states_to_pedestrians(frame).pedestrians}

    assert [peds[i].gait_phase for i in (1, 2, 3)] == pytest.approx([2.5, 0.0, 7.0])
    assert [peds[i].gait_cadence for i in (1, 2, 3)] == pytest.approx([1.2, 0.0, 1.9])
    assert [peds[i].agent_type for i in (1, 2, 3)] == ["elder", "", ""]

    adapter._agent_meta_callback(AgentMeta(agent_id=[3], name=["c"], handedness=[""], agent_type=["robot"]))
    peds = {ped.id: ped for ped in adapter._agent_states_to_pedestrians(frame).pedestrians}
    assert [peds[i].agent_type for i in (1, 2, 3)] == ["", "", "robot"]

    adapter._agent_meta_callback(AgentMeta(agent_id=[1, 2], name=["a", "b"], handedness=["", ""]))
    peds = {ped.id: ped for ped in adapter._agent_states_to_pedestrians(frame).pedestrians}
    assert [peds[i].agent_type for i in (1, 2, 3)] == ["", "", ""]


def test_path_based_agent_type_resolves_its_pose_profile_from_the_file(adapter_at: AdapterAt, tmp_path: Path) -> None:
    named = tmp_path / "rider.yaml"
    named.write_text("name: watcher\nextends: wheelchair_manual\n")
    unnamed = tmp_path / "roller.yaml"
    unnamed.write_text("extends: wheelchair_manual\n")
    adapter = adapter_at()
    for agent_type in (str(named), str(unnamed), "elder", str(tmp_path / "missing.yaml")):
        adapter._remember_agent_type_path(agent_type)

    adapter._agent_meta_callback(AgentMeta(agent_id=[1, 2, 3], name=["a", "b", "c"], handedness=["", "", ""], agent_type=["watcher", "roller", "elder"]))
    frame = _frame(1, agent_id=[1, 2, 3], x=[0.0, 0.0, 0.0], y=[0.0, 0.0, 0.0], theta=[0.0, 0.0, 0.0], vx=[0.0, 0.0, 0.0], vy=[0.0, 0.0, 0.0], animation_state=[1, 1, 1])
    peds = {ped.id: ped for ped in adapter._agent_states_to_pedestrians(frame).pedestrians}
    assert [peds[i].agent_type for i in (1, 2, 3)] == [str(named), str(unnamed), "elder"]

    seated = adapter._pose_profile_for("wheelchair_manual")
    assert seated != default_profile()
    assert adapter._pose_profile_for(peds[1].agent_type) == seated
    assert adapter._pose_profile_for(peds[2].agent_type) == seated


def test_pedestrians_default_gait_fields_when_the_frame_has_none(adapter_at: AdapterAt) -> None:
    frame = _frame(1, agent_id=[1, 2], x=[0.0, 0.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[0.0, 0.0], vy=[0.0, 0.0], animation_state=[1, 1])
    peds = adapter_at()._agent_states_to_pedestrians(frame).pedestrians
    assert [(p.gait_phase, p.gait_cadence, p.agent_type) for p in peds] == [(0.0, 0.0, ""), (0.0, 0.0, "")]


def test_agents_parked_on_their_held_seat_rest_on_it(adapter_at: AdapterAt, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = adapter_at()
    bundle = tmp_path / "furniture"
    bundle.mkdir()
    (bundle / "annotation.yaml").write_text("bounding_box: [[-0.5, 0.5], [-0.5, 0.5], [0.0, 1.0]]\n")
    bed = Obstacle(name="bed", model="bed", pose=Pose(Position(0.0, 0.0, 0.0)), humansim={"seats": [{"x": 2.0, "y": 0.0, "z": 0.6}]})
    stool = Obstacle(name="stool", model="stool", pose=Pose(Position(0.0, 0.0, 0.0)), humansim={"seats": [{"x": -2.0, "y": 0.0}]})
    bed.sim_path, stool.sim_path = "env_0/bed", "env_0/stool"

    async def resolve_path(_self: object) -> Path:
        return bundle

    monkeypatch.setattr(type(bed.model), "resolve_path", resolve_path)
    run_on(adapter, adapter._spawn_obstacles_impl([bed, stool]))
    interactions = InteractionFrame(
        interaction_id=[1, 2],
        interaction_type=[InteractionType.LIE_ON, InteractionType.SIT_ON],
        outcome=[InteractionOutcome.ACTIVE, InteractionOutcome.ACTIVE],
        object_id=["env_0/bed", "env_0/stool"],
        member_offset=[0, 2, 3],
        member_id=[1, 2, 3],
        member_role=[MembershipRole.PARTICIPANT] * 3,
        member_seat=[0, 0, 0],
    )
    call_on(adapter, adapter._apply_interactions, held_seats(interactions), seat_holds(interactions))
    frame = _frame(1, agent_id=[1, 2, 3, 4], x=[2.0, 2.5, -2.0, 2.0], y=[0.01, 0.0, 0.0, 0.0], theta=[0.0] * 4, vx=[0.0] * 4, vy=[0.0] * 4, animation_state=[0] * 4)
    peds = adapter._agent_states_to_pedestrians(frame).pedestrians
    assert {ped.id: adapter._support(ped) for ped in peds} == {1: Support("lie", 0.6), 2: None, 3: None, 4: None}


def test_roster_after_removal_covers_the_engines_last_frame(adapter_at: AdapterAt) -> None:
    last = _frame(5216, 778_000_000, agent_id=[1], x=[0.0], y=[0.0], theta=[0.0], vx=[0.0], vy=[0.0])
    adapter = adapter_at(curr=last)
    run_on(adapter, adapter._remove_pedestrians_impl())
    peds = adapter._agent_states_to_pedestrians(adapter._interpolate_agent_states(5216 * int(1e9) + 811_300_000))

    assert (peds.header.stamp.sec, peds.header.stamp.nanosec) == (5216, 778_000_000)
    assert peds.header.frame_id == "map"
    assert list(peds.pedestrians) == []


def test_no_roster_before_the_engine_has_published(adapter_at: AdapterAt) -> None:
    assert adapter_at()._interpolate_agent_states(int(1e9)) is None


def test_lerp_snaps_a_jump_its_speed_cannot_explain_and_sweeps_a_fast_walk(adapter_at: AdapterAt) -> None:
    prev = _frame(0, agent_id=[1, 2], x=[0.0, 0.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[1.0, 4.0], vy=[0.0, 0.0])
    curr = _frame(0, int(0.5e9), agent_id=[1, 2], x=[20.0, 2.0], y=[0.0, 0.0], theta=[0.0, 0.0], vx=[1.0, 4.0], vy=[0.0, 0.0])
    lerped = adapter_at(prev, curr)._interpolate_agent_states(int(0.25e9))

    assert list(lerped.x) == pytest.approx([20.0, 1.0])


def test_a_repeated_frame_republishes_without_shifting_the_interpolation_pair(adapter_at: AdapterAt) -> None:
    """The engine answers a repeated clock with its last frame: the roster goes out again, the lerp pair stays."""
    columns = {"agent_id": [1], "y": [0.0], "theta": [0.0], "vx": [1.0], "vy": [0.0]}
    prev, curr = _frame(1, x=[0.0], **columns), _frame(2, x=[1.0], **columns)
    adapter = adapter_at(prev, curr)
    adapter._agent_states_callback(_frame(2, x=[1.0], **columns))
    assert adapter._older_agent_states is None
    assert adapter._prev_agent_states is prev
    assert adapter._curr_agent_states is curr
    newer = _frame(3, x=[2.0], **columns)
    adapter._agent_states_callback(newer)
    assert adapter._older_agent_states is prev
    assert adapter._prev_agent_states is curr
    assert adapter._curr_agent_states is newer
    assert adapter._engine_stamp_ns == 3_000_000_000
