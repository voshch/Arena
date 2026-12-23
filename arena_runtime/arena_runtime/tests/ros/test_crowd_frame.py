"""The roster frame of a crowd: what it publishes, to whom, and what stays of an earlier one."""

from __future__ import annotations

import array
import copy
import typing

import numpy as np
import pytest
from arena_humansim_msgs.msg import AgentFrame
from arena_humansim_msgs.msg import Gesture
from arena_people_msgs.msg import AnimationStates, Pedestrian, PedestrianFrame, Pedestrians
from arena_runtime.humans.crowd import Crowd
from arena_runtime.humans.noop import NoopHumanSimulator
from arena_runtime.humans.wire import pedestrian_frame
from geometry_msgs.msg import Point

from humansim_bridge_rig import BridgeRig

N = 12


@pytest.fixture
def rig() -> typing.Iterator[BridgeRig]:
    with BridgeRig() as rig:
        rig.bridge._agent_names = {i: f"env_0/ped_{i}" for i in range(1, N + 1)}
        yield rig


def _engine_frame(stamp: float, shift: float) -> AgentFrame:
    def column(values: np.ndarray) -> array.array:
        return array.array("d", values.astype(np.float64).tobytes())

    frame = AgentFrame()
    frame.header.stamp.sec, frame.header.stamp.nanosec = int(stamp), round((stamp % 1.0) * 1e9)
    frame.agent_id = list(range(1, N + 1))
    frame.x, frame.y = column(np.arange(N) + shift), column(np.full(N, shift))
    frame.theta, frame.vx, frame.vy = column(np.zeros(N)), column(np.full(N, 1.0)), column(np.zeros(N))
    frame.animation_state = [Pedestrian.WALKING] * N
    return frame


def _publish(rig: BridgeRig, stamp: float, shift: float) -> Crowd:
    crowd = rig.call(rig.bridge._agent_states_to_pedestrians, _engine_frame(stamp, shift))
    crowd.published = rig.call(rig.bridge.publish_crowd, rig.bridge._named(crowd))
    return crowd


def test_a_kept_crowd_and_its_frame_stay_as_they_were(rig: BridgeRig) -> None:
    kept = _publish(rig, 10.0, 0.0)
    before, frame = kept.pedestrians, copy.deepcopy(kept.published)
    assert frame is not None
    for k in range(1, 6):
        _publish(rig, 10.0 + 0.05 * k, 0.1 * k)
    assert kept.pedestrians == before
    assert kept.published == frame
    discs, _ = rig.bridge.pedestrians_at(10_000_000_000)
    assert [xy for _, xy, _ in discs] == [(ped.pose.position.x, ped.pose.position.y) for ped in before]


def test_the_history_reaches_ten_seconds_back(rig: BridgeRig) -> None:
    for second in range(1, 12):
        _publish(rig, float(second), float(second))
        assert rig.bridge.pedestrian_history_from_ns() is None
    for second in range(12, 31):
        _publish(rig, float(second), float(second))
    assert rig.bridge.newest_pedestrians_ns() == 30_000_000_000
    assert rig.bridge.pedestrian_history_from_ns() == 20_000_000_000


def test_a_late_subscriber_gets_the_animation_states(rig: BridgeRig) -> None:
    _publish(rig, 1.0, 0.0)
    received: list[AnimationStates] = []
    rig.node.create_subscription(AnimationStates, str(rig.namespace("animation_states")), received.append, 10)
    rig.wait_for(lambda: rig.bridge._animation_states_publisher.wanted, "the subscription")
    _publish(rig, 1.05, 0.05)
    rig.wait_for(lambda: bool(received), "animation states")
    assert [(state.id, state.base) for state in received[0].peds] == [(i, "walk") for i in range(1, N + 1)]


def test_the_simulator_gets_the_published_frame_while_its_pedestrians_are_the_same(rig: BridgeRig) -> None:
    frames: list[PedestrianFrame] = []

    async def keep(frame: PedestrianFrame) -> list[bool]:
        frames.append(frame)
        return []

    rig.simulator.pedestrian_update = keep
    crowd = _publish(rig, 1.0, 0.0)
    rig.run(rig.bridge._relay_roster(crowd))
    assert crowd.published is not None
    assert frames[0] is crowd.published
    del rig.bridge._agent_names[1]
    rig.run(rig.bridge._relay_roster(crowd))
    assert list(frames[1].name) == list(crowd.published.name)[1:]
    assert np.array_equal(np.array(frames[1].body_rotations), np.array(crowd.published.body_rotations)[len(crowd.published.joints) * 4 :])


def test_a_crowd_is_published_as_its_messages_would_be(rig: BridgeRig) -> None:
    messages = NoopHumanSimulator(node=rig.node, namespace=rig.namespace("messages"), simulator=rig.simulator, realizer=rig.realizer, acoustics=rig.acoustics)
    looking = {2: [Gesture(slot="head", at=Point(x=5.0, y=5.0, z=1.6))], 5: [Gesture(slot="body", clip="t-pose")]}
    for k in range(40):
        engine = _engine_frame(1.0 + 0.05 * k, 0.05 * k)
        engine.animation_state = [(i + k // 13) % 3 for i in range(N)]
        rig.bridge._agent_gestures = looking if 10 <= k < 25 else {}
        crowd = rig.call(rig.bridge._agent_states_to_pedestrians, engine)
        alone = rig.call(messages.publish_arena_peds, Pedestrians(header=crowd.header, pedestrians=crowd.pedestrians))
        frame, expected = rig.call(rig.bridge.publish_crowd, crowd), pedestrian_frame(alone.pedestrians, alone.header)
        for field in frame.get_fields_and_field_types():
            ours, theirs = getattr(frame, field), getattr(expected, field)
            if field in ("body_rotations", "body_root_offset", "orientation", "gait_phase"):
                assert np.array(ours) == pytest.approx(np.array(theirs), abs=1e-6), (k, field)
            else:
                assert ours == theirs, (k, field)


def test_an_empty_crowd_is_published_as_an_empty_frame(rig: BridgeRig) -> None:
    _publish(rig, 1.0, 0.0)
    frame = rig.call(rig.bridge.publish_crowd, Crowd.empty("map"))
    assert (list(frame.name), list(frame.joints), len(frame.body_rotations)) == ([], [], 0)
    assert list(frame.driven_offset) == [0]
    assert rig.bridge.pedestrian_clips() == {}


def test_a_repeated_crowd_goes_out_again_as_it_was_and_a_changed_one_does_not(rig: BridgeRig) -> None:
    received: list[PedestrianFrame] = []
    rig.node.create_subscription(PedestrianFrame, str(rig.namespace("arena_peds")), received.append, 10)
    rig.wait_for(lambda: rig.bridge._arena_peds_publisher.get_subscription_count() > 0, "the subscription")
    first = _publish(rig, 1.0, 0.0)
    again = _publish(rig, 1.0, 0.0)
    rig.wait_for(lambda: len(received) == 2, "both frames")
    assert again.published is first.published
    assert received[0] == received[1]
    rig.bridge._agent_gestures = {2: [Gesture(slot="head", at=Point(x=5.0, y=5.0, z=1.6))]}
    looking = _publish(rig, 1.0, 0.0)
    assert looking.published is not None
    assert list(looking.published.gesture_ped) == [1]
    rig.bridge._agent_gestures = {}
    assert _publish(rig, 1.0, 0.0).published is not first.published


def test_a_change_under_a_standing_stamp_goes_out(rig: BridgeRig) -> None:
    def send(change: typing.Callable[[Crowd], None] = lambda _crowd: None) -> PedestrianFrame:
        crowd = rig.bridge._named(rig.call(rig.bridge._agent_states_to_pedestrians, _engine_frame(1.0, 0.0)))
        change(crowd)
        return rig.call(rig.bridge.publish_crowd, crowd)

    whole = send()
    assert send() is whole

    fewer = rig.call(rig.bridge.publish_crowd, rig.bridge._named(rig.call(rig.bridge._agent_states_to_pedestrians, _engine_frame(1.0, 0.0))).select([0]))
    assert len(fewer.id) == 1
    assert len(send().id) == len(whole.id)

    def widen(crowd: Crowd) -> None:
        crowd.radius[0] = 0.9

    def run(crowd: Crowd) -> None:
        crowd.animation_state[0] = Pedestrian.RUNNING

    def move(crowd: Crowd) -> None:
        crowd.position[0, 0] += 1.0

    assert list(send(widen).radius)[0] == pytest.approx(0.9)
    assert list(send(run).animation_state)[0] == Pedestrian.RUNNING
    assert list(send(move).position)[0] == pytest.approx(list(whole.position)[0] + 1.0)

    name = whole.name[0]
    rig.bridge._ped_model_uris[name] = "model://other"
    assert send().model_uri[0] == "model://other"
    del rig.bridge._ped_model_uris[name]


def test_a_missing_clip_is_rejected_by_its_name_and_a_known_one_plays(rig: BridgeRig) -> None:
    rig.bridge._agent_gestures = {1: [Gesture(slot="body", clip="beckon")], 2: [Gesture(slot="body", clip="no_such_clip")]}
    _publish(rig, 1.0, 0.0)
    assert [clip for _, clip, *_ in rig.bridge._gait.overlays(1)]
    assert not rig.bridge._gait.overlays(2)
    assert any("unknown clip 'no_such_clip'" in line for line in rig.node.log_lines)
