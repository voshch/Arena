from __future__ import annotations

import pytest
import yaml

from arena_simulation_setup.shared.ref import CAPS, ArmPose, ArmRef, Event, Go, MobileRef, Offset, PathSpec, Ref, Set, SetpointRef, Speed, Stop
from arena_simulation_setup.shared.task import GoToPhase, ReachPhase, TaskPhase

MOBILE_REF = """
mobile:
  speed: 0.8
  lookahead: 1.2
  path:
    frame: start
    points: [[1.0, 0.5], [2.0, -0.5]]
  events:
  - when: robot within 4.0 of ped_0
    do:
    - stop: 0.6
    - go: 0.8
    - speed: 0.3
    - offset: 0.7
      toward: ped_1
      over: 2.0
    - offset: 0.4
      away: ped_2
    - offset: 0
      over: 1.5
  - at: 3.0
    do:
    - stop:
        until: robot within 2.0 of ped_0
    - stop:
        until: {not: {subject: robot, near: ped_0, radius: 3.0}}
"""

FULL_REF = {
    "mobile": {"track": "walk.csv", "timing": "time", "events": [{"at": 1.0, "do": [{"go": 1.0}]}]},
    "arm": {
        "instance": "left",
        "speed": 2.0,
        "poses": [{"named": "ready", "duration": 2.0}, {"joints": {"fr3_joint1": 0.3}, "duration": 1.5}],
        "events": [{"at": 0.5, "do": [{"stop": 1.0}, {"speed": 0.5}]}],
    },
    "gripper": {"instance": "hand", "events": [{"at": 3.0, "do": [{"set": "close"}, {"set": 0.02}]}]},
    "lift": {"events": [{"when": "robot within 1.0 of ped_0", "do": [{"set": 0.3}]}]},
}


def test_mobile_block_parses_every_action_and_key() -> None:
    ref = Ref.parse(yaml.safe_load(MOBILE_REF))
    block = ref.mobile
    assert block is not None
    assert (block.speed, block.lookahead) == (0.8, 1.2)
    assert block.path == PathSpec("start", ((1.0, 0.5), (2.0, -0.5)))
    assert block.track is None
    first, second = block.events
    assert first.when == "robot within 4.0 of ped_0"
    assert first.do == (
        Stop(seconds=0.6),
        Go(0.8),
        Speed(0.3),
        Offset(0.7, toward="ped_1", over=2.0),
        Offset(0.4, away="ped_2", over=1.0),
        Offset(0.0, over=1.5),
    )
    assert second.at == 3.0
    assert isinstance(second.do[0], Stop)
    assert second.do[0].until == "robot within 2.0 of ped_0"
    assert isinstance(second.do[1], Stop)
    assert second.do[1].until == {"not": {"subject": "robot", "near": "ped_0", "radius": 3.0}}


def test_mobile_path_ref_round_trips_through_serialize() -> None:
    ref = Ref.parse(yaml.safe_load(MOBILE_REF))
    assert Ref.parse(ref.serialize()) == ref


def test_every_cap_ref_round_trips_through_serialize() -> None:
    ref = Ref.parse(FULL_REF)
    assert ref.mobile is not None
    assert ref.mobile.track == "walk.csv"
    assert ref.mobile.timing == "time"
    assert Ref.parse(ref.serialize()) == ref


def test_serialize_omits_defaults() -> None:
    ref = Ref.parse({"mobile": {"speed": 0.5, "lookahead": 0.8}, "arm": {"speed": 1.0, "instance": ""}, "gripper": {}, "lift": {"events": []}})
    assert ref.serialize() == {"mobile": {}, "arm": {}, "gripper": {}, "lift": {}}


def test_serialize_omits_default_offset_over_and_arc_timing() -> None:
    ref = Ref.parse({"mobile": {"track": "w.csv", "timing": "arc", "events": [{"at": 1.0, "do": [{"offset": 0.5, "away": "ped_0"}]}]}})
    assert ref.serialize() == {"mobile": {"track": "w.csv", "events": [{"at": 1.0, "do": [{"offset": 0.5, "away": "ped_0"}]}]}}


def test_block_returns_the_cap_block() -> None:
    ref = Ref.parse(FULL_REF)
    assert isinstance(ref.block("mobile"), MobileRef)
    assert isinstance(ref.block("arm", "left"), ArmRef)
    assert isinstance(ref.block("gripper", "hand"), SetpointRef)
    assert isinstance(ref.block("lift"), SetpointRef)
    assert Ref().block("arm") is None


def test_block_of_unknown_cap_names_the_caps() -> None:
    with pytest.raises(ValueError, match="unknown cap 'wheel'"):
        Ref().block("wheel")


def test_defaults_without_path_or_events() -> None:
    block = Ref.parse({"mobile": {}}).mobile
    assert block is not None
    assert (block.speed, block.lookahead, block.path, block.track, block.timing, block.events) == (0.5, 0.8, None, None, "arc", ())


def test_unknown_cap_names_the_caps() -> None:
    with pytest.raises(ValueError, match=r"ref: unknown caps \['wheel'\], expected one of \['mobile', 'arm', 'gripper', 'lift'\]"):
        Ref.parse({"wheel": {}})
    assert CAPS == ("mobile", "arm", "gripper", "lift")


def test_unknown_block_key_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile: unknown keys \['bogus'\]"):
        Ref.parse({"mobile": {"bogus": 1}})


def test_unknown_gripper_key_names_the_allowed_keys() -> None:
    with pytest.raises(ValueError, match=r"ref\.gripper: unknown keys \['speed'\], expected one of \['events', 'instance'\]"):
        Ref.parse({"gripper": {"speed": 1.0}})


def test_unknown_action_key_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]\.do\[1\]: unknown action keys \['jump'\]"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"go": 1.0}, {"jump": 1}]}]}})


def test_where_prefixes_every_error() -> None:
    with pytest.raises(ValueError, match=r"^robots\[0\]\.phases\[1\]\.ref\.mobile\.speed: must be > 0"):
        Ref.parse({"mobile": {"speed": 0}}, "robots[0].phases[1].ref")


def test_offset_with_toward_and_away_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]\.do\[0\]: offset takes at most one of toward and away, got both"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"offset": 0.5, "toward": "a", "away": "b"}]}]}})


def test_offset_with_non_positive_over_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]\.over: must be > 0"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"offset": 0.5, "over": 0}]}]}})


def test_offset_with_unknown_key_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]: unknown offset keys \['wide'\]"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"offset": 0.5, "wide": 1}]}]}})


def test_path_together_with_track_is_rejected() -> None:
    with pytest.raises(ValueError, match="path and track are exclusive"):
        Ref.parse({"mobile": {"path": {"points": []}, "track": "walk.csv"}})


def test_timing_without_track_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.timing: only allowed together with track"):
        Ref.parse({"mobile": {"timing": "time"}})


def test_unknown_timing_is_rejected() -> None:
    with pytest.raises(ValueError, match="timing: 'fast' is not one of"):
        Ref.parse({"mobile": {"track": "walk.csv", "timing": "fast"}})


def test_bad_path_frame_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.path\.frame: 'map' is not one of \['goal', 'start', 'world'\]"):
        Ref.parse({"mobile": {"path": {"frame": "map", "points": []}}})


@pytest.mark.parametrize("frame", ["world", "start", "goal"])
def test_path_frames_are_accepted(frame: str) -> None:
    block = Ref.parse({"mobile": {"path": {"frame": frame, "points": [[1, 2]]}}}).mobile
    assert block is not None
    assert block.path == PathSpec(frame, ((1.0, 2.0),))


def test_bad_path_point_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.path\.points\[1\]: expected \[x, y\]"):
        Ref.parse({"mobile": {"path": {"points": [[0, 0], [1, 2, 3]]}}})


def test_track_must_be_a_file_name() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.track: expected a CSV file name"):
        Ref.parse({"mobile": {"track": ""}})


def test_event_with_both_when_and_at_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]: exactly one of 'when' and 'at' is required"):
        Ref.parse({"mobile": {"events": [{"when": "robot within 1.0 of ped_0", "at": 1.0, "do": [{"go": 1.0}]}]}})


def test_event_with_neither_when_nor_at_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]: exactly one of 'when' and 'at' is required"):
        Ref.parse({"mobile": {"events": [{"do": [{"go": 1.0}]}]}})


def test_event_with_empty_do_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]\.do: expected a non-empty list of actions"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": []}]}})


def test_bad_condition_string_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]\.when: "):
        Ref.parse({"mobile": {"events": [{"when": "robot flies over ped_0", "do": [{"go": 1.0}]}]}})


def test_bad_stop_until_condition_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.events\[0\]\.do\[0\]\.stop\.until: "):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"stop": {"until": "robot flies over ped_0"}}]}]}})


def test_stop_mapping_with_unknown_key_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]\.stop: unknown keys \['for'\]"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"stop": {"for": 1}}]}]}})


def test_non_positive_speed_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.mobile\.speed: must be > 0"):
        Ref.parse({"mobile": {"speed": 0}})


def test_non_positive_speed_action_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]\.speed: must be > 0"):
        Ref.parse({"arm": {"events": [{"at": 1.0, "do": [{"speed": -1}]}]}})


def test_negative_event_time_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"events\[0\]\.at: must be >= 0"):
        Ref.parse({"mobile": {"events": [{"at": -1.0, "do": [{"go": 1.0}]}]}})


def test_two_actions_in_one_entry_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]: one action per entry"):
        Ref.parse({"mobile": {"events": [{"at": 1.0, "do": [{"go": 1.0, "stop": 1.0}]}]}})


def test_non_mapping_block_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm: expected a mapping"):
        Ref.parse({"arm": "ready"})


def test_offset_is_not_allowed_for_a_gripper() -> None:
    with pytest.raises(ValueError, match=r"ref\.gripper\.events\[0\]\.do\[0\]: action 'offset' is not allowed for gripper, expected one of \['go', 'set', 'stop'\]"):
        Ref.parse({"gripper": {"events": [{"at": 1.0, "do": [{"offset": 0.5}]}]}})


def test_set_is_not_allowed_for_mobile_and_arm() -> None:
    for cap in ("mobile", "arm"):
        with pytest.raises(ValueError, match=rf"ref\.{cap}\.events\[0\]\.do\[0\]: action 'set' is not allowed for {cap}"):
            Ref.parse({cap: {"events": [{"at": 1.0, "do": [{"set": 1.0}]}]}})


def test_speed_is_not_allowed_for_gripper_and_lift() -> None:
    for cap in ("gripper", "lift"):
        with pytest.raises(ValueError, match=rf"ref\.{cap}\.events\[0\]\.do\[0\]: action 'speed' is not allowed for {cap}"):
            Ref.parse({cap: {"events": [{"at": 1.0, "do": [{"speed": 1.0}]}]}})


def test_offset_is_not_allowed_for_an_arm() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.events\[0\]\.do\[0\]: action 'offset' is not allowed for arm, expected one of \['go', 'speed', 'stop'\]"):
        Ref.parse({"arm": {"events": [{"at": 1.0, "do": [{"offset": 0.5}]}]}})


def test_gripper_set_takes_open_close_or_a_number() -> None:
    ref = Ref.parse({"gripper": {"events": [{"at": 0.0, "do": [{"set": "open"}, {"set": "close"}, {"set": 0.04}]}]}})
    block = ref.block("gripper")
    assert isinstance(block, SetpointRef)
    assert block.events[0].do == (Set("open"), Set("close"), Set(0.04))


def test_gripper_set_rejects_other_words() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]\.set: expected \['close', 'open'\] or a number, got 'ajar'"):
        Ref.parse({"gripper": {"events": [{"at": 1.0, "do": [{"set": "ajar"}]}]}})


def test_lift_set_takes_only_a_number() -> None:
    ref = Ref.parse({"lift": {"events": [{"at": 0.0, "do": [{"set": 0.25}]}]}})
    block = ref.block("lift")
    assert isinstance(block, SetpointRef)
    assert block.events[0].do == (Set(0.25),)
    with pytest.raises(ValueError, match=r"ref\.lift\.events\[0\]\.do\[0\]\.set: expected a number, got 'open'"):
        Ref.parse({"lift": {"events": [{"at": 1.0, "do": [{"set": "open"}]}]}})


def test_set_rejects_a_boolean() -> None:
    with pytest.raises(ValueError, match=r"do\[0\]\.set: expected a number, got True"):
        Ref.parse({"lift": {"events": [{"at": 1.0, "do": [{"set": True}]}]}})


def test_stop_go_are_allowed_for_every_cap() -> None:
    for cap in CAPS:
        block = Ref.parse({cap: {"events": [{"at": 1.0, "do": [{"stop": 0.5}, {"go": 0.5}, {"stop": {"until": "robot within 1.0 of ped_0"}}]}]}}).block(cap)
        assert block is not None
        assert len(block.events[0].do) == 3


def test_arm_block_parses_poses_and_instance() -> None:
    block = Ref.parse(FULL_REF).block("arm", "left")
    assert block is not None
    assert block.instance == "left"
    assert block.speed == 2.0
    assert block.poses == (ArmPose(2.0, named="ready"), ArmPose(1.5, joints={"fr3_joint1": 0.3}))
    assert block.track is None


def test_arm_track_parses() -> None:
    block = Ref.parse({"arm": {"track": "handover.csv"}}).block("arm")
    assert block is not None
    assert block.track == "handover.csv"


def test_arm_track_together_with_poses_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm: track and poses are exclusive"):
        Ref.parse({"arm": {"track": "h.csv", "poses": [{"named": "ready", "duration": 1.0}]}})


def test_arm_non_positive_speed_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.speed: must be > 0"):
        Ref.parse({"arm": {"speed": 0}})


def test_arm_pose_with_named_and_joints_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.poses\[0\]: exactly one of 'named' and 'joints' is required"):
        Ref.parse({"arm": {"poses": [{"named": "ready", "joints": {"j": 0.1}, "duration": 1.0}]}})


def test_arm_pose_with_neither_named_nor_joints_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.poses\[0\]: exactly one of 'named' and 'joints' is required"):
        Ref.parse({"arm": {"poses": [{"duration": 1.0}]}})


def test_arm_pose_duration_must_be_positive() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.poses\[1\]\.duration: must be > 0"):
        Ref.parse({"arm": {"poses": [{"named": "ready", "duration": 1.0}, {"named": "stow", "duration": 0}]}})


def test_arm_pose_without_duration_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.poses\[0\]: 'duration' is required"):
        Ref.parse({"arm": {"poses": [{"named": "ready"}]}})


def test_arm_pose_joint_values_must_be_numbers() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.poses\[0\]\.joints\.fr3_joint1: expected a number"):
        Ref.parse({"arm": {"poses": [{"joints": {"fr3_joint1": "high"}, "duration": 1.0}]}})


def test_arm_pose_unknown_key_is_located() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\.poses\[0\]: unknown keys \['speed'\]"):
        Ref.parse({"arm": {"poses": [{"named": "ready", "duration": 1.0, "speed": 2}]}})


def test_instance_must_be_a_string() -> None:
    with pytest.raises(ValueError, match=r"ref\.lift\.instance: expected a mount name"):
        Ref.parse({"lift": {"instance": 3}})


def test_subjects_collect_peds_of_conditions_and_offsets() -> None:
    ref = Ref.parse(
        {
            "mobile": {
                "events": [
                    {"when": "robot within 4.0 of ped_0 and ped_1 in far_zone", "do": [{"offset": 0.5, "toward": "ped_3"}, {"offset": 0.5, "away": "ped_4"}]},
                    {"at": 1.0, "do": [{"stop": {"until": {"not": {"subject": "robot", "near": "ped_2", "radius": 3.0}}}}]},
                ]
            }
        }
    )
    assert ref.subjects() == {"ped_0", "ped_1", "ped_2", "ped_3", "ped_4"}


def test_subjects_span_every_cap_and_exclude_robot() -> None:
    assert Ref.parse(FULL_REF).subjects() == {"ped_0"}


def test_subjects_of_empty_ref_is_empty() -> None:
    assert Ref().subjects() == set()


def test_event_serialize_keeps_at_without_when() -> None:
    event = Event((Go(1.0),), at=2.0)
    assert event.serialize() == {"at": 2.0, "do": [{"go": 1.0}]}


def test_event_requires_exactly_one_trigger_and_a_do() -> None:
    with pytest.raises(ValueError, match="exactly one of when and at"):
        Event((Go(1.0),), when="robot within 1.0 of ped_0", at=1.0)
    with pytest.raises(ValueError, match="non-empty do"):
        Event((), at=1.0)


def test_stop_requires_exactly_one_of_seconds_and_until() -> None:
    with pytest.raises(ValueError, match="exactly one of seconds and until"):
        Stop()
    with pytest.raises(ValueError, match="exactly one of seconds and until"):
        Stop(seconds=1.0, until="robot within 1.0 of ped_0")


def test_stop_until_node_parses_the_condition() -> None:
    assert Stop(seconds=1.0).until_node is None
    assert Stop(until="robot within 1.0 of ped_0").until_node is not None


def test_event_when_node_parses_the_condition() -> None:
    assert Event((Go(1.0),), at=1.0).when_node is None
    assert Event((Go(1.0),), when="robot within 1.0 of ped_0").when_node is not None


def test_mobile_ref_rejects_path_with_track_when_built_directly() -> None:
    with pytest.raises(ValueError, match="path and track are exclusive"):
        MobileRef(path=PathSpec(), track="walk.csv")


def test_set_rejects_an_unknown_word_when_built_directly() -> None:
    with pytest.raises(ValueError, match="set value 'ajar'"):
        Set("ajar")


def test_task_phase_round_trips_a_ref() -> None:
    phase = TaskPhase.parse({"goto": [25.875, 73.516, -1.571], "dispatch": False, "ref": FULL_REF})
    assert isinstance(phase, GoToPhase)
    assert phase.ref == Ref.parse(FULL_REF)
    again = TaskPhase.parse(phase.serialize())
    assert again == phase
    assert phase.serialize()["ref"] == Ref.parse(FULL_REF).serialize()


def test_task_phase_without_ref_serializes_no_ref_key() -> None:
    phase = TaskPhase.parse({"goto": [1.0, 2.0, 0.0]})
    assert phase.ref is None
    assert "ref" not in phase.serialize()


def test_reach_phase_parses_a_ref() -> None:
    phase = TaskPhase.parse({"reach": "handover", "ref": {"arm": {"poses": [{"named": "ready", "duration": 1.0}]}}})
    assert isinstance(phase, ReachPhase)
    assert phase.ref is not None
    assert isinstance(phase.ref.block("arm"), ArmRef)
    assert TaskPhase.parse(phase.serialize()) == phase


def test_gesture_and_hold_phases_parse_a_ref() -> None:
    gesture = TaskPhase.parse({"gesture": "wave", "ref": {"arm": {"track": "wave.csv"}}})
    hold = TaskPhase.parse({"until": "robot within 1.0 of ped_0", "ref": {"gripper": {}}})
    assert gesture.ref == Ref(arm=ArmRef(track="wave.csv"))
    assert hold.ref == Ref(gripper=SetpointRef())
    assert TaskPhase.parse(gesture.serialize()) == gesture
    assert TaskPhase.parse(hold.serialize()) == hold


def test_loop_phase_rejects_ref_but_its_phases_take_one() -> None:
    with pytest.raises(ValueError, match=r"unknown phase keys \['ref'\] for LoopPhase"):
        TaskPhase.parse({"loop": [{"goto": [1.0, 2.0, 0.0]}], "ref": {"mobile": {}}})
    loop = TaskPhase.parse({"loop": [{"goto": [1.0, 2.0, 0.0], "ref": {"mobile": {"speed": 1.0}}}]})
    assert TaskPhase.parse(loop.serialize()) == loop


def test_task_phase_ref_error_is_located_under_ref() -> None:
    with pytest.raises(ValueError, match=r"^ref\.mobile\.speed: must be > 0"):
        TaskPhase.parse({"goto": [1.0, 2.0, 0.0], "ref": {"mobile": {"speed": 0}}})


LISTED_ARMS = {
    "arm": [
        {"instance": "left", "speed": 2.0, "events": [{"when": "robot within 1.0 of ped_0", "do": [{"go": 1.0}]}]},
        {"instance": "right", "poses": [{"named": "ready", "duration": 2.0}], "events": [{"at": 1.0, "do": [{"stop": {"until": "robot within 2.0 of ped_1"}}]}]},
    ]
}


def test_listed_blocks_parse_one_block_per_instance() -> None:
    ref = Ref.parse(LISTED_ARMS)
    left, right = ref.blocks("arm")
    assert isinstance(left, ArmRef)
    assert isinstance(right, ArmRef)
    assert (left.instance, right.instance) == ("left", "right")
    assert ref.block("arm", "right") is right
    assert ref.block("arm", "left") is left
    assert ref.block("arm", "middle") is None
    assert ref.block("arm") is None


def test_listed_blocks_round_trip_as_a_list() -> None:
    ref = Ref.parse(LISTED_ARMS)
    assert ref.serialize()["arm"] == [block.serialize() for block in ref.blocks("arm")]
    assert Ref.parse(ref.serialize()) == ref


def test_a_single_block_serializes_as_a_mapping_even_when_authored_as_a_list() -> None:
    ref = Ref.parse({"gripper": [{"instance": "hand", "events": [{"at": 1.0, "do": [{"set": "close"}]}]}]})
    assert ref.serialize() == {"gripper": {"instance": "hand", "events": [{"at": 1.0, "do": [{"set": "close"}]}]}}
    assert Ref.parse(ref.serialize()) == ref


def test_a_single_block_without_instance_matches_every_instance() -> None:
    ref = Ref.parse({"lift": {"events": [{"at": 1.0, "do": [{"set": 0.2}]}]}})
    block = ref.block("lift", "torso")
    assert block is not None
    assert ref.block("lift", "") is block
    assert len(ref.blocks("lift")) == 1


def test_a_single_block_naming_an_instance_matches_only_it() -> None:
    ref = Ref.parse({"arm": {"instance": "left"}})
    assert ref.block("arm", "left") is not None
    assert ref.block("arm", "right") is None
    assert ref.block("arm") is None


def test_blocks_of_mobile_is_zero_or_one() -> None:
    assert Ref().blocks("mobile") == ()
    assert len(Ref.parse({"mobile": {}}).blocks("mobile")) == 1
    assert Ref.parse({"mobile": {}}).block("mobile", "anything") is not None


def test_blocks_of_unknown_cap_names_the_caps() -> None:
    with pytest.raises(ValueError, match="unknown cap 'wheel'"):
        Ref().blocks("wheel")


def test_listed_blocks_reject_a_repeated_instance() -> None:
    with pytest.raises(ValueError, match=r"^ref\.arm\[1\]\.instance: 'left' is already used by ref\.arm\[0\]"):
        Ref.parse({"arm": [{"instance": "left"}, {"instance": "left"}]})


def test_listed_blocks_reject_an_empty_instance() -> None:
    with pytest.raises(ValueError, match=r"^ref\.gripper\[1\]\.instance: an empty instance is only allowed when ref\.gripper has one block"):
        Ref.parse({"gripper": [{"instance": "a"}, {}]})
    with pytest.raises(ValueError, match=r"^ref\.lift\[0\]\.instance: an empty instance"):
        Ref.parse({"lift": [{}, {}]})


def test_a_list_of_one_block_may_have_an_empty_instance() -> None:
    assert Ref.parse({"arm": [{}]}) == Ref(arm=ArmRef())


def test_an_empty_list_of_blocks_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"^ref\.arm: expected at least one block"):
        Ref.parse({"arm": []})


def test_listed_block_errors_are_located_by_index() -> None:
    with pytest.raises(ValueError, match=r"^ref\.arm\[1\]\.events\[0\]\.do\[0\]: action 'offset' is not allowed for arm"):
        Ref.parse({"arm": [{"instance": "a"}, {"instance": "b", "events": [{"at": 1.0, "do": [{"offset": 0.5}]}]}]})
    with pytest.raises(ValueError, match=r"^ref\.gripper\[0\]: expected a mapping, got 3"):
        Ref.parse({"gripper": [3]})


def test_blocks_built_directly_are_checked_too() -> None:
    with pytest.raises(ValueError, match=r"ref\.arm\[1\]\.instance: 'a' is already used"):
        Ref(arm=(ArmRef(instance="a"), ArmRef(instance="a")))


def test_subjects_cover_every_listed_block() -> None:
    assert Ref.parse(LISTED_ARMS).subjects() == {"ped_0", "ped_1"}


def test_task_phase_round_trips_listed_blocks() -> None:
    phase = TaskPhase.parse({"reach": "handover", "ref": LISTED_ARMS})
    assert isinstance(phase, ReachPhase)
    assert TaskPhase.parse(phase.serialize()) == phase
    with pytest.raises(ValueError, match=r"^ref\.arm\[1\]\.instance: 'a' is already used"):
        TaskPhase.parse({"reach": "handover", "ref": {"arm": [{"instance": "a"}, {"instance": "a"}]}})
