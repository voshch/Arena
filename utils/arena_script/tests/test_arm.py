from __future__ import annotations

from pathlib import Path

import pytest
from arena_simulation_setup.shared.judge import Sample
from arena_simulation_setup.shared.ref import ArmRef, Ref

from arena_script.arm import ArmDefault, ArmReference, JointTrack, default_arm_ref

DT = 0.05
CHAIN = ("j1", "j2")
NAMED = {"ready": {"j1": 0.0, "j2": 1.0, "gripper_joint": 0.5}, "up": {"j1": 1.0, "j2": 1.0}}
START = {"j1": 0.0, "j2": 0.0}


def arm(block: dict) -> ArmRef:
    ref = Ref.parse({"arm": block}).block("arm")
    assert isinstance(ref, ArmRef)
    return ref


def write_track(directory: Path, rows: list[str], header: str = "t,j2,j1,extra") -> Path:
    path = directory / "arm.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def run(reference: ArmReference, seconds: float, *, t0: float = 0.0, peds: dict[str, tuple[float, float]] | None = None) -> list[tuple[float, dict[str, float]]]:
    out = []
    for i in range(round(seconds / DT)):
        t = t0 + i * DT
        out.append((t, reference.step(Sample(t=t, robots={"robot": (0.0, 0.0, 0.0)}, peds=peds or {}), {}, DT)))
        if reference.done:
            break
    return out


def poses_reference(block: dict, start: dict[str, float] = START) -> ArmReference:
    reference = ArmReference(arm(block), CHAIN, NAMED)
    reference.begin(start, 0.0)
    return reference


def test_track_interpolates_linearly_in_chain_order(tmp_path: Path) -> None:
    track = JointTrack.load(write_track(tmp_path, ["0,0.0,0.0,9", "2,1.0,2.0,9"]), CHAIN)
    assert track.at(1.0) == {"j1": pytest.approx(1.0), "j2": pytest.approx(0.5)}
    assert track.at(5.0) == {"j1": pytest.approx(2.0), "j2": pytest.approx(1.0)}
    assert track.at(-1.0) == {"j1": pytest.approx(0.0), "j2": pytest.approx(0.0)}
    assert track.end == 2.0


def test_track_without_every_chain_joint_is_rejected(tmp_path: Path) -> None:
    path = write_track(tmp_path, ["0,0.0", "1,1.0"], header="t,j1")
    with pytest.raises(ValueError, match=r"lacks chain joints \['j2'\]"):
        JointTrack.load(path, CHAIN)


def test_track_with_non_increasing_times_is_rejected(tmp_path: Path) -> None:
    path = write_track(tmp_path, ["0,0,0,0", "0,1,1,1"])
    with pytest.raises(ValueError, match="increase strictly"):
        JointTrack.load(path, CHAIN)


def test_track_reference_runs_to_its_end_and_clamps(tmp_path: Path) -> None:
    track = JointTrack.load(write_track(tmp_path, ["0,0.0,0.0,0", "1,1.0,2.0,0"]), CHAIN)
    reference = ArmReference(arm({"track": "arm.csv"}), CHAIN, NAMED, track)
    reference.begin(None, 0.0)
    trace = run(reference, 5.0)
    assert reference.done
    assert trace[-1][1] == {"j1": pytest.approx(2.0), "j2": pytest.approx(1.0)}
    assert trace[-1][0] == pytest.approx(1.0, abs=2 * DT)
    assert reference.progress == 1.0
    assert reference.step(Sample(t=9.0), {}, DT) == trace[-1][1]


def test_track_reference_requires_the_loaded_track() -> None:
    with pytest.raises(ValueError, match="loaded track"):
        ArmReference(arm({"track": "arm.csv"}), CHAIN, NAMED)


def test_poses_interpolate_from_the_current_joint_states_over_each_duration() -> None:
    reference = poses_reference({"poses": [{"named": "up", "duration": 2.0}, {"joints": {"j2": 3.0}, "duration": 1.0}]})
    trace = run(reference, 10.0)
    at = {round(t, 2): target for t, target in trace}
    assert at[1.0] == {"j1": pytest.approx(0.5, abs=0.03), "j2": pytest.approx(0.5, abs=0.03)}
    assert at[1.95] == {"j1": pytest.approx(1.0, abs=0.03), "j2": pytest.approx(1.0, abs=0.03)}
    assert trace[-1][1] == {"j1": pytest.approx(1.0), "j2": pytest.approx(3.0)}
    assert reference.done


def test_pose_omitting_joints_keeps_the_previous_value() -> None:
    reference = poses_reference({"poses": [{"joints": {"j1": 0.4}, "duration": 1.0}, {"joints": {"j2": 0.8}, "duration": 1.0}]}, {"j1": 0.0, "j2": 0.2})
    trace = run(reference, 5.0)
    first_leg_end = next(target for t, target in trace if t >= 0.9)
    assert first_leg_end["j1"] == pytest.approx(0.4, abs=0.03)
    assert first_leg_end["j2"] == pytest.approx(0.2, abs=0.03)
    assert trace[-1][1] == {"j1": pytest.approx(0.4), "j2": pytest.approx(0.8)}


def test_named_pose_keeps_only_chain_joints() -> None:
    reference = poses_reference({"poses": [{"named": "ready", "duration": 1.0}]})
    trace = run(reference, 3.0)
    assert set(trace[-1][1]) == set(CHAIN)
    assert trace[-1][1]["j2"] == pytest.approx(1.0)


def test_unknown_named_pose_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown named pose 'nowhere'"):
        ArmReference(arm({"poses": [{"named": "nowhere", "duration": 1.0}]}), CHAIN, NAMED)


def test_pose_joint_outside_the_chain_is_rejected() -> None:
    with pytest.raises(ValueError, match="not in the arm chain"):
        ArmReference(arm({"poses": [{"joints": {"elbow": 0.1}, "duration": 1.0}]}), CHAIN, NAMED)


def test_start_without_every_chain_joint_is_rejected() -> None:
    reference = ArmReference(arm({"poses": [{"named": "up", "duration": 1.0}]}), CHAIN, NAMED)
    with pytest.raises(ValueError, match=r"lack chain joints \['j2'\]"):
        reference.begin({"j1": 0.0}, 0.0)


def test_poses_reference_does_not_step_before_it_has_a_start() -> None:
    reference = ArmReference(arm({"poses": [{"named": "up", "duration": 1.0}]}), CHAIN, NAMED)
    assert not reference.started
    with pytest.raises(RuntimeError, match="start joint positions"):
        reference.step(Sample(t=0.0), {}, DT)


def test_speed_scales_the_reference_clock() -> None:
    slow = poses_reference({"speed": 0.5, "poses": [{"named": "up", "duration": 2.0}]})
    fast = poses_reference({"speed": 2.0, "poses": [{"named": "up", "duration": 2.0}]})
    slow_trace, fast_trace = run(slow, 10.0), run(fast, 10.0)
    assert slow_trace[-1][0] == pytest.approx(4.0, abs=2 * DT)
    assert fast_trace[-1][0] == pytest.approx(1.0, abs=2 * DT)


def test_speed_action_changes_the_clock_rate() -> None:
    reference = poses_reference({"poses": [{"named": "up", "duration": 4.0}], "events": [{"at": 1.0, "do": [{"speed": 2.0}]}]})
    trace = run(reference, 10.0)
    assert trace[-1][0] == pytest.approx(2.5, abs=3 * DT)


def test_stop_holds_the_clock_and_the_target() -> None:
    reference = poses_reference({"poses": [{"named": "up", "duration": 4.0}], "events": [{"at": 1.0, "do": [{"stop": 2.0}]}]})
    trace = run(reference, 20.0)
    held = [target for t, target in trace if 1.2 <= t <= 2.8]
    assert held
    assert all(target == held[0] for target in held)
    assert trace[-1][0] == pytest.approx(6.0, abs=3 * DT)
    assert reference.clock >= 4.0


def test_stop_until_holds_the_clock_until_the_pedestrian_leaves() -> None:
    block = {"poses": [{"named": "up", "duration": 2.0}], "events": [{"at": 0.5, "do": [{"stop": {"until": {"not": {"subject": "robot", "near": "ped_0", "radius": 2.0}}}}]}]}
    reference = poses_reference(block)
    near, far = {"ped_0": (1.0, 0.0)}, {"ped_0": (9.0, 0.0)}
    first = run(reference, 3.0, peds=near)
    assert not reference.done
    held_clock = reference.clock
    assert held_clock == pytest.approx(0.5, abs=2 * DT)
    assert first[-1][1]["j1"] == pytest.approx(0.25, abs=0.05)
    run(reference, 5.0, t0=3.0, peds=far)
    assert reference.done


def test_when_event_fires_once_and_is_recorded() -> None:
    reference = poses_reference({"poses": [{"named": "up", "duration": 2.0}], "events": [{"when": "robot within 2.0 of ped_0", "do": [{"speed": 0.5}]}]})
    run(reference, 4.0, peds={"ped_0": (1.0, 0.0)})
    assert [fired.index for fired in reference.fired] == [0]
    assert reference.fired[0].text == "robot within 2 of ped_0"


def test_begin_resets_clock_and_fired_events() -> None:
    reference = poses_reference({"poses": [{"named": "up", "duration": 1.0}], "events": [{"at": 0.0, "do": [{"speed": 2.0}]}]})
    run(reference, 3.0)
    assert reference.done
    reference.begin(START, 10.0)
    assert not reference.done
    assert reference.clock == 0.0
    assert reference.fired == ()


WAVE = [("ready", 0.0), ("up", 0.6), ("ready", 1.4)]


def test_arm_default_takes_exactly_one_of_named_and_gesture() -> None:
    with pytest.raises(ValueError, match="exactly one of named and gesture"):
        ArmDefault()
    with pytest.raises(ValueError, match="exactly one of named and gesture"):
        ArmDefault(named="up", gesture="wave")


def test_default_named_pose_lasts_at_least_one_second() -> None:
    block = default_arm_ref(ArmDefault(named="up"), CHAIN, NAMED, {"j1": 0.9, "j2": 1.0})
    assert [(pose.named, pose.duration) for pose in block.poses] == [("up", 1.0)]


def test_default_named_pose_duration_is_the_largest_joint_distance_over_half_a_radian_per_second() -> None:
    block = default_arm_ref(ArmDefault(named="up"), CHAIN, NAMED, {"j1": -2.0, "j2": 1.0})
    assert block.poses[0].duration == pytest.approx(6.0)


def test_default_named_pose_ignores_joints_outside_the_chain() -> None:
    named = {"far": {"j1": 0.0, "j2": 0.0, "gripper_joint": 50.0}}
    block = default_arm_ref(ArmDefault(named="far"), CHAIN, named, START)
    assert block.poses[0].duration == 1.0


def test_default_unknown_named_pose_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown named pose 'nowhere'"):
        default_arm_ref(ArmDefault(named="nowhere"), CHAIN, NAMED, START)


def test_default_gesture_waypoints_follow_the_keyframe_gaps() -> None:
    block = default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, {"j1": 0.0, "j2": 1.0}, WAVE)
    assert [(pose.named, pose.duration) for pose in block.poses] == [("ready", 1.0), ("up", pytest.approx(0.6)), ("ready", pytest.approx(0.8))]


def test_default_gesture_first_keyframe_takes_the_later_of_its_time_and_the_travel_time() -> None:
    late = default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, {"j1": 0.0, "j2": 1.0}, [("ready", 2.5), ("up", 3.0)])
    far = default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, {"j1": 0.0, "j2": 4.0}, [("ready", 0.0), ("up", 1.0)])
    assert late.poses[0].duration == 2.5
    assert far.poses[0].duration == pytest.approx(6.0)


def test_default_gesture_with_a_pose_the_arm_lacks_names_it() -> None:
    with pytest.raises(ValueError, match="gesture 'wave' keyframe pose 'wave_l' is not a named pose of the arm"):
        default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, START, [("ready", 0.0), ("wave_l", 1.0)])


def test_default_gesture_needs_increasing_keyframe_times_and_some_keyframes() -> None:
    with pytest.raises(ValueError, match="keyframe times must increase"):
        default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, START, [("ready", 0.0), ("up", 1.0), ("ready", 1.0)])
    with pytest.raises(ValueError, match="gesture 'wave' has no keyframes"):
        default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, START)


def test_default_gesture_runs_through_every_waypoint_in_the_summed_time() -> None:
    block = default_arm_ref(ArmDefault(gesture="wave"), CHAIN, NAMED, {"j1": 0.0, "j2": 1.0}, WAVE)
    reference = ArmReference(block, CHAIN, NAMED)
    reference.begin({"j1": 0.0, "j2": 1.0}, 0.0)
    trace = run(reference, 10.0)
    assert reference.done
    assert trace[-1][0] == pytest.approx(2.4, abs=2 * DT)
    assert max(target["j1"] for _, target in trace) == pytest.approx(1.0, abs=0.1)
    assert trace[-1][1] == {"j1": pytest.approx(0.0), "j2": pytest.approx(1.0)}
