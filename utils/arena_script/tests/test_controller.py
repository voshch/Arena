from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import attrs
import pytest
from arena_simulation_setup.shared.judge import Sample
from arena_simulation_setup.shared.ref import MobileRef, Ref
from arena_simulation_setup.shared.track import Track

from arena_script.controller import Command, Controller, Limits
from arena_script.events import Fired

DT = 0.05
Pose = tuple[float, float, float]
Peds = Callable[[float], dict[str, tuple[float, float]]]

DIFF = Limits(v_max=1.0, w_max=1.5, a_max=1.0, alpha_max=3.0)


@attrs.frozen
class Tick:
    t: float
    cmd: Command
    pose: Pose


def no_peds(t: float) -> dict[str, tuple[float, float]]:
    return {}


def still(**peds: tuple[float, float]) -> Peds:
    return lambda t: dict(peds)


def integrate(pose: Pose, cmd: Command) -> Pose:
    x, y, yaw = pose
    return (
        x + (cmd.vx * math.cos(yaw) - cmd.vy * math.sin(yaw)) * DT,
        y + (cmd.vx * math.sin(yaw) + cmd.vy * math.cos(yaw)) * DT,
        yaw + cmd.wz * DT,
    )


def drive(controller: Controller, pose: Pose, *, seconds: float = 60.0, peds: Peds = no_peds, t0: float = 0.0, until_done: bool = True) -> list[Tick]:
    trace: list[Tick] = []
    for i in range(round(seconds / DT)):
        t = t0 + i * DT
        sample = Sample(t=t, robots={"robot": pose}, peds=peds(t))
        cmd = controller.step(sample, {}, DT)
        trace.append(Tick(t, cmd, pose))
        pose = integrate(pose, cmd)
        if until_done and controller.done:
            break
    return trace


def final_pose(trace: list[Tick]) -> Pose:
    return integrate(trace[-1].pose, trace[-1].cmd)


def at(trace: list[Tick], t: float) -> Tick:
    return min(trace, key=lambda tick: abs(tick.t - t))


def mobile(block: dict) -> MobileRef:
    ref = Ref.parse({"mobile": block}).mobile
    assert ref is not None
    return ref


def build(block: dict, limits: Limits = DIFF, base: Path | None = None) -> Controller:
    ref = mobile(block)
    track = Track.load(base / ref.track) if base is not None and ref.track is not None else None
    return Controller(ref, limits, track)


def started(block: dict, start: Pose, goal: Pose | None, limits: Limits = DIFF, base: Path | None = None, yaw_tolerance: float | None = None) -> Controller:
    controller = build(block, limits, base)
    controller.begin(start, goal, 0.0, yaw_tolerance)
    return controller


def test_straight_path_reaches_goal_and_reports_done() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (5.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0))
    x, y, _ = final_pose(trace)
    assert controller.done
    assert math.hypot(x - 5.0, y) < 0.2
    assert controller.step(Sample(t=99.0, robots={"robot": (x, y, 0.0)}), {}, DT) == Command()


def test_done_controller_commands_zero_until_begin() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    drive(controller, (0.0, 0.0, 0.0))
    tail = drive(controller, (1.0, 0.0, 0.0), seconds=1.0, t0=50.0, until_done=False)
    assert all(tick.cmd == Command() for tick in tail)


def test_path_without_points_or_goal_is_done_at_once() -> None:
    controller = started({}, (0.0, 0.0, 0.0), None)
    assert controller.done


def test_speed_never_exceeds_cruise() -> None:
    controller = started({"speed": 0.4}, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert max(tick.cmd.vx for tick in trace) <= 0.4 + 1e-9
    assert max(tick.cmd.vx for tick in trace) > 0.35


def test_speed_never_exceeds_v_max() -> None:
    controller = started({"speed": 3.0}, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert max(tick.cmd.vx for tick in trace) <= DIFF.v_max + 1e-9
    assert max(tick.cmd.vx for tick in trace) > 0.95


def test_speed_changes_by_at_most_a_max_dt_per_step() -> None:
    script = {"speed": 0.8, "events": [{"at": 3.0, "do": [{"stop": 1.0}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (8.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0))
    speeds = [0.0] + [tick.cmd.vx for tick in trace]
    steps = [abs(b - a) for a, b in zip(speeds, speeds[1:], strict=False)]
    assert max(steps) <= DIFF.a_max * DT + 1e-9
    assert max(steps) > 0.9 * DIFF.a_max * DT


def test_at_event_speed_action_changes_the_cruise() -> None:
    script = {"speed": 0.4, "events": [{"at": 2.0, "do": [{"speed": 0.9}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (30.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=8.0, until_done=False)
    assert max(tick.cmd.vx for tick in trace if tick.t < 2.0) <= 0.4 + 1e-9
    assert at(trace, 6.0).cmd.vx == pytest.approx(0.9)


def test_when_within_stop_holds_zero_then_resumes() -> None:
    script = {"speed": 0.5, "events": [{"when": "robot within 1.0 of ped_0", "do": [{"stop": 3.0}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), peds=still(ped_0=(3.0, 0.0)), seconds=40.0)
    fired = controller.fired[0].t
    held = [tick for tick in trace if fired + 0.6 <= tick.t <= fired + 2.9]
    assert held
    assert all(tick.cmd == Command() for tick in held)
    assert len({tick.pose[:2] for tick in held}) == 1
    assert at(trace, fired + 3.8).cmd.vx > 0.3
    assert controller.done


def test_stop_until_holds_until_pedestrian_moved_away() -> None:
    script = {
        "speed": 0.5,
        "events": [
            {
                "when": "robot within 1.5 of ped_0",
                "do": [{"stop": {"until": {"not": {"subject": "robot", "near": "ped_0", "radius": 1.5}}}}],
            }
        ],
    }
    controller = started(script, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0))

    def walker(t: float) -> dict[str, tuple[float, float]]:
        return {"ped_0": (2.0, 0.0) if t < 8.0 else (2.0, 10.0)}

    trace = drive(controller, (0.0, 0.0, 0.0), peds=walker, seconds=40.0)
    held = [tick for tick in trace if controller.fired[0].t + 0.7 <= tick.t < 8.0]
    assert held
    assert all(tick.cmd == Command() for tick in held)
    assert at(trace, 9.5).cmd.vx > 0.3
    assert controller.done


def zero_runs(trace: list[Tick]) -> list[float]:
    runs: list[float] = []
    start: float | None = None
    moved = False
    for tick in trace:
        if tick.cmd.vx != 0.0:
            moved = True
            if start is not None:
                runs.append(tick.t - start)
                start = None
        elif moved and start is None:
            start = tick.t
    return runs


def test_stop_go_stop_stutter_holds_each_stop_after_braking() -> None:
    script = {"speed": 0.5, "events": [{"at": 2.0, "do": [{"stop": 0.6}, {"go": 0.8}, {"stop": 0.6}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (30.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=8.0, until_done=False)
    assert at(trace, 1.9).cmd.vx == pytest.approx(0.5)
    runs = zero_runs(trace)
    assert len(runs) == 2
    assert all(run == pytest.approx(0.6, abs=1.5 * DT) for run in runs)
    assert at(trace, 7.5).cmd.vx == pytest.approx(0.5)


def test_timed_stop_from_cruise_holds_zero_for_its_full_seconds() -> None:
    script = {"speed": 0.8, "events": [{"at": 2.0, "do": [{"stop": 2.0}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (30.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=8.0, until_done=False)
    assert zero_runs(trace) == [pytest.approx(2.0, abs=1.5 * DT)]


def test_offset_away_from_pedestrian_on_the_left_moves_right_of_path() -> None:
    script = {"speed": 0.6, "events": [{"at": 1.0, "do": [{"offset": 0.8, "away": "ped_0", "over": 1.0}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (12.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), peds=still(ped_0=(4.0, 1.0)), seconds=60.0)
    assert min(tick.pose[1] for tick in trace) < -0.5
    assert max(tick.pose[1] for tick in trace) < 0.1


def test_offset_toward_pedestrian_on_the_left_moves_left_of_path() -> None:
    script = {"speed": 0.6, "events": [{"at": 1.0, "do": [{"offset": 0.8, "toward": "ped_0", "over": 1.0}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (12.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), peds=still(ped_0=(4.0, 1.0)), seconds=60.0)
    assert max(tick.pose[1] for tick in trace) > 0.5
    assert min(tick.pose[1] for tick in trace) > -0.1


def test_offset_zero_returns_to_the_path() -> None:
    script = {
        "speed": 0.6,
        "events": [
            {"at": 1.0, "do": [{"offset": 0.8, "away": "ped_0", "over": 1.0}]},
            {"at": 8.0, "do": [{"offset": 0, "over": 1.0}]},
        ],
    }
    controller = started(script, (0.0, 0.0, 0.0), (14.0, 0.0, 0.0))
    trace = drive(controller, (0.0, 0.0, 0.0), peds=still(ped_0=(4.0, 1.0)), seconds=60.0)
    assert at(trace, 7.5).pose[1] < -0.5
    assert all(abs(tick.pose[1]) < 0.1 for tick in trace if 15.0 <= tick.t)


def test_start_frame_places_points_forward_and_left_of_the_start_pose() -> None:
    controller = started({"path": {"frame": "start", "points": [[2.0, 1.0]]}}, (1.0, 2.0, math.pi / 2), None)
    (x0, y0), (x1, y1) = controller.path
    assert (x0, y0) == (1.0, 2.0)
    assert (x1, y1) == pytest.approx((0.0, 4.0))


def test_goal_frame_places_points_along_and_left_of_the_start_goal_line() -> None:
    controller = started({"path": {"frame": "goal", "points": [[2.0, 1.0]]}}, (0.0, 0.0, 0.0), (0.0, 4.0, 0.0))
    assert controller.path[1] == pytest.approx((-1.0, 2.0))
    assert controller.path[-1] == (0.0, 4.0)


def test_goal_frame_along_the_x_axis() -> None:
    controller = started({"path": {"frame": "goal", "points": [[2.0, 1.0]]}}, (0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    assert controller.path == ((0.0, 0.0), pytest.approx((2.0, 1.0)), (4.0, 0.0))


def test_world_frame_path_is_followed_through_its_points_to_the_goal() -> None:
    script = {"speed": 0.6, "path": {"frame": "world", "points": [[3.0, 0.0], [3.0, 3.0]]}}
    controller = started(script, (0.0, 0.0, 0.0), (6.0, 3.0, 0.0))
    assert controller.path == ((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (6.0, 3.0))
    trace = drive(controller, (0.0, 0.0, 0.0))
    x, y, _ = final_pose(trace)
    assert controller.done
    assert math.hypot(x - 6.0, y - 3.0) < 0.2


def test_goal_frame_path_without_a_goal_raises() -> None:
    controller = build({"path": {"frame": "goal", "points": [[1.0, 0.0]]}})
    with pytest.raises(ValueError, match="needs a goal"):
        controller.begin((0.0, 0.0, 0.0), None, 0.0)


def test_retarget_after_done_drives_to_the_new_goal() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    first = drive(controller, (0.0, 0.0, 0.0))
    assert controller.done
    pose = final_pose(first)
    controller.retarget((2.0, 3.0, 0.0))
    assert not controller.done
    second = drive(controller, pose, t0=first[-1].t + DT)
    x, y, _ = final_pose(second)
    assert controller.done
    assert math.hypot(x - 2.0, y - 3.0) < 0.2


def test_holonomic_limits_produce_bounded_lateral_motion() -> None:
    limits = Limits(v_max=1.0, w_max=1.5, a_max=1.0, alpha_max=3.0, holonomic=True, vy_max=0.3)
    controller = started({"speed": 0.8}, (0.0, 0.0, 0.0), (4.0, 3.0, 0.0), limits)
    trace = drive(controller, (0.0, 0.0, 0.0))
    lateral = [abs(tick.cmd.vy) for tick in trace]
    assert max(lateral) > 0.02
    assert max(lateral) <= 0.3 + 1e-9
    assert max(tick.cmd.vx for tick in trace) <= limits.v_max + 1e-9
    x, y, _ = final_pose(trace)
    assert controller.done
    assert math.hypot(x - 4.0, y - 3.0) < 0.2


def write_walk(directory: Path, speed: float, seconds: int) -> None:
    rows = ["t,x,y,yaw"] + [f"{float(t)},{speed * t},0.0,0.0" for t in range(seconds + 1)]
    (directory / "walk.csv").write_text("\n".join(rows) + "\n")


def test_track_arc_timing_follows_the_tracks_own_speed(tmp_path: Path) -> None:
    write_walk(tmp_path, 0.4, 10)
    controller = started({"track": "walk.csv", "timing": "arc", "speed": 2.0}, (0.0, 0.0, 0.0), None, base=tmp_path)
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert max(tick.cmd.vx for tick in trace) <= 0.4 + 1e-9
    assert at(trace, 5.0).cmd.vx == pytest.approx(0.4)
    assert controller.done
    assert final_pose(trace)[0] == pytest.approx(4.0, abs=0.2)


def test_track_arc_timing_is_capped_by_v_max(tmp_path: Path) -> None:
    write_walk(tmp_path, 2.0, 5)
    controller = started({"track": "walk.csv"}, (0.0, 0.0, 0.0), None, base=tmp_path)
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert max(tick.cmd.vx for tick in trace) <= DIFF.v_max + 1e-9


def test_track_time_timing_keeps_pace_with_the_track(tmp_path: Path) -> None:
    write_walk(tmp_path, 0.4, 10)
    controller = started({"track": "walk.csv", "timing": "time"}, (0.0, 0.0, 0.0), None, base=tmp_path)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=8.0, until_done=False)
    assert at(trace, 6.0).pose[0] == pytest.approx(0.4 * 6.0, abs=0.3)
    assert at(trace, 6.0).cmd.vx == pytest.approx(0.4, abs=0.1)


def stutter_run() -> list[Command]:
    script = {
        "speed": 0.7,
        "events": [
            {"when": "robot within 2.0 of ped_0", "do": [{"stop": 0.6}, {"go": 0.8}, {"offset": 0.5, "away": "ped_0"}, {"stop": 0.6}]},
            {"at": 4.0, "do": [{"speed": 0.4}]},
        ],
    }
    controller = started(script, (0.0, 0.0, 0.0), (8.0, 0.0, 0.0))
    return [tick.cmd for tick in drive(controller, (0.0, 0.0, 0.0), peds=still(ped_0=(3.0, 0.5)))]


def test_identical_runs_give_identical_command_sequences() -> None:
    first, second = stutter_run(), stutter_run()
    assert len(first) > 100
    assert first == second


def test_fired_records_each_event_once_with_its_index() -> None:
    script = {
        "speed": 0.5,
        "events": [
            {"when": "robot within 50.0 of ped_0", "do": [{"speed": 0.6}]},
            {"at": 1.0, "do": [{"speed": 0.7}]},
        ],
    }
    controller = started(script, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0))
    drive(controller, (0.0, 0.0, 0.0), peds=still(ped_0=(3.0, 0.0)), seconds=30.0, until_done=False)
    assert [fired.index for fired in controller.fired] == [0, 1]
    assert controller.fired[0].t == 0.0
    assert controller.fired[1].t == pytest.approx(1.0)
    assert controller.fired[1].text == "at 1"


def test_begin_clears_fired_events() -> None:
    script = {"events": [{"at": 0.0, "do": [{"speed": 0.6}]}]}
    controller = started(script, (0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
    drive(controller, (0.0, 0.0, 0.0), seconds=1.0, until_done=False)
    assert len(controller.fired) == 1
    controller.begin((0.0, 0.0, 0.0), (3.0, 0.0, 0.0), 10.0)
    assert controller.fired == ()


def test_fired_records_are_events_fired_values() -> None:
    controller = started({"events": [{"at": 0.0, "do": [{"speed": 0.6}]}]}, (0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
    drive(controller, (0.0, 0.0, 0.0), seconds=0.5, until_done=False)
    assert controller.fired == (Fired(0.0, 0, "at 0"),)


def test_events_start_relative_to_the_begin_time() -> None:
    controller = Controller(mobile({"speed": 0.5, "events": [{"at": 2.0, "do": [{"speed": 0.9}]}]}), DIFF)
    controller.begin((0.0, 0.0, 0.0), (30.0, 0.0, 0.0), 100.0)
    drive(controller, (0.0, 0.0, 0.0), seconds=4.0, t0=100.0, until_done=False)
    assert controller.fired[0].t == pytest.approx(102.0)


def test_track_block_without_a_loaded_track_is_rejected() -> None:
    with pytest.raises(ValueError, match="loaded track"):
        Controller(mobile({"track": "walk.csv"}), DIFF)


def test_progress_and_clock_follow_the_path() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    assert controller.progress == 0.0
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert controller.progress == 1.0
    assert controller.clock == pytest.approx(trace[-1].t, abs=DT)


HOLONOMIC = Limits(v_max=1.0, w_max=1.5, a_max=1.0, alpha_max=3.0, holonomic=True, vy_max=0.5)


def yaw_error(pose: Pose, goal_yaw: float) -> float:
    return abs(math.atan2(math.sin(goal_yaw - pose[2]), math.cos(goal_yaw - pose[2])))


def test_final_heading_turns_in_place_to_the_goal_yaw_within_half_the_tolerance() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (3.0, 0.0, 1.571), yaw_tolerance=0.2)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=90.0)
    x, y, yaw = final_pose(trace)
    assert controller.done
    assert math.hypot(x - 3.0, y) < 0.2
    assert yaw_error((x, y, yaw), 1.571) < 0.1
    assert controller.step(Sample(t=99.0, robots={"robot": (x, y, yaw)}), {}, DT) == Command()


def test_final_heading_respects_the_angular_limits() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (1.0, 0.0, 3.0), yaw_tolerance=0.1)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=90.0)
    turns = [tick.cmd.wz for tick in trace]
    assert max(abs(w) for w in turns) <= DIFF.w_max + 1e-9
    steps = [abs(b - a) for a, b in zip([0.0, *turns], turns, strict=False)]
    assert max(steps) <= DIFF.alpha_max * DT + 1e-9
    assert controller.done


def test_final_heading_turns_the_short_way_round() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 3.0), (1.0, 0.0, -3.0), yaw_tolerance=0.1)
    trace = drive(controller, (0.0, 0.0, 3.0), seconds=90.0)
    assert yaw_error(final_pose(trace), -3.0) < 0.05
    assert controller.done


def test_final_heading_also_turns_holonomic_robots() -> None:
    controller = started({"speed": 0.8}, (0.0, 0.0, 0.0), (3.0, 0.0, -1.2), HOLONOMIC, yaw_tolerance=0.2)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=90.0)
    assert controller.done
    assert yaw_error(final_pose(trace), -1.2) < 0.1
    assert max(abs(tick.cmd.vy) for tick in trace[-20:]) < 0.05


def test_without_a_yaw_tolerance_the_goal_yaw_is_ignored() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (3.0, 0.0, 2.0))
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert controller.done
    assert yaw_error(final_pose(trace), 0.0) < 0.1


def test_the_turn_tolerance_has_a_floor_of_one_degree() -> None:
    controller = started({}, (0.0, 0.0, 0.0), (0.0, 0.0, 0.5), yaw_tolerance=0.001)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=60.0)
    assert controller.done
    assert yaw_error(final_pose(trace), 0.5) < math.radians(1.0) + 1e-9


def test_a_robot_already_at_the_goal_still_turns_to_its_yaw() -> None:
    controller = started({}, (2.0, 1.0, 0.0), (2.0, 1.0, 1.0), yaw_tolerance=0.2)
    assert not controller.done
    trace = drive(controller, (2.0, 1.0, 0.0), seconds=60.0)
    assert controller.done
    assert yaw_error(final_pose(trace), 1.0) < 0.1
    assert all(abs(tick.cmd.vx) < 1e-9 for tick in trace)


def test_a_robot_already_at_the_goal_with_the_right_yaw_is_done_at_once() -> None:
    controller = started({}, (2.0, 1.0, 1.0), (2.0, 1.0, 1.0), yaw_tolerance=0.2)
    controller.step(Sample(t=0.0, robots={"robot": (2.0, 1.0, 1.0)}), {}, DT)
    assert controller.done


def test_a_track_without_a_goal_skips_the_final_heading(tmp_path: Path) -> None:
    write_walk(tmp_path, 0.4, 5)
    controller = started({"track": "walk.csv"}, (0.0, 0.0, 0.0), None, base=tmp_path, yaw_tolerance=0.2)
    trace = drive(controller, (0.0, 0.0, 0.0))
    assert controller.done
    assert yaw_error(final_pose(trace), 1.5) > 1.0


def test_a_track_with_a_goal_turns_to_the_goal_yaw_at_its_end(tmp_path: Path) -> None:
    write_walk(tmp_path, 0.4, 5)
    controller = started({"track": "walk.csv"}, (0.0, 0.0, 0.0), (2.0, 0.0, 1.5), base=tmp_path, yaw_tolerance=0.2)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=90.0)
    assert controller.done
    assert yaw_error(final_pose(trace), 1.5) < 0.1


def test_retarget_updates_the_final_heading() -> None:
    controller = started({"speed": 0.5}, (0.0, 0.0, 0.0), (2.0, 0.0, 1.0), yaw_tolerance=0.2)
    trace = drive(controller, (0.0, 0.0, 0.0), seconds=90.0)
    assert controller.done
    controller.retarget((2.0, 0.0, -1.0))
    assert not controller.done
    again = drive(controller, final_pose(trace), seconds=90.0, t0=200.0)
    assert controller.done
    assert yaw_error(final_pose(again), -1.0) < 0.1
