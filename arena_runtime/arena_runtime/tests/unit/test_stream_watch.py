"""Streams a robot needs going silent, on the sim and the wall clock."""

from __future__ import annotations

import pytest

from arena_runtime.env.stream_watch import PLAN_STALE, DriveWatch, Now, PlanWatch, PoseWatch

LIMIT = 10.0
ORIGIN = (0.0, 0.0, 0.0)


def _drive(watch: DriveWatch, until: float, velocity: tuple[float, float], *, poses: object = ORIGIN, blocked: bool = False, rtf: float = 1.0) -> str | None:
    """Commands at 10 Hz and one check per 0.5 wall s, the first fault found."""
    tick = 0.1
    due = 0.0
    for i in range(int(until / tick)):
        sim = i * tick
        watch.command(velocity, sim)
        if sim / rtf >= due:
            due += 0.5
            pose = poses(sim) if callable(poses) else poses
            if (fault := watch.fault(pose, Now(sim, sim / rtf), LIMIT, blocked=lambda: blocked)) is not None:
                return fault
    return None


def test_a_pose_whose_stamp_stands_still_is_a_fault() -> None:
    watch = PoseWatch()
    assert watch.fault(1, Now(0.0, 0.0), LIMIT) is None
    assert watch.fault(1, Now(9.0, 9.0), LIMIT) is None
    assert watch.fault(1, Now(10.5, 10.5), LIMIT) is not None


def test_a_missing_pose_is_a_fault() -> None:
    watch = PoseWatch()
    watch.restart(Now(0.0, 0.0))
    assert watch.fault(None, Now(10.5, 10.5), LIMIT) is not None


def test_a_pose_that_keeps_coming_is_none() -> None:
    watch = PoseWatch()
    assert all(watch.fault(t, Now(float(t), float(t)), LIMIT) is None for t in range(1, 60))


def test_a_stalled_sim_is_no_silence() -> None:
    watch = PoseWatch()
    watch.fault(1, Now(3.0, 0.0), LIMIT)
    assert watch.fault(1, Now(3.0, 600.0), LIMIT) is None


def test_a_fast_sim_gets_the_wall_floor() -> None:
    watch = PoseWatch()
    watch.fault(1, Now(0.0, 0.0), LIMIT)
    assert watch.fault(1, Now(30.0, 4.0), LIMIT) is None
    assert watch.fault(1, Now(45.0, 6.0), LIMIT) is not None


def test_plans_to_the_previous_goal_are_silence() -> None:
    watch = PlanWatch()
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    watch.plan((5.2, 0.1), Now(1.0, 1.0))
    watch.aim((-5.0, 0.0), Now(2.0, 2.0))
    for t in range(3, 14):
        watch.plan((5.2, 0.1), Now(float(t), float(t)))
    fault = watch.fault(Now(13.0, 13.0), LIMIT)
    assert fault is not None
    assert "(5.20, 0.10)" in fault
    assert "(-5.00, 0.00)" in fault


def test_a_late_plan_to_the_old_goal_is_forgiven_by_one_to_the_new() -> None:
    watch = PlanWatch()
    watch.aim((-5.0, 0.0), Now(0.0, 0.0))
    watch.plan((5.0, 0.0), Now(0.1, 0.1))
    watch.plan((-4.6, 0.2), Now(9.0, 9.0))
    assert watch.fault(Now(18.0, 18.0), LIMIT) is None


def test_a_refused_plan_request_is_an_answer() -> None:
    watch = PlanWatch()
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    for t in range(1, 60):
        watch.refused(Now(float(t), float(t)))
        assert watch.fault(Now(float(t), float(t)), LIMIT) is None
    assert watch.fault(Now(60.0, 60.0), LIMIT, ended=True) is None


@pytest.mark.parametrize(("heard", "faulted"), [(False, True), (True, False)])
def test_an_ended_fast_episode_needs_one_answer(heard: bool, faulted: bool) -> None:
    watch = PlanWatch()
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    if heard:
        watch.plan((5.0, 0.0), Now(1.0, 0.1))
    assert watch.fault(Now(24.0, 3.0), LIMIT) is None
    assert (watch.fault(Now(24.0, 3.0), LIMIT, ended=True) is not None) is faulted


def test_the_only_plan_of_a_robot_that_plans_once_counts_when_it_comes_before_the_goal_is_aimed_at() -> None:
    watch = PlanWatch(replans=False)
    watch.restart(Now(0.0, 0.0))
    watch.plan((5.1, 0.0), Now(0.1, 0.1))
    watch.aim((5.0, 0.0), Now(0.2, 0.2))
    assert watch.fault(Now(30.0, 30.0), LIMIT) is None
    assert watch.fault(Now(30.0, 30.0), LIMIT, ended=True) is None


def test_a_plan_from_before_the_restart_does_not_count_for_the_next_goal() -> None:
    watch = PlanWatch(replans=False)
    watch.plan((5.0, 0.0), Now(0.0, 0.0))
    watch.restart(Now(1.0, 1.0))
    watch.aim((5.0, 0.0), Now(1.1, 1.1))
    assert watch.fault(Now(30.0, 30.0), LIMIT) is not None


def test_a_goal_without_a_plan_does_not_blame_the_plan_of_the_goal_before() -> None:
    watch = PlanWatch(replans=False)
    watch.restart(Now(0.0, 0.0))
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    watch.plan((5.0, 0.0), Now(0.1, 0.1))
    watch.aim((-5.0, 0.0), Now(2.0, 2.0))
    assert watch.fault(Now(30.0, 30.0), LIMIT) == f"no global plan to its goal for {LIMIT:.0f} sim s"


def test_one_plan_is_enough_without_replanning() -> None:
    watch = PlanWatch(replans=False)
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    assert watch.fault(Now(10.5, 10.5), LIMIT) is not None
    watch.plan((5.0, 0.0), Now(11.0, 11.0))
    assert watch.fault(Now(60.0, 60.0), LIMIT) is None
    watch.aim((-5.0, 0.0), Now(61.0, 61.0))
    assert watch.fault(Now(72.0, 72.0), LIMIT) is not None


def test_a_robot_that_stands_at_its_goal_needs_no_plan_until_the_next_goal() -> None:
    watch = PlanWatch(replans=False)
    watch.aim((0.0, 0.0), Now(0.0, 0.0))
    watch.arrived()
    assert watch.fault(Now(60.0, 60.0), LIMIT) is None
    assert watch.fault(Now(60.0, 60.0), LIMIT, ended=True) is None
    watch.aim((5.0, 0.0), Now(61.0, 61.0))
    assert watch.fault(Now(72.0, 72.0), LIMIT) is not None


def test_a_replanning_robot_that_stands_at_its_goal_still_needs_its_plans() -> None:
    watch = PlanWatch()
    watch.aim((0.0, 0.0), Now(0.0, 0.0))
    watch.arrived()
    assert watch.fault(Now(11.0, 11.0), LIMIT) is not None


def test_a_stream_of_plans_that_stops_is_stale() -> None:
    watch = PlanWatch()
    assert watch.stale(Now(100.0, 1.0), PLAN_STALE) is None
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    assert watch.stale(Now(2.0, 0.1), PLAN_STALE) is None
    assert watch.stale(Now(6.0, 0.1), PLAN_STALE) == 6.0
    watch.plan((5.0, 0.0), Now(7.0, 0.2))
    assert watch.stale(Now(9.0, 0.3), PLAN_STALE) is None
    watch.refused(Now(9.5, 0.3))
    assert watch.stale(Now(12.0, 0.4), PLAN_STALE) is None
    assert watch.stale(Now(14.5, 0.5), PLAN_STALE) == 5.0


def test_plans_that_stopped_before_the_goal_are_stale_after_it() -> None:
    watch = PlanWatch()
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    watch.plan((5.0, 0.0), Now(1.0, 0.1))
    watch.aim(None, Now(6.0, 0.5))
    assert watch.stale(Now(60.0, 5.0), PLAN_STALE) == 5.0
    watch.restart(Now(61.0, 5.1))
    assert watch.stale(Now(70.0, 6.0), PLAN_STALE) is None
    watch.aim((5.0, 0.0), Now(70.0, 6.0))
    watch.plan((5.0, 0.0), Now(75.5, 6.4))
    watch.aim(None, Now(76.0, 6.5))
    assert watch.stale(Now(90.0, 8.0), PLAN_STALE) is None


def test_a_planner_that_plans_once_is_never_stale() -> None:
    watch = PlanWatch(replans=False)
    watch.aim((5.0, 0.0), Now(0.0, 0.0))
    watch.plan((5.0, 0.0), Now(1.0, 0.1))
    assert watch.stale(Now(60.0, 60.0), PLAN_STALE) is None


def test_no_goal_needs_no_plan() -> None:
    watch = PlanWatch()
    watch.aim(None, Now(0.0, 0.0))
    assert watch.fault(Now(100.0, 100.0), LIMIT, ended=True) is None


def test_commands_without_motion_are_a_fault() -> None:
    fault = _drive(DriveWatch(), 20.0, (0.5, 0.0))
    assert fault is not None
    assert "not moved" in fault


def test_a_planner_that_stands_still_is_none() -> None:
    assert _drive(DriveWatch(), 120.0, (0.0, 0.0)) is None


def test_a_robot_held_by_something_near_is_none() -> None:
    assert _drive(DriveWatch(), 120.0, (0.5, 0.0), blocked=True) is None


def test_a_robot_that_drives_is_none() -> None:
    assert _drive(DriveWatch(), 120.0, (0.5, 0.0), poses=lambda t: (0.5 * t, 0.0, 0.0)) is None


def test_commands_back_and_forth_cancel_out() -> None:
    watch = DriveWatch()
    for i in range(600):
        sim = i * 0.1
        watch.command((0.5 if i % 2 else -0.5, 0.0), sim)
        assert watch.fault(ORIGIN, Now(sim, sim), LIMIT, blocked=lambda: False) is None


def test_a_command_is_held_for_half_a_second_at_most() -> None:
    watch = DriveWatch()
    watch.fault(ORIGIN, Now(0.0, 0.0), LIMIT, blocked=lambda: False)
    watch.command((0.5, 0.0), 0.0)
    watch.command((0.0, 0.0), 30.0)
    assert watch.fault(ORIGIN, Now(30.0, 30.0), LIMIT, blocked=lambda: False) is None
