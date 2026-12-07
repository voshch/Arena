from __future__ import annotations

import math

import numpy as np
from arena_runtime.env.robot_manager.follow_goal import FOLLOW, HOLD, SEEK, SPIN, FollowGoalStream
from arena_simulation_setup.shared.judge import Sample, WallGrid

DT = 0.1
OPEN = WallGrid(cells=np.zeros((400, 400), dtype=bool), origin=(0.0, 0.0), resolution=0.05)


def make(recovery: bool = True) -> FollowGoalStream:
    return FollowGoalStream(target="p", rule="standoff", noise=0.0, correlation=0.5, acceleration=0.5, standing_sigmas=2.0, delay=0.0, translation=0.2, rotation=math.radians(15.0), period=0.0, rng=np.random.default_rng(1), recovery=recovery)


def sample(t: float, ped: tuple[float, float] | None, walls: WallGrid | None = OPEN) -> Sample:
    peds = {} if ped is None else {"p": ped}
    return Sample(t=t, robots={}, peds=peds, field=lambda e, f: None, clips={}, walls=walls)


def walk(stream: FollowGoalStream, seconds: float = 4.0, speed: float = 1.0, start: float = 2.0) -> float:
    return walk_to(stream, seconds, speed, start)[0]


def walk_to(stream: FollowGoalStream, seconds: float = 4.0, speed: float = 1.0, start: float = 2.0) -> tuple[float, float]:
    t, last_x = 0.0, start
    while t < seconds:
        observed = stream.observe(sample(t, (start + speed * t, 5.0)), True)
        assert observed is not None
        last_x = observed.position[0]
        t += DT
    return t, last_x


def lose(stream: FollowGoalStream, t: float, walls: WallGrid | None = OPEN) -> float:
    stream.observe(sample(t, (0.0, 5.0), walls), False)
    return t + DT


def test_gated_loss_enters_seek_with_the_pushed_point() -> None:
    stream = make()
    t, last_x = walk_to(stream)
    t = lose(stream, t)
    assert stream.state == SEEK
    goal = stream.recovery_goal((0.0, 5.0, 0.0), t)
    x, y, yaw = goal.to_2d()
    assert 0.9 < x - last_x < 1.1 and abs(y - 5.0) < 0.1 and abs(yaw) < 0.1
    assert stream.recovery_goal((0.0, 5.0, 0.0), t + DT) is None


def test_push_is_capped_at_two_metres() -> None:
    stream = make()
    t, last_x = walk_to(stream, seconds=5.0, speed=3.0)
    lose(stream, t)
    x, _, _ = stream.recovery_goal((0.0, 5.0, 0.0), t).to_2d()
    assert 1.9 < x - last_x < 2.1


def test_seek_point_in_a_wall_snaps_to_the_nearest_free_cell() -> None:
    stream = make()
    t, last_x = walk_to(stream)
    cells = np.zeros((400, 400), dtype=bool)
    wall = WallGrid(cells=cells, origin=(0.0, 0.0), resolution=0.05)
    row, col = wall.cell(last_x + 1.0, 5.0)
    cells[row - 6 : row + 7, col - 6 : col + 7] = True
    t = lose(stream, t, wall)
    x, y, _ = stream.recovery_goal((0.0, 5.0, 0.0), t).to_2d()
    assert not wall.cells[wall.cell(x, y)]
    assert math.hypot(x - (last_x + 1.0), y - 5.0) <= 1.0


def test_seek_without_a_free_cell_uses_the_last_tracked_position() -> None:
    stream = make()
    t, last_x = walk_to(stream)
    full = WallGrid(cells=np.ones((400, 400), dtype=bool), origin=(0.0, 0.0), resolution=0.05)
    t = lose(stream, t, full)
    x, y, _ = stream.recovery_goal((0.0, 5.0, 0.0), t).to_2d()
    assert abs(x - last_x) < 1e-6 and abs(y - 5.0) < 1e-6


def test_seek_spins_only_on_arrival() -> None:
    stream = make()
    t = walk(stream)
    t = lose(stream, t)
    goal = stream.recovery_goal((0.0, 5.0, 0.0), t)
    x, y, _ = goal.to_2d()
    stream.recovery_goal((x - 0.3, y, 0.0), t + 0.5)
    assert stream.state == SPIN

    other = make()
    t = walk(other)
    t = lose(other, t)
    goal = other.recovery_goal((0.0, 5.0, 0.0), t)
    x, y, _ = goal.to_2d()
    other.recovery_goal((0.0, 5.0, 0.0), t + 4.0)
    assert other.state == SEEK
    other.recovery_goal((0.0, 5.0, 0.0), t + 5.1)
    assert other.state == SEEK
    other.recovery_goal((0.0, 5.0, 0.0), t + 9.9)
    assert other.state == SEEK
    other.recovery_goal((x, y, 0.0), t + 10.0)
    assert other.state == SPIN


def test_spin_steps_ninety_degrees_every_two_seconds() -> None:
    stream = make()
    t = walk(stream)
    t = lose(stream, t)
    goal = stream.recovery_goal((0.0, 5.0, 0.0), t)
    x, y, _ = goal.to_2d()
    stream.recovery_goal((x, y, 0.0), t + 6.0)
    assert stream.state == SPIN
    sends = []
    for k in range(80):
        goal = stream.recovery_goal((1.0, 2.0, 0.3), t + 6.0 + k * 0.1)
        if goal is not None:
            sends.append((t + 6.0 + k * 0.1, goal.to_2d()))
    assert len(sends) >= 3
    assert all(abs(s[1][2] - (0.3 + math.pi / 2)) < 1e-6 and s[1][:2] == (1.0, 2.0) for s in sends)
    assert all(abs((b[0] - a[0]) - 2.0) < 0.11 for a, b in zip(sends, sends[1:], strict=False))


def test_reacquisition_returns_to_follow_and_forces_the_next_goal() -> None:
    stream = make()
    t = walk(stream)
    t = lose(stream, t)
    assert stream.state == SEEK
    stream.observe(sample(t, (6.0, 5.0)), True)
    assert stream.state == FOLLOW
    observation = stream.observe(sample(t + DT, (6.0, 5.0)), True)
    assert stream.update((0.0, 0.0), observation, 1.2, t + DT) is not None
    assert stream.update((0.0, 0.0), observation, 1.2, t + 2 * DT) is None


def test_recovery_off_holds_and_sends_nothing() -> None:
    stream = make(recovery=False)
    t = walk(stream)
    lose(stream, t)
    assert stream.state == HOLD
    assert stream.recovery_goal((0.0, 5.0, 0.0), t + 1.0) is None


def test_a_missing_target_does_not_enter_seek() -> None:
    stream = make()
    t = walk(stream)
    stream.observe(sample(t, None), True)
    assert stream.state == FOLLOW
    stream.observe(sample(t + DT, None), False)
    assert stream.state == FOLLOW


def test_loss_before_the_first_observation_does_not_enter_seek() -> None:
    stream = make()
    lose(stream, 0.0)
    assert stream.state == FOLLOW
