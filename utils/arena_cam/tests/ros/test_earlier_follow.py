"""Shots and stills from a new process while an earlier one left the stand-in sim viewport following a robot."""

from __future__ import annotations

import subprocess
import sys

import pytest
import rclpy
from standin import Runtime


@pytest.fixture(autouse=True)
def _rclpy():
    rclpy.init()
    yield
    rclpy.shutdown()


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, timeout=120, check=False)


@pytest.mark.parametrize(
    ("shot", "references"),
    [
        (("hold", "duration=0.2"), ["world"]),
        (("look",), ["world"]),
        (("track", "entity=env_0/jackal/base_link"), ["env_0/jackal/base_link"]),
        (("latch",), ["latched"]),
        (("cutaway", "depth=1"), []),
    ],
)
def test_a_shot_leaves_an_earlier_follow_only_when_it_sends_world_poses(shot: tuple[str, ...], references: list[str]) -> None:
    with Runtime() as runtime:
        runtime.reference = "env_0/turtlebot/base_link"
        done = _run("arena_cam.cli", *shot, "--sim")
    assert done.returncode == 0, done.stderr
    assert runtime.references == references


def test_a_still_without_a_view_asks_for_one_and_films_nothing() -> None:
    with Runtime() as runtime:
        runtime.reference = "env_0/turtlebot/base_link"
        done = _run("arena_mcp", "call", "view_capture")
    assert done.returncode != 0
    assert "unknown to this process" in done.stdout + done.stderr
    assert runtime.captures == []
    assert runtime.references == []
