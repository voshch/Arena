from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest

pytest.importorskip("arena_mcp")
pytest.importorskip("rclpy")

import arena_mcp.core.ros as ros_core
from arena_mcp.core import ENVS_TOPIC, ROS, current_episode, episode_records
from arena_runtime_msgs.msg import EnvRegistry, EpisodeRecord
from arena_runtime_msgs.srv import ResetEpisode
from std_msgs.msg import Bool

from arena_runtime.env import episode_mcp as episode

from arena_runtime.testing.env_peer import ENV, fqn

PATIENCE_S = 60.0


class _Clock:
    """A `time` for the code under test that moves only when the test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


async def _until(condition: Callable[[], object]) -> None:
    async with asyncio.timeout(PATIENCE_S):
        while not condition():
            await asyncio.sleep(0.01)


async def _rediscovered() -> None:
    """Return once a restarted server has the env's services and every latched topic but its episode records."""
    assert await ROS.ready(ResetEpisode, f"{fqn(ENV)}/lifecycle/reset_episode", timeout=PATIENCE_S)
    await ROS.latest(EnvRegistry, ENVS_TOPIC, timeout=PATIENCE_S)
    await ROS.latest(Bool, f"{fqn(ENV)}/state/resetting", timeout=PATIENCE_S)
    await ROS.latest(EpisodeRecord, f"{fqn(ENV)}/state/queue", timeout=PATIENCE_S)


@pytest.fixture()
def replayed(run, peers):
    first = peers.humansim.episode_id
    peers.humansim.burst([EpisodeRecord.SUCCESS, EpisodeRecord.FAILED, EpisodeRecord.SKIPPED])
    run(ROS.shutdown())
    run(ROS.node())
    run(_rediscovered())
    return first


@pytest.fixture()
def after_replay(replayed, monkeypatch) -> Callable[[Awaitable[object]], Awaitable[object]]:
    """Run a call on a cold episode cache whose replay goes quiet only once all of it arrived."""
    clock = _Clock()
    monkeypatch.setattr(ros_core, "time", clock)
    monkeypatch.setattr(episode, "FIRST_TIMEOUT_S", PATIENCE_S)

    async def run_call(call: Awaitable[object]) -> object:
        task = asyncio.ensure_future(call)
        cache = await episode_records(fqn(ENV))
        await _until(lambda: cache.last is not None and cache.last.episode_id == replayed + 3)
        clock.now += ros_core.DDS_HEARTBEAT_S + ros_core.REPLAY_QUIET_S
        return await asyncio.wait_for(task, PATIENCE_S)

    return run_call


def test_current_on_a_cold_cache_is_the_newest_record_of_the_replay(run, replayed, after_replay):
    current = run(after_replay(episode.episode_current(env_id=ENV)))
    assert current["current"]["episode_id"] == replayed + 3
    assert current["current"]["outcome"] == "running"
    assert run(current_episode(fqn(ENV))).episode_id == replayed + 3


def test_history_lists_every_replayed_episode_newest_first_with_its_final_outcome(run, replayed, after_replay):
    history = run(after_replay(episode.episode_history(env_id=ENV, limit=4)))
    assert [(entry["episode_id"], entry["outcome"]) for entry in history] == [(replayed + 3, "running"), (replayed + 2, "skipped"), (replayed + 1, "failed"), (replayed, "success")]


def test_reset_after_a_replay_waits_for_the_episode_after_the_newest(run, peers, replayed, after_replay):
    reset = run(after_replay(episode.episode_reset(env_id=ENV)))
    assert reset["episode_id"] == replayed + 4
    assert peers.humansim.episode_id == replayed + 4
