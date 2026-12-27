"""An env driven by a caller hands an unusable env to that caller as FATAL and does not give itself up."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_runtime_msgs.msg")


def test_an_unusable_driven_env_is_fatal_for_the_caller_and_gives_nothing_up(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_bringup.constants import GAVE_UP_REASON
    from arena_runtime_msgs.action import RunEpisode
    from arena_runtime_msgs.msg import ShutdownRequest

    from arena_runtime.env.episode_node import EnvUnusable
    from arena_runtime.testing.env_host import episode_on_dummy

    async def unusable(record: object) -> None:
        del record
        raise EnvUnusable("robots crashed")

    fake_task_layer.task.reset_robots = unusable
    heard: list[str] = []

    async def main() -> None:
        async with episode_on_dummy(on_taken=pytest.skip) as (env, rig):
            probe = rclpy_context.create_node("give_up_probe")
            probe.create_subscription(ShutdownRequest, "/arena/shutdown_request", lambda request: heard.append(request.reason), 10)
            rig.executor.add_node(probe)
            try:
                result = await asyncio.wait_for(env._run_episode(), 60.0)
                await asyncio.sleep(1.0)
            finally:
                rig.executor.remove_node(probe)
                probe.destroy_node()
            assert result.state == RunEpisode.Result.FATAL
            assert "robots crashed" in result.info
            assert not [reason for reason in heard if reason.startswith(GAVE_UP_REASON)]

    asyncio.run(main())
