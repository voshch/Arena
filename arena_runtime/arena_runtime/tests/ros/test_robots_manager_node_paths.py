from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("rclpy")


def test_provide_node_paths_lets_a_cancelled_launch_propagate_and_stops_its_poller():
    from world_rig import environment_on_dummy

    from arena_runtime.env.robot_manager.robots_manager import RobotsManager
    from arena_runtime.testing.env_host import env_host, release_node

    paths: set[str] = set()
    pollers: list[asyncio.Task] = []

    async def scenario() -> bool:
        node = env_host("node_paths_probe")
        try:
            robots_manager = RobotsManager(node=node, environment_manager=await environment_on_dummy(node))

            async def launch() -> None:
                with robots_manager.provide_node_paths(paths) as poller:
                    pollers.append(poller)
                    await asyncio.sleep(60)

            task = asyncio.create_task(launch())
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0)
            return pollers[0].cancelled()
        finally:
            release_node(node)

    assert asyncio.run(scenario())
    assert "/node_paths_probe" in paths
