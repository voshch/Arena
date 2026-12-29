from __future__ import annotations

import asyncio

import pytest
from arena_runtime.testing.env_peer import ENV, PLAIN_ENV, Peers, TaskModes, fqn

PATIENCE_S = 60.0


def _task_modes() -> TaskModes:
    import importlib

    from arena_runtime.env.task_layer import declare_mode_schemas, registered_modes

    from task_generator.tasks import layer

    for package in ("robots", "obstacles", "modules"):
        importlib.import_module(f"task_generator.tasks.{package}")
    modes = registered_modes(layer)
    return TaskModes(lambda node: declare_mode_schemas(layer, node), tuple(modes["robots"]), tuple(modes["obstacles"]), tuple(modes["modules"]))


@pytest.fixture(scope="module")
def loop(rclpy_context: object) -> asyncio.AbstractEventLoop:
    """One event loop for every test in the module, with the shared ROS node started on it."""
    from arena_mcp.core import ROS

    event_loop = asyncio.new_event_loop()
    event_loop.run_until_complete(ROS.node())
    yield event_loop
    event_loop.run_until_complete(ROS.shutdown())
    event_loop.close()


async def _discovered() -> None:
    """Return once the server has every peer's services and has read each latched topic the tools use."""
    from arena_mcp.core import ENVS_TOPIC, EPISODE_HISTORY, ROS
    from arena_runtime_msgs.msg import EnvRegistry, EpisodeRecord, RobotFleet
    from arena_runtime_msgs.srv import QueryWorlds
    from std_msgs.msg import Bool, String

    await ROS.latest(EnvRegistry, ENVS_TOPIC, timeout=PATIENCE_S)
    for env_id in (ENV, PLAIN_ENV):
        node = fqn(env_id)
        assert await ROS.ready(QueryWorlds, f"{node}/query/worlds", timeout=PATIENCE_S)
        assert await ROS.served(f"{node}/lifecycle/run_episode/_action/send_goal", timeout=PATIENCE_S)
        await ROS.latest(EpisodeRecord, f"{node}/state/episode", timeout=PATIENCE_S, depth=EPISODE_HISTORY)
        await ROS.latest(EpisodeRecord, f"{node}/state/queue", timeout=PATIENCE_S)
        await ROS.latest(Bool, f"{node}/state/resetting", timeout=PATIENCE_S)
        await ROS.latest(String, f"{node}/state/world", timeout=PATIENCE_S)
        await ROS.latest(RobotFleet, f"{node}/state/robots", timeout=PATIENCE_S)


@pytest.fixture(scope="module")
def peers(loop: asyncio.AbstractEventLoop) -> Peers:
    started = Peers(_task_modes())
    loop.run_until_complete(_discovered())
    yield started
    started.close()


@pytest.fixture()
def run(loop: asyncio.AbstractEventLoop, peers: Peers) -> object:
    def runner(awaitable: object) -> object:
        return loop.run_until_complete(awaitable)

    return runner
