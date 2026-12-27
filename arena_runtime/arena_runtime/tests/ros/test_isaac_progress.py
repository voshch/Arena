"""Calls to Isaac Sim outlast its compiling and give up on one that stands still."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import typing

import pytest

pytest.importorskip("rclpy")

TIMEOUT_S = 0.6


@contextlib.asynccontextmanager
async def _isaac(name: str, *, reports: bool, limit_s: float = 60.0) -> typing.AsyncIterator[tuple[typing.Any, threading.Event]]:
    """A client of a service that answers once released, on a server that reports progress or stays silent."""
    import rclpy
    import rclpy.executors
    import std_msgs.msg
    from arena_rclpy_mixins import ArenaMixinNode
    from rclpy.callback_groups import ReentrantCallbackGroup
    from std_srvs.srv import Trigger

    from arena_runtime.sim._isaac_progress import PROGRESS_TOPIC, IsaacProgress

    release = threading.Event()

    def answer(_: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        release.wait(20.0)
        response.success = True
        return response

    server = rclpy.create_node(f"{name}_server")
    server.create_service(Trigger, f"/{name}", answer)
    if reports:
        publisher = server.create_publisher(std_msgs.msg.Empty, PROGRESS_TOPIC, 1)
        server.create_timer(0.1, lambda: publisher.publish(std_msgs.msg.Empty()), callback_group=ReentrantCallbackGroup())
    node = ArenaMixinNode(f"{name}_client")
    client = IsaacProgress(node, quiet_s=TIMEOUT_S, limit_s=limit_s).client(Trigger, f"/{name}")
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(server)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        await client.ensure()
        yield client, release
    finally:
        release.set()
        executor.shutdown()
        spinner.join(5.0)
        node.destroy_node()
        server.destroy_node()


def test_a_call_outlasts_its_timeout_while_isaac_reports_progress():
    from std_srvs.srv import Trigger

    async def main() -> None:
        async with _isaac("isaac_compiles", reports=True) as (client, release):
            call = asyncio.ensure_future(client.call_timeout(Trigger.Request(), timeout_sec=TIMEOUT_S))
            await asyncio.sleep(4 * TIMEOUT_S)
            assert not call.done()
            release.set()
            response = await asyncio.wait_for(call, 5.0)
            assert response is not None
            assert response.success

    asyncio.run(main())


def test_a_silent_isaac_times_out():
    from std_srvs.srv import Trigger

    async def main() -> None:
        async with _isaac("isaac_frozen", reports=False) as (client, _):
            started = time.monotonic()
            assert await client.call_timeout(Trigger.Request(), timeout_sec=TIMEOUT_S) is None
            assert time.monotonic() - started < 10 * TIMEOUT_S
            with pytest.raises(TimeoutError, match="/isaac_frozen"):
                await client.call_forever(Trigger.Request(), timeout_sec=TIMEOUT_S)

    asyncio.run(main())


def test_endless_progress_ends_at_the_limit():
    from std_srvs.srv import Trigger

    async def main() -> None:
        async with _isaac("isaac_endless", reports=True, limit_s=2 * TIMEOUT_S) as (client, _):
            assert await asyncio.wait_for(client.call_timeout(Trigger.Request(), timeout_sec=TIMEOUT_S), 10.0) is None

    asyncio.run(main())


def test_a_stopping_node_does_not_wait_for_a_compiling_isaac():
    from std_srvs.srv import Trigger

    from arena_runtime.sim._isaac_progress import STOP_GRACE_S

    async def main() -> None:
        async with _isaac("isaac_left", reports=True) as (client, _):
            call = asyncio.ensure_future(client.call_timeout(Trigger.Request(), timeout_sec=30.0))
            await asyncio.sleep(0.5)
            assert not call.done()
            client._node.stopping = True
            assert await asyncio.wait_for(call, 2 * STOP_GRACE_S) is None

    asyncio.run(main())
