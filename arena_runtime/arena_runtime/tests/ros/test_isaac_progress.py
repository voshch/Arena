"""Calls to Isaac Sim outlast its compiling and give up on one that stands still, on a clock the tests move."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import typing

import pytest

pytest.importorskip("rclpy")

TIMEOUT_S = 0.6
PATIENCE_S = 60.0


class _Clock:
    """Stands in for the `time` of the code under test, so a machine that stands still costs no time."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    async def run(self) -> None:
        while True:
            await asyncio.sleep(0.01)
            self.now += 0.02


class _Isaac(typing.NamedTuple):
    client: typing.Any
    clock: _Clock
    asked: threading.Event
    release: threading.Event
    progress: typing.Any

    async def compile(self, seconds: float) -> None:
        """Move the clock on in steps shorter than the timeout, each followed by word of progress."""
        for _ in range(round(seconds / (TIMEOUT_S / 2))):
            before = self.clock.now
            self.clock.now += TIMEOUT_S / 2
            await _until(lambda before=before: self.progress.deadline(before, 0.0) > before)


async def _until(condition: typing.Callable[[], bool]) -> None:
    async with asyncio.timeout(PATIENCE_S):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from arena_runtime.sim import _isaac_progress

    clock = _Clock()
    monkeypatch.setattr(_isaac_progress, "time", clock)
    return clock


@contextlib.asynccontextmanager
async def _isaac(name: str, clock: _Clock, *, reports: bool, limit_s: float = 60.0) -> typing.AsyncIterator[_Isaac]:
    """A client of a service that answers once released, on a server that reports progress or stays silent."""
    import rclpy
    import rclpy.executors
    import std_msgs.msg
    from arena_rclpy_mixins import ArenaMixinNode
    from rclpy.callback_groups import ReentrantCallbackGroup
    from std_srvs.srv import Trigger

    from arena_runtime.sim._isaac_progress import PROGRESS_TOPIC, IsaacProgress

    asked, release = threading.Event(), threading.Event()

    def answer(_: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        asked.set()
        release.wait(PATIENCE_S)
        response.success = True
        return response

    server = rclpy.create_node(f"{name}_server")
    server.create_service(Trigger, f"/{name}", answer)
    if reports:
        publisher = server.create_publisher(std_msgs.msg.Empty, PROGRESS_TOPIC, 1)
        server.create_timer(0.02, lambda: publisher.publish(std_msgs.msg.Empty()), callback_group=ReentrantCallbackGroup())
    node = ArenaMixinNode(f"{name}_client")
    progress = IsaacProgress(node, quiet_s=TIMEOUT_S, limit_s=limit_s)
    client = progress.client(Trigger, f"/{name}")
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(server)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        await client.ensure()
        yield _Isaac(client, clock, asked, release, progress)
    finally:
        release.set()
        executor.shutdown()
        spinner.join(5.0)
        node.destroy_node()
        server.destroy_node()


def test_a_call_outlasts_its_timeout_while_isaac_reports_progress(clock: _Clock) -> None:
    from std_srvs.srv import Trigger

    async def main() -> None:
        async with _isaac("isaac_compiles", clock, reports=True) as isaac:
            call = asyncio.ensure_future(isaac.client.call_timeout(Trigger.Request(), timeout_sec=TIMEOUT_S))
            await _until(isaac.asked.is_set)
            await isaac.compile(4 * TIMEOUT_S)
            await asyncio.sleep(0.5)
            assert not call.done()
            isaac.release.set()
            response = await asyncio.wait_for(call, PATIENCE_S)
            assert response is not None
            assert response.success

    asyncio.run(main())


def test_a_silent_isaac_times_out(clock: _Clock) -> None:
    from std_srvs.srv import Trigger

    async def main() -> None:
        async with _isaac("isaac_frozen", clock, reports=False) as isaac:
            running = asyncio.ensure_future(clock.run())
            started = clock.now
            assert await isaac.client.call_timeout(Trigger.Request(), timeout_sec=TIMEOUT_S) is None
            assert TIMEOUT_S <= clock.now - started < 10 * TIMEOUT_S
            with pytest.raises(TimeoutError, match="/isaac_frozen"):
                await isaac.client.call_forever(Trigger.Request(), timeout_sec=TIMEOUT_S)
            running.cancel()

    asyncio.run(main())


def test_endless_progress_ends_at_the_limit(clock: _Clock) -> None:
    from std_srvs.srv import Trigger

    async def main() -> None:
        async with _isaac("isaac_endless", clock, reports=True, limit_s=4 * TIMEOUT_S) as isaac:
            call = asyncio.ensure_future(isaac.client.call_timeout(Trigger.Request(), timeout_sec=TIMEOUT_S))
            await _until(isaac.asked.is_set)
            await isaac.compile(3 * TIMEOUT_S)
            await asyncio.sleep(0.5)
            assert not call.done()
            await isaac.compile(2 * TIMEOUT_S)
            assert await asyncio.wait_for(call, PATIENCE_S) is None

    asyncio.run(main())


def test_a_stopping_node_does_not_wait_for_a_compiling_isaac(clock: _Clock) -> None:
    from std_srvs.srv import Trigger

    from arena_runtime.sim._isaac_progress import STOP_GRACE_S

    async def main() -> None:
        async with _isaac("isaac_left", clock, reports=True) as isaac:
            call = asyncio.ensure_future(isaac.client.call_timeout(Trigger.Request(), timeout_sec=30.0))
            await _until(isaac.asked.is_set)
            await asyncio.sleep(0.5)
            assert not call.done()
            running, stopped = asyncio.ensure_future(clock.run()), clock.now
            isaac.client._node.stopping = True
            assert await asyncio.wait_for(call, PATIENCE_S) is None
            assert clock.now - stopped < 2 * STOP_GRACE_S
            running.cancel()

    asyncio.run(main())
