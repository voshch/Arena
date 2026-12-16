from __future__ import annotations

import asyncio
import typing

import pytest
from arena_robots.task_kinds import TaskKind, endpoint
from robot_rig import RobotRig, on_robot

from arena_runtime.env.adapters.mobile.nav2 import Nav2Adapter
from arena_runtime.testing.env_host import FakeTaskLayer


def _on_nav2(layer: FakeTaskLayer, body: typing.Callable[[RobotRig, Nav2Adapter, set[str]], typing.Awaitable[None]], adapter: type[Nav2Adapter] = Nav2Adapter) -> None:
    async def main() -> None:
        async with on_robot(layer, model="jackal") as rig:
            planner_nodes = {str(rig.manager.namespace("bt_navigator"))}
            await body(rig, adapter(robot_manager=rig.manager), planner_nodes)

    asyncio.run(main())


def test_await_ready_raises_on_expiry(fake_task_layer: FakeTaskLayer):
    async def body(rig: RobotRig, adapter: Nav2Adapter, nodes: set[str]) -> None:
        with pytest.raises(TimeoutError) as excinfo:
            await adapter.await_ready(rig.manager, nodes, 0.2)

        msg = str(excinfo.value)
        assert "'nav2'" in msg
        assert f"'{rig.manager.name}'" in msg
        assert endpoint(str(rig.manager.namespace), TaskKind.GOTO_POSE) in msg

    _on_nav2(fake_task_layer, body)


def test_await_ready_infinite_timeout_stays_unbounded(fake_task_layer: FakeTaskLayer):
    async def body(rig: RobotRig, adapter: Nav2Adapter, nodes: set[str]) -> None:
        task = asyncio.ensure_future(adapter.await_ready(rig.manager, nodes, float("inf")))
        await asyncio.sleep(0.3)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    _on_nav2(fake_task_layer, body)


def test_await_ready_passes_through_inner_timeout(fake_task_layer: FakeTaskLayer):
    class PlannerNeverAcks(Nav2Adapter):
        async def wait_until_ready(self, robot: typing.Any, node_paths: set[str]) -> None:
            raise TimeoutError("planner did not send init_ack within 60s")

    async def body(rig: RobotRig, adapter: Nav2Adapter, nodes: set[str]) -> None:
        for timeout in (5.0, float("inf")):
            with pytest.raises(TimeoutError) as excinfo:
                await adapter.await_ready(rig.manager, nodes, timeout)
            assert "init_ack" in str(excinfo.value)

    _on_nav2(fake_task_layer, body, adapter=PlannerNeverAcks)
