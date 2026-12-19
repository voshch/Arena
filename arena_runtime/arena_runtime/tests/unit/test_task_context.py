from __future__ import annotations

import asyncio
import typing

import pytest

pytest.importorskip("rclpy")


def _on_context(layer: object, body: typing.Callable[[typing.Any, typing.Any], typing.Awaitable[None]]) -> None:
    from arena_runtime.testing.env_host import episode_on_dummy

    async def main() -> None:
        async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
            await body(layer.ctx, (env, rig))  # pyright: ignore[reportAttributeAccessIssue]

    asyncio.run(main())


def test_task_context_robots_property_returns_managers_dict(fake_task_layer: object):
    from arena_runtime.testing.env_host import spawn_robot

    async def body(ctx: typing.Any, host: tuple) -> None:
        env, rig = host
        first = await spawn_robot(env, rig, "jackal", "robot_a")
        second = await spawn_robot(env, rig, "jackal", "robot_b")
        assert ctx.robots is ctx.robots_manager.managers
        assert ctx.robots["robot_a"] is first
        assert ctx.robots["robot_b"] is second

    _on_context(fake_task_layer, body)


def test_task_context_robots_empty(fake_task_layer: object):
    async def body(ctx: typing.Any, host: tuple) -> None:
        assert ctx.robots == {}

    _on_context(fake_task_layer, body)


def test_task_context_attributes_accessible(fake_task_layer: object):
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.robot_manager.robots_manager import RobotsManager
    from arena_runtime.env.world_manager.world_manager import WorldManager

    async def body(ctx: typing.Any, host: tuple) -> None:
        env, _ = host
        assert isinstance(ctx.environment_manager, EnvironmentManager)
        assert isinstance(ctx.robots_manager, RobotsManager)
        assert isinstance(ctx.world_manager, WorldManager)
        assert ctx.robots_manager is env.robots_manager
        assert ctx.robots is ctx.robots_manager.managers

    _on_context(fake_task_layer, body)
