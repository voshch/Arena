from __future__ import annotations

import asyncio
import typing

import pytest

geometry_msgs = pytest.importorskip("geometry_msgs.msg")

from arena_runtime.env.episode_node import _is_map_frame


def _stamped(frame: str, x: float, y: float) -> object:
    msg = geometry_msgs.PoseStamped()
    msg.header.frame_id = frame
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.orientation.w = 1.0
    return msg


@pytest.mark.parametrize(("frame", "accepted"), [("", True), ("map", True), ("env_0/map", True), ("odom", False), ("env_0/jackal/base_link", False), ("mapper", False)])
def test_map_frames_are_the_plain_and_the_env_namespaced_map(frame, accepted):
    assert _is_map_frame(frame) is accepted


def _offset(layer: object) -> tuple[float, float]:
    from arena_runtime.shared import Position

    shifted = layer.ctx.realizer.realize(Position(0.0, 0.0, 0.0))  # pyright: ignore[reportAttributeAccessIssue]
    return shifted.x, shifted.y


def _on_env(layer: object, body: typing.Callable[[typing.Any, typing.Any], typing.Awaitable[None]]) -> None:
    from arena_runtime.testing.env_host import episode_on_dummy

    async def main() -> None:
        async with episode_on_dummy({"robot.mobile_adapter": "none"}, on_taken=pytest.skip) as (env, rig):
            assert _offset(layer) != (0.0, 0.0)
            await body(env, rig)

    asyncio.run(main())


async def _call(env: typing.Any, rig: typing.Any, service: type, request: object, name: str) -> object:
    from arena_runtime.testing.env_host import register_as_ros_future

    client = rig.probe.create_client(service, f"{env.get_fully_qualified_name()}/runtime/{name}")
    assert await asyncio.to_thread(client.wait_for_service, 10.0)
    return await asyncio.wrap_future(register_as_ros_future(client.call_async(request)))


def test_spawn_poses_are_shifted_from_the_map_frame_into_the_world_frame(fake_task_layer: object):
    from arena_runtime_msgs.srv import SpawnRobot

    async def body(env: typing.Any, rig: typing.Any) -> None:
        shift_x, shift_y = _offset(fake_task_layer)
        request = SpawnRobot.Request(model="jackal", name="from_map", use_pose=True, immediate=True, pose=_stamped("env_0/map", 6.0 + shift_x, 10.0 + shift_y))
        response = await _call(env, rig, SpawnRobot, request, "spawn_robot")
        assert response.success, response.error_msg  # pyright: ignore[reportAttributeAccessIssue]
        position = env.robots_manager.managers["from_map"].start_pos.position
        assert (position.x, position.y) == pytest.approx((6.0, 10.0))
        refused = await _call(env, rig, SpawnRobot, SpawnRobot.Request(model="jackal", name="from_odom", use_pose=True, pose=_stamped("odom", 6.0, 10.0)), "spawn_robot")
        assert not refused.success  # pyright: ignore[reportAttributeAccessIssue]
        assert "map frame" in refused.error_msg  # pyright: ignore[reportAttributeAccessIssue]

    _on_env(fake_task_layer, body)


def test_submitted_goto_poses_are_shifted_from_the_map_frame_into_the_world_frame(fake_task_layer: object):
    from arena_runtime_msgs.srv import SubmitTask
    from robot_rig import PlannerServer

    from arena_runtime.env.request import leaf_phases
    from arena_runtime.testing.env_host import spawn_robot

    async def body(env: typing.Any, rig: typing.Any) -> None:
        shift_x, shift_y = _offset(fake_task_layer)
        manager = await spawn_robot(env, rig, "jackal", "walker")
        PlannerServer(rig.probe, str(manager.namespace))
        task_yaml = f"[{{goto: [{6.0 + shift_x}, {10.0 + shift_y}, 0.0]}}, {{loop: [{{goto: [{5.0 + shift_x}, {7.0 + shift_y}, 0.0]}}, {{goto: empty_zone}}]}}]"
        response = await _call(env, rig, SubmitTask, SubmitTask.Request(robot="walker", task_yaml=task_yaml), "submit_task")
        assert response.success, response.error_msg  # pyright: ignore[reportAttributeAccessIssue]
        first, inner, named = leaf_phases([state.phase for state in manager.runner.phases])
        assert (first.pose.position.x, first.pose.position.y) == pytest.approx((6.0, 10.0))
        assert (inner.pose.position.x, inner.pose.position.y) == pytest.approx((5.0, 7.0))
        assert named.target == "empty_zone"

    _on_env(fake_task_layer, body)
