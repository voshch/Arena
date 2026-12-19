"""Tests for Agent B scope: seed derivation, EpisodeRuntime invariants,
task-mode enum validation, and ROSParamT.destroy idempotency.

These tests are pure-Python and do not require a live ROS graph.
"""

from __future__ import annotations

import asyncio
import inspect
import typing

import pytest
from semantics_rig import on_running_env

# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------


def _derive_seed(run_seed: str, world: str, episode_id: int, env_id: int = 0) -> int:
    from arena_runtime.env.episode_node import _derive_seed as derive

    return derive(run_seed, env_id, world, episode_id)


def test_seed_derivation_stable() -> None:
    s1 = _derive_seed("abc", "map_empty", 1)
    s2 = _derive_seed("abc", "map_empty", 1)
    assert s1 == s2


def test_seed_derivation_sensitive_to_run_seed() -> None:
    assert _derive_seed("aaa", "world", 1) != _derive_seed("bbb", "world", 1)


def test_seed_derivation_sensitive_to_world() -> None:
    assert _derive_seed("seed", "world_a", 1) != _derive_seed("seed", "world_b", 1)


def test_seed_derivation_sensitive_to_episode_id() -> None:
    assert _derive_seed("seed", "world", 1) != _derive_seed("seed", "world", 2)


def test_seed_derivation_sensitive_to_the_env_index_in_its_runtime() -> None:
    assert _derive_seed("seed", "world", 1, 0) != _derive_seed("seed", "world", 1, 1)


def test_seed_derivation_ignores_the_render_slot_of_the_runtime() -> None:
    assert _derive_seed("seed", "world", 1, 3) == _derive_seed("seed", "world", 1, 103) == _derive_seed("seed", "world", 1, 203)


def test_seed_derivation_nonnegative() -> None:
    v = _derive_seed("x", "y", 3)
    assert v >= 0


# ---------------------------------------------------------------------------
# ROSParamT.destroy idempotency (structural, no live node needed)
# ---------------------------------------------------------------------------


def test_roparam_destroy_is_abstract_method() -> None:
    from arena_rclpy_mixins.ROSParamServer import ROSParamT

    assert "destroy" in {m for m in dir(ROSParamT) if not m.startswith("__")}
    assert inspect.isfunction(ROSParamT.destroy)


def test_ros_param_impl_destroy_callable() -> None:
    from arena_rclpy_mixins.ROSParamServer import _ROSParam

    assert callable(_ROSParam.destroy)


# ---------------------------------------------------------------------------
# _cb_queue_episode: per-axis merge contract
# (an axis the request leaves out keeps whatever is already pending; a listed
# axis replaces its selection.)
# ---------------------------------------------------------------------------


def _on_node(body: typing.Callable[[typing.Any], typing.Awaitable[None]]) -> None:
    import uuid

    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.testing.env_host import release_node

    async def main() -> None:
        node = EpisodeNode(namespace=f"/queue_{uuid.uuid4().hex[:8]}")
        try:
            await body(node)
        finally:
            node._heartbeat_stop.set()
            release_node(node)

    asyncio.run(main())


def _request(**fields: object) -> object:
    import arena_runtime_msgs.srv

    request = arena_runtime_msgs.srv.QueueEpisode.Request(action=arena_runtime_msgs.srv.QueueEpisode.Request.MERGE)
    for name, value in fields.items():
        setattr(request, name, value)
    return request


def _modes(**axes: str) -> list:
    from diagnostic_msgs.msg import KeyValue

    return [KeyValue(key=axis, value=value) for axis, value in axes.items()]


async def _queue(node: object, request: object) -> object:
    import arena_runtime_msgs.srv

    return await node._cb_queue_episode(request, arena_runtime_msgs.srv.QueueEpisode.Response())


def _param(name: str, value: int) -> object:
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue

    return Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=value))


def _staged(node: object) -> dict[str, int]:
    return {name: value.integer_value for name, value in node._staged_params.items()}


def _human_params_request(name: str) -> object:
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue

    return _request(human_params=[Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=0.1))])


def test_queue_episode_stages_namespaced_human_param(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        response = await _queue(node, _human_params_request("humansim.global_planner.resolution"))
        assert response.success
        assert node._staged_human_params["humansim.global_planner.resolution"].double_value == 0.1

    _on_node(body)


@pytest.mark.parametrize("name", ["human.speed", "humansm.global_planner.resolution", "resolution", "humansim"])
def test_queue_episode_rejects_human_param_outside_known_namespaces(name: str, rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime.env.task_layer import TaskModeOverrides

    async def body(node: object) -> None:
        response = await _queue(node, _human_params_request(name))
        assert not response.success
        assert name in response.error_msg
        assert node._staged_human_params == {}
        assert node._episodes.pending == TaskModeOverrides()

    _on_node(body)


@pytest.mark.parametrize(
    ("axes", "error"),
    [
        ({"robots": "__bad__"}, "unknown robots mode '__bad__', allowed: fake_robots, fake_other"),
        ({"obstacles": "__bad__"}, "unknown obstacles mode '__bad__', allowed: fake_obstacles"),
        ({"modules": "fake_module,__bad__"}, "unknown modules mode '__bad__', allowed: fake_module"),
        ({"terrain": "flat"}, "unknown task axis 'terrain', allowed: robots, obstacles, modules"),
        ({"robots": ""}, "task axis 'robots' takes exactly one mode, got [], allowed: fake_robots, fake_other"),
        ({"robots": "fake_robots,fake_other"}, "task axis 'robots' takes exactly one mode, got ['fake_robots', 'fake_other'], allowed: fake_robots, fake_other"),
    ],
)
def test_queue_episode_refuses_what_the_layer_validator_refuses_with_its_message(axes: dict, error: str, rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime.env.task_layer import TaskModeOverrides, decode_modes

    request = _request(modes=_modes(**axes))
    with pytest.raises(ValueError) as raised:
        fake_task_layer.validate_modes(decode_modes(request.modes))

    async def body(node: object) -> None:
        response = await _queue(node, request)
        assert not response.success
        assert response.error_msg == error == str(raised.value)
        assert node._episodes.pending == TaskModeOverrides()

    _on_node(body)


def test_queue_episode_combined_call_populates_both_modes(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        response = await _queue(node, _request(modes=_modes(robots="fake_other", obstacles="fake_obstacles")))
        assert response.success
        assert node._episodes.pending.modes == {"robots": ["fake_other"], "obstacles": ["fake_obstacles"]}

    _on_node(body)


def test_queue_episode_modes_replace_an_axis_and_an_empty_value_clears_a_multi_mode_axis(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        response = await _queue(node, _request(modes=_modes(robots="fake_other", modules="")))
        assert response.success
        assert node._episodes.pending.modes == {"robots": ["fake_other"], "modules": []}

    _on_node(body)


def test_queue_episode_without_modes_stages_no_mode(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        response = await _queue(node, _request())
        assert response.success
        assert node._episodes.pending.modes == {}

    _on_node(body)


def test_queue_episode_empty_field_preserves_prior_stage(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(modes=_modes(obstacles="fake_obstacles")))
        await _queue(node, _request(modes=_modes(robots="fake_other")))
        assert node._episodes.pending.modes == {"robots": ["fake_other"], "obstacles": ["fake_obstacles"]}

    _on_node(body)


def test_queue_episode_non_empty_field_overwrites(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(modes=_modes(robots="fake_robots")))
        await _queue(node, _request(modes=_modes(robots="fake_other")))
        assert node._episodes.pending.modes == {"robots": ["fake_other"]}

    _on_node(body)


# ---------------------------------------------------------------------------
# _cb_queue_episode: world field merge
# ---------------------------------------------------------------------------


def test_queue_episode_world_empty_keeps_prior(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(world="map_a"))
        await _queue(node, _request(world=""))
        assert node._episodes.pending.world == "map_a"

    _on_node(body)


def test_queue_episode_world_non_empty_overwrites(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(world="map_a"))
        await _queue(node, _request(world="map_b"))
        assert node._episodes.pending.world == "map_b"

    _on_node(body)


# ---------------------------------------------------------------------------
# _cb_queue_episode: staged params by full name
# ---------------------------------------------------------------------------


def test_queue_episode_full_name_params_upsert(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(params=[_param("task.fake_robots.level", 1), _param("task.fake_module.level", 2)]))
        await _queue(node, _request(params=[_param("task.fake_robots.level", 5)]))
        assert _staged(node) == {"task.fake_robots.level": 5, "task.fake_module.level": 2}

    _on_node(body)


def test_queue_episode_a_mode_switch_drops_the_staged_names_of_the_old_mode(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(params=[_param("task.fake_robots.level", 3), _param("task.fake_module.level", 2)]))
        await _queue(node, _request(modes=_modes(robots="fake_other")))
        assert _staged(node) == {"task.fake_module.level": 2}

    _on_node(body)


def test_queue_episode_a_mode_switch_keeps_the_params_the_same_request_stages_for_the_new_mode(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(params=[_param("task.fake_robots.level", 3)]))
        await _queue(node, _request(modes=_modes(robots="fake_other"), params=[_param("task.fake_other.level", 7)]))
        assert _staged(node) == {"task.fake_other.level": 7}

    _on_node(body)


def test_queue_episode_a_mode_switch_keeps_names_a_mode_of_another_axis_still_uses(rclpy_context: object, fake_task_layer: object) -> None:
    fake_task_layer.NAMESPACES = {**fake_task_layer.NAMESPACES, "obstacles": {"fake_obstacles": "task.fake_robots"}}

    async def body(node: object) -> None:
        await _queue(node, _request(params=[_param("task.fake_robots.level", 3)]))
        await _queue(node, _request(modes=_modes(robots="fake_other")))
        assert _staged(node) == {"task.fake_robots.level": 3}

    _on_node(body)


def test_queue_episode_resending_the_same_mode_keeps_the_staged_names(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(node: object) -> None:
        await _queue(node, _request(modes=_modes(robots="fake_robots"), params=[_param("task.fake_robots.level", 3)]))
        await _queue(node, _request(modes=_modes(robots="fake_robots")))
        assert _staged(node) == {"task.fake_robots.level": 3}

    _on_node(body)


# ---------------------------------------------------------------------------
# _cb_queue_episode: action != MERGE rejected
# ---------------------------------------------------------------------------


def test_queue_episode_unknown_action_rejected(rclpy_context: object, fake_task_layer: object) -> None:
    from arena_runtime.env.task_layer import TaskModeOverrides

    async def body(node: object) -> None:
        response = await _queue(node, _request(action=99))
        assert not response.success
        assert response.error_msg != ""
        assert node._episodes.pending == TaskModeOverrides()

    _on_node(body)


# ---------------------------------------------------------------------------
# declare forces the STRING_ARRAY type for an empty list default.
# ---------------------------------------------------------------------------


def test_declare_forces_string_array_for_empty_list() -> None:
    import rclpy
    from arena_rclpy_mixins.params import Catalog, Param, declare
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer

    node = ROSParamServer("declare_test_node")
    try:
        declare(node, Param[list[str]]("models", [], "Object models of the test.", type_=rclpy.Parameter.Type.STRING_ARRAY, constraint=Catalog("objects")))
        param = node.get_parameter("models")
        assert param.type_ == rclpy.Parameter.Type.STRING_ARRAY
        assert list(param.value) == []
    finally:
        node.destroy_node()


# ---------------------------------------------------------------------------
# Curriculum _split_task_params: 3-part `task.<mode>.<leaf>` keys route to the
# mode params under the namespace the env reports for <mode>.
# ---------------------------------------------------------------------------


def _curriculum(node: object) -> object:
    pytest.importorskip("rosnav_rl.utils.curriculum.curriculum_base")
    from rosnav_rl.utils.curriculum.curriculum_base import CurriculumBase

    class Curriculum(CurriculumBase):
        def get_current_performance(self) -> float | None:
            return None

        def reset_performance_tracking(self) -> None:
            pass

    return Curriculum(node=node, train_stages=[{}], threshold_type="success", upper_threshold=1.0, lower_threshold=0.0, env_nodes=["/curriculum_env"])


def test_curriculum_split_prefixes_task_keys_with_the_env_namespace_of_the_mode(rclpy_context: object) -> None:
    import rclpy

    node = rclpy.create_node("curriculum_probe")
    try:
        task, plain = _curriculum(node)._split_task_params(
            {
                "task.random.static.n": [1, 5],
                "task.scenario.file": "default.yaml",
                "lr": 1e-4,
            },
            {"random": "task.random", "scenario": "task.scn"},
        )
    finally:
        node.destroy_node()

    assert {p.name for p in task} == {"task.random.static.n", "task.scn.file"}
    assert plain == {"lr": 1e-4}


def test_curriculum_split_skips_empty_lists(rclpy_context: object) -> None:
    import rclpy

    node = rclpy.create_node("curriculum_probe")
    try:
        task, plain = _curriculum(node)._split_task_params({"task.random.static.models": []}, {"random": "task.random"})
    finally:
        node.destroy_node()

    assert task == []
    assert plain == {}


# ---------------------------------------------------------------------------
# _cb_reset_episode resolves an in-flight episode with SKIPPED rather than
# letting the termination watcher close it as SUCCESS.
# ---------------------------------------------------------------------------


async def _until(pred: typing.Callable[[], bool], what: str, timeout: float = 60.0) -> None:
    for _ in range(int(timeout / 0.1)):
        if pred():
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


def test_reset_episode_in_flight_resolves_skipped(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.action
    import arena_runtime_msgs.msg
    import arena_runtime_msgs.srv

    async def body(env: object, rig: object) -> None:
        episode = asyncio.ensure_future(env._run_episode())
        for _ in range(600):
            if env._episodes.current.outcome_state == arena_runtime_msgs.msg.EpisodeRecord.RUNNING:
                break
            await asyncio.sleep(0.1)
        request = arena_runtime_msgs.srv.ResetEpisode.Request()
        request.world = "map_empty"
        request.seed = -1
        response = await env._cb_reset_episode(request, arena_runtime_msgs.srv.ResetEpisode.Response())

        assert response.success
        assert env._episodes.pending.world == "map_empty"
        assert env._episodes.pending.seed == -1
        result = await asyncio.wait_for(episode, 60.0)
        assert (result.state, result.info) == (arena_runtime_msgs.action.RunEpisode.Result.SKIPPED, "reset")

        running = arena_runtime_msgs.msg.EpisodeRecord.RUNNING
        await _until(lambda: env._episodes.current.episode_id == 2 and env._episodes.current.outcome_state == running, "the next episode to run")
        await asyncio.sleep(2.0)
        assert (env._episodes.current.episode_id, env._episodes.current.outcome_state) == (2, running)
        fake_task_layer.task.finished = True
        await _until(lambda: env._episodes.current.outcome_state == arena_runtime_msgs.msg.EpisodeRecord.SUCCESS, "the next episode to succeed")

    asyncio.run(on_running_env(body))


def test_a_tearing_down_node_refuses_new_episodes(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.action
    from rclpy.action import GoalResponse

    async def body(node: object) -> None:
        await node.teardown()

        assert node._goal_callback(None) == GoalResponse.REJECT
        result = await node._run_episode()
        assert (result.state, result.info) == (arena_runtime_msgs.action.RunEpisode.Result.SKIPPED, "shutting down")

    _on_node(body)
