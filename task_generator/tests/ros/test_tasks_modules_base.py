from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

_nodes = []


@pytest.fixture(autouse=True)
def _destroy_nodes():
    yield
    while _nodes:
        _nodes.pop().destroy_node()


def _node():
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer

    node = ROSParamServer(f"modules_base_{uuid.uuid4().hex[:8]}", start_parameter_services=False)
    _nodes.append(node)
    return node


def _make_tm_module(task=None):
    from arena_rclpy_mixins.shared import Namespace

    from task_generator.tasks.modules import TM_Module

    ctx = SimpleNamespace(
        robots_manager=SimpleNamespace(managers={}),
        environment_manager=SimpleNamespace(),
        world_manager=SimpleNamespace(),
    )

    class _ConcreteModule(TM_Module):
        pass

    return _ConcreteModule(
        node=_node(),
        ctx=ctx,
        namespace=Namespace("test"),
        task=SimpleNamespace() if task is None else task,
    )


def test_tm_module_before_reset_callable():
    tm = _make_tm_module()
    result = tm.before_reset()
    assert result is None


def test_tm_module_after_reset_callable():
    tm = _make_tm_module()
    result = tm.after_reset()
    assert result is None


def test_tm_module_task_stored():
    task = SimpleNamespace(name="test_task")
    tm = _make_tm_module(task)
    assert tm._task is task


def test_tm_module_ctx_stored():
    tm = _make_tm_module()
    assert tm._ctx is not None


def test_clear_forbidden_zones_clears_them_before_every_reset() -> None:
    from arena_rclpy_mixins.shared import Namespace

    from task_generator.tasks.modules.clear_forbidden_zones.impl import Mod_ClearForbiddenZones

    forbidden = ["kitchen"]
    ctx = SimpleNamespace(world_manager=SimpleNamespace(forbid_clear=forbidden.clear))
    module = Mod_ClearForbiddenZones(ctx=ctx, namespace=Namespace("test"), node=_node(), task=SimpleNamespace())
    module.before_reset()
    assert forbidden == []
