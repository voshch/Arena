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


def _make_task_mode(namespace_str="root"):
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer
    from arena_rclpy_mixins.shared import Namespace

    from task_generator.tasks.mode import TaskMode

    node = ROSParamServer(f"task_mode_{uuid.uuid4().hex[:8]}", start_parameter_services=False)
    _nodes.append(node)

    ctx = SimpleNamespace(
        robots_manager=SimpleNamespace(managers={}),
        environment_manager=SimpleNamespace(),
        world_manager=SimpleNamespace(),
    )

    class _ConcreteMode(TaskMode):
        pass

    return _ConcreteMode(
        node=node,
        ctx=ctx,
        namespace=Namespace(namespace_str),
    )


def test_namespace_returns_namespace_type():
    from arena_rclpy_mixins.shared import Namespace

    tm = _make_task_mode("root")
    result = tm.namespace("child")
    assert isinstance(result, Namespace)


def test_namespace_no_args():
    tm = _make_task_mode("myns")
    result = tm.namespace()
    assert isinstance(result, str)


def test_namespace_single_arg():
    tm = _make_task_mode("base")
    result = tm.namespace("sub")
    assert "sub" in str(result)


def test_namespace_multiple_args():
    tm = _make_task_mode("base")
    result = tm.namespace("a", "b")
    s = str(result)
    assert "a" in s
    assert "b" in s


def test_ctx_accessible():
    tm = _make_task_mode()
    assert tm._ctx is not None


def test_node_accessible():
    tm = _make_task_mode()
    assert tm.node is not None
