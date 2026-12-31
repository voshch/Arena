from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable

import pytest

rclpy = pytest.importorskip("rclpy")

from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

import arena_mcp.core.ros as ros_core
from arena_mcp.core.errors import ToolError
from arena_mcp.core.ros import LATCHED, ROS, TopicCache, profile

PATIENCE_S = 60.0
GAP_S = 1.0


class _Clock:
    """A `time` for the code under test that moves only when the test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


async def _until(condition: Callable[[], object]) -> None:
    async with asyncio.timeout(PATIENCE_S):
        while not condition():
            await asyncio.sleep(0.01)


def _newest(cache: TopicCache) -> str | None:
    return cache.last.data if cache.last is not None else None


def _peer():
    node = rclpy.create_node("arena_mcp_bridge_peer")
    node.declare_parameter("timeout", -1)
    node.declare_parameter("ratio", 0.5)
    node.declare_parameter("label", "x")
    node.create_service(Trigger, "/arena_mcp_test/trigger", lambda request, response: Trigger.Response(success=True, message="pong"))
    publisher = node.create_publisher(String, "/arena_mcp_test/latched", profile(LATCHED, 1))
    publisher.publish(String(data="kept"))
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    return node, executor


def test_bridge_calls_reads_latched_and_coerces_params(monkeypatch):
    monkeypatch.setattr(ros_core, "SETTLE_S", 0.0)

    async def scenario():
        await ROS.node()
        node, executor = _peer()
        try:
            response = await ROS.call(Trigger, "/arena_mcp_test/trigger", Trigger.Request(), ready=PATIENCE_S)
            latched = await ROS.latest(String, "/arena_mcp_test/latched", timeout=PATIENCE_S)
            start = time.monotonic()
            with pytest.raises(ToolError, match="not available"):
                await ROS.call(Trigger, "/arena_mcp_test/nobody_serves_this", Trigger.Request(), ready=0.5)
            fast = time.monotonic() - start
            peer = "/arena_mcp_bridge_peer"
            set_result = await ROS.set_params(peer, {"timeout": 30, "ratio": 2, "label": 7})
            with pytest.raises(ToolError, match="not a valid int"):
                await ROS.set_params(peer, {"timeout": 1.5})
            values = await ROS.get_params(peer, ["timeout", "ratio", "label"])
            with pytest.raises(ToolError, match="does not declare nope"):
                await ROS.get_params(peer, ["timeout", "nope"])
            with pytest.raises(ToolError, match="does not declare nope"):
                await ROS.set_params(peer, {"nope": 1})
            shallow = await ROS.cache(String, "/arena_mcp_test/latched", depth=1)
            deep = await ROS.cache(String, "/arena_mcp_test/latched", depth=50)
            assert deep is shallow and deep.history.maxlen == 50 and deep.last.data == "kept"
            graph = await ROS.graph()
            own = await ROS.node()
            deadline = time.monotonic() + PATIENCE_S
            while (lingering := own.get_client_names_and_types_by_node(own.get_name(), own.get_namespace())) and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            ready_absent = await ROS.ready(Trigger, "/arena_mcp_test/nobody_serves_this", timeout=0.3)
            ready_typed = await ROS.ready(Trigger, "/arena_mcp_test/trigger", timeout=PATIENCE_S)
            ready_mistyped = await ROS.ready(SetBool, "/arena_mcp_test/trigger", timeout=0.3)
            lingering_after_probe = own.get_client_names_and_types_by_node(own.get_name(), own.get_namespace())
            return response, latched, fast, set_result, values, graph, lingering, (ready_absent, ready_typed, ready_mistyped), lingering_after_probe
        finally:
            executor.shutdown()
            node.destroy_node()
            await ROS.shutdown()

    response, latched, fast, set_result, values, graph, lingering, ready_absent, lingering_after_probe = asyncio.run(scenario())
    assert response.success and response.message == "pong"
    assert latched.data == "kept"
    assert fast < 10.0
    assert all(entry["ok"] for entry in set_result.values())
    assert values == {"timeout": 30, "ratio": 2.0, "label": "7"}
    assert "/arena_mcp_bridge_peer" in graph["nodes"]
    assert lingering == [] and lingering_after_probe == []
    assert ready_absent == (False, True, False)


def test_latest_on_a_latched_topic_returns_the_newest_message_of_a_replay_with_a_gap(monkeypatch):
    monkeypatch.setattr(ros_core, "SETTLE_S", 0.0)
    clock = _Clock()
    quiet_s = ros_core.DDS_HEARTBEAT_S + ros_core.REPLAY_QUIET_S

    async def scenario():
        await ROS.node()
        node = rclpy.create_node("arena_mcp_replay_peer")
        shallow = node.create_publisher(String, "/arena_mcp_test/replay_shallow", profile(LATCHED, 20))
        deep = node.create_publisher(String, "/arena_mcp_test/replay_deep", profile(LATCHED, 20))
        for index in range(10):
            shallow.publish(String(data=str(index)))
            deep.publish(String(data=str(index)))
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        try:
            monkeypatch.setattr(ros_core, "time", clock)
            reading = asyncio.ensure_future(ROS.latest(String, "/arena_mcp_test/replay_deep", timeout=PATIENCE_S, depth=50))
            cache = await ROS.cache(String, "/arena_mcp_test/replay_deep", depth=50)
            await _until(lambda: _newest(cache) == "9")
            clock.now += GAP_S
            await asyncio.sleep(ros_core.REPLAY_QUIET_S)
            for index in range(10, 20):
                shallow.publish(String(data=str(index)))
                deep.publish(String(data=str(index)))
            await _until(lambda: _newest(cache) == "19")
            assert not reading.done()
            clock.now += quiet_s
            settled = await asyncio.wait_for(reading, PATIENCE_S)
            reading = asyncio.ensure_future(ROS.latest(String, "/arena_mcp_test/replay_shallow", timeout=PATIENCE_S))
            shallow_cache = await ROS.cache(String, "/arena_mcp_test/replay_shallow")
            await _until(lambda: _newest(shallow_cache) == "19")
            clock.now += quiet_s
            newest = await asyncio.wait_for(reading, PATIENCE_S)
            return newest.data, settled.data, [msg.data for msg in cache.snapshot()]
        finally:
            executor.shutdown()
            node.destroy_node()
            await ROS.shutdown()

    newest, settled, replay = asyncio.run(scenario())
    assert newest == "19"
    assert settled == "19"
    assert replay == [str(index) for index in range(20)]
