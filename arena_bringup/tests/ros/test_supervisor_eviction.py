"""`arena launch` ends with an error once an eviction or an env that gave up leaves it without envs, and stays up while another one lives."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Iterator

import pytest

HOST = 'bash -c "sleep 60; :" env __node:=arena_env_node __ns:=/arena/env_{env}; :'


@pytest.fixture
def rig(rclpy_context) -> Iterator[tuple]:
    if rclpy_context is None:
        pytest.skip("ROS2 not available")
    import rclpy.qos
    from arena_bringup.supervisor import ENVS_TOPIC, SHUTDOWN_REQUEST_TOPIC, Supervisor
    from arena_runtime_msgs.msg import EnvRegistry, ShutdownRequest

    node = rclpy_context.create_node(f"supervisor_eviction_{uuid.uuid4().hex[:8]}")
    runtime = rclpy_context.create_node(f"runtime_{uuid.uuid4().hex[:8]}")
    envs = runtime.create_publisher(EnvRegistry, ENVS_TOPIC, rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
    requests = runtime.create_publisher(ShutdownRequest, SHUTDOWN_REQUEST_TOPIC, 10)
    supervisor = Supervisor(node)
    try:
        yield supervisor, envs, requests, runtime
    finally:
        supervisor.cleanup()
        supervisor.release()
        node.destroy_node()
        runtime.destroy_node()


def _records(*env_ids: int):
    from arena_runtime_msgs.msg import EnvRecord, EnvRegistry

    registry = EnvRegistry()
    for env_id in env_ids:
        record = EnvRecord(env_id=env_id, fqn=f"/arena/env_{env_id}/arena_env_node", ready=True)
        record.last_heartbeat.sec = int(time.time()) - 31
        registry.envs.append(record)
    return registry


def _result(supervisor, within: float = 5.0) -> int | None:
    from arena_bringup.supervisor import env_failed

    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if (rc := env_failed(supervisor)) is not None:
            return rc
        time.sleep(0.05)
    return None


def _start(rig, *env_ids: int, foreign: tuple[int, ...] = ()) -> None:
    supervisor, envs, *_ = rig
    supervisor.spawn("runtime", ["sleep", "60"])
    for env_id in env_ids:
        supervisor.spawn(f"env_{env_id}", ["bash", "-c", HOST.format(env=env_id)])
    time.sleep(0.5)
    envs.publish(_records(*env_ids, *foreign))
    assert _result(supervisor, 1.5) is None


def _evict(rig, env_id: int, *left: int, reason: str = "heartbeat_timeout") -> None:
    from arena_runtime_msgs.msg import ShutdownRequest

    _, envs, requests, _ = rig
    requests.publish(ShutdownRequest(env_id=env_id, reason=reason))
    time.sleep(0.3)
    envs.publish(_records(*left))


def test_the_eviction_of_the_only_env_ends_the_launch_and_names_it(rig, capfd) -> None:
    _start(rig, 0)
    _evict(rig, 0)
    assert _result(rig[0]) == 1
    assert "env_0 was evicted after 3" in capfd.readouterr().err


def test_the_named_silence_counts_from_the_last_heartbeat(rig, capfd) -> None:
    from arena_runtime_msgs.msg import Heartbeat

    _start(rig, 0)
    beats = rig[3].create_publisher(Heartbeat, "/arena/env_0/arena_env_node/state/heartbeat", 10)
    assert _result(rig[0], 1.5) is None
    beat = Heartbeat()
    beat.stamp.sec = int(time.time()) - 12
    beats.publish(beat)
    assert _result(rig[0], 1.0) is None
    _evict(rig, 0)
    assert _result(rig[0]) == 1
    assert re.search("evicted after 1[34] s", capfd.readouterr().err)


def test_a_launch_with_another_env_stays_up_until_that_one_is_evicted_too(rig, capfd) -> None:
    _start(rig, 0, 1)
    _evict(rig, 0, 1)
    assert _result(rig[0], 2.0) is None
    assert "env_0 was evicted" in capfd.readouterr().err
    _evict(rig, 1)
    assert _result(rig[0]) == 1


def test_a_launch_whose_runtime_holds_an_env_of_another_launch_stays_up(rig) -> None:
    _start(rig, 0, foreign=(7,))
    _evict(rig, 0, 7)
    assert _result(rig[0], 2.0) is None


def test_a_despawned_env_does_not_end_the_launch(rig) -> None:
    _start(rig, 0)
    _evict(rig, 0, reason="despawn_env")
    assert _result(rig[0], 2.0) is None


def test_an_env_that_gave_up_ends_the_launch_with_its_reason(rig, capfd) -> None:
    from arena_bringup.constants import GAVE_UP_REASON

    _start(rig, 0)
    _evict(rig, 0, reason=f"{GAVE_UP_REASON}: robots crashed")
    assert _result(rig[0]) == 1
    assert "env_0 gave up: robots crashed, log: " in capfd.readouterr().err


def test_a_launch_with_another_env_stays_up_and_names_the_one_that_gave_up_once(rig, capfd) -> None:
    from arena_bringup.constants import GAVE_UP_REASON

    _start(rig, 0, 1)
    _evict(rig, 0, 1, reason=f"{GAVE_UP_REASON}: robots crashed")
    _evict(rig, 0, 1, reason=f"{GAVE_UP_REASON}: robots crashed")
    assert _result(rig[0], 2.0) is None
    assert capfd.readouterr().err.count("env_0 gave up") == 1
