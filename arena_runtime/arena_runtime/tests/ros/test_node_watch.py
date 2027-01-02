"""Hung node detection: the miss tally, and real node processes frozen, killed and left running."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
import typing
import uuid
from pathlib import Path

import pytest


NS = "/node_watch_probe"
TIMEOUT = 1.0
RETIRE_S = 60.0
_CHILD = """
import rclpy, sys
rclpy.init()
node = rclpy.create_node(sys.argv[1], namespace=sys.argv[2])
rclpy.spin(node)
"""


_LIFECYCLE_CHILD = """
import rclpy, sys
from rclpy.lifecycle import LifecycleNode
rclpy.init()
node = LifecycleNode(sys.argv[1], namespace=sys.argv[2])
if sys.argv[3] == "activate":
    node.trigger_configure()
    node.trigger_activate()
rclpy.spin(node)
"""


_LATE_STATE_CHILD = """
import os, rclpy, sys
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
rclpy.init()
node = rclpy.create_node(sys.argv[1], namespace=sys.argv[2])
def unconfigured(_request, reply):
    reply.current_state.id = State.PRIMARY_STATE_UNCONFIGURED
    return reply
def offer_state():
    if os.path.exists(sys.argv[3]):
        node.create_service(GetState, f"{sys.argv[1]}/get_state", unconfigured)
        timer.cancel()
timer = node.create_timer(0.1, offer_state)
rclpy.spin(node)
"""


_LATE_ACTION_CHILD = """
import os, rclpy, sys
from arena_robots_msgs.action import GotoPose
from rclpy.action import ActionServer
rclpy.init()
node = rclpy.create_node(sys.argv[1], namespace=sys.argv[2])
def offer_action():
    if os.path.exists(sys.argv[3]):
        node.server = ActionServer(node, GotoPose, "goto_pose", lambda goal: GotoPose.Result())
        timer.cancel()
timer = node.create_timer(0.1, offer_action)
rclpy.spin(node)
"""


_SILENT_CHILD = """
import rclpy, sys, time
rclpy.init()
nodes = [rclpy.create_node(name, namespace=sys.argv[1]) for name in sys.argv[2:]]
time.sleep(3600)
"""


@pytest.fixture(autouse=True)
def _own_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test's nodes in a namespace of their own."""
    monkeypatch.setattr(sys.modules[__name__], "NS", f"/node_watch_probe_{uuid.uuid4().hex[:8]}")


def _tally(limit: int = 3) -> typing.Any:
    from arena_runtime.env.node_watch import MissTally

    return MissTally(limit)


def test_a_node_past_the_limit_is_returned_once_its_misses_add_up() -> None:
    tally = _tally()
    assert tally.record({"a", "b", "c"}) is None
    assert [tally.record({"b", "c"}) for _ in range(3)] == [None, None, "a"]


def test_an_answer_clears_the_misses() -> None:
    tally = _tally()
    tally.record({"a", "b", "c"})
    assert [tally.record({"b", "c"}), tally.record({"b", "c"}), tally.record({"a", "b", "c"}), tally.record({"b", "c"})] == [None, None, None, None]


def test_a_round_most_nodes_missed_counts_for_nobody() -> None:
    tally = _tally(1)
    tally.record({"a", "b", "c"})
    assert tally.record({"c"}) is None
    assert tally.record(set()) is None


def test_a_node_that_never_answered_is_not_tracked() -> None:
    tally = _tally(1)
    tally.record({"a", "b"})
    assert tally.record({"a", "b"}) is None


def test_nodes_gone_between_episodes_are_forgotten() -> None:
    tally = _tally(1)
    tally.record({"a", "b", "c"})
    tally.forget_absent({"b", "c"})
    assert tally.record({"b", "c"}) is None


def test_the_nodes_of_a_removed_robot_are_forgotten_while_their_graph_entries_linger() -> None:
    tally = _tally(1)
    tally.record({"/env/fr3_0/move_group", "/env/fr3_0/task_server", "/env/tiago/task_server", "/env/map_server"})
    tally.forget_under("/env/fr3_0")
    tally.forget_absent({"/env/fr3_0/move_group", "/env/fr3_0/task_server", "/env/tiago/task_server", "/env/map_server"})
    assert tally.record({"/env/tiago/task_server", "/env/map_server"}) is None
    assert tally.record({"/env/map_server"}) == "/env/tiago/task_server"


def _spawn(*names: str) -> dict[str, subprocess.Popen]:
    return {name: subprocess.Popen([sys.executable, "-c", _CHILD, name, NS]) for name in names}


def _spawn_lifecycle(name: str, start: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", _LIFECYCLE_CHILD, name, NS, start])


async def _ping(pinger: typing.Any, *, new_episode: bool = False) -> str | None:
    return await pinger.round(TIMEOUT, new_episode=new_episode)


async def _until_all_answer(pinger: typing.Any, count: int) -> None:
    for _ in range(150):
        await _ping(pinger)
        await asyncio.sleep(0.2)
        if len(pinger._tally._misses) == count:
            return
    raise AssertionError(f"only {sorted(pinger._tally._misses)} answered")


async def _named_after_three_misses(pinger: typing.Any, victim: str) -> str:
    """Ping until a node is named, `victim` missing every round but those that time out for most nodes and count for nobody."""
    for _ in range(20):
        misses, started = pinger._tally._misses[victim], time.monotonic()
        hung = await _ping(pinger)
        if hung is not None:
            assert misses == 2
            return hung
        assert pinger._tally._misses[victim] == misses + 1 or (pinger._tally._misses[victim] == misses and time.monotonic() - started >= TIMEOUT)
    raise AssertionError("no node was named in 20 rounds")


def _with_pinger(scenario: typing.Callable[[typing.Any, dict[str, subprocess.Popen]], typing.Coroutine[typing.Any, typing.Any, None]]) -> None:
    from arena_rclpy_mixins.Async import AsyncNode
    from rclpy.executors import SingleThreadedExecutor

    from arena_runtime.env.node_watch import NodePinger

    async def run() -> None:
        node = AsyncNode("node_watch_host", namespace=NS)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        children = _spawn("healthy_a", "healthy_b", "healthy_c", "victim")
        try:
            await scenario(NodePinger(node, NS, 3), children)
        finally:
            for child in children.values():
                child.kill()
                child.wait()
            executor.shutdown()
            node.destroy_node()

    asyncio.run(run())


def test_a_frozen_process_is_named(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        os.kill(children["victim"].pid, signal.SIGSTOP)
        assert await _named_after_three_misses(pinger, f"{NS}/victim") == f"{NS}/victim"

    _with_pinger(scenario)


def test_a_removed_robots_frozen_node_is_neither_pinged_nor_named(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        robot = subprocess.Popen([sys.executable, "-c", _CHILD, "move_group", f"{NS}/fr3_0"])
        frozen = f"{NS}/fr3_0/move_group/get_parameters"
        try:
            await _until_all_answer(pinger, 5)
            assert frozen in pinger._clients
            os.kill(robot.pid, signal.SIGSTOP)
            pinger.forget_under(f"{NS}/fr3_0")
            for _ in range(3):
                assert await _ping(pinger) is None
                assert frozen not in pinger._clients
        finally:
            robot.kill()
            robot.wait()

    _with_pinger(scenario)


def test_a_killed_node_counts_as_replaced_once_its_successor_answers(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        from arena_runtime.env.robot_manager.robot_manager import _REPLACED_PING, _REPLACED_TIMEOUT

        await _until_all_answer(pinger, 4)
        listed = {f"{NS}/victim"}
        assert listed <= pinger.present()
        children["victim"].kill()
        children["victim"].wait()
        assert listed <= pinger.present()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(1.5):
                await pinger.replaced(listed, {}, 0.5)
        children.update(_spawn("victim"))
        async with asyncio.timeout(_REPLACED_TIMEOUT):
            await pinger.replaced(listed, {}, _REPLACED_PING)
        pinger.close()

    _with_pinger(scenario)


def test_a_node_without_a_successor_counts_as_replaced_once_it_left(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        from arena_runtime.env.robot_manager.robot_manager import _REPLACED_PING, _REPLACED_TIMEOUT

        children["silent"] = subprocess.Popen([sys.executable, "-c", _SILENT_CHILD, NS, "silent"])
        await _until_all_answer(pinger, 4)
        listed = {f"{NS}/silent"}
        while not listed <= pinger.present():
            await asyncio.sleep(0.2)
        waiting = asyncio.create_task(pinger.replaced(listed, {}, _REPLACED_PING))
        await asyncio.sleep(1.5)
        assert not waiting.done()
        children["silent"].send_signal(signal.SIGINT)
        async with asyncio.timeout(_REPLACED_TIMEOUT):
            await waiting
        pinger.close()

    _with_pinger(scenario)


def test_a_killed_action_server_counts_as_replaced_once_its_successor_offers_the_action(rclpy_context: object, tmp_path: Path) -> None:
    def server(offer: Path) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-c", _LATE_ACTION_CHILD, "tasks", NS, str(offer)])

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        from arena_runtime.env.robot_manager.robot_manager import _REPLACED_PING, _REPLACED_TIMEOUT

        now, later = tmp_path / "now", tmp_path / "later"
        now.touch()
        children["tasks"] = server(now)
        await _until_all_answer(pinger, 5)
        while not (servers := pinger.action_servers()):
            await asyncio.sleep(0.2)
        assert list(servers) == [f"{NS}/goto_pose/_action/status"]
        children["tasks"].kill()
        children["tasks"].wait()
        children["tasks"] = server(later)
        listed = {f"{NS}/tasks"}
        async with asyncio.timeout(_REPLACED_TIMEOUT):
            await pinger.replaced(listed, {}, _REPLACED_PING)
        waiting = asyncio.create_task(pinger.replaced(listed, servers, _REPLACED_PING))
        await asyncio.sleep(1.5)
        assert not waiting.done()
        later.touch()
        async with asyncio.timeout(_REPLACED_TIMEOUT):
            await waiting
        pinger.close()

    _with_pinger(scenario)


def test_a_node_that_dies_mid_episode_is_named(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        children["victim"].kill()
        children["victim"].wait()
        assert await _named_after_three_misses(pinger, f"{NS}/victim") == f"{NS}/victim"

    _with_pinger(scenario)


def test_a_name_only_clients_ask_for_costs_a_round_no_timeout(rclpy_context: object) -> None:
    from rcl_interfaces.srv import GetParameters

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        asked = f"{NS}/nobody/get_parameters"
        pinger._node.create_client(GetParameters, asked)
        await _until_all_answer(pinger, 4)
        for _ in range(150):
            if asked in {name for name, _ in pinger._node.get_service_names_and_types()}:
                break
            await asyncio.sleep(0.2)
        else:
            raise AssertionError("the client never showed up in the graph")
        assert f"{NS}/nobody" not in pinger.present()
        timeout = 20.0
        start = time.monotonic()
        assert await pinger.round(timeout, new_episode=False) is None
        assert time.monotonic() - start < timeout / 2

    _with_pinger(scenario)


def test_a_node_that_exits_between_episodes_is_named_in_the_next(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        victim = f"{NS}/victim"
        await _until_all_answer(pinger, 4)
        children["victim"].send_signal(signal.SIGINT)
        children["victim"].wait()
        async with asyncio.timeout(RETIRE_S):
            while pinger._node.count_services(f"{victim}/get_parameters"):
                await asyncio.sleep(0.2)
        assert await _ping(pinger, new_episode=True) is None
        assert await _named_after_three_misses(pinger, victim) == victim

    _with_pinger(scenario)


def test_healthy_nodes_never_fault(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        assert [await _ping(pinger) for _ in range(6)] == [None] * 6

    _with_pinger(scenario)


def test_a_deactivated_lifecycle_node_is_named(rclpy_context: object) -> None:
    from lifecycle_msgs.msg import Transition
    from lifecycle_msgs.srv import ChangeState

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        children["planner"] = _spawn_lifecycle("planner", "activate")
        await _until_all_answer(pinger, 5)
        client = pinger._node.create_client_wrapper(ChangeState, f"{NS}/planner/change_state", timeout=5.0)
        request = ChangeState.Request()
        request.transition.id = Transition.TRANSITION_DEACTIVATE
        assert (await client.call_timeout(request)).success
        assert await _named_after_three_misses(pinger, f"{NS}/planner") == f"{NS}/planner"

    _with_pinger(scenario)


def test_a_lifecycle_node_that_never_went_active_is_not_tracked(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        children["idle"] = _spawn_lifecycle("idle", "stay")
        await _until_all_answer(pinger, 4)
        assert [await _ping(pinger) for _ in range(4)] == [None] * 4
        assert f"{NS}/idle" not in pinger._tally._misses

    _with_pinger(scenario)


def test_a_lifecycle_node_seen_before_its_state_service_is_not_tracked(rclpy_context: object, tmp_path: Path) -> None:
    offer = tmp_path / "offer_state"
    late = f"late_{uuid.uuid4().hex[:8]}"

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        children[late] = subprocess.Popen([sys.executable, "-c", _LATE_STATE_CHILD, late, NS, str(offer)])
        await _until_all_answer(pinger, 5)
        offer.touch()
        for _ in range(150):
            if f"{NS}/{late}/get_state" in {name for name, _ in pinger._node.get_service_names_and_types()}:
                break
            await asyncio.sleep(0.2)
        else:
            raise AssertionError("the late get_state never showed up in the graph")
        assert [await _ping(pinger) for _ in range(5)] == [None] * 5
        assert f"{NS}/{late}" not in pinger._tally._misses

    _with_pinger(scenario)


def test_moveit_helper_nodes_cost_a_round_no_timeout(rclpy_context: object) -> None:
    from arena_runtime.env.node_watch import NodePinger

    root = "/node_watch_moveit"
    silent = {f"{root}/moveit/get_parameters", f"{root}/moveit_2800241937/get_parameters"}

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        arm = NodePinger(pinger._node, root, 3)
        children["arm_driver"] = subprocess.Popen([sys.executable, "-c", _CHILD, "arm_driver", root])
        children["move_group"] = subprocess.Popen([sys.executable, "-c", _SILENT_CHILD, root, "moveit", "moveit_2800241937"])
        await _until_all_answer(arm, 1)
        for _ in range(150):
            if silent <= {name for name, _ in pinger._node.get_service_names_and_types()}:
                break
            await asyncio.sleep(0.2)
        else:
            raise AssertionError("the moveit nodes never showed up in the graph")
        timeout = 20.0
        start = time.monotonic()
        assert await arm.round(timeout, new_episode=False) is None
        assert time.monotonic() - start < timeout / 2

    _with_pinger(scenario)


def _retire(child: subprocess.Popen) -> None:
    """Stop a child so that its node leaves the graph at once, failing on one that ignores SIGINT."""
    child.send_signal(signal.SIGCONT)
    child.send_signal(signal.SIGINT)
    try:
        child.wait(timeout=RETIRE_S)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        raise AssertionError(f"child {child.args[3]} ignored SIGINT for {RETIRE_S:.0f} s") from None


def _on_running_env(scenario: typing.Callable[[typing.Any, typing.Any, dict[str, subprocess.Popen]], typing.Coroutine[typing.Any, typing.Any, None]], *, auto_reset: bool = False, period: float = 1.0, misses: int = 2, spawn: bool = True) -> None:
    import rclpy.parameter

    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.testing.env_host import arena_on_dummy, release_node

    async def run() -> None:
        async with arena_on_dummy(on_taken=pytest.skip) as rig:
            overrides = [
                rclpy.parameter.Parameter("env_id", value=rig.env_id),
                rclpy.parameter.Parameter("world", value="map_empty"),
                rclpy.parameter.Parameter("sim", value="dummy"),
                rclpy.parameter.Parameter("human", value="dummy"),
                rclpy.parameter.Parameter("acoustics", value="none"),
                rclpy.parameter.Parameter("task.episode.auto_reset", value=auto_reset),
                rclpy.parameter.Parameter("task.episode.node_ping.period", value=period),
                rclpy.parameter.Parameter("task.episode.node_ping.misses", value=misses),
            ]
            env = EpisodeNode(namespace=f"/{rig.namespace}", parameter_overrides=overrides)
            rig.executor.add_node(env)
            children: dict[str, subprocess.Popen] = {}
            try:
                await asyncio.wait_for(env.setup(), 60.0)
                env.trigger_activate()
                children = {name: subprocess.Popen([sys.executable, "-c", _CHILD, name, env.get_namespace()]) for name in (("healthy_a", "healthy_b", "healthy_c", "victim") if spawn else ())}
                try:
                    await scenario(env, rig, children)
                finally:
                    for child in children.values():
                        _retire(child)
                    mine = {(name, env.get_namespace()) for name in children}
                    await _until(lambda: not mine & set(rig.probe.get_node_names_and_namespaces()), "the children to leave the graph")
                    await asyncio.wait_for(env.teardown(), 60.0)
            finally:
                rig.executor.remove_node(env)
                release_node(env)

    asyncio.run(run())


async def _start_episode(env: typing.Any) -> asyncio.Task:
    import arena_runtime_msgs.msg

    episode = asyncio.ensure_future(env._run_episode())
    for _ in range(600):
        if env._episodes.current.outcome_state == arena_runtime_msgs.msg.EpisodeRecord.RUNNING:
            return episode
        await asyncio.sleep(0.1)
    raise AssertionError("the episode never started running")


async def _until(pred: typing.Callable[[], bool], what: str, timeout: float = 60.0) -> None:
    for _ in range(int(timeout / 0.1)):
        if pred():
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


async def _warm_up(env: typing.Any) -> None:
    await _until(lambda: env._node_pinger is not None and len(env._node_pinger._tally._misses) >= 4, "every node to answer")


def test_the_watchdog_faults_a_running_episode_on_a_frozen_node(rclpy_context: object, fake_task_layer: object) -> None:
    import arena_runtime_msgs.action

    async def scenario(env: typing.Any, rig: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        episode = await _start_episode(env)
        await _warm_up(env)
        os.kill(children["victim"].pid, signal.SIGSTOP)
        result = await asyncio.wait_for(episode, 60.0)
        reason = f"node {env.get_namespace()}/victim stopped answering or left its active state"
        assert (result.state, result.info) == (arena_runtime_msgs.action.RunEpisode.Result.FATAL, reason)

    _on_running_env(scenario)


def test_the_watchdog_only_logs_a_frozen_node_in_standalone_mode(rclpy_context: object, fake_task_layer: object) -> None:
    from rcl_interfaces.msg import Log

    from arena_runtime.testing.env_host import NodeLog

    async def scenario(env: typing.Any, rig: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        log = NodeLog(rig.probe, env)
        episode = await _start_episode(env)
        await _warm_up(env)
        os.kill(children["victim"].pid, signal.SIGSTOP)
        reason = f"node {env.get_namespace()}/victim stopped answering or left its active state"
        await _until(lambda: reason in log.lines(Log.ERROR), "the hung node to be logged")
        assert not episode.done()
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    _on_running_env(scenario, auto_reset=True)


def test_the_watchdog_pings_nobody_between_episodes(rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario(env: typing.Any, rig: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await asyncio.sleep(3.5)
        env._watch_nodes()
        assert env._node_watch_task is None
        assert env._node_pinger is None

    _on_running_env(scenario, spawn=False)


def test_the_watchdog_starts_no_round_while_one_is_in_flight(rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario(env: typing.Any, rig: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        episode = await _start_episode(env)
        env._watch_nodes()
        first = env._node_watch_task
        assert first is not None
        env._watch_nodes()
        assert env._node_watch_task is first
        await first
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    _on_running_env(scenario, period=0.0, spawn=False)


def test_the_watchdog_pings_at_most_once_a_period(rclpy_context: object, fake_task_layer: object) -> None:
    async def scenario(env: typing.Any, rig: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        episode = await _start_episode(env)
        await _until(lambda: env._node_watch_task is not None, "the first round")
        first = env._node_watch_task
        await first
        env._watch_nodes()
        assert env._node_watch_task is first
        fake_task_layer.task.finished = True
        await asyncio.wait_for(episode, 60.0)

    _on_running_env(scenario, period=30.0, spawn=False)
