"""The map_server bringup lands in the task generator namespace, also when relaunched."""

from __future__ import annotations

import asyncio
import os
import threading

import pytest

from clocks import Clock


@pytest.fixture(scope="module", autouse=True)
def _require_ament() -> None:
    if "AMENT_PREFIX_PATH" not in os.environ:
        pytest.skip("AMENT_PREFIX_PATH unset: source install/setup.bash")


def _node_levels(description) -> dict[str, str | None]:
    import launch
    from arena_bringup.extensions.NodeLogLevelExtension import NodeLogLevelExtension
    from launch_ros.actions import Node

    ctx = launch.LaunchContext()
    levels: dict[str, str | None] = {}

    def walk(entity) -> None:
        if isinstance(entity, Node):
            entity._perform_substitutions(ctx)
            args, _ = NodeLogLevelExtension().prepare_for_execute(ctx, {}, entity)
            levels[entity.node_name] = args[1][0].text if args else None
        elif isinstance(entity, launch.LaunchDescription):
            for child in entity.entities:
                walk(child)
        elif isinstance(entity, launch.Action):
            for child in entity.execute(ctx) or []:
                walk(child)

    walk(description)
    return levels


def test_map_server_bringup_is_under_the_namespace() -> None:
    from arena_runtime.env.world_manager.world_manager_ros import map_server_launch_description

    assert set(_node_levels(map_server_launch_description("/arena/env_3/arena_env_node", "warn"))) == {
        "/arena/env_3/arena_env_node/map_server",
        "/arena/env_3/arena_env_node/lifecycle_manager_map_server",
    }


def test_map_server_bringup_logs_by_the_env_rule_set() -> None:
    from arena_runtime.env.world_manager.world_manager_ros import map_server_launch_description

    levels = _node_levels(map_server_launch_description("/arena/env_3/arena_env_node", "{**/map_server:info, warn}"))
    assert levels == {
        "/arena/env_3/arena_env_node/map_server": "info",
        "/arena/env_3/arena_env_node/lifecycle_manager_map_server": "warn",
    }


def _probe_class() -> type:
    from arena_rclpy_mixins.LifecycleClient import AsyncLifecycleClient
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer
    from arena_rclpy_mixins.ServiceNamespace import ServiceNamespace
    from arena_rclpy_mixins.Time import Time

    from arena_runtime.env.constants.runtime import Configuration

    class Probe(AsyncLifecycleClient, ServiceNamespace, ROSParamServer):
        skew = Clock()
        launches = 0

        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.conf = Configuration(self)

        @property
        def wall_time(self) -> Time:
            return super().wall_time + Time.from_float(self.skew.ahead)

        async def do_launch_tracked(self, launch_description: object) -> object:
            self.launches += 1
            return await super().do_launch_tracked(launch_description)

    return Probe


def _node_processes(name: str) -> dict[int, str]:
    """The namespace of each running process whose command line names it as the node name, by its pid."""
    found: dict[int, str] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"{entry.path}/cmdline", "rb") as f:
                remaps = dict(arg.split(":=", 1) for arg in f.read().decode(errors="replace").split("\0") if arg.startswith(("__node:=", "__ns:=")))
        except OSError:
            continue
        if remaps.get("__node") == name:
            found[int(entry.name)] = remaps.get("__ns", "/")
    return found


async def _graph_settles(node, namespace: str, wanted: dict[str, int], timeout: float) -> list[str]:
    """The node names under namespace once they hold exactly the wanted counts, or as they stand after timeout seconds."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        names = [name for name, ns in node.get_node_names_and_namespaces() if ns == namespace]
        if all(names.count(name) == count for name, count in wanted.items()) or asyncio.get_running_loop().time() >= deadline:
            return names
        await asyncio.sleep(0.2)


def test_relaunch_replaces_the_bringup_in_the_namespace() -> None:
    import lifecycle_msgs.msg
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor

    from arena_runtime.env.world_manager.world_manager_ros import MapServerHandler

    namespace = f"/map_server_relaunch_{os.getpid()}"
    context = Context()
    rclpy.init(context=context)

    async def main() -> tuple[bool, bool, bool, dict[int, str], dict[int, str], list[str]]:
        node = _probe_class()("probe", namespace=namespace, context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        handler = MapServerHandler(node=node)
        map_server = f"{namespace}/probe/map_server"
        active = lifecycle_msgs.msg.State.PRIMARY_STATE_ACTIVE
        try:
            await handler.launch_map_server("warn")
            first = handler._map_server_launch
            assert first is not None
            await asyncio.wait_for(handler.ensure_map_server(), timeout=150.0)
            first_active = await node.wait_for_lifecycle_state_async(map_server, active, timeout=5.0)
            before = _node_processes("map_server")
            await handler.launch_map_server("warn")
            first_gone = first.task.done()
            await asyncio.wait_for(handler.ensure_map_server(), timeout=150.0)
            relaunch_active = await node.wait_for_lifecycle_state_async(map_server, active, timeout=5.0)
            after = _node_processes("map_server")
            root = await _graph_settles(node, "/", {"map_server": 0}, timeout=15.0)
            return first_active, first_gone, relaunch_active, before, after, root
        finally:
            await node.kill_launches()
            executor.shutdown()
            node.destroy_node()

    try:
        first_active, first_gone, relaunch_active, before, after, root = asyncio.run(main())
    finally:
        rclpy.shutdown(context=context)

    assert first_active
    assert first_gone
    assert relaunch_active
    first, second = ({pid for pid, ns in processes.items() if ns == f"{namespace}/probe"} for processes in (before, after))
    assert len(first) == len(second) == 1
    assert first.isdisjoint(after)
    assert "map_server" not in root


def _ensure_on_unmanaged_map_server(label: str, yaml_filename: str, wanted: dict[str, int]) -> tuple[bool, bool, list[str], dict[int, str]]:
    import launch
    import launch.events.process
    import launch_ros.actions
    import launch_ros.event_handlers
    import lifecycle_msgs.msg
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor

    from arena_runtime.env.world_manager.world_manager_ros import MapServerHandler

    namespace = f"/map_server_{label}_{os.getpid()}"
    context = Context()
    rclpy.init(context=context)

    async def main() -> tuple[bool, bool, list[str], dict[int, str]]:
        node = _probe_class()("probe", namespace=namespace, context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        handler = MapServerHandler(node=node)
        map_server = f"{namespace}/probe/map_server"
        server = launch_ros.actions.LifecycleNode(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            namespace=f"{namespace}/probe",
            parameters=[{"topic_name": "map", "frame_id": "map", "yaml_filename": yaml_filename}],
        )
        unmanaged = launch.LaunchDescription(
            [
                server,
                launch.actions.RegisterEventHandler(
                    launch_ros.event_handlers.OnStateTransition(
                        target_lifecycle_node=server,
                        goal_state="finalized",
                        entities=[launch.actions.EmitEvent(event=launch.events.process.ShutdownProcess(process_matcher=launch.events.matches_action(server)))],
                    )
                ),
            ]
        )
        try:
            await node.do_launch_tracked(unmanaged)
            unconfigured = await node.wait_for_lifecycle_state_async(map_server, lifecycle_msgs.msg.State.PRIMARY_STATE_UNCONFIGURED, timeout=60.0)
            hurry = asyncio.ensure_future(node.skew.run_until(lambda: node.launches > 1, 1.0, every=0.1, patience=150.0))
            try:
                await asyncio.wait_for(handler.ensure_map_server(), timeout=150.0)
            finally:
                hurry.cancel()
            active = await node.wait_for_lifecycle_state_async(map_server, lifecycle_msgs.msg.State.PRIMARY_STATE_ACTIVE, timeout=5.0)
            names = await _graph_settles(node, f"{namespace}/probe", wanted, timeout=15.0)
            managers = {pid: ns for pid, ns in _node_processes("lifecycle_manager_map_server").items() if ns == f"{namespace}/probe"}
            return unconfigured, active, names, managers
        finally:
            await node.kill_launches()
            executor.shutdown()
            node.destroy_node()

    try:
        return asyncio.run(main())
    finally:
        rclpy.shutdown(context=context)


def test_ensure_moves_an_answering_map_server_to_active_without_a_relaunch() -> None:
    unconfigured, active, names, managers = _ensure_on_unmanaged_map_server("unmanaged", "", {"map_server": 1})

    assert unconfigured
    assert active
    assert "lifecycle_manager_map_server" not in names
    assert not managers


def test_ensure_relaunches_an_answering_map_server_that_does_not_advance() -> None:
    unconfigured, active, names, _ = _ensure_on_unmanaged_map_server("stuck", "/nonexistent/map.yaml", {"map_server": 1, "lifecycle_manager_map_server": 1})

    assert unconfigured
    assert active
    assert "lifecycle_manager_map_server" in names
    assert names.count("map_server") == 1
