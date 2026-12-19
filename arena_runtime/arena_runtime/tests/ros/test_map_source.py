from __future__ import annotations

import asyncio
import pathlib

import pytest
import yaml

try:
    import lifecycle_msgs.msg
    import lifecycle_msgs.srv
    import nav2_msgs.srv
    from arena_rclpy_mixins.spin import create_executor
    from arena_runtime.env.world_manager.world_manager_ros import WorldManagerROS
    from arena_runtime.testing.env_host import EnvHost, stop_executor
    from arena_runtime_msgs.srv import ConfirmWorld
    from arena_simulation_setup.tree.World import WorldIdentifier
    from rclpy.parameter import Parameter
    from world_rig import environment_on_dummy
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

WORLD = "hospital_1_bare"


def _serve_map_server(node: EnvHost, loads: list[bytes]) -> None:
    def get_state(request: lifecycle_msgs.srv.GetState.Request, response: lifecycle_msgs.srv.GetState.Response) -> lifecycle_msgs.srv.GetState.Response:
        response.current_state.id = lifecycle_msgs.msg.State.PRIMARY_STATE_ACTIVE
        return response

    def confirm_world(request: ConfirmWorld.Request, response: ConfirmWorld.Response) -> ConfirmWorld.Response:
        response.success = True
        response.reallocated = False
        return response

    def load_map(request: nav2_msgs.srv.LoadMap.Request, response: nav2_msgs.srv.LoadMap.Response) -> nav2_msgs.srv.LoadMap.Response:
        with open(request.map_url) as map_file:
            image = yaml.safe_load(map_file)["image"]
        loads.append((pathlib.Path(request.map_url).parent / image).read_bytes())
        response.result = nav2_msgs.srv.LoadMap.Response.RESULT_SUCCESS
        return response

    node.create_service(lifecycle_msgs.srv.GetState, str(node.service_namespace("map_server", "get_state")), get_state)
    node.create_service(ConfirmWorld, "/arena/confirm_world", confirm_world)
    node.create_service(nav2_msgs.srv.LoadMap, str(node.service_namespace("map_server", "load_map")), load_map)


def test_first_map_server_bringup_serves_the_disk_map() -> None:
    world_view = WorldIdentifier(WORLD).resolve_sync()
    map_yaml = world_view.map_yaml(world_view.load().level_ids[0])
    png = map_yaml.parent / yaml.safe_load(map_yaml.read_text())["image"]
    loads: list[bytes] = []

    class OffProcessMapServer(WorldManagerROS):
        async def launch_map_server(self, log_spec: str) -> None:
            del log_spec

    async def main() -> None:
        executor = create_executor()
        node = EnvHost("map_source_host", automatically_declare_parameters_from_overrides=True, parameter_overrides=[Parameter("debug.map_source", value="disk"), Parameter("world", value=WORLD)])
        executor.add_node(node)
        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        try:
            _serve_map_server(node, loads)
            manager = OffProcessMapServer(node=node, environment_manager=await environment_on_dummy(node))
            node.host(world_manager=manager)
            await manager.start()
            await asyncio.wait_for(manager.require_map_server(), 60.0)
        finally:
            await stop_executor(executor, spin)

    asyncio.run(main())
    assert loads == [png.read_bytes()]
