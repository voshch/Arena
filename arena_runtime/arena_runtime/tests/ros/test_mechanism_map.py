"""Opt-in mechanism map: blocked-door logic, PNG painting, WorldManagerROS push flow (no map_server)."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import pytest

try:
    import PIL.Image
    from arena_runtime.sim._semantics import SemanticEntitySnapshot
    from arena_simulation_setup.shared import Door
    from arena_simulation_setup.tree.World.Map import Map
    from arena_simulation_setup.utils.geometry import Position as GeoPosition

    from arena_runtime.env.world_manager import mechanism_map
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")


def _door(name: str, *, activation: float = 3.0, gate: dict | None = None, start=(4.0, 1.5), end=(4.0, 2.5)) -> Door:
    semantics = [{"preset": "gate", "params": gate}] if gate is not None else []
    return Door(name=name, start=GeoPosition(*start, 0.0), end=GeoPosition(*end, 0.0), activation_distance=activation, semantics=semantics)


def _snap(entity: str, kind: str, *, state: str | None = None, locked: bool | None = None) -> SemanticEntitySnapshot:
    discrete = {} if state is None else {"state": state}
    predicates = {} if locked is None else {"locked": locked}
    return SemanticEntitySnapshot(entity, kind, discrete, {}, predicates)


# blocked_doors


def test_plain_door_never_blocked():
    assert mechanism_map.blocked_doors([("d", _door("d"))], [_snap("d", "door", state="closed")], ["jackal"]) == frozenset()


def test_zero_activation_blocked_until_held_open():
    doors = [("d", _door("d", activation=0.0))]
    assert mechanism_map.blocked_doors(doors, [_snap("d", "door", state="closed")], ["jackal"]) == {"d"}
    assert mechanism_map.blocked_doors(doors, [], ["jackal"]) == {"d"}
    assert mechanism_map.blocked_doors(doors, [_snap("d", "door", state="open")], ["jackal"]) == frozenset()
    assert mechanism_map.blocked_doors(doors, [_snap("d", "door", state="opening")], ["jackal"]) == frozenset()


def test_locked_gate_blocks_unauthorized_robot_only():
    doors = [("env0/g", _door("g", gate={"authorized": ["jackal"], "locked": False}))]
    locked = [_snap("env0/g", "door", state="closed"), _snap("env0/g", "gate", locked=True)]
    assert mechanism_map.blocked_doors(doors, locked, ["jackal"]) == frozenset()
    assert mechanism_map.blocked_doors(doors, locked, ["env0/jackal"]) == frozenset()
    assert mechanism_map.blocked_doors(doors, locked, ["burger", "env0/burger"]) == {"env0/g"}
    unlocked = [_snap("env0/g", "door", state="closed"), _snap("env0/g", "gate", locked=False)]
    assert mechanism_map.blocked_doors(doors, unlocked, ["burger"]) == frozenset()


def test_gate_falls_back_to_authored_initial_lock():
    doors = [("g", _door("g", gate={"authorized": [], "locked": True}))]
    assert mechanism_map.blocked_doors(doors, [], ["jackal"]) == {"g"}
    doors = [("g", _door("g", gate={"authorized": [], "locked": False}))]
    assert mechanism_map.blocked_doors(doors, [], ["jackal"]) == frozenset()


def test_gate_config_reads_preset():
    is_gate, authorized, locked = mechanism_map.gate_config(_door("g", gate={"authorized": ["a", "b"], "unlock_on": "alarm", "locked": True}))
    assert is_gate and authorized == {"a", "b"} and locked is True
    assert mechanism_map.gate_config(_door("p"))[0] is False


# paint_segments


def _blank_map(w: int = 100, h: int = 60, origin=(-1.0, -1.0), resolution: float = 0.1) -> tuple[bytes, str]:
    buf = io.BytesIO()
    PIL.Image.new("L", (w, h), 255).save(buf, format="PNG")
    return buf.getvalue(), Map.generate_map_yaml(resolution=resolution, filename="map.png", origin=origin)


def _pixel(png: bytes, yaml_text: str, x: float, y: float) -> int:
    import yaml

    meta = yaml.safe_load(yaml_text)
    img = PIL.Image.open(io.BytesIO(png))
    col = int((x - meta["origin"][0]) / meta["resolution"])
    row = img.size[1] - 1 - int((y - meta["origin"][1]) / meta["resolution"])
    value = img.getpixel((col, row))
    return value[0] if isinstance(value, tuple) else value


def test_paint_marks_segment_occupied_in_nav2_image_frame():
    png, yaml_text = _blank_map()
    painted = mechanism_map.paint_segments(png, yaml_text, [((4.0, 1.5), (4.0, 2.5), 0.1)])
    assert _pixel(painted, yaml_text, 4.0, 2.0) == 0
    assert _pixel(painted, yaml_text, 4.0, 1.55) == 0
    assert _pixel(painted, yaml_text, 4.0, 2.45) == 0
    assert _pixel(painted, yaml_text, 6.0, 2.0) == 255
    assert _pixel(painted, yaml_text, 4.0, 3.5) == 255
    assert _pixel(png, yaml_text, 4.0, 2.0) == 255


def test_paint_rgb_image():
    buf = io.BytesIO()
    PIL.Image.new("RGB", (100, 60), (255, 255, 255)).save(buf, format="PNG")
    yaml_text = Map.generate_map_yaml(resolution=0.1, filename="map.png", origin=(0.0, 0.0))
    painted = mechanism_map.paint_segments(buf.getvalue(), yaml_text, [((1.0, 1.0), (3.0, 3.0), 0.1)])
    assert PIL.Image.open(io.BytesIO(painted)).getpixel((20, 59 - 20)) == (0, 0, 0)


# door mask


def test_door_mask_leaves_out_the_doors_served_as_blocked():
    locked, plain = _door("g", activation=0.0), _door("p", start=(6.0, 1.5), end=(6.0, 2.5))
    world_doors = [("env0/g/1", locked), ("env0/p/1", plain)]
    assert mechanism_map.mask_doors([locked, plain], world_doors, frozenset({"env0/g/1"})) == [plain]
    assert mechanism_map.mask_doors([locked, plain], world_doors, frozenset()) == [locked, plain]


# WorldManagerROS flow

WORLD = "mechanism_map_rig"
TIMEOUT = 10.0


def _write_world(root, doors: list[dict], ramps: list[dict], level_origin: tuple[float, float] | None) -> None:
    import yaml

    world = root / "worlds" / WORLD
    world.mkdir(parents=True)
    zone = {"name": "z", "polygon": [[0.0, 0.0], [8.0, 0.0], [8.0, 4.0], [0.0, 4.0]]}
    level = {"id": "1", "zones": [zone], "doors": doors, "ramps": ramps}
    (world / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [level]}), encoding="utf-8")
    if level_origin is not None:
        (world / "level_origins.yaml").write_text(yaml.safe_dump({"1": list(level_origin)}), encoding="utf-8")


def _door_entry(name: str, *, activation: float = 3.0, gate: dict | None = None) -> dict:
    entry: dict = {"name": name, "span": [[4.0, 1.5], [4.0, 2.5]], "activation_distance": activation}
    if gate is not None:
        entry["semantics"] = [{"preset": "gate", "params": gate}]
    return entry


class _Rig:
    def __init__(self, manager, node, realizer, simulator, loads, grids) -> None:
        self.manager = manager
        self.node = node
        self.realizer = realizer
        self.simulator = simulator
        self.loads = loads
        self.grids = grids

    def name(self, door: str) -> str:
        return str(self.realizer.prefix(door, "1"))

    def snap(self, door: str, kind: str, **fields) -> SemanticEntitySnapshot:
        return _snap(self.name(door), kind, **fields)

    def cell(self, x: float, y: float) -> int:
        grid = self.grids[-1]
        res = grid.info.resolution
        col = int((x - grid.info.origin.position.x) / res)
        row = int((y - grid.info.origin.position.y) / res)
        return grid.data[row * grid.info.width + col]

    async def until(self, condition) -> None:
        deadline = asyncio.get_running_loop().time() + TIMEOUT
        while not condition():
            assert asyncio.get_running_loop().time() < deadline, "timed out"
            await asyncio.sleep(0.02)

    async def settle(self) -> None:
        await asyncio.sleep(0.3)


def _on_world_manager(tmp_path, monkeypatch, doors: list[dict], body, *, ramps: list[dict] | None = None, level_origin: tuple[float, float] | None = (10.0, 0.0)) -> None:
    """Run `body` on a real WorldManagerROS, the map server and confirm_world served by doubles."""
    import nav2_msgs.srv
    import nav_msgs.msg
    import rclpy.parameter
    import rclpy.qos
    import yaml
    from arena_rclpy_mixins.spin import create_executor
    from arena_runtime_msgs.srv import ConfirmWorld

    from arena_runtime.acoustics import AcousticsSimulatorRegistry
    from arena_runtime.env.constants import Constants
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.world_manager.world_manager_ros import WorldManagerROS
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.testing.env_host import EnvHost, stop_executor

    _write_world(tmp_path, doors, ramps or [], level_origin)
    monkeypatch.setenv("ARENA_ASSETS_DIR_LOCAL", str(tmp_path))

    snapshots: list[SemanticEntitySnapshot] = []

    class Simulator(DummySimulator):
        def semantics_snapshot(self) -> list[SemanticEntitySnapshot]:
            return list(snapshots)

    class ManagerWithoutMapServerProcess(WorldManagerROS):
        async def launch_map_server(self, log_spec: str) -> None:
            del log_spec

        async def ensure_map_server(self) -> None:
            return

    loads: list[tuple[bytes, str]] = []
    grids: list = []

    def on_load_map(request, response):
        map_yaml = yaml.safe_load(open(request.map_url).read())
        image = (Path(request.map_url).parent / map_yaml["image"]).read_bytes()
        loads.append((image, open(request.map_url).read()))
        response.result = nav2_msgs.srv.LoadMap.Response.RESULT_SUCCESS
        return response

    def on_confirm_world(request, response):
        del request
        response.success = True
        response.reallocated = False
        return response

    async def main() -> None:
        executor = create_executor()
        node = EnvHost("env_host", automatically_declare_parameters_from_overrides=True, parameter_overrides=[rclpy.parameter.Parameter("world", value=WORLD)])
        executor.add_node(node)
        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix="env_0"), level_origins={"1": (0.0, 0.0)})
            simulator = Simulator(node=node, namespace=node._namespace, realizer=realizer)
            acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=node, namespace=node._namespace)
            human = NoopHumanSimulator(node=node, namespace=node._namespace, simulator=simulator, realizer=realizer, acoustics=acoustics)
            environment = EnvironmentManager(node=node, simulator=simulator, human_simulator=human, realizer=realizer)
            node.host(realizer=realizer, simulator=simulator)
            node.create_service(nav2_msgs.srv.LoadMap, node.service_namespace("map_server", "load_map"), on_load_map)
            node.create_service(ConfirmWorld, "/arena/confirm_world", on_confirm_world)
            latched = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE)
            node.create_subscription(nav_msgs.msg.OccupancyGrid, "door_mask", grids.append, latched)
            manager = ManagerWithoutMapServerProcess(node=node, environment_manager=environment)
            node.host(world_manager=manager)
            await manager.start()
            await body(_Rig(manager, node, realizer, simulator, loads, grids), snapshots)
        finally:
            node._heartbeat_stop.set()
            await stop_executor(executor, spin)

    asyncio.run(main())


def test_door_mask_leaves_ramps_to_the_sensors(tmp_path, monkeypatch):
    ramps = [
        {"name": "slab", "mouth": [2.0, 1.0], "size": [4.0, 1.0], "rise": 0.5},
        {"name": "scan", "mouth": [2.0, 3.0], "size": [4.0, 1.0], "rise": 0.5, "floor": False},
    ]

    async def body(rig, snapshots):
        await rig.manager.require_map_server()
        await rig.until(lambda: rig.grids)
        assert (rig.cell(4.0, 1.0), rig.cell(4.0, 3.0), rig.cell(8.0, 1.0)) == (-1, -1, -1)

    _on_world_manager(tmp_path, monkeypatch, [], body, ramps=ramps, level_origin=None)


def test_world_manager_ros_mechanism_map_follows_semantics(tmp_path, monkeypatch):
    gate = _door_entry("g", gate={"authorized": ["jackal"], "locked": False})

    async def body(rig, snapshots):
        manager = rig.manager
        await manager.require_map_server()
        await rig.until(lambda: len(rig.loads) == 1 and rig.grids)
        png = rig.loads[0][0]
        yaml_text = rig.loads[0][1]
        assert rig.cell(14.0, 2.0) == 0

        snapshots[:] = [rig.snap("g", "gate", locked=True)]
        manager.publish_world_markers(snapshots)
        await rig.settle()
        assert len(rig.loads) == 1

        manager.set_mechanism_map(True, ["burger", "env_0/burger"])
        await rig.until(lambda: len(rig.loads) == 2)
        await rig.until(lambda: rig.cell(14.0, 2.0) == -1)
        assert _pixel(rig.loads[-1][0], yaml_text, 14.0, 2.0) == 0
        assert _pixel(rig.loads[-1][0], yaml_text, 4.0, 2.0) == 255

        manager.publish_world_markers(snapshots)
        await rig.settle()
        assert len(rig.loads) == 2

        snapshots[:] = [rig.snap("g", "gate", locked=False)]
        manager.publish_world_markers(snapshots)
        await rig.until(lambda: len(rig.loads) == 3)
        assert rig.loads[-1][0] == png
        await rig.until(lambda: rig.cell(14.0, 2.0) == 0)

        snapshots[:] = [rig.snap("g", "gate", locked=True)]
        manager.publish_world_markers(snapshots)
        await rig.until(lambda: len(rig.loads) == 4)
        await manager.require_map_server()
        assert _pixel(rig.loads[-1][0], yaml_text, 14.0, 2.0) == 0

        manager.set_mechanism_map(True, ["jackal"])
        await rig.until(lambda: rig.loads[-1][0] == png)
        snapshots[:] = [rig.snap("g", "gate", locked=True)]
        manager.set_mechanism_map(True, ["burger"])
        await rig.until(lambda: _pixel(rig.loads[-1][0], yaml_text, 14.0, 2.0) == 0)
        manager.set_mechanism_map(False, [])
        await rig.until(lambda: rig.loads[-1][0] == png)
        await rig.until(lambda: rig.cell(14.0, 2.0) == 0)

    _on_world_manager(tmp_path, monkeypatch, [gate], body)


def test_mechanism_map_without_map_server_is_noop(tmp_path, monkeypatch):
    async def body(rig, snapshots):
        rig.manager.set_mechanism_map(True, ["jackal"])
        await rig.settle()
        assert rig.loads == []
        assert rig.grids == []
        await rig.manager.require_map_server()
        await rig.until(lambda: len(rig.loads) == 1)
        assert _pixel(rig.loads[0][0], rig.loads[0][1], 14.0, 2.0) == 0

    _on_world_manager(tmp_path, monkeypatch, [_door_entry("d", activation=0.0)], body)
