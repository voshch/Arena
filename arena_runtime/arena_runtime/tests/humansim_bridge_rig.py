"""A real ArenaHumanSimulator on an env host node, its arena_humansim services served by a recording engine."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import os
import threading
import time
import typing
import uuid
from collections.abc import Coroutine

import rclpy.executors
import rclpy.node
import rclpy.task
from arena_humansim_msgs.srv import (
    AddObstacles,
    AddWalls,
    AddWorldObjects,
    NotifyStimulus,
    RemoveAgents,
    RemoveObstacles,
    RemoveWalls,
    RemoveWorldObjects,
    ResetSimulation,
    SetTeleportZones,
    SetWaypoints,
    SetZoneAccess,
    SpawnAgents,
    TeleportAgents,
    UpdateRobot,
)
from arena_rclpy_mixins.shared import Namespace
from builtin_interfaces.msg import Time
from rcl_interfaces.msg import SetParametersResult
from rcl_interfaces.srv import SetParameters, SetParametersAtomically
from rclpy.impl import rcutils_logger
from rosgraph_msgs.msg import Clock

from arena_runtime.acoustics import AcousticsSimulatorRegistry
from arena_runtime.env.constants import Constants
from arena_runtime.env.realizer import Realizer
from arena_runtime.humans import BaseHumanSimulator
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
from arena_runtime.sim.dummy_simulator import DummySimulator
from arena_runtime.testing.env_host import EnvHost

_STOP_S = 2.0

SERVICES: dict[str, type] = {
    ArenaHumanSimulator.SERVICE_SPAWN_AGENTS: SpawnAgents,
    ArenaHumanSimulator.SERVICE_REMOVE_AGENTS: RemoveAgents,
    ArenaHumanSimulator.SERVICE_UPDATE_ROBOT: UpdateRobot,
    ArenaHumanSimulator.SERVICE_SET_WAYPOINTS: SetWaypoints,
    ArenaHumanSimulator.SERVICE_NOTIFY_STIMULUS: NotifyStimulus,
    ArenaHumanSimulator.SERVICE_ADD_WALLS: AddWalls,
    ArenaHumanSimulator.SERVICE_REMOVE_WALLS: RemoveWalls,
    ArenaHumanSimulator.SERVICE_ADD_OBSTACLES: AddObstacles,
    ArenaHumanSimulator.SERVICE_REMOVE_OBSTACLES: RemoveObstacles,
    ArenaHumanSimulator.SERVICE_ADD_WORLD_OBJECTS: AddWorldObjects,
    ArenaHumanSimulator.SERVICE_REMOVE_WORLD_OBJECTS: RemoveWorldObjects,
    ArenaHumanSimulator.SERVICE_SET_TELEPORT_ZONES: SetTeleportZones,
    ArenaHumanSimulator.SERVICE_SET_ZONE_ACCESS: SetZoneAccess,
    ArenaHumanSimulator.SERVICE_TELEPORT_AGENTS: TeleportAgents,
    ArenaHumanSimulator.SERVICE_RESET: ResetSimulation,
}

rcutils_logger._internal_callers.append(os.path.realpath(__file__))


class RecordingLogger:
    """A node logger that also keeps every line it is given."""

    LEVELS = ("debug", "info", "warning", "warn", "error", "fatal")

    def __init__(self, real: typing.Any, lines: list[str]) -> None:
        self._real = real
        self._lines = lines

    def get_child(self, name: str) -> RecordingLogger:
        return RecordingLogger(self._real.get_child(name), self._lines)

    def __getattr__(self, name: str) -> typing.Any:
        attribute = getattr(self._real, name)
        if name not in self.LEVELS:
            return attribute

        def log(message: str, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            self._lines.append(f"{name}: {message}")
            return attribute(message, *args, **kwargs)

        return log


class Host(EnvHost):
    """The env node the bridge runs on, recording the semantic writes the env authority receives and the lines it logs."""

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        self.log_lines: list[str] = []
        self._recording: RecordingLogger | None = None
        self.semantic_writes: list[tuple[str, str, str]] = []
        super().__init__(*args, **kwargs)

    def get_logger(self) -> RecordingLogger:
        if self._recording is None:
            self._recording = RecordingLogger(super().get_logger(), self.log_lines)
        return self._recording

    def _set_semantic(self, entity: str, field: str, value: str) -> bool:
        self.semantic_writes.append((entity, field, value))
        return True


class Engine:
    """The arena_humansim engine's services, answering every request and keeping it by service name."""

    def __init__(self, node: Host, *, removed: bool = True) -> None:
        self.removed = removed
        self.spawns = True
        self.requests: dict[str, list[typing.Any]] = {name: [] for name in SERVICES}
        self.ids = itertools.count(1)
        for name, kind in SERVICES.items():
            node.create_service(kind, str(node.service_namespace(name)), lambda request, response, name=name: self._answer(name, request, response))
        node.create_service(SetParametersAtomically, str(node.service_namespace("arena_humansim", "set_parameters_atomically")), self._set_params)
        node.create_service(SetParameters, str(node.service_namespace("arena_humansim_viz", "set_parameters")), self._set_viz_params)

    def _answer(self, name: str, request: typing.Any, response: typing.Any) -> typing.Any:
        self.requests[name].append(request)
        response.success = self.removed if name == ArenaHumanSimulator.SERVICE_REMOVE_AGENTS else self.spawns if name == ArenaHumanSimulator.SERVICE_SPAWN_AGENTS else True
        if name == ArenaHumanSimulator.SERVICE_SPAWN_AGENTS:
            response.spawned_ids = [agent.agent_id or next(self.ids) for agent in request.agents]
        return response

    @staticmethod
    def _set_params(request: SetParametersAtomically.Request, response: SetParametersAtomically.Response) -> SetParametersAtomically.Response:
        del request
        response.result = SetParametersResult(successful=True)
        return response

    @staticmethod
    def _set_viz_params(request: SetParameters.Request, response: SetParameters.Response) -> SetParameters.Response:
        response.results = [SetParametersResult(successful=True) for _ in request.parameters]
        return response

    def __getitem__(self, name: str) -> list[typing.Any]:
        return self.requests[name]

    @property
    def stimuli(self) -> list[tuple[int, str, float]]:
        return [(r.agent_id, r.stimulus, round(r.intensity, 3)) for r in self.requests[ArenaHumanSimulator.SERVICE_NOTIFY_STIMULUS]]


class BridgeRig:
    """A bridge, its simulator and its engine on one env node spun in a worker thread, driven from the test thread through `run`."""

    def __init__(self, *, level_origins: dict[str, tuple[float, float]] | None = None, x: float = 100.0, y: float = 50.0, prefix: str = "env_0", removed: bool = True, simulator: type[DummySimulator] = DummySimulator) -> None:
        self._level_origins = dict(level_origins or {})
        self._config = Realizer._Configuration(x=x, y=y, prefix=prefix)
        self._removed = removed
        self._simulator_type = simulator
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._executor: rclpy.executors.SingleThreadedExecutor | None = None
        self._spin_thread: threading.Thread | None = None
        self._spin_done = rclpy.task.Future()

    def __enter__(self) -> BridgeRig:
        self._loop_thread.start()
        try:
            self.run(self._start())
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self.run(self._stop())
        finally:
            self._close()

    def _close(self) -> None:
        """Stop the spin thread, then free the executor and the node once it is gone, then stop the loop."""
        self._spin_done.set_result(None)
        spinning = False
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=_STOP_S)
            spinning = self._spin_thread.is_alive()
        if self._executor is not None and not spinning:
            self._executor.shutdown(timeout_sec=_STOP_S)
            self.node.destroy_node()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._loop_thread.join(timeout=_STOP_S)
        self._loop.close()
        assert not spinning, f"the rig's spin thread still runs {_STOP_S} s after it was told to stop"

    def run[T](self, coro: Coroutine[typing.Any, typing.Any, T], timeout: float = 30.0) -> T:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def _stop(self) -> None:
        await self.simulator.stop_mechanisms()
        tasks = asyncio.all_tasks() - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _start(self) -> None:
        suffix = uuid.uuid4().hex[:8]
        namespace = Namespace(f"/humansim_rig_{suffix}")
        self.node = Host(f"humansim_rig_{suffix}", namespace=str(namespace), automatically_declare_parameters_from_overrides=True)
        self.namespace = namespace
        self._executor = rclpy.executors.SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self.realizer = Realizer(self._config, dict(self._level_origins))
        self.simulator = self._simulator_type(node=self.node, namespace=namespace, realizer=self.realizer)
        self.acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=self.node, namespace=namespace)
        self.bridge = ArenaHumanSimulator(node=self.node, namespace=namespace, simulator=self.simulator, realizer=self.realizer, acoustics=self.acoustics)
        self.engine = Engine(self.node, removed=self._removed)
        self._clock = self.node.create_publisher(Clock, "/clock", 10)
        self._spin_thread = threading.Thread(target=self._executor.spin_until_future_complete, args=(self._spin_done,), daemon=True)
        self._spin_thread.start()
        for client in (self.bridge._spawn_client, self.bridge._remove_client, self.bridge._notify_stimulus_client, self.bridge._set_params_client):
            assert await client.ensure(timeout_sec=5.0)

    def call[T](self, function: typing.Callable[..., T], *args: typing.Any) -> T:
        async def invoke() -> T:
            return function(*args)

        return self.run(invoke())

    def build[S: BaseHumanSimulator](self, kind: type[S]) -> S:
        return self.call(lambda: kind(node=self.node, namespace=self.namespace, simulator=self.simulator, realizer=self.realizer, acoustics=self.acoustics))

    def set_clock(self, seconds: float) -> None:
        deadline = time.monotonic() + 10.0
        while self.node.sim_time.to_seconds() < seconds:
            assert time.monotonic() < deadline, "the node never saw the clock"
            self._clock.publish(Clock(clock=Time(sec=int(seconds), nanosec=round((seconds % 1.0) * 1e9))))
            time.sleep(0.02)

    def wait_for(self, predicate: typing.Callable[[], bool], what: str, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            assert time.monotonic() < deadline, f"timed out waiting for {what}"
            time.sleep(0.02)

    @contextlib.contextmanager
    def engine_params(self, **params: float) -> typing.Iterator[None]:
        """The engine node's own parameters, dots written as double underscores."""
        namespace, _, name = str(self.node.service_namespace("arena_humansim")).rpartition("/")
        node = rclpy.node.Node(name, namespace=namespace)
        for key, value in params.items():
            node.declare_parameter(key.replace("__", "."), value)
        self._executor.add_node(node)
        try:
            yield
        finally:
            self._executor.remove_node(node)
            node.destroy_node()


def run_on[T](bridge: ArenaHumanSimulator, coro: Coroutine[typing.Any, typing.Any, T], timeout: float = 30.0) -> T:
    return asyncio.run_coroutine_threadsafe(coro, bridge.node.event_loop).result(timeout)


def call_on[T](bridge: ArenaHumanSimulator, function: typing.Callable[..., T], *args: typing.Any) -> T:
    async def invoke() -> T:
        return function(*args)

    return run_on(bridge, invoke())
