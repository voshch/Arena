"""Robot navigation-stack adapters."""

from __future__ import annotations

import asyncio
import enum
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, ClassVar, NotRequired, TypedDict, Unpack

import attrs
from arena_rclpy_mixins.registry import ClassRegistry
from arena_robots.Sensor import SensorSpec, SensorType, SensorTypeOrStr
from arena_runtime_msgs.msg import RecordedTopic
from arena_viz.kinds import DisplayKind
from launch.actions import GroupAction

if TYPE_CHECKING:
    from arena_rclpy_mixins.shared import Namespace
    from arena_robots.bringup import Bringup
    from arena_robots.clients import Client
    from arena_robots.helpers import Helper
    from arena_robots.task_kinds import TaskKind

    from arena_runtime.env.request import TaskPhase
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.stream_watch import Now
    from arena_runtime.shared import Pose

_log = logging.getLogger(__name__)

CANCEL_TIMEOUT = 5.0
END_GOALS_TIMEOUT = 1.5

INTEGRITY_REASON = "scripted_driver"
MISSED_INPUTS_PREFIX = "planner ticks without inputs: "


TASK_PHASE_TOPIC = RecordedTopic(
    key="robot_task_phase",
    topic="{ns}/task_phase",
    msg_type="arena_runtime_msgs/msg/TaskPhase",
    robot_scoped=True,
    throttled=False,
    qos_transient_local=True,
    reliable=True,
    depth=0,
    recorded=True,
)


def scripted_recorded_topics(cap: str, instances: Iterable[str]) -> tuple[RecordedTopic, ...]:
    """One status topic per driver instance of a scripted cap, latched strings the recorder keeps whole."""
    return tuple(
        RecordedTopic(
            key=f"script_status_{cap}_{instance}" if instance else f"script_status_{cap}",
            topic=f"{{ns}}/script/{cap}/{instance}/status" if instance else f"{{ns}}/script/{cap}/status",
            msg_type="std_msgs/msg/String",
            robot_scoped=True,
            throttled=False,
            qos_transient_local=True,
            reliable=True,
            depth=0,
            recorded=True,
        )
        for instance in instances
    )


@attrs.frozen
class Drive:
    """A speed the robot drove at or was sent, the larger of the linear (m/s) and the angular (rad/s) one, and when in sim seconds."""

    at: float
    speed: float


@attrs.frozen
class ResetContext:
    """Immutable per-episode context handed to adapter reset methods."""

    rng: object
    start_pose: Pose | None = None
    episode_index: int = 0


class ActuatorCap(enum.StrEnum):
    """Canonical actuator-capability vocabulary."""

    MOBILE = "mobile"
    DRONE = "drone"
    MANIPULATOR = "arm"


type Cap = ActuatorCap | str


@attrs.frozen
class AdapterCtx:
    """Immutable config-time snapshot handed to an adapter."""

    namespace: Namespace
    robot_name: str
    frame: str
    arena_env_node: str
    env_namespace: str
    use_sim_time: bool
    base_frame: str
    odom_frame: str
    sensors: list[SensorSpec]
    tf_buffer: object
    node_handle: object


@attrs.frozen
class AdapterDisplayHint:
    """Declarative display entry attached to an adapter kind. Mirrors AdapterDisplay.msg."""

    name: str
    topic: str
    kind: DisplayKind
    topic_type: str = ""
    style_json: str = ""
    topic_must_exist: bool = False
    robot_colored: bool = False


class _AdapterMetaKwargs(TypedDict):
    accepts: Iterable[TaskKind]
    bringup: type[Bringup]
    cap: str
    displays: NotRequired[Iterable[AdapterDisplayHint]]
    client: NotRequired[type[Client] | None]
    clients: NotRequired[dict[TaskKind, type[Client]] | None]


@attrs.frozen
class AdapterMeta:
    """Canonical metadata block for an adapter class.

    Supply exactly one of `client` (shorthand for single-accept adapters) or
    `clients` (explicit per-TaskKind map for multi-accept adapters).  The
    constructor normalizes `client` into `clients` immediately via
    `__attrs_post_init__`, so callers can always read `meta.clients`.
    """

    accepts: frozenset[TaskKind] = attrs.field(converter=frozenset)
    bringup: type[Bringup]
    cap: str
    displays: tuple[AdapterDisplayHint, ...] = attrs.field(default=(), converter=tuple)
    client: type[Client] | None = None
    clients: dict[TaskKind, type[Client]] | None = None

    def __attrs_post_init__(self) -> None:
        if (self.client is None) == (self.clients is None):
            raise ValueError("AdapterMeta: supply exactly one of 'client' or 'clients'")
        if self.client is not None:
            normalized: dict[TaskKind, type[Client]] = {tk: self.client for tk in self.accepts}
            object.__setattr__(self, "clients", normalized)
            object.__setattr__(self, "client", None)

    @classmethod
    def attach(cls, **kwargs: Unpack[_AdapterMetaKwargs]) -> Callable[[type], type]:
        meta = cls(**kwargs)

        def wrap(target: type) -> type:
            target._adapter_meta = meta
            return target

        return wrap


ADAPTERS: dict[str, ClassRegistry[str, type[Adapter]]] = {
    "mobile": ClassRegistry(),
    "arm": ClassRegistry(),
    "lift": ClassRegistry(),
    "gripper": ClassRegistry(),
}


class Adapter(ABC):
    """Abstract base class for robot navstack adapters. Metadata is registry-driven."""

    kind: ClassVar[str]
    _adapter_meta: ClassVar[AdapterMeta]
    routes_levels: ClassVar[bool] = False
    cap_displays: ClassVar[tuple[AdapterDisplayHint, ...]] = (
        AdapterDisplayHint(
            name="Robot Model",
            topic="{ns}/robot_description",
            topic_type="std_msgs/String",
            kind=DisplayKind.ROBOT_MODEL,
        ),
        AdapterDisplayHint(
            name="Odometry",
            topic="{ns}/odom",
            topic_type="nav_msgs/Odometry",
            kind=DisplayKind.ODOM,
        ),
    )

    def __init__(self, robot_manager: RobotManager, **bringup_kwargs: object) -> None:
        self.rm = robot_manager
        self._bringup_kwargs = bringup_kwargs
        self.bringup = self.bringup_cls(
            robot_manager.robot_view,
            str(robot_manager.namespace),
            request=robot_manager.robot.instance_request,
        )
        meta = self._meta()
        assert meta.clients is not None
        self._clients: dict[TaskKind, Client] = {
            tk: cls(
                robot_manager.robot_view,
                str(robot_manager.namespace),
                node=robot_manager.node,
                tf_buffer=robot_manager.tf_buffer,
            )
            for tk, cls in meta.clients.items()
        }

    @classmethod
    def _meta(cls) -> AdapterMeta:
        return cls._adapter_meta

    @property
    def accepts(self) -> frozenset[TaskKind]:
        return self._meta().accepts

    @property
    def bringup_cls(self) -> type[Bringup]:
        return self._meta().bringup

    @property
    def client_cls(self) -> type[Client]:
        meta = self._meta()
        assert meta.clients is not None
        if len(meta.clients) == 1:
            return next(iter(meta.clients.values()))
        raise RuntimeError("multi-kind adapter; use client_for(tk)")

    @property
    def client(self) -> Client:
        if len(self._clients) == 1:
            return next(iter(self._clients.values()))
        raise RuntimeError("multi-kind adapter; use client_for(tk)")

    def client_for(self, tk: TaskKind) -> Client:
        return self._clients[tk]

    @property
    def displays(self) -> tuple[AdapterDisplayHint, ...]:
        return (*self.cap_displays, *self._meta().displays)

    @property
    def requires(self) -> frozenset[str]:
        return self.bringup.requires

    def _bringup_arguments(self, ctx: AdapterCtx) -> dict[str, Any]:
        return {
            "use_sim_time": ctx.use_sim_time,
            "frame": ctx.frame,
            "arena_env_node": ctx.arena_env_node,
            "env_namespace": ctx.env_namespace,
            "sensors": ctx.sensors,
            **self._bringup_kwargs,
        }

    def launch_description(self, ctx: AdapterCtx) -> GroupAction:
        return GroupAction([*self.bringup._launch_actions(**self._bringup_arguments(ctx))])

    def helpers(self, ctx: AdapterCtx) -> list[Helper]:
        """The nodes this part adds to the robot's helper process."""
        return self.bringup.helpers(**self._bringup_arguments(ctx))

    async def ensure_services(self) -> None:
        """Bring up any shared singletons this adapter consumes. Called before per-robot launch."""
        return None

    async def wait_until_ready(
        self,
        robot: RobotManager,
        node_paths: set[str],
    ) -> None:
        await asyncio.gather(*(c.wait_ready() for c in self._clients.values()))

    async def await_ready(
        self,
        robot: RobotManager,
        node_paths: set[str],
        timeout: float,
    ) -> None:
        """wait_until_ready, bounded when timeout is finite. Expiry raises, failing the episode instead of wedging the env."""
        if not math.isfinite(timeout):
            await self.wait_until_ready(robot, node_paths)
            return
        scope = asyncio.timeout(timeout)
        try:
            async with scope:
                await self.wait_until_ready(robot, node_paths)
        except TimeoutError:
            if not scope.expired():
                raise
            endpoints = ", ".join(c.action_endpoint() for c in self._clients.values())
            raise TimeoutError(f"adapter {self.kind!r} for robot {robot.name!r} not ready after {timeout:.0f}s, still waiting on action servers [{endpoints}] or adapter nodes (the preceding 'waiting on' warnings name the holdout)") from None

    @abstractmethod
    async def dispatch_phase(
        self,
        phase: TaskPhase,
        robot: RobotManager,
    ) -> None: ...

    def cancel_goals(self) -> None:
        """Cancel the in-flight goal of every client."""
        for client in self._clients.values():
            if client.is_done() is False:
                client.cancel()

    async def cancel_and_wait(self, kinds: Iterable[TaskKind] | None = None) -> None:
        """Cancel the in-flight goal of the clients of `kinds` (all by default) and wait until their servers answer."""
        clients = self._clients.values() if kinds is None else (client for kind, client in self._clients.items() if kind in kinds)
        pending = [future for client in clients if client.is_done() is False and (future := client.cancel()) is not None]
        if not pending:
            return
        try:
            async with asyncio.timeout(CANCEL_TIMEOUT):
                await asyncio.gather(*(self.rm.node.await_ros(future) for future in pending))
        except TimeoutError:
            _log.warning("adapter %r: goal cancel unanswered after %.0f s", self.kind, CANCEL_TIMEOUT)

    async def end_goals(self) -> None:
        """Cancel every in-flight goal and wait until its server is done with it, before that server is stopped."""
        try:
            async with asyncio.timeout(END_GOALS_TIMEOUT):
                await self.cancel_and_wait()
                while any(client.is_done() is False for client in self._clients.values()):
                    await asyncio.sleep(0.02)
        except TimeoutError:
            _log.warning("adapter %r: a goal still ran %.1f s after its cancel", self.kind, END_GOALS_TIMEOUT)

    def on_phase_tick(
        self,
        phase: TaskPhase,
        robot: RobotManager,
    ) -> None:
        """Called every judge tick while `phase` is active and not yet met, `phase` as `dispatch_phase` received it (goto poses in the map frame)."""
        return None

    @property
    def signals(self) -> frozenset[str]:
        """Signals the driven robot can send Arena, such as "arrived"."""
        return frozenset()

    @property
    def signal(self) -> str | None:
        """The signal the robot has sent for the active phase, None until it does."""
        return None

    @property
    def last_drive(self) -> Drive | None:
        """The last time the robot's odometry reported a speed or a command asked for one, None before the first."""
        return None

    @property
    def braking_time(self) -> float:
        """Sim seconds the robot takes from top speed to a stop."""
        return 0.0

    async def before_move(
        self,
        pose: Pose,
        robot: RobotManager,
    ) -> None:
        return None

    async def on_move(
        self,
        pose: Pose,
        robot: RobotManager,
    ) -> None:
        return None

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        return None

    async def hold_start(self) -> None:
        """Called on every robot of an episode reset before the first is reset: send no motion until `on_start`."""
        return None

    async def before_start(self) -> None:
        """Called last in a reset, the sim still held, before the episode's start time is taken."""
        return None

    async def on_start(self) -> None:
        """Called on every robot at the episode's start time, after the last `before_start`."""
        return None

    async def on_cabin_open(self, robot: RobotManager) -> None:
        """Called once per elevator ride, when the cabin that delivered the robot reports its door open."""
        return None

    async def on_controllers_active(self, robot: RobotManager) -> None:
        """Called once per robot bring-up after every spawned controller reports active."""
        return None

    def recorded_topics(self) -> tuple[RecordedTopic, ...]:
        """Topics this adapter adds to the env's recorded-topics manifest."""
        return ()

    async def teardown(self) -> None:
        """Release any out-of-band resources this adapter owns (subprocesses, threads). Called on robot destroy and env shutdown."""
        await self.rm.node.on_executor(self.release)

    def restart_watch(self, now: Now) -> None:
        """Start `fault` over at the start of an episode."""
        return None

    def fault(self, now: Now, limit: float, *, ended: bool = False) -> str | None:
        """What cuts the robot off from its env for over `limit` sim seconds, None while nothing does, checked twice a wall second and once when the episode has `ended`."""
        return None

    def stale_plan(self, now: Now) -> str | None:
        """What the planner drives without at the end of an episode, None while its plans keep coming."""
        return None

    def missed_inputs(self) -> str | None:
        """The inputs the planner ticked without in this episode, None when every tick had them."""
        return None

    def release(self) -> None:
        """Destroy the nodes and the env node's entities this adapter created, on the executor's thread."""
        for client in self._clients.values():
            client.destroy()


__all__ = [
    "ADAPTERS",
    "ActuatorCap",
    "Adapter",
    "AdapterCtx",
    "AdapterDisplayHint",
    "AdapterMeta",
    "Cap",
    "INTEGRITY_REASON",
    "DisplayKind",
    "ResetContext",
    "scripted_recorded_topics",
    "SensorSpec",
    "SensorType",
    "SensorTypeOrStr",
]

from . import arm, gripper, lift, mobile  # noqa: F401, E402
