from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import typing

import arena_runtime_msgs.msg
import arena_runtime_msgs.srv
import rclpy
import rclpy.lifecycle
import rclpy.logging
import rclpy.qos
import rclpy.subscription
import rclpy.timer
import rosgraph_msgs.msg
from ament_index_python.packages import get_package_share_directory
from arena_bringup.constants import SimSimulator
from arena_bringup.reaper import group_alive
from arena_rclpy_mixins import ArenaMixinNode, stop_budget
from arena_rclpy_mixins.Time import Time
from lifecycle_msgs.msg import State as LcState
from lifecycle_msgs.msg import Transition, TransitionEvent
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.event_handler import QoSSubscriptionMatchedInfo, SubscriptionEventCallbacks
from std_msgs.msg import Bool, Header
from std_srvs.srv import Trigger

from arena_runtime.env.task_layer import task_layer_entry_point
from arena_runtime.holds import HoldRegistry
from arena_runtime.lockstep import LockstepConfig, LockstepScheduler, _parse_channel_spec, spec_from_msg
from arena_runtime.lockstep_gates import env_match
from arena_runtime.registry import _SLOT_IDS, EnvRegistry, SweepClock, _extent_eq, sweep_verdict
from arena_runtime.runtime_params import RuntimeParams
from arena_runtime.sim import LifecycleRegistry, SimLifecycle, SimUnavailable, loop_rates
from arena_runtime.sim._isaac_progress import COMPILE_LIMIT_S
from arena_runtime.sim.dummy_simulator import DummyHost
from arena_runtime.sim.loop_rates import LoopConstraints, LoopRates

_LATCHED = rclpy.qos.QoSProfile(
    depth=1,
    durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
)
_ENV_DISPOSE_GRACE_S = stop_budget.child_grace_s()
_SLOT_SPAN = 1000.0


def _tee_subprocess_output(
    pipe: typing.IO[bytes],
    log_file: typing.IO[bytes],
    echo_prefix: bytes | None,
) -> None:
    """Drain a subprocess pipe to a log file, optionally echoing each line to parent stdout."""
    try:
        for line in iter(pipe.readline, b""):
            log_file.write(line)
            log_file.flush()
            if echo_prefix is not None:
                sys.stdout.buffer.write(echo_prefix + line)
                sys.stdout.buffer.flush()
    finally:
        log_file.close()


@dataclasses.dataclass
class ManagedEnv:
    """Per-env state owned by ArenaRuntimeNode: subscriptions, optional spawn future, optional wrapper Popen."""

    env_id: int
    namespace: str
    transition_sub: rclpy.subscription.Subscription
    heartbeat_sub: rclpy.subscription.Subscription
    spawn_ready: asyncio.Future[None] | None = None
    popen: subprocess.Popen | None = None
    log_path: pathlib.Path | None = None
    tee_thread: threading.Thread | None = None
    heartbeat_unmatched: bool = False
    despawn_requested: bool = False

    def process_alive(self) -> bool | None:
        """Wrapper liveness for spawned envs, heartbeat publisher presence for registered ones, None while unknown."""
        if self.popen is not None:
            return self.popen.poll() is None
        return False if self.heartbeat_unmatched else None

    def on_heartbeat_matched(self, info: QoSSubscriptionMatchedInfo) -> None:
        self.heartbeat_unmatched = info.total_count > 0 and info.current_count == 0

    async def dispose(self, node: ArenaRuntimeNode, *, grace_seconds: float) -> None:
        """Drop subs, cancel pending spawn future, reap the wrapper pgid."""
        for sub in (self.transition_sub, self.heartbeat_sub):
            with contextlib.suppress(Exception):
                node.destroy_subscription(sub)
        if self.spawn_ready is not None and not self.spawn_ready.done():
            self.spawn_ready.cancel()
        if self.popen is not None:
            await node._shutdown_pg(self.env_id, self.popen, grace_seconds=grace_seconds)
        if self.tee_thread is not None:
            await asyncio.get_running_loop().run_in_executor(None, self.tee_thread.join, stop_budget.CHILD_JOIN_S)


def _group_alive(popen: subprocess.Popen) -> bool:
    popen.poll()
    return group_alive(popen.pid)


async def _group_gone(popen: subprocess.Popen, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while _group_alive(popen):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.2)
    return True


_WINDOW_REASON = "unpause_window"
_LIFECYCLE_FAILURE_LIMIT = 2
_RENDERER_NOTICE_S = 60.0
_HOLD_SETTLE_S = 10.0


class _LifecycleLiveness(SimLifecycle):
    """Lifecycle proxy: two consecutive failures mark the sim dead, step callers report explicitly."""

    def __init__(
        self,
        node: ArenaRuntimeNode,
        inner: SimLifecycle,
        render: SimLifecycle | None,
        render_limit: float = COMPILE_LIMIT_S,
        render_notice: float = _RENDERER_NOTICE_S,
        clock: typing.Callable[[], float] = time.monotonic,
    ) -> None:
        self._node = node
        self._inner = inner
        self._render = render
        self._render_limit = render_limit
        self._render_notice = render_notice
        self._clock = clock
        self._failures = 0

    @property
    def step_dt(self) -> float:
        return self._inner.step_dt

    def loop_constraints(self) -> LoopConstraints:
        return self._inner.loop_constraints()

    async def apply_loop_rates(self, rates: LoopRates) -> None:
        await self._inner.apply_loop_rates(rates)

    async def ensure_ready(self) -> None:
        await self._inner.ensure_ready()
        if self._render is None:
            return
        reachable = asyncio.ensure_future(self._render.ensure_reachable())
        started = self._clock()
        try:
            while (left := started + self._render_limit - self._clock()) > 0:
                done, _ = await asyncio.wait({reachable}, timeout=min(left, self._render_notice))
                if done:
                    reachable.result()
                    return
                self._node.get_logger().warning(f"waiting for the renderer, {self._clock() - started:.0f} s so far. {self._render.slow_start}".rstrip())
        finally:
            if not reachable.done():
                reachable.cancel()
        raise RuntimeError(f"the renderer did not offer its services within {self._render_limit:.0f} s")

    async def pause(self) -> bool:
        return await self._guard("pause", self._inner.pause())

    async def unpause(self) -> bool:
        return await self._guard("unpause", self._inner.unpause())

    async def cleanup_namespace(self, prefix: str) -> int:
        removed = await self._inner.cleanup_namespace(prefix)
        if self._render is not None:
            removed += await self._render.cleanup_namespace(prefix)
        return removed

    def env_prefix(self, env_id: int) -> str:
        return self._inner.env_prefix(env_id)

    async def step_seconds(self, seconds: float) -> float:
        return await self._inner.step_seconds(seconds)

    def record_success(self) -> None:
        self._failures = 0

    async def record_failure(self, detail: str) -> None:
        self._failures += 1
        if self._failures >= _LIFECYCLE_FAILURE_LIMIT:
            await self._node._mark_sim_dead(detail)

    async def _guard(self, name: str, call: typing.Awaitable[bool]) -> bool:
        try:
            ok = await call
        except Exception as e:
            await self.record_failure(f"{name}: {e!r}")
            raise
        if ok:
            self.record_success()
        else:
            await self.record_failure(f"{name} returned False")
        return ok


class ArenaRuntimeNode(ArenaMixinNode, rclpy.lifecycle.LifecycleNode):
    TEARDOWN_TIMEOUT_S = stop_budget.parent_teardown_timeout_s()
    _lifecycle: _LifecycleLiveness
    _holds: HoldRegistry
    _env_registry: EnvRegistry
    _envs: dict[int, ManagedEnv]
    _heartbeat_timer: rclpy.timer.Timer | None
    _clock_task: asyncio.Task | None
    _windows: HoldRegistry
    _lockstep: LockstepScheduler
    _sim_dead: bool
    _sim_dead_reason: str

    def __init__(self) -> None:
        super().__init__("arena")
        self._envs = {}
        self._heartbeat_timer = None
        self._clock_task = None
        self._windows = HoldRegistry()
        self._sim_dead = False
        self._sim_dead_reason = ""

    def on_configure(self, state: rclpy.lifecycle.State) -> rclpy.lifecycle.TransitionCallbackReturn:
        return rclpy.lifecycle.TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: rclpy.lifecycle.State) -> rclpy.lifecycle.TransitionCallbackReturn:
        super().on_activate(state)
        return rclpy.lifecycle.TransitionCallbackReturn.SUCCESS

    @property
    def _render_dt(self) -> float:
        period = self._params.DT.value if self._params.DT_RENDER.value is None else self._params.DT_RENDER.value
        return period or 0.0

    async def _apply_loop_rates(self, sim_name: str) -> None:
        """Resolve the sim.dt periods against the simulator's constraints and run it at them when any was given."""
        wanted = loop_rates.requested(self._params.DT.value, self._params.DT_PHYSICS.value, self._params.DT_RENDER.value, self._params.DT_ROS.value)
        if self._physics is not self._params.SIM.value:
            wanted.pop('render', None)
        rates, notes = loop_rates.resolve(sim_name, wanted, self._lifecycle.loop_constraints())
        for note in notes:
            self.get_logger().warning(note)
        if wanted:
            await self._lifecycle.apply_loop_rates(rates)
        self._params.LOOP_PHYSICS.value = rates.physics
        self._params.LOOP_ROS.value = rates.ros
        self.get_logger().info(f"{sim_name} loop periods: physics {rates.physics:g} s, render {rates.render:g} s, ros {rates.ros:g} s")

    async def setup(self) -> None:
        self._params = RuntimeParams(self)
        self._physics = SimSimulator(self._params.PHYSICS.value or self._params.SIM.value)
        sim_key = self._physics
        sim_name = sim_key.value
        raw_lifecycle = await LifecycleRegistry.get(sim_key, node=self, isaac_physics=self._params.ISAAC_PHYSICS.value)
        self._holds = HoldRegistry()
        self._lockstep = LockstepScheduler(self)

        if isinstance(raw_lifecycle, DummyHost):
            self._clock_publisher = self.create_publisher(rosgraph_msgs.msg.Clock, '/clock', 10)
            self._clock_task = asyncio.create_task(self._publish_clock_loop(raw_lifecycle))

        render_lifecycle = None if self._physics is self._params.SIM.value else await LifecycleRegistry.get(self._params.SIM.value, node=self, isaac_physics=self._params.ISAAC_PHYSICS.value)
        self._lifecycle = _LifecycleLiveness(self, raw_lifecycle, render_lifecycle)

        period = self._params.HEARTBEAT_PERIOD.value
        self._sweeps = SweepClock(period)

        slot = self._params.RENDER_SLOT.value
        self._env_registry = EnvRegistry(slot_buffer=self._params.SLOT_BUFFER.value, first_id=_SLOT_IDS * slot, origin=(0.0, _SLOT_SPAN * slot))
        self._pending_cleanup: list[str] = []
        self._gone_envs: set[str] = set()

        self._pub_paused = self.create_publisher(
            Bool,
            self.service_namespace("state", "paused"),
            _LATCHED,
        )
        self._pub_holders = self.create_publisher(
            arena_runtime_msgs.msg.HoldRegistry,
            self.service_namespace("state", "holders"),
            _LATCHED,
        )
        self._pub_envs = self.create_publisher(
            arena_runtime_msgs.msg.EnvRegistry,
            self.service_namespace("state", "envs"),
            _LATCHED,
        )
        self._pub_sim_state = self.create_publisher(
            arena_runtime_msgs.msg.SimState,
            self.service_namespace("state", "sim"),
            _LATCHED,
        )
        self._pub_shutdown_request = self.create_publisher(
            arena_runtime_msgs.msg.ShutdownRequest,
            self.service_namespace("shutdown_request"),
            10,
        )

        awaited = sim_name if render_lifecycle is None else f"{sim_name} and {self._params.SIM.value.value}"
        self.get_logger().info(f"waiting for {awaited} services to come up")
        await self._lifecycle.ensure_ready()
        await self._apply_loop_rates(sim_name)
        self.get_logger().info(f"{awaited} services are up")

        register_env_name = str(self.service_namespace("register_env"))
        if any(name == register_env_name for name, _ in self.get_service_names_and_types()):
            raise RuntimeError(f"another arena runtime is already running ({register_env_name} exists); shut it down first")

        srv_cb_group = ReentrantCallbackGroup()

        self._srv_hold = self.create_service(
            arena_runtime_msgs.srv.LifecycleHold,
            self.service_namespace("sim_lifecycle", "hold"),
            self._cb_hold,
            callback_group=srv_cb_group,
        )
        self._srv_unpause_window = self.create_service(
            arena_runtime_msgs.srv.LifecycleUnpauseWindow,
            self.service_namespace("sim_lifecycle", "unpause_window"),
            self._cb_unpause_window,
            callback_group=srv_cb_group,
        )
        self._srv_step = self.create_service(
            arena_runtime_msgs.srv.LifecycleStep,
            self.service_namespace("sim_lifecycle", "step"),
            self._cb_step,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_start = self.create_service(
            arena_runtime_msgs.srv.LockstepStart,
            self.service_namespace("sim_lifecycle", "lockstep", "start"),
            self._cb_lockstep_start,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_advance = self.create_service(
            arena_runtime_msgs.srv.LockstepAdvance,
            self.service_namespace("sim_lifecycle", "lockstep", "advance"),
            self._cb_lockstep_advance,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_register = self.create_service(
            arena_runtime_msgs.srv.LockstepRegister,
            self.service_namespace("sim_lifecycle", "lockstep", "register"),
            self._cb_lockstep_register,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_drop = self.create_service(
            arena_runtime_msgs.srv.LockstepDrop,
            self.service_namespace("sim_lifecycle", "lockstep", "drop"),
            self._cb_lockstep_drop,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_stop = self.create_service(
            Trigger,
            self.service_namespace("sim_lifecycle", "lockstep", "stop"),
            self._cb_lockstep_stop,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_pause = self.create_service(
            Trigger,
            self.service_namespace("sim_lifecycle", "lockstep", "pause"),
            self._cb_lockstep_pause,
            callback_group=srv_cb_group,
        )
        self._srv_lockstep_resume = self.create_service(
            Trigger,
            self.service_namespace("sim_lifecycle", "lockstep", "resume"),
            self._cb_lockstep_resume,
            callback_group=srv_cb_group,
        )
        self._srv_cleanup = self.create_service(
            arena_runtime_msgs.srv.CleanupEnv,
            self.service_namespace("cleanup_env"),
            self._cb_cleanup_env,
            callback_group=srv_cb_group,
        )
        self._srv_register_env = self.create_service(
            arena_runtime_msgs.srv.RegisterEnv,
            self.service_namespace("register_env"),
            self._cb_register_env,
            callback_group=srv_cb_group,
        )
        self._srv_spawn_env = self.create_service(
            arena_runtime_msgs.srv.SpawnEnv,
            self.service_namespace("spawn_env"),
            self._cb_spawn_env,
            callback_group=srv_cb_group,
        )
        self._srv_despawn_env = self.create_service(
            arena_runtime_msgs.srv.DespawnEnv,
            self.service_namespace("despawn_env"),
            self._cb_despawn_env,
            callback_group=srv_cb_group,
        )
        self._srv_confirm_world = self.create_service(
            arena_runtime_msgs.srv.ConfirmWorld,
            self.service_namespace("confirm_world"),
            self._cb_confirm_world,
            callback_group=srv_cb_group,
        )

        self._publish_state()
        self._publish_envs()
        self._publish_sim_state(True, "")

        self._heartbeat_timer = self.wall_timer(period, self._cb_heartbeat_check)

        self.get_logger().info(f"node initialized (sim={sim_name})")

        env_n = self._params.ENV_N.value
        if env_n > 0:
            asyncio.create_task(self._spawn_initial_envs(env_n))

        # bootstrap-only: read once here, runtime control goes through the services
        channels = list(self._params.LOCKSTEP_CHANNELS.value or [])
        bootstrap_ok = True
        if channels:
            try:
                specs = [_parse_channel_spec(e) for e in channels if e]
            except ValueError as e:
                self.get_logger().error(f"lockstep bootstrap channels invalid: {e}")
                bootstrap_ok = False
            else:
                self._lockstep.register("launch", "", specs)
        if bootstrap_ok and self._params.LOCKSTEP_AUTOSTART.value:
            rtf = self._params.LOCKSTEP_TARGET_RTF.value
            try:
                config = LockstepConfig(target_rtf=rtf, ungated=False)
            except ValueError as e:
                self.get_logger().error(f"lockstep autostart config invalid: {e}")
            else:
                await self._lockstep.start(config)
                if self._params.LOCKSTEP_PAUSED.value:
                    self._lockstep.pause()
                    self.get_logger().warning("lockstep paused")

        self.trigger_configure()
        self.trigger_activate()

    async def _spawn_initial_envs(self, n: int) -> None:
        """Self-orchestrate the initial env fleet."""

        async def _spawn_one(i: int) -> None:
            req = arena_runtime_msgs.srv.SpawnEnv.Request()
            req.headless = False
            req.launch_args = []
            resp = arena_runtime_msgs.srv.SpawnEnv.Response()
            try:
                await self._cb_spawn_env(req, resp)
            except Exception as e:
                self.get_logger().error(f"spawn env {i} crashed: {e!r}")
                return
            if not resp.success:
                self.get_logger().error(f"spawn env {i} failed: {resp.error_msg}")

        await asyncio.gather(*(_spawn_one(i) for i in range(n)))

    async def _publish_clock_loop(self, lifecycle: DummyHost) -> None:
        try:
            while True:
                self._clock_publisher.publish(Time.from_float(lifecycle.now()).to_rosgraph_msg())
                await lifecycle.next_tick()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.get_logger().error(f"clock loop crashed: {e!r}")

    def _publish_state(self) -> None:
        self._pub_paused.publish(Bool(data=not self._holds.is_empty()))
        self._pub_holders.publish(arena_runtime_msgs.msg.HoldRegistry(holds=self._holds.snapshot()))

    def _publish_envs(self) -> None:
        self._pub_envs.publish(arena_runtime_msgs.msg.EnvRegistry(envs=self._env_registry.snapshot()))

    def _publish_sim_state(self, alive: bool, reason: str) -> None:
        self._pub_sim_state.publish(arena_runtime_msgs.msg.SimState(header=Header(stamp=self.wall_time.to_msg()), alive=alive, reason=reason))

    async def _mark_sim_dead(self, reason: str) -> None:
        """Sim death is terminal: publish it and fail everything waiting on the sim, no recovery."""
        if self._sim_dead:
            return
        self._sim_dead = True
        self._sim_dead_reason = reason
        self.get_logger().error(f"sim marked dead: {reason}")
        self._publish_sim_state(False, reason)
        for env in self._envs.values():
            if env.spawn_ready is not None and not env.spawn_ready.done():
                env.spawn_ready.set_exception(RuntimeError(f"sim dead: {reason}"))
        if self._lockstep.running and not self._lockstep.owns_current_task():
            await self._lockstep.stop()

    def _make_managed_env(self, env_id: int, namespace: str) -> ManagedEnv:
        self._gone_envs.discard(f"/{namespace}")
        transition_topic = f"/{namespace}/transition_event"
        heartbeat_topic = f"/{namespace}/state/heartbeat"

        def _transition_cb(msg: TransitionEvent) -> None:
            self._on_transition_event(env_id, msg)

        def _heartbeat_cb(msg: arena_runtime_msgs.msg.Heartbeat) -> None:
            self._env_registry.update_heartbeat(env_id, msg.stamp)

        def _heartbeat_matched_cb(info: QoSSubscriptionMatchedInfo) -> None:
            env = self._envs.get(env_id)
            if env is not None:
                env.on_heartbeat_matched(info)

        transition_sub = self.create_subscription(TransitionEvent, transition_topic, _transition_cb, 10)
        heartbeat_sub = self.create_subscription(
            arena_runtime_msgs.msg.Heartbeat,
            heartbeat_topic,
            _heartbeat_cb,
            10,
            event_callbacks=SubscriptionEventCallbacks(matched=_heartbeat_matched_cb),
        )

        env = ManagedEnv(
            env_id=env_id,
            namespace=namespace,
            transition_sub=transition_sub,
            heartbeat_sub=heartbeat_sub,
        )
        self._envs[env_id] = env
        return env

    def _on_transition_event(self, env_id: int, msg: TransitionEvent) -> None:
        goal_state_id = msg.goal_state.id
        ready = goal_state_id == LcState.PRIMARY_STATE_ACTIVE
        self._env_registry.update_ready(env_id, ready)
        self._publish_envs()
        if ready:
            env = self._envs.get(env_id)
            if env is not None and env.spawn_ready is not None:
                fut = env.spawn_ready

                def _resolve() -> None:
                    if not fut.done():
                        fut.set_result(None)

                self.event_loop.call_soon_threadsafe(_resolve)
        if goal_state_id == LcState.PRIMARY_STATE_INACTIVE:
            env = self._envs.get(env_id)
            if env is not None:
                asyncio.run_coroutine_threadsafe(
                    self._activate_env(env_id, env.namespace),
                    self.event_loop,
                )
        if goal_state_id == LcState.PRIMARY_STATE_FINALIZED:
            asyncio.run_coroutine_threadsafe(
                self._evict(env_id, "lifecycle_finalized"),
                self.event_loop,
            )

    async def _activate_env(self, env_id: int, namespace: str) -> None:
        try:
            ok = await self.change_lifecycle_state_async(
                f"/{namespace}",
                Transition.TRANSITION_ACTIVATE,
                timeout=None,
            )
            if not ok:
                self.get_logger().error(f"failed to activate env_{env_id}")
        except Exception as e:
            self.get_logger().error(f"activate env_{env_id} raised: {e!r}")

    def _cb_heartbeat_check(self) -> None:
        asyncio.run_coroutine_threadsafe(
            self._check_heartbeats(),
            self.event_loop,
        )

    async def _check_heartbeats(self) -> None:
        timeout = self._params.HEARTBEAT_TIMEOUT.value
        reset_timeout = self._params.RESET_HOLD_TIMEOUT.value
        bootstrap_timeout = self._params.BOOTSTRAP_TIMEOUT.value
        now = self.wall_time.to_seconds()
        self._sweeps.tick(now)
        for env_id, record in self._env_registry.items():
            elapsed = self._sweeps.age(Time.from_msg(record.last_heartbeat).to_seconds(), now)
            age = self._sweeps.age(Time.from_msg(record.reserved_at).to_seconds(), now)
            env = self._envs.get(env_id)
            process_alive = env.process_alive() if env is not None else None
            # an env mid-reset blocks its loop for seconds; tolerate longer while it holds "reset", but still cap it
            reason = sweep_verdict(
                record,
                elapsed=elapsed,
                age=age,
                has_reset_hold=self._holds.has(record.fqn, "reset"),
                process_alive=process_alive,
                heartbeat_timeout=timeout,
                reset_timeout=reset_timeout,
                bootstrap_timeout=bootstrap_timeout,
            )
            if reason is not None:
                await self._evict(env_id, reason)
            elif env is not None and env.despawn_requested:
                self._publish_shutdown_request(env_id, "despawn_env")

    async def _evict(self, env_id: int, reason: str) -> None:
        if not self._env_registry.start_eviction(env_id):
            return

        record = self._env_registry.get(env_id)
        if record is None:
            return

        heartbeat_age = (self.wall_time - Time.from_msg(record.last_heartbeat)).to_seconds()
        self.get_logger().warning(f"evicting env_{env_id} ({reason}), last heartbeat {heartbeat_age:.1f} s ago")
        self._gone_envs.add(record.fqn)
        self._publish_envs()

        await self._force_release_window(record.fqn)

        self._holds.release_all(record.fqn)
        if self._holds.is_empty() and self._windows.is_empty():
            await self._lifecycle.unpause()
        self._publish_state()

        self._lockstep.drop_env(record.fqn)

        self._publish_shutdown_request(env_id, reason)

        env = self._envs.pop(env_id, None)
        if env is not None:
            if env.popen is not None:
                await env.dispose(self, grace_seconds=_ENV_DISPOSE_GRACE_S)
            else:
                await env.dispose(self, grace_seconds=0.0)
                await asyncio.sleep(2.0)  # give external env time to observe shutdown_request

        prefixes = [*self._pending_cleanup, self._lifecycle.env_prefix(env_id)]
        self._pending_cleanup = []
        for prefix in prefixes:
            try:
                await self._lifecycle.cleanup_namespace(prefix)
            except SimUnavailable as e:
                self.get_logger().warning(f"cleanup_namespace {prefix!r} failed, retrying at the next eviction: {e!r}")
                self._pending_cleanup.append(prefix)

        self._env_registry.complete_eviction(env_id)
        self._publish_envs()

        self.get_logger().info(f"evicted env_{env_id} ({reason})")

    async def _acquire_hold(self, caller: str, reason: str) -> int:
        """Acquire a hold, pausing the sim on the empty->nonempty edge if no window is open. Without an open window, returns once a lockstep step in flight has finished."""
        was_empty = self._holds.is_empty()
        count = self._holds.acquire(caller, reason)
        self.get_logger().debug(f"hold + {caller}/{reason} (holds={count})")
        if was_empty and self._windows.is_empty():
            await self._lifecycle.pause()
            self.get_logger().info(f"sim paused (first hold {caller}/{reason})")
        if self._windows.is_empty() and self._lockstep.running and not self._lockstep.owns_current_task() and not await self._lockstep.step_settled(_HOLD_SETTLE_S):
            self.get_logger().warning(f"hold {caller}/{reason} granted with a lockstep step still in flight after {_HOLD_SETTLE_S:.0f}s")
        return count

    async def _release_hold(self, caller: str, reason: str) -> int:
        """Release a hold, unpausing the sim on the nonempty->empty edge if no window is open."""
        count = self._holds.release(caller, reason)
        self.get_logger().debug(f"hold - {caller}/{reason} (holds={count})")
        if self._holds.is_empty() and self._windows.is_empty():
            await self._lifecycle.unpause()
            self.get_logger().info(f"sim unpaused (last hold {caller}/{reason})")
        return count

    async def _cb_hold(
        self,
        request: arena_runtime_msgs.srv.LifecycleHold.Request,
        response: arena_runtime_msgs.srv.LifecycleHold.Response,
    ) -> arena_runtime_msgs.srv.LifecycleHold.Response:
        caller = request.caller_id
        reason = request.reason

        if request.action == arena_runtime_msgs.srv.LifecycleHold.Request.ACQUIRE:
            count = await self._acquire_hold(caller, reason)
        elif request.action == arena_runtime_msgs.srv.LifecycleHold.Request.RELEASE:
            count = await self._release_hold(caller, reason)
        else:
            self.get_logger().warning(f"unknown action {request.action}; ignoring")
            count = self._holds.total_count()

        self._publish_state()

        response.paused = not self._holds.is_empty()
        response.hold_count = count
        return response

    async def _cb_unpause_window(
        self,
        request: arena_runtime_msgs.srv.LifecycleUnpauseWindow.Request,
        response: arena_runtime_msgs.srv.LifecycleUnpauseWindow.Response,
    ) -> arena_runtime_msgs.srv.LifecycleUnpauseWindow.Response:
        if request.action == arena_runtime_msgs.srv.LifecycleUnpauseWindow.Request.ACQUIRE:
            was_empty = self._windows.is_empty()
            self._windows.acquire(request.caller_id, _WINDOW_REASON)
            self._lockstep.wake()
            if was_empty and not self._lockstep.running:
                try:
                    unpaused = await self._lifecycle.unpause()
                except Exception as e:
                    self._windows.release(request.caller_id, _WINDOW_REASON)
                    response.success = False
                    response.error_msg = f"unpause failed: {e!r}"
                    return response
                if not unpaused:
                    self._windows.release(request.caller_id, _WINDOW_REASON)
                    response.success = False
                    response.error_msg = "unpause returned failure"
                    return response
                if not self._holds.is_empty():
                    self.get_logger().info(f"sim unpaused (window {request.caller_id})")
            self.get_logger().debug(f"window + {request.caller_id}")
            response.success = True
            response.error_msg = ""
            return response

        if request.action == arena_runtime_msgs.srv.LifecycleUnpauseWindow.Request.RELEASE:
            if not self._windows.has(request.caller_id, _WINDOW_REASON):
                response.success = False
                response.error_msg = f"caller {request.caller_id} does not hold a window"
                return response
            self._windows.release(request.caller_id, _WINDOW_REASON)
            self._lockstep.wake()
            self.get_logger().debug(f"window - {request.caller_id}")
            if self._windows.is_empty() and not self._holds.is_empty() and not self._lockstep.running:
                await self._lifecycle.pause()
                self.get_logger().info(f"sim paused (window {request.caller_id} closed, holds remain)")
            response.success = True
            response.error_msg = ""
            return response

        self.get_logger().warning(f"unknown unpause_window action {request.action}; ignoring")
        response.success = False
        response.error_msg = f"unknown action {request.action}"
        return response

    async def _cb_step(
        self,
        request: arena_runtime_msgs.srv.LifecycleStep.Request,
        response: arena_runtime_msgs.srv.LifecycleStep.Response,
    ) -> arena_runtime_msgs.srv.LifecycleStep.Response:
        if self._holds.is_empty() or not self._windows.is_empty():
            response.success = False
            response.advanced = 0.0
            response.error_msg = "step requires an active hold and no open unpause window"
            return response

        try:
            response.advanced = await self._lifecycle.step_seconds(request.seconds)
        except NotImplementedError:
            response.success = False
            response.advanced = 0.0
            response.error_msg = "unsupported for this simulator"
            return response
        except RuntimeError as e:
            await self._lifecycle.record_failure(f"step_seconds: {e}")
            response.success = False
            response.advanced = 0.0
            response.error_msg = str(e)
            return response

        self._lifecycle.record_success()
        response.success = True
        response.error_msg = ""
        return response

    async def _cb_lockstep_start(
        self,
        request: arena_runtime_msgs.srv.LockstepStart.Request,
        response: arena_runtime_msgs.srv.LockstepStart.Response,
    ) -> arena_runtime_msgs.srv.LockstepStart.Response:
        try:
            config = LockstepConfig(target_rtf=request.target_rtf, ungated=request.ungated, driven=request.driven)
        except ValueError as e:
            response.success = False
            response.error_msg = str(e)
            return response
        await self._lockstep.start(config)
        response.success = True
        response.error_msg = ""
        return response

    async def _cb_lockstep_advance(
        self,
        request: arena_runtime_msgs.srv.LockstepAdvance.Request,
        response: arena_runtime_msgs.srv.LockstepAdvance.Response,
    ) -> arena_runtime_msgs.srv.LockstepAdvance.Response:
        try:
            response.advanced = await self._lockstep.advance(request.seconds)
        except (RuntimeError, ValueError) as e:
            response.success = False
            response.advanced = 0.0
            response.error_msg = str(e)
            return response
        response.success = True
        response.error_msg = ""
        return response

    async def _cb_lockstep_register(
        self,
        request: arena_runtime_msgs.srv.LockstepRegister.Request,
        response: arena_runtime_msgs.srv.LockstepRegister.Response,
    ) -> arena_runtime_msgs.srv.LockstepRegister.Response:
        registration = request.registration
        if registration.channels and self._env_gone(registration.env):
            response.success = False
            response.error_msg = f"env {registration.env} was evicted"
            self.get_logger().warning(f"lockstep: refused the channels of {registration.caller}, {response.error_msg}")
            return response
        try:
            self._lockstep.register(
                registration.caller,
                registration.env,
                [spec_from_msg(ch, exact_ticks=self._params.LOCKSTEP_EXACT_TICKS.value) for ch in registration.channels],
            )
        except ValueError as e:
            response.success = False
            response.error_msg = str(e)
            return response
        response.success = True
        response.error_msg = ""
        return response

    def _env_gone(self, env: str) -> bool:
        """Whether `env` belongs to an evicted env and to no live one."""
        if not env.strip("/") or not any(env_match(fqn, env) for fqn in self._gone_envs):
            return False
        return not any(env_match(record.fqn, env) for _, record in self._env_registry.items() if not record.draining)

    async def _cb_lockstep_drop(
        self,
        request: arena_runtime_msgs.srv.LockstepDrop.Request,
        response: arena_runtime_msgs.srv.LockstepDrop.Response,
    ) -> arena_runtime_msgs.srv.LockstepDrop.Response:
        try:
            self._lockstep.drop_callers(request.prefix)
        except ValueError as e:
            response.success = False
            response.error_msg = str(e)
            return response
        response.success = True
        response.error_msg = ""
        return response

    async def _cb_lockstep_stop(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        await self._lockstep.stop()
        response.success = True
        response.message = ""
        return response

    async def _cb_lockstep_pause(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        response.success = self._lockstep.pause()
        response.message = "" if response.success else "lockstep not running"
        return response

    async def _cb_lockstep_resume(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        response.success = self._lockstep.resume()
        response.message = "" if response.success else "lockstep not running"
        return response

    async def _force_release_window(self, caller_id: str) -> None:
        """Force-release all unpause windows held by a caller, e.g. on eviction."""
        if not self._windows.has(caller_id, _WINDOW_REASON):
            return
        self._windows.release_all(caller_id)
        self._lockstep.wake()
        if self._windows.is_empty() and not self._holds.is_empty() and not self._lockstep.running:
            await self._lifecycle.pause()

    async def _cb_cleanup_env(
        self,
        request: arena_runtime_msgs.srv.CleanupEnv.Request,
        response: arena_runtime_msgs.srv.CleanupEnv.Response,
    ) -> arena_runtime_msgs.srv.CleanupEnv.Response:
        prefix = self._lifecycle.env_prefix(request.env_id)
        removed = await self._lifecycle.cleanup_namespace(prefix)
        self.get_logger().info(f"cleanup env_{request.env_id} ('{prefix}') removed {removed}")
        response.success = True
        response.removed = removed
        response.error_msg = ""
        return response

    async def _cb_register_env(
        self,
        request: arena_runtime_msgs.srv.RegisterEnv.Request,
        response: arena_runtime_msgs.srv.RegisterEnv.Response,
    ) -> arena_runtime_msgs.srv.RegisterEnv.Response:
        requested = request.env_id if request.env_id != 0xFFFF else None
        requested_ns = request.ns or None

        try:
            env_id, namespace = self._env_registry.reserve(
                requested_env_id=requested,
                requested_ns=requested_ns,
                now=self.wall_time.to_msg(),
            )
        except ValueError as e:
            response.success = False
            response.error_msg = str(e)
            return response

        self._make_managed_env(env_id, namespace)

        self._publish_envs()
        self.get_logger().info(f"registered env_{env_id} (ns={namespace})")

        response.success = True
        response.env_id = env_id
        response.ns = namespace
        response.sim = self._params.SIM.value.value
        response.physics = self._physics.value
        response.render_dt = self._render_dt
        response.physics_dt = self._params.LOOP_PHYSICS.value or 0.0
        response.ros_dt = self._params.LOOP_ROS.value or 0.0
        response.error_msg = ""
        return response

    def _publish_shutdown_request(self, env_id: int, reason: str) -> None:
        msg = arena_runtime_msgs.msg.ShutdownRequest(env_id=env_id, reason=reason)
        self._pub_shutdown_request.publish(msg)

    async def _shutdown_pg(
        self,
        env_id: int,
        popen: subprocess.Popen,
        *,
        grace_seconds: float,
    ) -> None:
        """Reap a wrapper-python pgid: SIGINT-pgid at once for members outliving the wrapper, optional grace, SIGTERM-pgid, SIGKILL-pgid.

        The wrapper is started with start_new_session=True so killpg targets its
        own group, not arena_runtime_node's.
        """
        if popen.poll() is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(popen.pid, signal.SIGINT)
        if await _group_gone(popen, grace_seconds):
            return
        if grace_seconds > 0:
            self.get_logger().warning(f"env_{env_id} did not exit within {grace_seconds:.1f}s, sending SIGTERM")
        try:
            os.killpg(popen.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception as e:
            self.get_logger().warning(f"SIGTERM env_{env_id} failed: {e!r}")
        if await _group_gone(popen, stop_budget.CHILD_TERM_WAIT_S):
            return
        self.get_logger().warning(f"env_{env_id} did not exit after SIGTERM, sending SIGKILL")
        try:
            os.killpg(popen.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception as e:
            self.get_logger().warning(f"SIGKILL env_{env_id} failed: {e!r}")

    async def teardown(self) -> None:
        envs = list(self._envs.values())
        self._envs.clear()
        if not envs:
            return
        self.get_logger().info(f"reaping {len(envs)} managed env(s)")
        for env in envs:
            with contextlib.suppress(Exception):
                self._publish_shutdown_request(env.env_id, "arena_runtime_node_teardown")
        await asyncio.gather(
            *(env.dispose(self, grace_seconds=_ENV_DISPOSE_GRACE_S) for env in envs),
            return_exceptions=True,
        )

    _LAUNCH_WRAPPER_SCRIPT = """
import json
import os
import sys

payload = json.loads(os.environ.pop('ARENA_LAUNCH_PAYLOAD'))
sys.argv = [sys.argv[0]]

import launch
import launch.actions
import launch.launch_description_sources

src = launch.launch_description_sources.PythonLaunchDescriptionSource(payload['launchfile'])
ld = launch.LaunchDescription([
    launch.actions.IncludeLaunchDescription(src, launch_arguments=payload['args']),
])
ls = launch.LaunchService()
ls.include_launch_description(ld)
sys.exit(ls.run())
"""

    async def _cb_spawn_env(
        self,
        request: arena_runtime_msgs.srv.SpawnEnv.Request,
        response: arena_runtime_msgs.srv.SpawnEnv.Response,
    ) -> arena_runtime_msgs.srv.SpawnEnv.Response:
        if self._sim_dead:
            response.success = False
            response.error_msg = f"sim dead: {self._sim_dead_reason}"
            return response

        requested: dict[str, str] = {}
        for source in (self._params.ENV_ARGS.value or [], request.launch_args):
            for s in source:
                if ":=" in s:
                    k, v = s.split(":=", 1)
                    requested[k] = v

        try:
            task_layer_entry_point(requested.get("task_layer", ""))
        except LookupError as e:
            response.success = False
            response.error_msg = str(e)
            return response

        launchfile = os.path.join(get_package_share_directory("arena_runtime"), "launch", "env.launch.py")
        sim_name = self._params.SIM.value.value
        requested_ns = request.ns or None

        try:
            env_id, namespace = self._env_registry.reserve(
                requested_env_id=None,
                requested_ns=requested_ns,
                now=self.wall_time.to_msg(),
            )
        except ValueError as e:
            response.success = False
            response.error_msg = f"reserve failed: {e}"
            return response

        env = self._make_managed_env(env_id, namespace)
        env.spawn_ready = self.event_loop.create_future()
        self._publish_envs()

        per_spawn_fixed: dict[str, str] = {
            "env.managed": "true",
            "env.id": str(env_id),
            "env.ns": namespace,
            "sim": sim_name,
            "sim.physics": self._physics.value,
            "sim.dt.render": str(self._render_dt),
            "sim.loop.physics": str(self._params.LOOP_PHYSICS.value or 0.0),
            "sim.loop.ros": str(self._params.LOOP_ROS.value or 0.0),
        }

        merged = {**requested, **per_spawn_fixed}

        launch_args: list[list[str]] = [[k, v] for k, v in merged.items()]

        proc_env = {
            **os.environ,
            "ARENA_LAUNCH_PAYLOAD": json.dumps(
                {
                    "launchfile": launchfile,
                    "args": launch_args,
                }
            ),
        }

        log_dir = pathlib.Path(rclpy.logging.get_logging_directory())
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = log_dir / f"arena_env_{env_id}_{ts}.log"
        env.log_path = log_path

        try:
            log_file = log_path.open("wb")
        except Exception as e:
            self._envs.pop(env_id, None)
            await env.dispose(self, grace_seconds=0.0)
            self._env_registry.free(env_id)
            self._publish_envs()
            response.success = False
            response.error_msg = f"open log file failed: {e!r}"
            return response

        try:
            env.popen = subprocess.Popen(
                [sys.executable, "-c", self._LAUNCH_WRAPPER_SCRIPT],
                env=proc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as e:
            log_file.close()
            self._envs.pop(env_id, None)
            await env.dispose(self, grace_seconds=0.0)
            self._env_registry.free(env_id)
            self._publish_envs()
            response.success = False
            response.error_msg = f"popen failed: {e!r}"
            return response

        echo_prefix = None if request.headless else f"[env_{env_id}] ".encode()
        env.tee_thread = threading.Thread(
            target=_tee_subprocess_output,
            args=(env.popen.stdout, log_file, echo_prefix),
            name=f"arena_env_{env_id}_tee",
            daemon=True,
        )
        env.tee_thread.start()

        self.get_logger().info(f"env_{env_id} spawned (ns={namespace}), logs at {log_path}")

        try:
            await self.await_forever(env.spawn_ready, f"env_{env_id} spawn ACTIVE")
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and not env.spawn_ready.cancelled():
                raise
            self._envs.pop(env_id, None)
            await env.dispose(self, grace_seconds=0.0)
            self._env_registry.free(env_id)
            self._publish_envs()
            response.success = False
            response.error_msg = f"spawn ACTIVE wait failed: {e!r} (see {log_path} for details)"
            response.log_path = str(log_path)
            return response

        self.get_logger().info(f"env_{env_id} reached ACTIVE")

        response.success = True
        response.env_id = env_id
        response.ns = namespace
        response.log_path = str(log_path)
        response.error_msg = ""
        return response

    async def _cb_despawn_env(
        self,
        request: arena_runtime_msgs.srv.DespawnEnv.Request,
        response: arena_runtime_msgs.srv.DespawnEnv.Response,
    ) -> arena_runtime_msgs.srv.DespawnEnv.Response:
        env_id = request.env_id
        record = self._env_registry.get(env_id)
        if record is None:
            response.success = False
            response.error_msg = f"env_id {env_id} not registered"
            return response
        env = self._envs.get(env_id)
        if env is not None:
            env.despawn_requested = True
        self._publish_shutdown_request(env_id, "despawn_env")
        self.get_logger().info(f"despawn env_{env_id}")
        response.success = True
        response.error_msg = ""
        return response

    async def _cb_confirm_world(
        self,
        request: arena_runtime_msgs.srv.ConfirmWorld.Request,
        response: arena_runtime_msgs.srv.ConfirmWorld.Response,
    ) -> arena_runtime_msgs.srv.ConfirmWorld.Response:
        record = self._env_registry.get(request.env_id)
        if record is None:
            response.success = False
            response.reallocated = False
            response.error_msg = f"env_id {request.env_id} not registered"
            return response

        was_placed = record.placed
        prior_extent = record.extent

        try:
            placement = self._env_registry.place(request.env_id, request.extent)
        except ValueError as e:
            response.success = False
            response.reallocated = False
            response.error_msg = str(e)
            return response

        self._publish_envs()

        reallocated = (not was_placed) or (not _extent_eq(prior_extent, request.extent))
        self.get_logger().info(f"placed env_{request.env_id} (reallocated={reallocated})")

        response.success = True
        response.reference = list(placement.reference)
        response.slot_extent = list(placement.slot_extent)
        response.prespawn = list(placement.prespawn)
        response.reallocated = reallocated
        response.error_msg = ""
        return response


def main(args: list[str] | None = None) -> None:
    del args
    ArenaRuntimeNode.run_main()
