from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import typing
import weakref

import arena_runtime_msgs.msg
import arena_runtime_msgs.srv
import rclpy.qos
import rclpy.subscription
import rosgraph_msgs.msg
from arena_rclpy_mixins.Time import Time
from rosidl_runtime_py.utilities import get_message

from arena_runtime.lockstep_gates import Channel, ChannelRegistry, ChannelSpec, GateLedger, Pacer, channel_label, describe_publishers, describe_silence, parse_channel_entry, step_slice

if typing.TYPE_CHECKING:
    import std_msgs.msg
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.Async import AsyncNode

    from arena_runtime.arena_runtime_node import ArenaRuntimeNode


class _Stamped(typing.Protocol):
    @property
    def header(self) -> std_msgs.msg.Header: ...


_LOCKSTEP_REASON = "lockstep"
_STATUS_PERIOD = 1.0
_STALL_AFTER = 1.0
_CLOCK_NUDGE_S = 0.5
_STEP_RETRIES = 5
_STEP_BACKOFF_S = 1.0
_PACE_DEBT_S = 0.25
_CLOCK_CATCHUP_S = 1.0

_CLOCK_QOS = rclpy.qos.QoSProfile(
    depth=1,
    reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
    durability=rclpy.qos.DurabilityPolicy.VOLATILE,
    history=rclpy.qos.HistoryPolicy.KEEP_LAST,
)

_LATCHED = rclpy.qos.QoSProfile(
    depth=1,
    durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
)


LOCKSTEP_REGISTER_SERVICE = "/arena/sim_lifecycle/lockstep/register"
LOCKSTEP_DROP_SERVICE = "/arena/sim_lifecycle/lockstep/drop"
UNCONFIRMED_CHANNEL_PREFIX = "lockstep channel unconfirmed: "

_unconfirmed: weakref.WeakKeyDictionary[ArenaMixinNode, dict[str, tuple[str, ...]]] = weakref.WeakKeyDictionary()


def unconfirmed_channels(node: ArenaMixinNode) -> tuple[str, ...]:
    """The hard channels whose registration by `node` went unanswered and no later registration of the same caller replaced."""
    return tuple(sorted({name for names in _unconfirmed.get(node, {}).values() for name in names}))


async def register_channels(
    node: ArenaMixinNode,
    channels: typing.Sequence[arena_runtime_msgs.msg.LockstepChannel],
    *,
    env: str,
    caller: str | None = None,
    timeout: float = 3.0,
    attempts: int = 3,
) -> bool:
    """Lockstep channel registration under caller (default the node's fully qualified name), asked up to `attempts` times while unanswered and the node is not stopping, empty channels clears it. True when accepted."""
    caller = caller if caller is not None else node.get_fully_qualified_name()
    what = f"lockstep registration of {caller} ({', '.join(ch.name for ch in channels) or 'none'})"
    client = node.create_client_wrapper(arena_runtime_msgs.srv.LockstepRegister, LOCKSTEP_REGISTER_SERVICE, timeout=timeout)
    try:
        if not await client.ensure(timeout_sec=timeout):
            node.get_logger().info("lockstep register service not available, skipping channel registration")
            return False
        request = arena_runtime_msgs.srv.LockstepRegister.Request(
            registration=arena_runtime_msgs.msg.LockstepRegistration(caller=caller, env=env, channels=list(channels)),
        )
        response = None
        for attempt in range(attempts):
            if node.stopping:
                return False
            response = await client.call_timeout(request)
            if response is not None:
                break
            if attempt == 0 and attempts > 1:
                node.get_logger().warning(f"{what} unanswered after {timeout:.1f} s, asking again")
    finally:
        node.destroy_client(client.client)
    if response is None:
        node.get_logger().error(f"{what} unanswered {attempts} times")
        _unconfirmed.setdefault(node, {})[caller] = tuple(ch.name for ch in channels if ch.hard)
        return False
    _unconfirmed.get(node, {}).pop(caller, None)
    if not response.success:
        node.get_logger().warning(f"lockstep channel registration rejected: {response.error_msg}")
        return False
    return True


async def drop_channels(node: AsyncNode, namespace: str, *, timeout: float = 3.0) -> bool:
    """Best-effort drop of every lockstep registration whose caller lies under namespace. True when accepted."""
    client = node.create_client_wrapper(arena_runtime_msgs.srv.LockstepDrop, LOCKSTEP_DROP_SERVICE, timeout=timeout)
    try:
        if not await client.ensure(timeout_sec=timeout):
            return False
        response = await client.call_timeout(arena_runtime_msgs.srv.LockstepDrop.Request(prefix=namespace))
    finally:
        node.destroy_client(client.client)
    if response is None:
        return False
    if not response.success:
        node.get_logger().warning(f"lockstep drop of {namespace} rejected: {response.error_msg}")
        return False
    return True


def spec_from_msg(msg: arena_runtime_msgs.msg.LockstepChannel, *, exact_ticks: bool = True) -> ChannelSpec:
    return ChannelSpec(name=msg.name, topic_template=msg.topic, type_name=msg.type, period_s=msg.period_s, hard=msg.hard, exact=msg.exact and exact_ticks)


def spec_to_msg(spec: ChannelSpec) -> arena_runtime_msgs.msg.LockstepChannel:
    return arena_runtime_msgs.msg.LockstepChannel(
        name=spec.name,
        topic=spec.topic_template,
        type=spec.type_name,
        period_s=spec.period_s,
        hard=spec.hard,
        exact=spec.exact,
    )


def _validate_spec(spec: ChannelSpec) -> None:
    try:
        msg_type = get_message(spec.type_name)
    except (AttributeError, LookupError, ModuleNotFoundError, ValueError) as e:
        raise ValueError(f"lockstep channel {spec.name!r}: cannot resolve type {spec.type_name!r}") from e
    if msg_type.get_fields_and_field_types().get("header") != "std_msgs/Header":
        raise ValueError(f"lockstep channel {spec.name!r}: type {spec.type_name!r} has no std_msgs/Header header to gate on")


def _parse_channel_spec(entry: str) -> ChannelSpec:
    spec = parse_channel_entry(entry)
    _validate_spec(spec)
    return spec


@dataclasses.dataclass(frozen=True)
class LockstepConfig:
    """Run parameters only. The gate set comes from the registration registry."""

    target_rtf: float
    ungated: bool
    driven: bool = False

    def __post_init__(self) -> None:
        if self.target_rtf < 0.0:
            raise ValueError("target_rtf must be >= 0")


@dataclasses.dataclass
class _Advance:
    seconds: float
    future: asyncio.Future[float]
    start: float = 0.0
    target: float | None = None


class LockstepScheduler:
    """Owns the lockstep step/wait loop: holds the sim paused and steps it exactly one
    channel period at a time, gating on HARD channels' latest header.stamp."""

    def __init__(self, node: ArenaRuntimeNode) -> None:
        self._node = node
        self._config: LockstepConfig | None = None
        self._task: asyncio.Task | None = None
        self._resume_task: asyncio.Task | None = None
        self._measured_rtf = 0.0
        self._waiting: list[str] = []
        self._ledger: GateLedger | None = None
        self._resume = asyncio.Event()
        self._resume.set()
        self._arrived = asyncio.Event()
        self._kick = asyncio.Event()
        self._step_done = asyncio.Event()
        self._step_done.set()
        self._pending: collections.deque[_Advance] = collections.deque()
        self._registry = ChannelRegistry()
        self._pub_status = node.create_publisher(
            arena_runtime_msgs.msg.LockstepStatus,
            node.service_namespace("state", "lockstep"),
            _LATCHED,
        )
        self._pub_clock = node.create_publisher(rosgraph_msgs.msg.Clock, "/clock", _CLOCK_QOS)
        self._publish_status()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def owns_current_task(self) -> bool:
        """True when called from inside the loop task itself."""
        return self._task is not None and asyncio.current_task() is self._task

    def register(self, caller: str, env: str, channels: typing.Sequence[ChannelSpec]) -> None:
        """Replace the caller's registration (empty channels clears it). Raises ValueError with no state change."""
        for spec in channels:
            _validate_spec(spec)
        self._registry.register(caller, env, channels)
        self._publish_status()
        self.wake()

    def drop_env(self, env: str) -> None:
        """Drop all registrations owned by a despawned env."""
        if self._registry.drop_env(env):
            self._publish_status()
            self.wake()

    def drop_callers(self, namespace: str) -> None:
        """Drop all registrations whose caller lies under a namespace. Raises ValueError on an empty one."""
        if self._registry.drop_callers(namespace):
            self._publish_status()
            self.wake()

    def wake(self) -> None:
        """Let a gate wait re-read the ledger: a message arrived, the registry or the open unpause windows changed."""
        self._node.event_loop.call_soon_threadsafe(self._arrived.set)
        self._node.event_loop.call_soon_threadsafe(self._kick.set)

    async def step_settled(self, timeout: float) -> bool:
        """Wait until no step of the run is in flight, False when one still is after `timeout` wall seconds."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._step_done.wait(), timeout)
        return self._step_done.is_set()

    async def advance(self, seconds: float) -> float:
        """Queue `seconds` of sim time on a driven run and return the sim seconds advanced once its last tick is gated. Raises RuntimeError without a driven run or when the run ends first."""
        config = self._config
        if not self.running or config is None or not config.driven:
            raise RuntimeError("advance requires a driven lockstep run")
        if seconds <= 0.0:
            raise ValueError("advance seconds must be > 0")
        request = _Advance(seconds=seconds, future=asyncio.get_running_loop().create_future())
        self._pending.append(request)
        self._kick.set()
        return await request.future

    async def start(self, config: LockstepConfig) -> None:
        """Start a run, or reconfigure a running one. A start with the running config only resumes it."""
        if self.running and config == self._config:
            self._resume.set()
            self._publish_status()
            return
        if self.running:
            # reconfigure: swap the task under the existing hold, no unpause blip
            await self._cancel_task()
        else:
            fqn = self._node.get_fully_qualified_name()
            await self._node._acquire_hold(fqn, _LOCKSTEP_REASON)
            if not self._node._windows.is_empty():
                await self._node._lifecycle.pause()
            self._node._publish_state()
        self._config = config
        self._resume.set()
        self._task = asyncio.create_task(self._run(config))
        self._publish_status()

    async def stop(self) -> None:
        if self.running:
            await self._cancel_task()
            fqn = self._node.get_fully_qualified_name()
            await self._node._release_hold(fqn, _LOCKSTEP_REASON)
            self._node._publish_state()
            self._resume_task = asyncio.create_task(self._ensure_resumed())
        self._config = None
        self._measured_rtf = 0.0
        self._resume.set()
        self._publish_status()

    def pause(self) -> bool:
        """Suspend stepping at the next tick boundary. The run and its hold stay intact."""
        if not self.running:
            return False
        self._resume.clear()
        self._publish_status()
        return True

    def resume(self) -> bool:
        if not self.running:
            return False
        self._resume.set()
        self._publish_status()
        return True

    async def _ensure_resumed(self) -> None:
        """A step request in flight during cancel re-pauses gz after its chunk drains.
        Once the clock quiesces, reassert whatever the hold ledger implies."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        last = self._node.sim_time
        quiet = 0.0
        while loop.time() < deadline:
            await asyncio.sleep(0.1)
            if self._node.sim_time > last:
                last = self._node.sim_time
                quiet = 0.0
                continue
            quiet += 0.1
            if quiet >= 0.5:
                if self._node._holds.is_empty() or not self._node._windows.is_empty():
                    await self._node._lifecycle.unpause()
                return

    async def _cancel_task(self) -> None:
        task = self._task
        self._task = None
        assert task is not None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    def _foreign_hold_active(self) -> bool:
        fqn = self._node.get_fully_qualified_name()
        return any(entry.caller_id != fqn or entry.reason != _LOCKSTEP_REASON for entry in self._node._holds.snapshot())

    async def _await_quiet_clock(self) -> None:
        """A cancelled predecessor (reconfigure, prior client) may have left the sim
        draining queued step iterations, so baseline only once the clock is quiet."""
        last_seen = self._node.sim_time
        quiet = 0.0
        while quiet < 0.3:
            await asyncio.sleep(0.05)
            if self._node.sim_time > last_seen:
                last_seen = self._node.sim_time
                quiet = 0.0
            else:
                quiet += 0.05

    def _window_holders(self) -> frozenset[str]:
        return frozenset(entry.caller_id for entry in self._node._windows.snapshot())

    def _gate_key(self) -> tuple[int, frozenset[str]]:
        return self._registry.version, self._window_holders()

    async def _await_request(self) -> bool:
        """Wait for an advance request or an unpause window to serve. True when it waited."""
        waited = False
        while self._node._windows.is_empty() and not self._pending:
            waited = True
            self._kick.clear()
            await self._kick.wait()
        return waited

    def _settle(self, ledger: GateLedger) -> None:
        """Resolve the queued requests the tick has reached, giving the next one its target."""
        while self._pending:
            head = self._pending[0]
            if head.target is None:
                head.start = ledger.tick
                head.target = ledger.tick + ledger.steps_to(ledger.tick + head.seconds) * ledger.dt
            if ledger.steps_to(head.target) > 0:
                return
            self._pending.popleft()
            if not head.future.done():
                head.future.set_result(ledger.tick - head.start)

    def _fail_pending(self, reason: str) -> None:
        while self._pending:
            request = self._pending.popleft()
            if not request.future.done():
                request.future.set_exception(RuntimeError(reason))

    def _owed(self) -> float:
        ledger = self._ledger
        owed = 0.0
        for request in self._pending:
            if request.target is not None and ledger is not None:
                owed += max(request.target - ledger.tick, 0.0)
            else:
                owed += request.seconds
        return owed

    async def _await_clock(self, ledger: GateLedger) -> bool:
        """Let /clock catch up with the steps this run took, so a late clock message is not read as the sim going back. False when it did not within the bound."""
        target = Time.from_float(ledger.tick - ledger.dt / 2.0)
        if self._node.sim_time >= target:
            return True
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._node.await_sim_time(target), _CLOCK_CATCHUP_S)
        return self._node.sim_time >= target

    async def _idle_while_owned(self) -> bool:
        """Idle while paused or while a foreign hold (env reset) owns the sim, an open
        unpause window (robot bringup, teleport) gets its sim time from gated steps. True when it idled."""
        idled = False
        while self._owned():
            idled = True
            await asyncio.sleep(0.05)
        return idled

    def _owned(self) -> bool:
        return self._node._windows.is_empty() and (not self._resume.is_set() or self._foreign_hold_active())

    async def _run(self, config: LockstepConfig) -> None:
        dt = self._node._lifecycle.step_dt
        await self._await_quiet_clock()
        ledger = GateLedger(dt=dt, base=self._node.sim_time.to_seconds())
        self._ledger = ledger
        subs: dict[str, rclpy.subscription.Subscription] = {}
        loop = asyncio.get_running_loop()
        window_start = loop.time()
        window_advance = 0.0
        failures = 0
        pacer: Pacer | None = None
        try:
            while True:
                sim_before = ledger.now
                idled = await self._idle_while_owned()
                if config.driven and await self._await_request():
                    continue

                # the window/hold ran the sim outside this loop's bookkeeping, so
                # rebase or every gate is satisfied by the previous window's stamp
                await self._await_clock(ledger)
                drift = ledger.rebase(self._node.sim_time.to_seconds())
                if drift > 0.0:
                    self._node.get_logger().info(f"lockstep: sim advanced {drift:.3f}s outside the run, rebasing")
                elif drift < 0.0:
                    self._node.get_logger().warning(f"lockstep: sim clock {-drift:.3f}s behind the ledger, rebasing back")
                if drift != 0.0:
                    sim_before = ledger.now

                version = self._gate_key()
                if not config.ungated:
                    removed, added = ledger.refresh(self._desired())
                    for ch in removed:
                        self._node.destroy_subscription(subs.pop(ch.topic))
                    for ch in added:
                        subs[ch.topic] = self._subscribe(ledger, ch)
                    ledger.skip(ledger.channels.keys() - self._gated().keys())

                if config.driven:
                    self._settle(ledger)
                    if not self._pending and self._node._windows.is_empty():
                        continue
                serving = config.driven and bool(self._pending)
                pace = 0.0 if config.driven else config.target_rtf
                if not config.ungated and not ledger.active() and pace <= 0.0 and not serving:
                    pace = 1.0
                gated = not config.ungated and bool(ledger.active())
                if pace <= 0.0:
                    pacer = None
                elif pacer is None or pacer.rtf != pace or idled or drift != 0.0:
                    pacer = Pacer(pace, _PACE_DEBT_S, loop.time())
                if serving:
                    target = self._pending[0].target
                    assert target is not None
                    delta = ledger.steps_to(target) * dt
                else:
                    delta = ledger.next_delta() if gated else step_slice(pace, dt)
                if self._owned():
                    continue
                self._step_done.clear()
                try:
                    advanced = await self._node._lifecycle.step_seconds(delta)
                except RuntimeError as e:
                    if self._node.stopping:
                        self._node.get_logger().info(f"lockstep: step failed while shutting down ({e}), stopping")
                        return
                    failures += 1
                    if failures > _STEP_RETRIES:
                        raise
                    backoff = _STEP_BACKOFF_S * 2 ** (failures - 1)
                    self._node.get_logger().warning(f"lockstep: step failed ({e}), retry {failures}/{_STEP_RETRIES} in {backoff:.0f}s")
                    await asyncio.sleep(backoff)
                    continue
                finally:
                    self._step_done.set()
                failures = 0
                ledger.advance(advanced)
                self._node._lifecycle.record_success()
                if gated:
                    due = ledger.due()
                    hard_due = [ch for ch in due if ch.hard]
                    if hard_due:
                        if not await self._await_clock(ledger):
                            self._node.get_logger().warning(
                                f"lockstep: /clock at {self._node.sim_time.to_seconds():.3f}s missed the step to {ledger.tick:.3f}s for {_CLOCK_CATCHUP_S:.0f}s, gating on the ledger",
                                throttle_duration_sec=10.0,
                            )
                        ledger.sync_clock(self._node.sim_time.to_seconds())
                        await self._await_hard(ledger, hard_due, version)
                    ledger.complete(due)
                if config.driven:
                    self._settle(ledger)

                window_advance += ledger.now - sim_before
                elapsed = loop.time() - window_start
                if elapsed >= _STATUS_PERIOD:
                    self._measured_rtf = window_advance / elapsed
                    window_start = loop.time()
                    window_advance = 0.0
                    self._publish_status(tick=Time.from_float(ledger.tick))

                if pacer is not None:
                    lag = pacer.delay(ledger.now - sim_before, loop.time())
                    if lag > 0.0:
                        await asyncio.sleep(lag)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._node.get_logger().error(f"lockstep scheduler crashed: {e!r}")
            await self._node._lifecycle.record_failure(f"lockstep step: {e!r}")
            fqn = self._node.get_fully_qualified_name()
            await self._node._release_hold(fqn, _LOCKSTEP_REASON)
            self._node._publish_state()
            self._resume_task = asyncio.create_task(self._ensure_resumed())
            self._config = None
            self._measured_rtf = 0.0
            self._publish_status()
        finally:
            self._fail_pending("lockstep run ended before the advance completed")
            self._waiting = []
            self._ledger = None
            for sub in subs.values():
                self._node.destroy_subscription(sub)

    def _desired(self) -> dict[str, tuple[ChannelSpec, str]]:
        return self._registry.desired(env_id for env_id, record in self._node._env_registry.items() if not record.draining)

    def _gated(self) -> dict[str, tuple[ChannelSpec, str]]:
        windowed = self._window_holders()
        return self._registry.desired((env_id for env_id, record in self._node._env_registry.items() if not record.draining and record.fqn not in windowed), skip=windowed)

    def _subscribe(self, ledger: GateLedger, channel: Channel) -> rclpy.subscription.Subscription:
        loop = self._node.event_loop

        def _cb(msg: _Stamped) -> None:
            stamp = Time.from_msg(msg.header.stamp).to_seconds()
            ledger.observe(channel, stamp)
            channel.heard = (stamp, self._node.wall_time.to_seconds())
            loop.call_soon_threadsafe(self._arrived.set)

        return self._node.create_subscription(get_message(channel.spec.type_name), channel.topic, _cb, 10)

    async def _await_hard(self, ledger: GateLedger, hard_due: list[Channel], version: tuple[int, frozenset[str]]) -> None:
        start = self._node.wall_time
        next_warn = 10.0
        stalled = False
        nudged = False
        reported: list[Channel] = []
        labels: list[str] = []
        outcome = 'cancelled'
        due_time = Time.from_float(ledger.tick)
        try:
            while True:
                self._arrived.clear()
                if self._gate_key() != version:
                    # a deregistered channel (env despawn) must not stall the tick forever
                    version = self._gate_key()
                    gated = self._gated()
                    hard_due = [ch for ch in hard_due if ch.topic in gated]
                waiting = ledger.waiting(hard_due)
                if not waiting:
                    outcome = 'over' if all(ch in hard_due for ch in reported) else 'ended by a dropped channel'
                    break
                elapsed = (self._node.wall_time - start).to_seconds()
                if elapsed >= _STALL_AFTER and not stalled:
                    stalled = True
                    self._publish_stall(ledger, due_time, hard_due)
                if elapsed >= next_warn:
                    if not reported:
                        reported = waiting
                        labels = [channel_label(ch, self._registry.env_of(ch.topic)) for ch in waiting]
                        self._node.get_logger().warning(f"lockstep: stalled for {elapsed:.0f}s at {ledger.tick:.3f}s, waiting on {' and '.join(self._describe(ledger, ch) for ch in waiting)}")
                    self._publish_stall(ledger, due_time, hard_due)
                    next_warn += 10.0
                threshold = next_warn if stalled else min(_STALL_AFTER, next_warn)
                timeout = max(threshold - elapsed, 0.01)
                if stalled:
                    timeout = min(timeout, _CLOCK_NUDGE_S)
                try:
                    await asyncio.wait_for(self._arrived.wait(), timeout=timeout)
                except TimeoutError:
                    if stalled:
                        if not nudged:
                            nudged = True
                            self._node.get_logger().info(f"lockstep: repeating /clock {self._node.sim_time.to_seconds():.3f}s while waiting on {', '.join(ch.name for ch in waiting)}")
                        self._pub_clock.publish(rosgraph_msgs.msg.Clock(clock=self._node.sim_time.to_msg()))
        finally:
            if reported:
                ended = ' and '.join(f"{label}, {describe_publishers(self._publishers(ch))}" for label, ch in zip(labels, reported, strict=True))
                self._node.get_logger().warning(f"lockstep: stall at {due_time.to_seconds():.3f}s {outcome} after {(self._node.wall_time - start).to_seconds():.0f}s, it waited on {ended}")
        self._waiting = []
        if stalled:
            self._publish_status(tick=due_time, arrived=[ch.name for ch in hard_due])

    def _publishers(self, channel: Channel) -> list[str]:
        return sorted({f"{info.node_namespace.rstrip('/')}/{info.node_name}" for info in self._node.get_publishers_info_by_topic(channel.topic)})

    def _describe(self, ledger: GateLedger, channel: Channel) -> str:
        return describe_silence(channel, self._registry.env_of(channel.topic), ledger.needed(channel), self._node.wall_time.to_seconds(), self._publishers(channel))

    def _publish_stall(self, ledger: GateLedger, due_time: Time, hard_due: list[Channel]) -> None:
        waiting_on = [ch.name for ch in ledger.waiting(hard_due)]
        arrived = [ch.name for ch in hard_due if ch.name not in waiting_on]
        self._waiting = waiting_on
        self._publish_status(tick=due_time, waiting_on=waiting_on, arrived=arrived)

    def _snapshot_registrations(self) -> list[arena_runtime_msgs.msg.LockstepRegistration]:
        return [
            arena_runtime_msgs.msg.LockstepRegistration(
                caller=caller,
                env=reg.env,
                channels=[spec_to_msg(spec) for spec in reg.channels],
            )
            for caller, reg in self._registry.items()
        ]

    def _publish_status(
        self,
        tick: Time | None = None,
        waiting_on: typing.Sequence[str] | None = None,
        arrived: typing.Sequence[str] = (),
    ) -> None:
        """Status reflects the live gate: a publish from register/drop mid-stall keeps waiting_on."""
        config = self._config
        ledger = self._ledger
        self._pub_status.publish(
            arena_runtime_msgs.msg.LockstepStatus(
                active=config is not None,
                paused=config is not None and not self._resume.is_set(),
                ungated=config.ungated if config is not None else False,
                driven=config.driven if config is not None else False,
                pending=self._owed(),
                target_rtf=config.target_rtf if config is not None else 0.0,
                measured_rtf=self._measured_rtf,
                tick=(tick if tick is not None else Time()).to_msg(),
                registrations=self._snapshot_registrations(),
                waiting_on=list(waiting_on) if waiting_on is not None else list(self._waiting),
                arrived=list(arrived),
                gated_ticks=ledger.gated_ticks if ledger is not None else 0,
                counts=[arena_runtime_msgs.msg.LockstepChannelCount(name=count.name, topic=topic, due=count.due, received=count.received) for topic, count in (ledger.counts.items() if ledger is not None else ())],
            )
        )
