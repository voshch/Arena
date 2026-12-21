"""Episode-wide phase list of one robot and the judge that advances it, ROS-independent."""

from __future__ import annotations

import enum
import math
import typing
from collections.abc import Iterable, Sequence

import attrs
from arena_runtime_msgs.msg import PhaseObject
from arena_simulation_setup.shared.conditions import EpisodeCondition, OnFailure, node_entities, render_until
from arena_simulation_setup.shared.judge import ConditionMonitor, FallMonitor, PhaseMonitor, Sample, UntilMonitor, Zones
from arena_simulation_setup.shared.task import LoopPhase, TaskPhase, condition_entities
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

Outcome = typing.Literal["pending", "met", "failed", "dropped"]


class DropReason(enum.StrEnum):
    """Why a pending phase was dropped, kept as its reason."""

    REPLACED = "replaced"
    STOPPED = "stopped"
    POLICY = "policy"


PED_STANDOFF_M = 0.8


def standoff_pose(robot: tuple[float, float], ped: tuple[float, float], standoff: float = PED_STANDOFF_M) -> Pose:
    """A pose `standoff` short of the pedestrian on the robot's side, facing them, the robot's own spot when it is already closer."""
    dx, dy = ped[0] - robot[0], ped[1] - robot[1]
    yaw = math.atan2(dy, dx)
    reach = min(standoff, math.hypot(dx, dy))
    return Pose(position=Position(ped[0] - math.cos(yaw) * reach, ped[1] - math.sin(yaw) * reach, 0.0), orientation=Orientation.from_yaw(yaw))


@attrs.define
class LoopRun:
    """One LoopPhase in flight: its body, its exit monitor and the index of the phase after it."""

    phase: LoopPhase
    monitor: UntilMonitor | None
    request: int
    resume: int | None = None


@attrs.define
class PhaseState:
    index: int
    phase: TaskPhase
    monitor: PhaseMonitor
    outcome: Outcome = "pending"
    reason: str = ""
    dispatched: bool = False
    instruction: dict[str, str] | None = None
    loop: LoopRun | None = None
    slot: int = 0
    request: int = 0
    task: str = ""


def phase_object_names(state: PhaseState, conditions: Iterable[EpisodeCondition] = ()) -> list[tuple[str, str, str]]:
    """(PhaseObject key, name, link) of every entity the phase and the request and episode conditions over it name, by the field naming it, the others as subjects."""
    from arena_runtime.env.request import GoToPhase, GraspPhase, ReachPhase

    phase = state.phase
    named: list[tuple[str, str, str]] = []
    if isinstance(phase, GraspPhase) and phase.object:
        named.append((PhaseObject.KEY_OBJECT, phase.object, ""))
    if isinstance(phase, ReachPhase) and phase.frame:
        name, _, link = phase.frame.partition("/")
        named.append((PhaseObject.KEY_FRAME, name, link))
    if isinstance(phase, GoToPhase) and phase.target:
        named.append((PhaseObject.KEY_TARGET, phase.target, ""))
    subjects = phase.entities()
    if state.loop is not None and (until := state.loop.phase.until_node) is not None:
        subjects |= node_entities(until)
    for condition in conditions:
        subjects |= condition_entities(condition)
    return named + [(PhaseObject.KEY_SUBJECT, name, "") for name in sorted(subjects - {name for _, name, _ in named})]


@attrs.define
class ScopedCondition:
    """A condition judged over a span of phases: a request's or the episode's."""

    id: str
    condition: EpisodeCondition
    monitor: ConditionMonitor
    first: int
    last: int | None = None

    def covers(self, index: int | None) -> bool:
        if index is None:
            return False
        return index >= self.first and (self.last is None or index <= self.last)


@attrs.define
class Transition:
    """What one tick decided: the phase that ended, how, and whether the task stops."""

    ended: PhaseState | None = None
    stop: bool = False
    abort: str | None = None
    violated: list[ScopedCondition] = attrs.field(factory=list)


@attrs.define
class TaskRunner:
    robot: str
    phases: list[PhaseState] = attrs.field(factory=list)
    active: int | None = None
    scoped: list[ScopedCondition] = attrs.field(factory=list)
    violated: list[str] = attrs.field(factory=list)
    changed: bool = False
    goal_inputs: tuple[str, ...] = ()
    _requests: int = 0
    _fall: FallMonitor = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        self._fall = FallMonitor(self.robot)

    def begin_episode(self) -> None:
        self.phases.clear()
        self.goal_inputs = ()
        self.active = None
        self.scoped.clear()
        self.violated.clear()
        self._requests = 0
        self._fall.reset()
        self.changed = True

    def set_episode_conditions(self, conditions: Sequence[EpisodeCondition]) -> None:
        self.scoped = [s for s in self.scoped if not s.id.startswith("e")]
        self.scoped.extend(ScopedCondition(id=f"e{i}", condition=c, monitor=ConditionMonitor(c, self.robot), first=0) for i, c in enumerate(conditions))

    def submit(self, phases: Sequence[TaskPhase], conditions: Sequence[EpisodeCondition] = (), task: str = "") -> list[PhaseState]:
        """Append resolved phases, dropping whatever of the previous request had not finished."""
        self.stop(DropReason.REPLACED)
        for scoped in self.scoped:
            if scoped.last is None and not scoped.id.startswith("e"):
                scoped.last = len(self.phases) - 1
        first = len(self.phases)
        request = self._requests
        self._requests += 1
        states: list[PhaseState] = []
        runs: list[LoopRun] = []
        for phase in phases:
            if isinstance(phase, LoopPhase):
                until = phase.until_node
                run = LoopRun(phase=phase, monitor=UntilMonitor(until, self.robot) if until is not None else None, request=request)
                states.extend(self._iteration(run, first + len(states), task))
                run.resume = first + len(states)
                runs.append(run)
            else:
                states.append(PhaseState(index=first + len(states), phase=phase, monitor=PhaseMonitor(phase, self.robot), request=request, task=task))
        self.phases.extend(states)
        for run in runs:
            if run.resume == len(self.phases):
                run.resume = None
        self.scoped.extend(ScopedCondition(id=f"r{request}:{i}", condition=c, monitor=ConditionMonitor(c, self.robot), first=first) for i, c in enumerate(conditions))
        self.active = first if states else None
        self.changed = True
        return states

    def _iteration(self, run: LoopRun, first: int, task: str) -> list[PhaseState]:
        return [PhaseState(index=first + slot, phase=phase, monitor=PhaseMonitor(phase, self.robot), loop=run, slot=slot, request=run.request, task=task) for slot, phase in enumerate(run.phase.phases)]

    def stop(self, reason: DropReason = DropReason.STOPPED) -> None:
        """Drop every pending phase for `reason`."""
        for state in self.phases:
            if state.outcome == "pending":
                state.outcome = "dropped"
                state.reason = reason
        self.active = None
        self.changed = True

    def request_outcome(self, request: int) -> Outcome | None:
        """How the phases one submit appended ended, None while one is pending: dropped by a later submit or a stop, failed by a phase or a failure policy, else met."""
        states = [state for state in self.phases if state.request == request]
        if any(state.outcome == "dropped" and state.reason in (DropReason.REPLACED, DropReason.STOPPED) for state in states):
            return "dropped"
        if any(state.outcome == "pending" for state in states):
            return None
        if any(state.outcome == "failed" or (state.outcome == "dropped" and state.reason == DropReason.POLICY) for state in states):
            return "failed"
        return "met"

    @property
    def active_state(self) -> PhaseState | None:
        return None if self.active is None else self.phases[self.active]

    @property
    def done(self) -> bool:
        return self.active is None

    @property
    def waiting(self) -> bool:
        state = self.active_state
        return state is not None and state.monitor.waiting

    def outcomes(self, outcome: Outcome) -> list[int]:
        return [s.index for s in self.phases if s.outcome == outcome]

    def step(self, sample: Sample, zones: Zones, action_done: bool | None, failure: tuple[int | None, str | None], signal: str | None = None) -> Transition:
        """Judge one sample. `failure` is the adapter's (status, reason) for the active phase, read when it ends, `signal` the robot's latched signal."""
        transition = Transition()
        state = self.active_state
        fallen = self._fall.reason is not None
        if self._fall.step(sample.clearance.get(self.robot), sample.t):
            if self._fall.reason is not None and not fallen:
                self._fail_fallen(state, self._fall.reason, transition)
            return transition
        for scoped in self.scoped:
            if scoped.covers(self.active) and not scoped.monitor.decided and scoped.monitor.update(sample, zones) is False:
                self._violate(scoped, transition)
        if state is None:
            return transition
        if state.loop is not None and state.loop.monitor is not None and state.loop.monitor.step(sample, zones):
            self._exit_loop(state, transition)
            return transition
        met = state.monitor.step(sample, zones, action_done, signal)
        for i, monitor in enumerate(state.monitor.conditions):
            if monitor.decided and monitor.verdict is False:
                self._violate(ScopedCondition(id=f"{state.index}:{i}", condition=state.phase.conditions[i], monitor=monitor, first=state.index, last=state.index), transition)
        if transition.stop:
            return transition
        if state.monitor.misfire is not None:
            self._end_phase(state, True, state.monitor.misfire, transition)
            if not transition.stop:
                self._apply_policy("abort_episode", state.monitor.misfire, transition)
            return transition
        if state.monitor.lost:
            self._end_phase(state, True, "lost", transition)
            return transition
        if not met:
            return transition
        status, reason = failure
        failed = status is not None and status != 0
        self._end_phase(state, failed, reason or "", transition)
        return transition

    def _fail_fallen(self, state: PhaseState | None, reason: str, transition: Transition) -> None:
        if state is not None:
            self._end_phase(state, True, reason, transition)
        self._apply_policy("abort_episode", reason, transition)

    def fail_active(self, reason: str) -> Transition:
        """End the active phase as failed without waiting for the judge."""
        transition = Transition()
        state = self.active_state
        if state is not None:
            self._end_phase(state, True, reason, transition)
        return transition

    def _end_phase(self, state: PhaseState, failed: bool, reason: str, transition: Transition) -> None:
        for i, verdict in enumerate(state.monitor.finish()):
            if verdict is False:
                scoped = ScopedCondition(id=f"{state.index}:{i}", condition=state.phase.conditions[i], monitor=state.monitor.conditions[i], first=state.index, last=state.index)
                self._violate(scoped, transition)
        state.outcome = "failed" if failed else "met"
        state.reason = reason if failed else ""
        transition.ended = state
        self.changed = True
        if failed and state.phase.on_failure != "continue":
            self._apply_policy(state.phase.on_failure, reason or f"phase {state.index} failed on robot {self.robot}", transition)
            return
        if transition.stop:
            return
        run = state.loop
        if run is not None and state.slot == len(run.phase.phases) - 1:
            self.phases.extend(self._iteration(run, len(self.phases), state.task))
            self._advance(len(self.phases) - len(run.phase.phases), transition)
            return
        self._advance(state.index + 1, transition)

    def _exit_loop(self, state: PhaseState, transition: Transition) -> None:
        assert state.loop is not None
        for other in self.phases:
            if other.loop is state.loop and other.outcome == "pending":
                other.outcome = "dropped"
        transition.ended = state
        self.changed = True
        self._advance(state.loop.resume, transition)

    def _advance(self, nxt: int | None, transition: Transition) -> None:
        self.active = nxt if nxt is not None and nxt < len(self.phases) and self.phases[nxt].outcome == "pending" else None
        if self.active is None:
            for scoped in self.scoped:
                if not scoped.id.startswith("e") and not scoped.monitor.decided:
                    if scoped.monitor.finish() is False:
                        self._violate(scoped, transition)

    def _violate(self, scoped: ScopedCondition, transition: Transition) -> None:
        if scoped.id in self.violated:
            return
        self.violated.append(scoped.id)
        transition.violated.append(scoped)
        self.changed = True
        if scoped.condition.on_failure != "continue":
            self._apply_policy(scoped.condition.on_failure, f"condition {scoped.id} ({render_until(scoped.condition.p_node)}) violated on robot {self.robot}", transition)

    def _apply_policy(self, policy: OnFailure, reason: str, transition: Transition) -> None:
        self.stop(DropReason.POLICY)
        transition.stop = True
        if policy == "abort_episode":
            transition.abort = reason

    def finish_episode(self) -> str | None:
        """Close every open condition scope at episode end and return the reason of a violation that aborts the episode."""
        transition = Transition()
        for scoped in self.scoped:
            if not scoped.monitor.decided and scoped.monitor.finish() is False:
                self._violate(scoped, transition)
        return transition.abort

    def serialize(self) -> dict:
        return {
            "phases": [s.phase.serialize() for s in self.phases],
            "tasks": [s.task for s in self.phases],
            "conditions": [{"id": s.id, "from": s.first, "to": s.last, **s.condition.serialize()} for s in self.scoped],
            "goal_inputs": list(self.goal_inputs),
            "instructions": [s.instruction for s in self.phases],
        }


__all__ = ["PED_STANDOFF_M", "DropReason", "LoopRun", "Outcome", "PhaseState", "ScopedCondition", "TaskRunner", "Transition", "standoff_pose"]
