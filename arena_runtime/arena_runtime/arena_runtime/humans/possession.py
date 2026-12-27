"""ROS-free stream validation and the possession table shared by all human backends."""

from __future__ import annotations

import copy
import typing

from arena_simulation_setup.shared.body import SEMANTIC_DOFS

_JOINT_NAMES: frozenset[str] = frozenset(SEMANTIC_DOFS)

POSSESSION_TIMEOUT_S = 1.0
POSSESSION_EXTRAPOLATION_S = 0.2


class _JointStateLike(typing.Protocol):
    @property
    def name(self) -> typing.Collection[str]: ...
    @property
    def position(self) -> typing.Collection[float]: ...


class _PointLike(typing.Protocol):
    @property
    def x(self) -> float: ...
    @x.setter
    def x(self, value: float) -> None: ...
    @property
    def y(self) -> float: ...
    @y.setter
    def y(self, value: float) -> None: ...


class _PoseLike(typing.Protocol):
    @property
    def position(self) -> _PointLike: ...


class _TwistLike(typing.Protocol):
    @property
    def linear(self) -> _PointLike: ...


class _PedestrianLike(typing.Protocol):
    @property
    def name(self) -> str: ...
    @property
    def joint_state(self) -> _JointStateLike: ...
    @property
    def model_uri(self) -> str: ...
    @model_uri.setter
    def model_uri(self, value: str) -> None: ...


class _PossessableLike(_PedestrianLike, typing.Protocol):
    @property
    def id(self) -> int: ...
    @id.setter
    def id(self, value: int) -> None: ...
    @property
    def gait_phase(self) -> float: ...
    @gait_phase.setter
    def gait_phase(self, value: float) -> None: ...
    @property
    def pose(self) -> _PoseLike: ...
    @property
    def twist(self) -> _TwistLike: ...


def bare_joint_names_valid(names: typing.Iterable[str]) -> bool:
    """True if every name is a bare semantic DOF (no hri_producer suffix)."""
    return all(name in _JOINT_NAMES for name in names)


def validate_stream[PedestrianT: _PedestrianLike](
    pedestrians: typing.Collection[PedestrianT],
    *,
    gate_open: bool,
    known_names: typing.Container[str],
) -> tuple[list[PedestrianT], frozenset[str], frozenset[str]]:
    """Return (copies with model_uri cleared, unknown names, bad joint names), all empty while the gate is closed."""
    if not gate_open:
        return [], frozenset(), frozenset()

    validated: list[PedestrianT] = []
    unknown: set[str] = set()
    bad_joints: set[str] = set()
    for ped in pedestrians:
        if ped.name not in known_names:
            unknown.add(ped.name)
            continue
        names = ped.joint_state.name
        if len(names) != len(ped.joint_state.position) or not bare_joint_names_valid(names):
            bad_joints.add(ped.name)
            continue
        accepted = copy.deepcopy(ped)
        accepted.model_uri = ""
        validated.append(accepted)
    return validated, frozenset(unknown), frozenset(bad_joints)


def snapshot_roster[PedestrianT: _PedestrianLike](cache: typing.Mapping[str, PedestrianT]) -> list[PedestrianT]:
    """Deep copies, safe to mutate/publish without touching the cache."""
    return [copy.deepcopy(ped) for ped in cache.values()]


class PossessionTable[PedestrianT: _PossessableLike]:
    """Publisher-claimed ped states, substituted into outbound batches until released or expired."""

    def __init__(self, phase: typing.Callable[[int], float] | None = None) -> None:
        self._phase = phase
        self._entries: dict[str, PedestrianT] = {}
        self._last_seen: dict[str, float] = {}

    def merge(
        self,
        batch: typing.Collection[PedestrianT],
        *,
        known_names: typing.Container[str],
        gate_open: bool,
        now: float,
    ) -> tuple[list[PedestrianT], frozenset[str], frozenset[str], list[tuple[str, PedestrianT]]]:
        """Validate a complete claim-set batch, claim/renew accepted names, release manifest omissions."""
        accepted, unknown, bad_joints = validate_stream(batch, gate_open=gate_open, known_names=known_names)
        released: list[tuple[str, PedestrianT]] = []
        if not gate_open:
            return accepted, unknown, bad_joints, released
        manifest = {ped.name for ped in batch}
        for name in [name for name in self._entries if name not in manifest]:
            released.append((name, self._release(name)))
        for ped in accepted:
            self._entries[ped.name] = copy.deepcopy(ped)
            self._last_seen[ped.name] = now
        return accepted, unknown, bad_joints, released

    def expire(self, now: float) -> list[tuple[str, PedestrianT]]:
        """Drop and return entries silent for longer than POSSESSION_TIMEOUT_S."""
        stale = [name for name in self._entries if not self._live(name, now)]
        return [(name, self._release(name)) for name in stale]

    def substitute(self, pedestrians: typing.Collection[PedestrianT], now: float) -> list[PedestrianT]:
        """Copy-on-write overlay: possessed names swap to stored copies advanced along their twist since receipt, everything else passes through untouched."""
        out: list[PedestrianT] = []
        for ped in pedestrians:
            if ped.name not in self._entries or not self._live(ped.name, now):
                out.append(ped)
                continue
            sub = copy.deepcopy(self._entries[ped.name])
            sub.id = ped.id
            elapsed = min(max(now - self._last_seen[ped.name], 0.0), POSSESSION_EXTRAPOLATION_S)
            sub.pose.position.x += sub.twist.linear.x * elapsed
            sub.pose.position.y += sub.twist.linear.y * elapsed
            if self._phase is not None:
                sub.gait_phase = self._phase(ped.id)
            out.append(sub)
        return out

    def empty(self) -> bool:
        """Whether no name is held, expired ones not yet dropped included."""
        return not self._entries

    def possessed(self, now: float) -> set[str]:
        """Names currently possessed, expiry-checked."""
        return {name for name in self._entries if self._live(name, now)}

    def states(self, now: float) -> dict[str, PedestrianT]:
        """Deep-copied name to state mapping of live entries."""
        return {name: copy.deepcopy(ped) for name, ped in self._entries.items() if self._live(name, now)}

    def clear(self) -> None:
        """Drop everything, no release reporting."""
        self._entries.clear()
        self._last_seen.clear()

    def _live(self, name: str, now: float) -> bool:
        return now - self._last_seen[name] <= POSSESSION_TIMEOUT_S

    def _release(self, name: str) -> PedestrianT:
        del self._last_seen[name]
        return self._entries.pop(name)
