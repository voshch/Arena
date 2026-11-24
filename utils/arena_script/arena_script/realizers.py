from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path

import attrs
import rclpy.qos
from arena_simulation_setup.shared.judge import Sample, Zones
from arena_simulation_setup.shared.ref import ArmRef, MobileRef, Set, SetpointRef
from arena_simulation_setup.shared.track import Track
from arena_simulation_setup.tree.Gesture import GestureIdentifier
from builtin_interfaces.msg import Duration
from control_msgs.msg import GripperCommand
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from arena_script.arm import ArmDefault, ArmReference, JointTrack, default_arm_ref
from arena_script.controller import Controller, Limits
from arena_script.events import Fired
from arena_script.setpoint import Sequencer

JOINT_STATES_WAIT_S = 5.0
TRAJECTORY_PERIODS = 2.0


@attrs.frozen
class Settings:
    command_topic: str
    rate_hz: float
    limits: Limits
    joint_states_topic: str = ""
    chain: tuple[str, ...] = ()
    named_poses: Mapping[str, Mapping[str, float]] = attrs.field(factory=dict)
    open_position: float = 0.0
    close_position: float = 0.0
    max_effort: float = 0.0
    gestures: Mapping[str, Mapping[str, object]] = attrs.field(factory=dict)


@attrs.frozen
class Phase:
    """What a realizer needs to begin a phase: sim time, pose and goal in the scenario frame, where relative track files resolve, and the `task` of the ref message."""

    t: float
    pose: tuple[float, float, float]
    goal: tuple[float, float, float] | None
    track_path: Callable[[str], Path]
    task: Mapping[str, object] = attrs.field(factory=dict)


class Realizer(ABC):
    """Turns the ref block of the active phase into commands of one cap."""

    def __init__(self, node: Node, settings: Settings) -> None:
        self._node = node
        self._settings = settings

    @abstractmethod
    def begin(self, block: MobileRef | ArmRef | SetpointRef | ArmDefault, phase: Phase) -> None: ...

    @abstractmethod
    def tick(self, sample: Sample, zones: Zones, dt: float) -> None: ...

    @property
    @abstractmethod
    def done(self) -> bool: ...

    @property
    @abstractmethod
    def progress(self) -> float: ...

    @property
    @abstractmethod
    def clock(self) -> float: ...

    @property
    @abstractmethod
    def fired(self) -> tuple[Fired, ...]: ...

    @property
    @abstractmethod
    def unresolved(self) -> tuple[str, ...]: ...

    def retarget(self, goal: tuple[float, float, float]) -> bool:
        """Follow a new goal, returns whether the realizer is working again."""
        del goal
        return False

    def release(self) -> None:
        """Leave the command topic at rest, a no-op for caps whose last command already holds."""
        return


class MobileRealizer(Realizer):
    def __init__(self, node: Node, settings: Settings) -> None:
        super().__init__(node, settings)
        self._pub = node.create_publisher(Twist, settings.command_topic, 10)
        self._controller: Controller | None = None

    def begin(self, block: MobileRef | ArmRef | SetpointRef | ArmDefault, phase: Phase) -> None:
        assert isinstance(block, MobileRef)
        has_via = block.path is not None and bool(block.path.points)
        if block.track is None and phase.goal is None and not has_via:
            raise ValueError("the phase has no goal and the mobile ref names no via points or track")
        track = Track.load(phase.track_path(block.track)) if block.track is not None else None
        controller = Controller(block, self._settings.limits, track)
        tolerance = phase.task.get("yaw_tolerance")
        controller.begin(phase.pose, phase.goal, phase.t, float(tolerance) if isinstance(tolerance, int | float) and not isinstance(tolerance, bool) else None)
        self._controller = controller

    def tick(self, sample: Sample, zones: Zones, dt: float) -> None:
        assert self._controller is not None
        command = self._controller.step(sample, zones, dt)
        twist = Twist()
        twist.linear.x = command.vx
        twist.linear.y = command.vy
        twist.angular.z = command.wz
        self._pub.publish(twist)

    @property
    def done(self) -> bool:
        return self._controller is not None and self._controller.done

    @property
    def progress(self) -> float:
        return 0.0 if self._controller is None else self._controller.progress

    @property
    def clock(self) -> float:
        return 0.0 if self._controller is None else self._controller.clock

    @property
    def fired(self) -> tuple[Fired, ...]:
        return () if self._controller is None else self._controller.fired

    @property
    def unresolved(self) -> tuple[str, ...]:
        return () if self._controller is None else self._controller.unresolved

    def retarget(self, goal: tuple[float, float, float]) -> bool:
        if self._controller is None:
            return False
        self._controller.retarget(goal)
        return True

    def release(self) -> None:
        self._pub.publish(Twist())


class ArmRealizer(Realizer):
    def __init__(self, node: Node, settings: Settings) -> None:
        super().__init__(node, settings)
        self._pub = node.create_publisher(JointTrajectory, settings.command_topic, 10)
        self._joints: dict[str, float] = {}
        node.create_subscription(JointState, settings.joint_states_topic, self._on_joint_states, rclpy.qos.qos_profile_sensor_data)
        self._reference: ArmReference | None = None
        self._default: ArmDefault | None = None
        self._waiting_since: float | None = None

    def _on_joint_states(self, msg: JointState) -> None:
        self._joints.update(zip(msg.name, msg.position, strict=False))

    def _keyframes(self, name: str) -> list[tuple[str, float]]:
        authored = self._settings.gestures.get(name)
        if authored is not None:
            frames = authored["keyframes"]
            assert isinstance(frames, list)
            return [(str(frame["pose"]), float(frame["t"])) for frame in frames]
        try:
            spec = GestureIdentifier(name).resolve_sync()
        except FileNotFoundError as error:
            raise ValueError(f"unknown gesture {name!r}: {error}") from error
        return [(frame.pose, frame.t) for frame in spec.keyframes]

    def begin(self, block: MobileRef | ArmRef | SetpointRef | ArmDefault, phase: Phase) -> None:
        assert isinstance(block, ArmRef | ArmDefault)
        chain = self._settings.chain
        self._reference = None
        self._default = None
        if isinstance(block, ArmDefault):
            self._default = block
        else:
            track = JointTrack.load(phase.track_path(block.track), chain) if block.track is not None else None
            self._reference = ArmReference(block, chain, self._settings.named_poses, track)
        self._waiting_since = phase.t

    def tick(self, sample: Sample, zones: Zones, dt: float) -> None:
        reference = self._reference
        if reference is None or not reference.started:
            missing = [joint for joint in self._settings.chain if joint not in self._joints]
            if missing:
                assert self._waiting_since is not None
                if sample.t - self._waiting_since > JOINT_STATES_WAIT_S:
                    raise ValueError(f"joint states of {self._settings.joint_states_topic} lack chain joints {missing}")
                return
            if reference is None:
                assert self._default is not None
                spec = self._default
                keyframes = self._keyframes(spec.gesture) if spec.gesture is not None else ()
                block = default_arm_ref(spec, self._settings.chain, self._settings.named_poses, self._joints, keyframes)
                reference = self._reference = ArmReference(block, self._settings.chain, self._settings.named_poses)
            reference.begin(self._joints, sample.t)
        target = reference.step(sample, zones, dt)
        chain = self._settings.chain
        point = JointTrajectoryPoint()
        point.positions = [target[joint] for joint in chain]
        seconds = TRAJECTORY_PERIODS / self._settings.rate_hz
        point.time_from_start = Duration(sec=int(seconds), nanosec=round((seconds - int(seconds)) * 1e9))
        msg = JointTrajectory()
        msg.joint_names = list(chain)
        msg.points = [point]
        self._pub.publish(msg)

    @property
    def done(self) -> bool:
        return self._reference is not None and self._reference.done

    @property
    def progress(self) -> float:
        return 0.0 if self._reference is None else self._reference.progress

    @property
    def clock(self) -> float:
        return 0.0 if self._reference is None else self._reference.clock

    @property
    def fired(self) -> tuple[Fired, ...]:
        return () if self._reference is None else self._reference.fired

    @property
    def unresolved(self) -> tuple[str, ...]:
        return () if self._reference is None else self._reference.unresolved


class SetpointRealizer(Realizer):
    def __init__(self, node: Node, settings: Settings) -> None:
        super().__init__(node, settings)
        self._sequencer: Sequencer | None = None

    @abstractmethod
    def _send(self, value: float | str) -> None: ...

    def begin(self, block: MobileRef | ArmRef | SetpointRef | ArmDefault, phase: Phase) -> None:
        assert isinstance(block, SetpointRef)
        self._check(block)
        self._sequencer = Sequencer(block)
        self._sequencer.begin(phase.t)

    def _check(self, block: SetpointRef) -> None: ...

    def tick(self, sample: Sample, zones: Zones, dt: float) -> None:
        assert self._sequencer is not None
        self._sequencer.step(sample, zones, self._send)

    @property
    def done(self) -> bool:
        return self._sequencer is not None and self._sequencer.done

    @property
    def progress(self) -> float:
        return 0.0 if self._sequencer is None else self._sequencer.progress

    @property
    def clock(self) -> float:
        return 0.0 if self._sequencer is None else self._sequencer.clock

    @property
    def fired(self) -> tuple[Fired, ...]:
        return () if self._sequencer is None else self._sequencer.fired

    @property
    def unresolved(self) -> tuple[str, ...]:
        return () if self._sequencer is None else self._sequencer.unresolved


class GripperRealizer(SetpointRealizer):
    def __init__(self, node: Node, settings: Settings) -> None:
        super().__init__(node, settings)
        self._pub = node.create_publisher(GripperCommand, settings.command_topic, 10)

    def _send(self, value: float | str) -> None:
        settings = self._settings
        position = {"open": settings.open_position, "close": settings.close_position}[value] if isinstance(value, str) else float(value)
        msg = GripperCommand()
        msg.position = position
        msg.max_effort = settings.max_effort
        self._pub.publish(msg)


class LiftRealizer(SetpointRealizer):
    def __init__(self, node: Node, settings: Settings) -> None:
        super().__init__(node, settings)
        self._pub = node.create_publisher(Float64, settings.command_topic, 10)

    def _check(self, block: SetpointRef) -> None:
        for event in block.events:
            for action in event.do:
                if isinstance(action, Set) and isinstance(action.value, str):
                    raise ValueError(f"lift set takes a height number, got {action.value!r}")

    def _send(self, value: float | str) -> None:
        assert not isinstance(value, str)
        if not math.isfinite(value):
            raise ValueError(f"lift height {value} is not finite")
        self._pub.publish(Float64(data=float(value)))


REALIZERS: dict[str, type[Realizer]] = {"mobile": MobileRealizer, "arm": ArmRealizer, "gripper": GripperRealizer, "lift": LiftRealizer}
