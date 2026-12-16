"""A MechanismITF host whose simulator seams record what the mechanism layer asks of them."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator, Mapping, Sequence

from arena_runtime.shared import Obstacle
from arena_runtime.sim._interface import MechanismITF
from arena_runtime.sim._mechanism_shim import _DoorRuntime, _ElevatorRuntime, _StairsRuntime
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

DT = 1.0 / 30.0
ROBOT_RADIUS = 0.3


class Logger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def info(self, msg: str) -> None:
        self.infos.append(msg)

    def warning(self, msg: str) -> None:
        self.warnings.append(msg)


class Clock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def to_seconds(self) -> float:
        return self.seconds


class Node:
    """The clock and logger the mechanism layer reads, with a tick loop that never ticks by itself."""

    def __init__(self) -> None:
        self.logger = Logger()
        self.sim_time = Clock()

    def get_logger(self) -> Logger:
        return self.logger

    @contextlib.contextmanager
    def sim_time_rate(self, rate: float) -> Iterator[tuple[asyncio.Event, asyncio.Queue[float]]]:
        del rate
        yield asyncio.Event(), asyncio.Queue()


class MechanismHost(MechanismITF):
    """The simulator primitives of MechanismITF as a recording double."""

    SIM_NAME = "gazebo"

    def __init__(self) -> None:
        super().__init__()
        self._node = Node()
        self.robots: dict[str, Pose] = {}
        self.robot_teleport_ok = True
        self.teleports: list[tuple[str, Pose]] = []
        self.boxes: dict[str, tuple[tuple[float, float, float], Pose, tuple[float, float, float] | None]] = {}
        self.in_wall: set[str] = set()
        self.moved: dict[str, Pose] = {}
        self.move_calls = 0
        self.velocity_calls: list[dict[str, tuple[float, float, float]]] = []
        self.level_changes: list[tuple[str, str]] = []
        self.objects: dict[str, Pose] = {}
        self.object_moves = 0

    @property
    def node(self) -> Node:
        return self._node

    def place(self, name: str, x: float, y: float) -> None:
        self.robots[name] = Pose(position=Position(x, y, 0.0), orientation=Orientation.from_yaw(0.0))

    def set_robots(self, positions: Mapping[str, tuple[float, float]]) -> None:
        self.robots.clear()
        for name, (x, y) in positions.items():
            self.place(name, x, y)

    def position_of(self, name: str) -> tuple[float, float]:
        pose = self.robots[name]
        return pose.position.x, pose.position.y

    def door_runtime(self, name: str) -> _DoorRuntime:
        return self._door_runtime[name]

    def elevator_runtime(self, name: str) -> _ElevatorRuntime:
        return self._elevator_runtime[name]

    def stair_runtimes(self) -> dict[str, _StairsRuntime]:
        return self._stair_runtime

    def robot_discs(self) -> list[tuple[str, tuple[float, float], float]]:
        return [(name, (pose.position.x, pose.position.y), ROBOT_RADIUS) for name, pose in self.robots.items()]

    def robot_pose(self, sim_path: str) -> Pose | None:
        return self.robots.get(sim_path)

    async def set_robot_pose(self, sim_path: str, pose: Pose) -> bool:
        self.teleports.append((sim_path, pose))
        if self.robot_teleport_ok:
            self.robots[sim_path] = pose
        return self.robot_teleport_ok

    async def robot_changed_level(self, sim_path: str, level: str) -> None:
        self.level_changes.append((sim_path, level))

    async def spawn_box(self, name, size, pose, material=None, *, velocity=None, comb=False, in_wall=False) -> bool:
        del material, comb
        self.boxes[name] = (size, pose, velocity)
        if in_wall:
            self.in_wall.add(name)
        return True

    async def move_box(self, name: str, pose: Pose) -> bool:
        self.moved[name] = pose
        return True

    async def move_boxes(self, poses: Mapping[str, Pose]) -> bool:
        self.move_calls += 1
        self.moved.update(poses)
        return True

    async def set_box_velocities(self, velocities: Mapping[str, tuple[float, float, float]]) -> bool:
        self.velocity_calls.append(dict(velocities))
        return True

    async def delete_box(self, name: str) -> bool:
        self.boxes.pop(name, None)
        return True

    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> list[bool]:
        self.objects.update((obstacle.name, obstacle.pose) for obstacle in obstacles)
        return [True] * len(obstacles)

    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> list[bool]:
        self.object_moves += 1
        self.objects.update((obstacle.name, obstacle.pose) for obstacle in obstacles)
        return [True] * len(obstacles)

    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> list[bool]:
        for obstacle in obstacles:
            self.objects.pop(obstacle.name)
        return [True] * len(obstacles)
