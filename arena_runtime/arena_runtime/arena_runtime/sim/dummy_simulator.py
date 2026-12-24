"""
`DummyHost` is constructed once by `arena_runtime_node` and owns the singleton paused-state flag that gates the /clock loop.
`DummySimulator` is per-env on `arena_env_node` and is a no-op stub for the spawn/move/delete verbs.
"""

from __future__ import annotations

import asyncio
import time
import typing
from collections.abc import Sequence

from arena_people_msgs.msg import PedestrianFrame
from arena_simulation_setup.shared import Stairs

from arena_runtime.shared import Door, DynamicObstacle, Elevator, Entity, Floor, Obstacle, Robot, Wall
from arena_runtime.sim import BaseSim, SimLifecycle
from arena_runtime.sim.loop_rates import DEFAULT_ROS, LoopConstraints, LoopRates, resolve

T = typing.TypeVar('T')


class DummyHost(SimLifecycle):
    """Sim clock = wall time minus paused time plus stepped time. arena_runtime_node publishes
    `now()` on /clock every `rates.ros` and at every pause and step."""

    STEP_SETTLE = 0.01

    CONSTRAINTS = LoopConstraints(defaults=LoopRates(physics=0.0333, render=0.0333, ros=DEFAULT_ROS))

    def __init__(self) -> None:
        self.rates, _ = resolve('dummy', {}, self.CONSTRAINTS)
        self._moved = asyncio.Event()
        self.paused = False
        self._start = time.monotonic()
        self._paused_total = 0.0
        self._pause_start: float | None = None
        self._stepped = 0.0

    def now(self) -> float:
        frozen = time.monotonic() if self._pause_start is None else self._pause_start
        return frozen - self._start - self._paused_total + self._stepped

    async def next_tick(self) -> None:
        """Return once /clock is due again."""
        try:
            async with asyncio.timeout(self.rates.ros):
                await self._moved.wait()
        except TimeoutError:
            pass
        self._moved.clear()

    async def pause(self) -> bool:
        if not self.paused:
            self.paused = True
            self._pause_start = time.monotonic()
            self._moved.set()
        return True

    async def unpause(self) -> bool:
        if self.paused:
            self.paused = False
            assert self._pause_start is not None
            self._paused_total += time.monotonic() - self._pause_start
            self._pause_start = None
        return True

    async def step_seconds(self, seconds: float) -> float:
        n = round(seconds / self.step_dt)
        if seconds > 0:
            n = max(1, n)
        if n <= 0:
            return 0.0
        self._stepped += n * self.step_dt
        self._moved.set()
        await asyncio.sleep(self.STEP_SETTLE)
        return n * self.step_dt

    async def cleanup_namespace(self, prefix: str) -> int:
        del prefix
        return 0

    async def ensure_ready(self) -> None:
        return

    def loop_constraints(self) -> LoopConstraints:
        return self.CONSTRAINTS


class DummySimulator(BaseSim):
    """
    Does nothing.
    """

    SIM_NAME = 'dummy'
    MOVES_ROBOTS = False

    # fake spawn
    @staticmethod
    async def _wrap_future(v: T) -> T:
        return v

    async def __spawn_entity(self, entities: Sequence[Entity]) -> Sequence[bool]:
        await asyncio.gather(*(self.safe_resolve(e.model) for e in entities))
        return tuple(True for _ in entities)

    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return await self.__spawn_entity(obstacles)

    async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        return await self.__spawn_entity(pedestrians)

    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return await self.__spawn_entity(robots)

    # fake move
    def __move_entity(self, entities: Sequence[Entity]) -> Sequence[bool]:
        self._logger.debug(f"moving {len(entities)} entities")
        return tuple(True for _ in entities)

    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return self.__move_entity(obstacles)

    async def pedestrian_move(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        return self.__move_entity(pedestrians)

    async def robot_move(self, robots: Sequence[Robot], *, stand: bool = False) -> Sequence[bool]:
        del stand
        return self.__move_entity(robots)

    # fake delete
    def __delete_entity(self, entities: Sequence[Entity]) -> Sequence[bool]:
        self._logger.debug(f"deleting {len(entities)} entities")
        return tuple(True for _ in entities)

    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return self.__delete_entity(obstacles)

    async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        return self.__delete_entity(pedestrians)

    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return self.__delete_entity(robots)

    # assorted
    async def pedestrian_update(self, frame: PedestrianFrame) -> Sequence[bool]:
        self._logger.debug(f'updating {len(frame.id)} pedestrians')
        return tuple(True for _ in frame.id)

    # world interface
    async def spawn_walls(self, walls: Sequence[Wall], clear_existing: bool = True) -> bool:
        async def resolve(wall: Wall):
            sub_walls_iter, obs_iter = await wall.assets()
            sub_walls = tuple(sub_walls_iter)
            obs = tuple(obs_iter)
            await asyncio.gather(
                self.__spawn_entity(obs),
                *(self.safe_resolve(w.material) for w in sub_walls),
            )

        await asyncio.gather(*map(resolve, walls))
        return True

    async def spawn_floors(self, floors: Sequence[Floor]) -> bool:
        await asyncio.gather(*(self.safe_resolve(floor.material) for floor in floors))
        return True

    async def remove_world(self) -> bool:
        self._logger.debug('removing all walls and doors')
        return True

    # mechanism interface
    async def spawn_doors(self, doors: Sequence[Door]) -> bool:
        await asyncio.gather(*(self.safe_resolve(door.material) for door in doors))
        return True

    async def remove_doors(self, names: Sequence[str]) -> bool:
        self._logger.debug(f'removing {len(names)} doors')
        return True

    async def spawn_elevators(self, elevators: Sequence[Elevator]) -> bool:
        await asyncio.gather(*(self.safe_resolve(elevator.material) for elevator in elevators))
        return True

    async def remove_elevators(self, names: Sequence[str]) -> bool:
        self._logger.debug(f'removing {len(names)} elevators')
        return True

    async def spawn_stairs(self, stairs: Sequence[Stairs]) -> bool:
        await asyncio.gather(*(self.safe_resolve(stair.material) for stair in stairs))
        return True

    async def remove_stairs(self, names: Sequence[str]) -> bool:
        self._logger.debug(f'removing {len(names)} stairs')
        return True
