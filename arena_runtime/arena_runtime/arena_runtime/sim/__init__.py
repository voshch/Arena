from __future__ import annotations

import abc
import asyncio
import traceback
import typing
from collections.abc import Awaitable, Callable, Iterable

import launch
from arena_bringup.constants import SimSimulator
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.Async import LaunchHandle
from arena_rclpy_mixins.registry import AsyncFactoryRegistry as Registry
from arena_rclpy_mixins.shared import Namespace
from arena_simulation_setup.tree import IdentifierProtocol
from arena_simulation_setup.tree.assets.Material import Material, MaterialIdentifier

from arena_runtime._node import NodeInterface
from arena_runtime.env.realizer import Realizer
from arena_runtime.ideal import Ideal
from arena_runtime.shared import Pose, Position, Robot, env_limits

from ._interface import MechanismITF, ObstacleITF, PedestrianITF, RobotITF, SimLifecycle, ViewportITF, WorldITF
from ._interface import ObjectPose as ObjectPose
from ._interface import SimUnavailable as SimUnavailable

_STACK_SHUTDOWN_TIMEOUT_S = 15.0


class SimKwargs(typing.TypedDict):
    node: ArenaMixinNode
    namespace: Namespace
    realizer: Realizer
    env_id: typing.NotRequired[int]


class BaseSim(NodeInterface[ArenaMixinNode], ObstacleITF, PedestrianITF, RobotITF, WorldITF, MechanismITF, ViewportITF, abc.ABC):
    RENDERED_SENSORS: typing.ClassVar[frozenset[str]] = frozenset()
    _namespace: Namespace
    _realizer: Realizer
    _env_id: int
    _robot_levels: dict[str, str]
    _robot_stacks: dict[str, LaunchHandle]
    _missing_materials: set[str]

    def __init__(self, **kwargs: typing.Unpack[SimKwargs]) -> None:
        super().__init__(node=kwargs['node'])
        self._namespace = kwargs['namespace']
        self._realizer = kwargs['realizer']
        self._env_id = kwargs.get('env_id', 0)
        self._robot_levels = {}
        self._robot_stacks = {}
        self._missing_materials = set()

    @property
    def ideal(self) -> Ideal:
        """The ideal parts the robots of this env spawn with."""
        return Ideal.of(self.node)

    def _limits_of(self, robot: Robot, sim: SimSimulator) -> bool | list[str]:
        """The robot's command limits selection, the env's `robot.limits` for a robot that requests none, the joints its parts ask for in ``sim`` under `auto`."""
        return robot.limits_of(env_limits(self.node), sim.value)

    async def _track_robot_stack(self, sim_path: str, ld: launch.LaunchDescription) -> None:
        """Launch the ROS nodes of a spawned robot in place of the ones it ran before."""
        await self._stop_robot_stacks((sim_path,))
        self._robot_stacks[sim_path] = await self.node.do_launch_tracked(ld)

    async def _stop_robot_stacks(self, sim_paths: Iterable[str]) -> None:
        """Stop the launched ROS nodes of the robots."""

        async def stop(sim_path: str) -> None:
            handle = self._robot_stacks.pop(sim_path, None)
            if handle is None:
                return
            try:
                await asyncio.wait_for(handle.shutdown(), timeout=_STACK_SHUTDOWN_TIMEOUT_S)
            except TimeoutError:
                self._logger.warning(f"robot stack of {sim_path!r} did not exit within {_STACK_SHUTDOWN_TIMEOUT_S}s")

        await asyncio.gather(*(stop(sim_path) for sim_path in sim_paths))

    async def before_reset_episode(self) -> bool:
        """Episode-boundary hook before the task resets, for sim work that must not ride
        the mid-episode pause path (physics state reset, contact caches). Puts carried objects back."""
        from ._carry import release_all

        self._phase_objects.clear()
        await release_all(self)
        return True

    async def await_picture(self, step: Callable[[float], Awaitable[bool]]) -> None:
        """Wait, the sim held and moved by `step` alone, until the drawn sensors show what was spawned. Default no-op."""

    async def after_reset_episode(self) -> bool:
        """Episode-boundary hook after the task resets. Default no-op."""
        return True

    async def step(self, n: int = 1) -> bool:
        """Advance the simulation by ``n`` ticks. Default no-op."""
        del n
        return True

    async def shutdown(self) -> None:
        """Per-env teardown, e.g. delete entities this env spawned. Default no-op."""

    # Placement of the abstract frame into the simulator frame, the identity unless the levels are stacked
    def _shift(self, x: float, y: float) -> tuple[float, float, float]:
        """Simulator minus abstract coordinates at an abstract point, by the level holding it."""
        placement = self._realizer.placement()
        return placement.shift(placement.level_at(x, y))

    def _placed(self, pose: Pose) -> Pose:
        """An abstract pose in the simulator frame."""
        dx, dy, dz = self._shift(pose.position.x, pose.position.y)
        return Pose(position=Position(pose.position.x + dx, pose.position.y + dy, pose.position.z + dz), orientation=pose.orientation)

    def _offset(self, x: float, y: float) -> Pose:
        """Spawn pose that moves a model authored in abstract coordinates around (x, y) into the simulator frame."""
        dx, dy, dz = self._shift(x, y)
        return Pose(position=Position(dx, dy, dz))

    def _robot_shift(self, sim_path: str) -> tuple[float, float, float]:
        """Simulator minus abstract coordinates on the level the robot stands on."""
        return self._realizer.placement().shift(self._robot_levels.get(sim_path, ''))

    def _track_level(self, sim_path: str, pose: Pose) -> None:
        """Record the level of the abstract pose a robot was spawned or teleported to and republish its map -> odom."""
        self._robot_levels[sim_path] = self._realizer.placement().level_at(pose.position.x, pose.position.y)
        self._publish_odom(sim_path)

    async def robot_changed_level(self, sim_path: str, level: str) -> None:
        if self._robot_levels.get(sim_path) == level:
            return
        self._robot_levels[sim_path] = level
        self._publish_odom(sim_path)

    def _publish_odom(self, sim_path: str) -> None:
        """Make the robot's map -> odom the inverse of `_robot_shift`. No-op on a simulator that does not stack."""

    # Utils
    async def safe_resolve(self, identifier: IdentifierProtocol) -> object:
        try:
            return await identifier.resolve()
        except Exception as e:
            self._logger.warning(f"Failed to resolve {identifier}")
            self._logger.debug(traceback.format_exc())
            return None

    async def _material(self, identifier: MaterialIdentifier) -> Material | None:
        """The material a surface names, None when no source has it so that the surface spawns in the simulator's plain look."""
        try:
            return await identifier.resolve()
        except FileNotFoundError:
            if (name := str(identifier.relpath())) not in self._missing_materials:
                self._missing_materials.add(name)
                self._logger.warning(f"material {identifier.shortname!r} {identifier.explain_miss()}. Its surfaces are plain gray")
            return None


SimulatorRegistry = Registry[SimSimulator, BaseSim]()
LifecycleRegistry = Registry[SimSimulator, SimLifecycle]()


@SimulatorRegistry.register(SimSimulator.DUMMY)
async def lazy_dummy(**kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    from .dummy_simulator import DummySimulator

    return DummySimulator(**kwargs)


@LifecycleRegistry.register(SimSimulator.DUMMY)
async def lazy_dummy_lifecycle(**kwargs: object) -> SimLifecycle:
    del kwargs
    from .dummy_simulator import DummyHost

    return DummyHost()


def _flatsim_missing(e: ModuleNotFoundError) -> typing.NoReturn:
    """Re-raise a failed adapter import, naming the feature when its packages are absent."""
    if e.name is not None and e.name.split('.')[0] in ('flatsim', 'flatsim_msgs'):
        raise SimUnavailable('sim:=flatsim needs the flatsim package, install it with `arena feature flatsim install`') from e
    raise e


@SimulatorRegistry.register(SimSimulator.FLATSIM)
async def lazy_flatsim(**kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    try:
        from .flatsim_simulator import FlatsimSimulator
    except ModuleNotFoundError as e:
        _flatsim_missing(e)

    return await FlatsimSimulator.create(**kwargs)


@LifecycleRegistry.register(SimSimulator.FLATSIM)
async def lazy_flatsim_lifecycle(node: object, **kwargs: object) -> SimLifecycle:
    from arena_rclpy_mixins import ArenaMixinNode

    try:
        from .flatsim_simulator.flatsim_simulator import FlatsimHost
    except ModuleNotFoundError as e:
        _flatsim_missing(e)

    del kwargs
    assert isinstance(node, ArenaMixinNode)
    return FlatsimHost(node)


# @SimulatorRegistry.register(SimSimulator.FLATLAND)
# async def lazy_flatland(**kwargs):
#     from .flatland_simulator import FlatlandSimulator
#     return FlatlandSimulator(**kwargs)


@SimulatorRegistry.register(SimSimulator.GAZEBO)
async def lazy_gazebo(**kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    from .gazebo_simulator import GazeboSimulator

    return await GazeboSimulator.create(**kwargs)


@LifecycleRegistry.register(SimSimulator.GAZEBO)
async def lazy_gazebo_lifecycle(node: object, **kwargs: object) -> SimLifecycle:
    import asyncio

    from arena_rclpy_mixins import ArenaMixinNode
    from ros_gz_interfaces.srv import ControlWorld, DeleteEntity

    from .gazebo_simulator.gazebo_simulator import GazeboHost

    del kwargs
    assert isinstance(node, ArenaMixinNode)
    semaphore = asyncio.Semaphore(5)
    return GazeboHost(
        node=node,
        semaphore=semaphore,
        service_control_world=node.create_client_wrapper(ControlWorld, "/world/default/control"),
        service_delete_entity=node.create_client_wrapper(DeleteEntity, "/world/default/remove"),
        logger=node.get_logger().get_child("GazeboHost"),
    )


# @SimulatorRegistry.register(SimSimulator.UNITY)
# async def lazy_unity(**kwargs):
#     from .unity_simulator import UnitySimulator
#     return UnitySimulator(**kwargs)


@SimulatorRegistry.register(SimSimulator.ISAAC)
async def lazy_isaac(**kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    from .isaac_simulator import IsaacSimulator

    return await IsaacSimulator.create(**kwargs)


@LifecycleRegistry.register(SimSimulator.ISAAC)
async def lazy_isaac_lifecycle(node: object, isaac_physics: str = 'physx', **kwargs: object) -> SimLifecycle:
    from arena_rclpy_mixins import ArenaMixinNode

    from .isaac_simulator import IsaacHost

    del kwargs
    assert isinstance(node, ArenaMixinNode)
    return IsaacHost(node=node, newton=isaac_physics == 'newton')


@SimulatorRegistry.register(SimSimulator.MUJOCO)
async def lazy_mujoco(**kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    from .mujoco_simulator import MujocoSimulator

    return await MujocoSimulator.create(**kwargs)


@LifecycleRegistry.register(SimSimulator.MUJOCO)
async def lazy_mujoco_lifecycle(node: object, **kwargs: object) -> SimLifecycle:
    from arena_rclpy_mixins import ArenaMixinNode

    from .mujoco_simulator import MujocoHost

    del kwargs
    assert isinstance(node, ArenaMixinNode)
    return MujocoHost(node=node)
