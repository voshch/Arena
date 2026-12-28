"""Interface definitions for simulator interactions with obstacles, pedestrians, robots, and lifecycle."""

import abc
import asyncio
import contextvars
import typing
from collections.abc import Collection, Iterable, Mapping, Sequence

import rclpy.subscription
import rclpy.time
import shapely
import tf2_ros
from arena_people_msgs.msg import PedestrianFrame
from arena_rclpy_mixins.Time import Time
from arena_robots.helpers import Helper
from arena_simulation_setup.shared import Ceiling, Light, Stairs
from arena_simulation_setup.tree.assets.Material import MaterialIdentifier
from arena_simulation_setup.utils.geometry import Orientation, Position
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from arena_runtime.shared import (
    WORLD_ENTITY_PREFIX,
    Door,
    DynamicObstacle,
    Elevator,
    Floor,
    Obstacle,
    Pose,
    Robot,
    Wall,
)
from arena_runtime.sim.loop_rates import LoopConstraints, LoopRates
from arena_runtime.tf_wire import BatchTransformListener

if typing.TYPE_CHECKING:
    import arena_robots.caps
    import arena_robots.Robot
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_simulation_setup.utils.articulation import Values

    from ._articulation import ArticulatedObject, JointCommand
    from ._carry import Carry


_BOX_FLOOR_CLEARANCE = 0.01  # keep the box base off the floor plane to avoid z-fight / poke-through

DEFAULT_AGENT_RADIUS = 0.3


def robot_footprint_radius(caps: "arena_robots.caps.RobotCaps") -> float:
    """Footprint radius from the mobile cap, DEFAULT_AGENT_RADIUS when unspecified."""
    if 'mobile' in caps.available:
        radius = caps.mobile.radius
        if radius is not None:
            return float(radius)
    return DEFAULT_AGENT_RADIUS


async def resolve_obstacle_box(obstacle: Obstacle) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Obstacle's annotated bbox as (size, center), or None to fall back to the mesh.
    z is grounded so the base rests just above pose.z, elevated geometry keeps its height."""
    try:
        view = await obstacle.model.resolve()
    except FileNotFoundError:
        return None
    if view.bbox is None:
        return None
    size, (cx, cy, cz) = view.bbox
    return size, (cx, cy, max(cz, size[2] / 2 + _BOX_FLOOR_CLEARANCE))


def offset_pose(pose: Pose, center: tuple[float, float, float]) -> Pose:
    """Box pose with the bbox center applied in the obstacle's local frame."""
    return Pose(position=pose * Position(*center), orientation=pose.orientation)


class ObjectPose(typing.NamedTuple):
    """Map pose of an object at a sim time, None for now."""

    pose: Pose
    stamp: Time | None = None


@typing.runtime_checkable
class HumanSimulator(typing.Protocol):
    """Capabilities the mechanism layer reads from the attached human simulator."""

    def pedestrian_discs(self) -> Iterable[tuple[str, tuple[float, float], float]]: ...

    async def pedestrian_teleport(self, destinations: Mapping[str, tuple[float, float]]) -> bool: ...

    async def elevator_doors_changed(self, doors: Mapping[str, bool]) -> None: ...

    async def stairs_changed(self, running: Mapping[str, bool]) -> None: ...

    def set_mechanism_walls(self, key: str, segments: Sequence[tuple[tuple[float, float], tuple[float, float]]] | None) -> None: ...


class SimUnavailable(RuntimeError):
    """Sim service call timed out or the sim transport is gone."""


class SimLifecycle(abc.ABC):
    """Process-singleton hooks for sim-wide pause/unpause and namespace cleanup."""

    rates: LoopRates
    slow_start = ''

    @property
    def step_dt(self) -> float:
        """Sim seconds of one step of step_seconds and of the lockstep."""
        return self.rates.physics

    @abc.abstractmethod
    def loop_constraints(self) -> LoopConstraints:
        """Default loop periods of the simulator and how they nest."""
        ...

    async def apply_loop_rates(self, rates: LoopRates) -> None:
        """Run the simulator at rates, which meet loop_constraints."""
        self.rates = rates

    @abc.abstractmethod
    async def pause(self) -> bool: ...

    @abc.abstractmethod
    async def unpause(self) -> bool: ...

    @abc.abstractmethod
    async def cleanup_namespace(self, prefix: str) -> int:
        """Delete all entities under the given namespace prefix. Returns count removed."""
        ...

    def env_prefix(self, env_id: int) -> str:
        """Cleanup-namespace prefix for env_id. Default: slash-nested (USD-style)."""
        return f"env_{env_id}/"

    @abc.abstractmethod
    async def ensure_ready(self) -> None:
        """Block until the underlying sim's services are reachable."""
        ...

    async def ensure_reachable(self) -> None:
        """Block until the services of a sim the launch started are reachable, starting nothing."""
        await self.ensure_ready()

    async def step_seconds(self, seconds: float) -> float:
        """Advance the held sim by an exact sim-time delta. Returns sim time actually advanced."""
        del seconds
        raise NotImplementedError('lockstep stepping unsupported')


MID_EPISODE: contextvars.ContextVar[bool] = contextvars.ContextVar('mid_episode', default=False)
"""True while obstacles spawn into a running episode, which must not wait for anything slow."""


class ObstacleITF(abc.ABC):
    """Abstract base class for obstacle management in simulators."""

    @abc.abstractmethod
    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        """Spawn obstacles."""
        raise NotImplementedError()

    @abc.abstractmethod
    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        """Move obstacles."""
        raise NotImplementedError()

    @abc.abstractmethod
    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        """Delete obstacles."""
        raise NotImplementedError()


class PedestrianITF(abc.ABC):
    """Abstract base class for pedestrian management in simulators."""

    @abc.abstractmethod
    async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        """Spawn pedestrians."""
        raise NotImplementedError()

    def pedestrian_expect(self, pedestrians: Sequence[DynamicObstacle]) -> bool:
        """Announce pedestrians that may join during the episode, True when the next `pedestrian_spawn`, an empty one too, prepares their bodies."""
        del pedestrians
        return False

    @abc.abstractmethod
    async def pedestrian_move(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        """Teleport pedestrians."""
        raise NotImplementedError()

    @abc.abstractmethod
    async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        """Delete pedestrians."""
        raise NotImplementedError()

    @abc.abstractmethod
    async def pedestrian_update(self, frame: PedestrianFrame) -> Sequence[bool]:
        """Navigate pedestrians to position with velocity."""
        raise NotImplementedError()


class RobotITF(abc.ABC):
    """Abstract base class for robot management in simulators."""

    def robot_controllers(self, robot: Robot) -> list[str]:
        """ros2_control controllers this simulator spawns for `robot`. Empty when it runs no control plane."""
        del robot
        return []

    def robot_helpers(self, robot: Robot) -> list[Helper]:
        """The nodes this simulator adds to the robot's helper process."""
        del robot
        return []

    @abc.abstractmethod
    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        """Spawn robots."""
        raise NotImplementedError()

    @abc.abstractmethod
    async def robot_move(self, robots: Sequence[Robot], *, stand: bool = False) -> Sequence[bool]:
        """Move robots."""
        raise NotImplementedError()

    @abc.abstractmethod
    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        """Delete robots."""
        raise NotImplementedError()


class WorldITF(abc.ABC):
    @abc.abstractmethod
    async def spawn_walls(self, walls: Sequence[Wall], clear_existing: bool = True) -> bool:
        """
        Add a list of walls to the simulator.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    async def spawn_floors(self, floors: Sequence[Floor]) -> bool:
        """
        Add a list of floors to the simulator.
        """
        raise NotImplementedError()

    async def spawn_ceilings(self, ceilings: Sequence[Ceiling]) -> bool:
        """
        Add a list of ceilings to the simulator. No-op by default.
        """
        return True

    async def remove_world(self) -> bool:
        """
        Remove every spawned world element.
        """
        raise NotImplementedError()


class ViewportITF:
    """GUI viewport camera control for external scene scripting and recording.

    The on-the-wire surface is the ``/arena/viewport/*`` services advertised by the
    simulator's GUI plugin; these methods mirror it for in-process callers. Defaults
    are graceful no-ops so simulators without a controllable viewport stay usable, the
    simulator that owns a viewport (Gazebo) overrides them.
    """

    async def viewport_set_view(
        self,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        fov: float = 0.0,
    ) -> bool:
        """Look from eye toward target. fov (radians) <= 0 leaves the field of view unchanged."""
        return False

    async def viewport_set_reference_frame(
        self,
        entity: str = "",
        pose: Pose | None = None,
        mode: str = "full",
    ) -> bool:
        """Set the frame the camera stream and set_view are expressed in.

        entity selects a tracked scene entity (sim_path); empty with a pose sets a
        constant frame; empty without a pose latches the current world pose. mode is
        'full', 'yaw' or 'position' and applies only when tracking an entity.
        """
        return False

    def viewport_stream_view(
        self,
        pose: Pose,
        world_orientation: bool = False,
        fov: float = 0.0,
    ) -> bool:
        """Publish one streamed camera pose in the current reference frame (fire-and-forget)."""
        return False

    async def viewport_set_projection(self, projection: str) -> bool:
        """Set the projection: 'perspective' or 'orthographic'."""
        return False

    def viewport_camera_pose(self) -> Pose | None:
        """Latest viewport camera pose, or None if unknown or unsupported."""
        return None


class MechanismITF:
    """Door + elevator orchestration with shim-backed defaults.

    Defaults spawn box geometry, animate doors, and pair-teleport elevator cabins.
    Simulators plug in by overriding the four primitives below. The attached
    HumanSimulator supplies ground-truth ped positions and ped teleport.

    The shim helpers read ``self.node`` (an ArenaMixinNode) for sim_time, the
    rate loop, and logging. That attribute is provided by NodeInterface in the
    BaseSim mixin chain; the annotation below makes the dependency type-visible
    without forcing MechanismITF to inherit NodeInterface directly.
    """

    if typing.TYPE_CHECKING:
        from collections.abc import Callable

        from arena_simulation_setup.shared.semantics import SemanticCfg

        from arena_runtime.env.realizer import Realizer

        from ._articulation import ArticulatedObject
        from ._carry import Carry
        from ._mechanism_shim import _DoorRuntime, _ElevatorRuntime, _StairsRuntime
        from ._semantics import SemanticChange, SemanticEntitySnapshot, SemanticsManager

        _human_simulator: HumanSimulator | None
        _door_runtime: dict[str, _DoorRuntime]
        _elevator_runtime: dict[str, _ElevatorRuntime]
        _door_primitives: dict[str, list[str]]
        _elevator_primitives: dict[str, list[str]]
        _elevator_doors: dict[str, str]
        _stair_runtime: dict[str, _StairsRuntime]
        _stair_primitives: dict[str, list[str]]
        _stair_models: dict[str, list[Obstacle]]
        _mechanism_loop_task: asyncio.Task | None
        _semantics: SemanticsManager
        _agent_robots: dict[str, tuple[str, float]]
        _mechanism_tf_buffer: tf2_ros.Buffer | None
        _mechanism_tf_listener: BatchTransformListener | None
        _lights: dict[str, Light]
        _light_outputs: dict[str, tuple[float, float]]
        _light_poses: dict[str, tuple[Position, float]]
        _incident_callback: Callable[[str], None] | None
        _articulated: dict[str, ArticulatedObject]
        _carry_objects: dict[str, Obstacle]
        _carried: dict[tuple[str, str], Carry]
        _carry_resting: dict[str, Obstacle]
        _movable: set[str]
        _interest: set[str]
        _loose: set[str]
        _phase_objects: set[str]
        _physics_poses: dict[str, TransformStamped]
        _object_poses_sub: rclpy.subscription.Subscription | None
        _realizer: Realizer

        @property
        def node(self) -> ArenaMixinNode: ...

        async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]: ...

        async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]: ...

        async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]: ...

        def _shift(self, x: float, y: float) -> tuple[float, float, float]: ...

        def _robot_shift(self, sim_path: str) -> tuple[float, float, float]: ...

    SIM_NAME: typing.ClassVar[str]
    STACKS_LEVELS: typing.ClassVar[bool] = False
    ARTICULATED_PHYSICS: typing.ClassVar[bool] = False
    MOVES_ROBOTS: typing.ClassVar[bool] = True
    OBJECT_POSES_TOPIC: typing.ClassVar[str | None] = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        from ._semantics import SemanticsManager

        self._human_simulator = None
        self._door_runtime = {}
        self._elevator_runtime = {}
        self._door_primitives = {}
        self._elevator_primitives = {}
        self._elevator_doors = {}
        self._stair_runtime = {}
        self._stair_primitives = {}
        self._stair_models = {}
        self._mechanism_loop_task = None
        self._semantics = SemanticsManager(self)
        self._semantics.set_sim(self.SIM_NAME)
        self._agent_robots = {}
        self._mechanism_tf_buffer = None
        self._mechanism_tf_listener = None
        self._lights = {}
        self._light_outputs = {}
        self._light_poses = {}
        self._incident_callback = None
        self._articulated = {}
        self._carry_objects = {}
        self._carried = {}
        self._carry_resting = {}
        self._movable = set()
        self._interest = set()
        self._loose = set()
        self._phase_objects = set()
        self._physics_poses = {}
        self._object_poses_sub = None

    def _register_agent_robot(self, robot: Robot, view: "arena_robots.Robot.RobotView") -> None:
        """Track a spawned robot for disc and pose reads, bringing up the TF machinery on first use."""
        if self._mechanism_tf_buffer is None:
            self._mechanism_tf_buffer = tf2_ros.Buffer()
            self._mechanism_tf_listener = BatchTransformListener(self._mechanism_tf_buffer, self.node)
        self._agent_robots[robot.sim_path] = (
            robot.frame.tf(robot.body_of(view).base_frame),
            robot_footprint_radius(robot.caps_of(view)),
        )

    def _forget_agent_robot(self, sim_path: str) -> None:
        from ._carry import forget_robot

        self._agent_robots.pop(sim_path, None)
        forget_robot(self, sim_path)

    def attach_human_simulator(self, hs: HumanSimulator) -> None:
        """Attach a human simulator for ped position reads and teleport dispatch."""
        self._human_simulator = hs

    def door_leaves(self, floor_z: float) -> dict[str, shapely.Geometry]:
        """Plan outline of every door leaf that blocks the level at `floor_z` right now, by door name."""
        from ._mechanism_shim import door_leaf_footprints

        return door_leaf_footprints(self, floor_z)

    def stair_travel(self) -> dict[str, float]:
        """How far the treads of each spawned stair half have moved, by stair name."""
        return {name: runtime.travel for name, runtime in self._stair_runtime.items()}

    # defaults: shim logic. Override only if the simulator has native support.
    async def spawn_doors(self, doors: Sequence[Door]) -> bool:
        from ._mechanism_shim import shim_spawn_doors

        ok = await shim_spawn_doors(self, doors)
        for door in doors:
            if door.name in self._door_runtime:
                self._semantics.attach("door", door.name)
        return ok

    async def remove_doors(self, names: Sequence[str]) -> bool:
        from ._mechanism_shim import shim_remove_doors

        for name in names:
            self._semantics.detach(name)
        return await shim_remove_doors(self, names)

    async def spawn_elevators(self, elevators: Sequence[Elevator]) -> bool:
        from ._mechanism_shim import _ensure_loop, shim_spawn_elevators

        ok = await shim_spawn_elevators(self, elevators)
        for elevator in elevators:
            if self._semantics.attach("elevator", elevator.name):
                _ensure_loop(self)
            self._semantics.set_recall(elevator.name, elevator.recall_on)
        return ok

    async def remove_elevators(self, names: Sequence[str]) -> bool:
        from ._mechanism_shim import shim_remove_elevators

        for name in names:
            self._semantics.detach(name)
        return await shim_remove_elevators(self, names)

    async def spawn_stairs(self, stairs: Sequence[Stairs]) -> bool:
        from ._mechanism_shim import _ensure_loop, shim_spawn_stairs

        ok = await shim_spawn_stairs(self, stairs)
        for stair in stairs:
            if stair.name in self._stair_runtime and self._semantics.attach(stair.kind, stair.name):
                _ensure_loop(self)
        return ok

    async def remove_stairs(self, names: Sequence[str]) -> bool:
        from ._mechanism_shim import shim_remove_stairs

        for name in names:
            self._semantics.detach(name)
        return await shim_remove_stairs(self, names)

    async def remove_mechanisms(self) -> bool:
        """Remove all mechanisms."""
        ok = await self.remove_stairs(tuple(self._stair_runtime))
        ok = await self.remove_elevators(tuple(self._elevator_runtime)) and ok
        return await self.remove_doors(tuple(self._door_runtime)) and ok

    async def spawn_objects(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        """Spawn obstacles, an articulated one as one obstacle per link bundle, its joints driven by the tick loop."""
        from ._articulation import spawn_objects
        from ._carry import forget, note_interest, remember

        remember(self, obstacles)
        await note_interest(self, obstacles)
        results = await spawn_objects(self, obstacles)
        forget(self, [obstacle for obstacle, ok in zip(obstacles, results, strict=True) if not ok])
        return results

    async def move_objects(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        """Move obstacles, an articulated one placed with its joints back at the initial values of its `joints`."""
        from ._articulation import move_objects
        from ._carry import remember

        remember(self, obstacles)
        return await move_objects(self, obstacles)

    async def delete_objects(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        """Delete obstacles, an articulated one with all its link obstacles and its semantics."""
        from ._articulation import delete_objects
        from ._carry import forget

        forget(self, obstacles)
        return await delete_objects(self, obstacles)

    async def grasp_attach(self, robot: Robot, joint: str, obj: str, hand: str) -> bool:
        """Carry the world object obj (an authored name) with the gripper joint of robot until grasp_detach, False when none is within reach of the TF frame hand."""
        from ._carry import attach

        return await attach(self, robot, joint, obj, hand)

    async def grasp_detach(self, robot: Robot, joint: str) -> None:
        """Release what the gripper joint of robot carries, leaving it where it is."""
        from ._carry import detach

        await detach(self, robot, joint)

    def held_objects(self) -> Mapping[str, frozenset[str]] | None:
        """Authored names of the objects each robot's grippers carry now, None when the simulator does not measure holding."""
        from ._carry import held

        return held(self)

    def carry_offsets(self, robot: str) -> Mapping[str, tuple[str, Pose]]:
        """Hand frame and the pose in it of each object the robot's grippers carry now, by authored name."""
        from ._carry import offsets

        return offsets(self, robot)

    def object_poses(self) -> Mapping[str, ObjectPose]:
        """Map pose of every framed object, by authored name: loose, carried, of interest or named in the episode's task phases."""
        from ._carry import object_poses

        return object_poses(self)

    def link_poses(self, roots: Mapping[str, ObjectPose]) -> Mapping[str, ObjectPose]:
        """Map pose of each link frame of the articulated objects among roots, by `<object>/<link>`, from the object's pose in roots and its joint values."""
        return {f'{name}/{link}': ObjectPose(pose, root.stamp) for name, root in roots.items() if (runtime := self._articulated_named(name)) is not None for link, pose in runtime.link_frames(root.pose).items()}

    def has_object(self, name: str) -> bool:
        """Whether an obstacle of this authored name is spawned."""
        return name in self._carry_objects or f'{WORLD_ENTITY_PREFIX}{name}' in self._carry_objects

    def _articulated_named(self, name: str) -> 'ArticulatedObject | None':
        """The spawned articulated object of this authored name."""
        return self._articulated.get(name) or self._articulated.get(f'{WORLD_ENTITY_PREFIX}{name}')

    def has_link(self, name: str, link: str) -> bool:
        """Whether the spawned articulated object of this authored name has a link of this name."""
        runtime = self._articulated_named(name)
        return runtime is not None and link in runtime.articulation.links

    def frame_objects(self, names: Iterable[str]) -> None:
        """Give the objects of these authored names a frame until the next episode reset."""
        self._phase_objects.update(names)

    def _on_object_poses(self, msg: TFMessage) -> None:
        self._physics_poses.update({t.child_frame_id: t for t in msg.transforms})

    def _track_physics(self, obstacle: Obstacle) -> None:
        """Follow the poses physics gives a loose obstacle on OBJECT_POSES_TOPIC."""
        assert self.OBJECT_POSES_TOPIC is not None, f"{self.SIM_NAME} publishes no object poses"
        self._movable.add(obstacle.name)
        self._loose.add(obstacle.name)
        if self._object_poses_sub is None:
            self._object_poses_sub = self.node.create_subscription(TFMessage, self.OBJECT_POSES_TOPIC, self._on_object_poses, 10)

    async def _loose_mass(self, obstacle: Obstacle) -> float | None:
        """Mass in kg of an obstacle physics moves, None for one that stays where it is placed."""
        try:
            return (await obstacle.model.resolve()).mass
        except FileNotFoundError:
            return None

    def _physics_name(self, obstacle: Obstacle) -> str:
        """The obstacle's name on OBJECT_POSES_TOPIC."""
        return obstacle.sim_path

    def _physics_pose(self, obstacle: Obstacle, pose: Pose) -> Pose:
        """The obstacle pose behind the pose physics reports for its body, both in the abstract frame."""
        del obstacle
        return pose

    def _measured_poses(self) -> Mapping[str, ObjectPose]:
        """Map poses physics gives the loose objects, by obstacle name."""
        from ._carry import carriers

        carried = carriers(self)
        followed = {carry.obstacle.name for carry in self._carried.values() if not carry.welded}
        poses: dict[str, ObjectPose] = {}
        for name in self._movable - followed:
            obstacle = self._carry_objects.get(name)
            if obstacle is None or (measured := self._physics_poses.get(self._physics_name(obstacle))) is None:
                continue
            carrier = carried.get(name)
            dx, dy, dz = self._shift(obstacle.pose.position.x, obstacle.pose.position.y) if carrier is None else self._robot_shift(carrier)
            position, orientation = measured.transform.translation, measured.transform.rotation
            pose = Pose(position=Position(position.x - dx, position.y - dy, position.z - dz), orientation=Orientation(w=orientation.w, x=orientation.x, y=orientation.y, z=orientation.z))
            poses[name] = ObjectPose(self._physics_pose(obstacle, pose), Time.from_msg(measured.header.stamp))
        return poses

    async def _carry_lift(self, obstacles: Sequence[Obstacle]) -> None:
        """Take obstacles a gripper starts to carry without a weld out of the way of the robot. No-op by default."""
        del obstacles

    async def _carry_weld(self, carry: "Carry") -> bool:
        """Hold the carried obstacle where it is relative to the robot body holding the carry's hand frame on every physics step, its collisions off, until `_carry_unweld` or its robot's or its own deletion, False without a weld so the obstacle is lifted and follows the hand on the mechanism tick."""
        del carry
        return False

    async def _carry_unweld(self, carry: "Carry") -> Pose | None:
        """Stop holding a welded obstacle and leave it where it is, its pose there or None when the simulator cannot tell."""
        del carry
        return None

    async def _carry_follow(self, obstacles: Sequence[Obstacle]) -> None:
        """Place carried obstacles at their new poses."""
        await self.obstacle_move(obstacles)

    async def _carry_drop(self, obstacles: Sequence[Obstacle]) -> None:
        """Place released obstacles at their poses, back in the way of the robot."""
        await self.obstacle_move(obstacles)

    async def _articulated_spawn(self, objects: "Sequence[ArticulatedObject]") -> Sequence[bool]:
        """Spawn each object as one physics model at its obstacle's pose, links with their inertias, joints at their current values with their dynamics and drives off."""
        raise NotImplementedError(f"{self.SIM_NAME} has no articulated physics")

    async def _articulated_drive(self, commands: "Sequence[JointCommand]") -> "Sequence[Values | None]":
        """Set the placed joints onto their reference at rest, switch each joint's drive on toward its reference or off, then read every movable joint, None for an object the simulator lost."""
        raise NotImplementedError(f"{self.SIM_NAME} has no articulated physics")

    async def spawn_lights(self, lights: Sequence[Light]) -> bool:
        """Spawn lights, their semantic output reaches the renderer on the mechanism tick."""
        ok = await self._spawn_lights(lights)
        for light in lights:
            self._lights[light.name] = light
        return ok

    async def remove_lights(self, names: Collection[str] | None = None) -> bool:
        """Remove the named spawned lights, every one without names."""
        lights = tuple(light for name, light in self._lights.items() if names is None or name in names)
        for light in lights:
            self._lights.pop(light.name, None)
            self._light_outputs.pop(light.name, None)
            self._light_poses.pop(light.name, None)
        if not lights:
            return True
        return await self._remove_lights(lights)

    def semantics_snapshot(self) -> "list[SemanticEntitySnapshot]":
        return self._semantics.snapshot()

    def reset_semantics(self) -> None:
        from ._mechanism_shim import reset_mechanisms

        reset_mechanisms(self)
        self._semantics.reset()

    def set_semantics_callback(self, cb: "Callable[[Sequence[SemanticChange]], None]") -> None:
        self._semantics.set_change_callback(cb)

    def set_incident_callback(self, cb: "Callable[[str], None]") -> None:
        """Receives the reason of every failure the mechanisms cannot recover from."""
        self._incident_callback = cb

    def attach_semantics(self, kind: str, entity: str, cfgs: "Sequence[SemanticCfg]", *, polygon: "Sequence[tuple[float, float]] | None" = None) -> bool:
        from ._mechanism_shim import _ensure_loop

        if self._semantics.attach(kind, entity, cfgs, polygon=polygon):
            _ensure_loop(self)
            return True
        return False

    def detach_semantics(self, entity: str) -> None:
        self._semantics.detach(entity)

    def set_semantic_value(self, entity: str, field: str, value: str) -> bool:
        return self._semantics.set_value(entity, field, value)

    async def stop_mechanisms(self) -> None:
        """Cancel the mechanism tick loop if running."""
        if self._mechanism_loop_task is not None and not self._mechanism_loop_task.done():
            self._mechanism_loop_task.cancel()
            try:
                await self._mechanism_loop_task
            except (asyncio.CancelledError, Exception):
                pass
        self._mechanism_loop_task = None

    # primitives: simulators must implement these.
    async def spawn_box(self, name: str, size: tuple[float, float, float], pose: Pose, material: MaterialIdentifier | None = None, *, velocity: tuple[float, float, float] | None = None, comb: bool = False, in_wall: bool = False) -> bool:
        """Spawn a box primitive, with the simulator's plain look when `material` is unset: static, or with `velocity` a gravity-free body moving at that world-frame velocity that carries what stands on it, and with `comb` a static box that moving boxes pass through, as escalator treads pass under a comb plate. `in_wall` marks a door leaf or cabin panel, which a viewport cutaway hides like a wall."""
        raise NotImplementedError

    async def move_box(self, name: str, pose: Pose) -> bool:
        """Move a previously spawned box primitive, a moving one keeps its velocity."""
        raise NotImplementedError

    async def set_box_velocities(self, velocities: Mapping[str, tuple[float, float, float]]) -> bool:
        """Change the world-frame velocity of boxes spawned with one."""
        raise NotImplementedError

    async def move_boxes(self, poses: Mapping[str, Pose]) -> bool:
        """Move several previously spawned box primitives at once."""
        results = await asyncio.gather(*(self.move_box(name, pose) for name, pose in poses.items()), return_exceptions=True)
        return all(result is True for result in results)

    async def delete_box(self, name: str) -> bool:
        """Delete a previously spawned box primitive."""
        raise NotImplementedError

    async def set_robot_pose(self, sim_path: str, pose: Pose) -> bool:
        """Teleport a robot to the given pose."""
        raise NotImplementedError

    async def robot_changed_level(self, sim_path: str, level: str) -> None:
        """A robot walked onto another level of a stacked world without a teleport."""
        raise NotImplementedError

    async def _spawn_lights(self, lights: Sequence[Light]) -> bool:
        """Create the light entities. No-op by default."""
        return True

    async def _remove_lights(self, lights: Sequence[Light]) -> bool:
        """Delete the light entities. No-op by default."""
        return True

    async def _apply_light(self, light: Light, level: float, alive: Sequence[bool]) -> None:
        """Render a light at level in 0..1 with the given per-fixture alive mask. No-op by default."""
        return

    async def _move_light(self, light: Light, position: Position, yaw: float) -> None:
        """Place a frame-anchored or link-riding light at a map position, its direction turned by yaw. No-op by default."""
        return

    def frame_pose(self, frame: str) -> tuple[Position, float] | None:
        """Map-frame position and yaw of a TF frame, None while it is unknown."""
        if self._mechanism_tf_buffer is None:
            return None
        try:
            t = self._mechanism_tf_buffer.lookup_transform('map', frame, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        tr = t.transform.translation
        rot = t.transform.rotation
        return Position(x=tr.x, y=tr.y, z=tr.z), Orientation(w=rot.w, x=rot.x, y=rot.y, z=rot.z).to_yaw()

    def frame_transform(self, frame: str) -> Pose | None:
        """Map-frame pose of a TF frame, None while it is unknown."""
        if self._mechanism_tf_buffer is None:
            return None
        try:
            t = self._mechanism_tf_buffer.lookup_transform('map', frame, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        tr = t.transform.translation
        rot = t.transform.rotation
        return Pose(position=Position(x=tr.x, y=tr.y, z=tr.z), orientation=Orientation(w=rot.w, x=rot.x, y=rot.y, z=rot.z))

    def robot_discs(self) -> Iterable[tuple[str, tuple[float, float], float]]:
        """Yield (sim_path, (x, y), footprint radius) for each tracked robot."""
        if self._mechanism_tf_buffer is None:
            return []
        out: list[tuple[str, tuple[float, float], float]] = []
        for sim_path, (frame, radius) in list(self._agent_robots.items()):
            try:
                t = self._mechanism_tf_buffer.lookup_transform('map', frame, rclpy.time.Time())
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                continue
            out.append((sim_path, (t.transform.translation.x, t.transform.translation.y), radius))
        return out

    def robot_pose(self, sim_path: str) -> Pose | None:
        """Return the current full pose of a tracked robot, or None if unavailable."""
        entry = self._agent_robots.get(sim_path)
        return None if entry is None else self.frame_transform(entry[0])
