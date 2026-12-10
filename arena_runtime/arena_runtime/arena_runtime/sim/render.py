"""A physics simulator whose cameras a render-only Isaac Sim draws: spawns are mirrored visual only, poses stream once per camera frame."""

from __future__ import annotations

import asyncio
import json
import math
import time
import traceback
import typing
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence

import arena_robots.Robot
import rclpy.clock
import rclpy.publisher
import rclpy.qos
import rclpy.time
import tf2_ros
from arena_people_msgs.msg import Pedestrians
from arena_rclpy_mixins.params import declare
from arena_runtime_msgs.msg import LockstepChannel
from geometry_msgs.msg import Transform, TransformStamped
from isaacsim_msgs.srv import DeletePrims, SpawnUrdf
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from arena_runtime.lockstep import register_channels
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import DynamicObstacle, Floor, Obstacle, Orientation, Pose, Position, Robot, Wall
from arena_runtime.sim import BaseSim, SimKwargs, SimUnavailable
from arena_runtime.sim._robot import render_robot
from arena_runtime.sim.isaac_simulator import IsaacSimulator

if typing.TYPE_CHECKING:
    from arena_simulation_setup.tree.assets.Material import MaterialIdentifier

    from arena_runtime.sim.flatsim_simulator import FlatsimSimulator as _Physics
else:
    _Physics = object

POSES_TOPIC = '/isaac/render/poses'
CAMERAS_TOPIC = '/isaac/render/cameras'
WORLD = 'world'
_TF_WAIT_S = 0.25
_LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
_RELIABLE = rclpy.qos.QoSProfile(depth=100, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE)
_CLOCK = rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)


class RenderedRobot(typing.NamedTuple):
    prim: str
    namespace: str
    base_frame: str
    links: tuple[tuple[str, str, str], ...]


def moving_links(urdf: str) -> tuple[tuple[str, str], ...]:
    """(parent, child) links of every joint of a URDF that is not fixed."""
    return tuple((parent.attrib['link'], child.attrib['link']) for joint in ET.fromstring(urdf).iter('joint') if joint.attrib.get('type') != 'fixed' and (parent := joint.find('parent')) is not None and (child := joint.find('child')) is not None)


def entry(stamp: rclpy.time.Time, parent: str, child: str, transform: Transform) -> TransformStamped:
    """One pose of a packet: `child` is a prim name under /World for parent `world`, else a link of the robot prim `parent`."""
    out = TransformStamped()
    out.header.stamp = stamp.to_msg()
    out.header.frame_id = parent
    out.child_frame_id = child
    out.transform = transform
    return out


def pose_transform(pose: Pose) -> Transform:
    transform = Transform()
    transform.translation.x, transform.translation.y, transform.translation.z = pose.position.x, pose.position.y, pose.position.z
    q = pose.orientation
    transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w = q.x, q.y, q.z, q.w
    return transform


def owned_cameras(manifest: Sequence[Mapping[str, typing.Any]], namespaces: Sequence[str]) -> list[Mapping[str, typing.Any]]:
    """The cameras of the renderer's manifest that publish under one of `namespaces`."""
    return [camera for camera in manifest if any(str(camera['topic']).startswith(namespace.rstrip('/') + '/') for namespace in namespaces)]


def camera_channel(camera: Mapping[str, typing.Any]) -> LockstepChannel:
    """Hard lockstep channel of a rendered camera, covering its pipeline depth of frames."""
    return LockstepChannel(name=f'render{camera["topic"]}', topic=str(camera['topic']), type='sensor_msgs/msg/Image', period_s=float(camera['period']) * int(camera['depth']), hard=True)


class Rendered(_Physics):
    """Physics simulator mixin whose cameras a render-only Isaac Sim draws from mirrored visual-only spawns."""

    RENDERED_CAMERAS = True

    _render: IsaacSimulator
    _rendered_robots: dict[str, RenderedRobot]
    _render_poses: dict[str, Pose]
    _render_pending: list[tuple[rclpy.time.Time, float]]
    _render_period: float
    _render_next: float
    _render_channels: list[LockstepChannel]
    _render_manifest: list[Mapping[str, typing.Any]]
    _render_pub: rclpy.publisher.Publisher

    def __init__(self, **kwargs: typing.Unpack[SimKwargs]) -> None:
        super().__init__(**kwargs)
        self._render = IsaacSimulator(**kwargs)
        self._rendered_robots = {}
        self._render_poses = {}
        self._render_pending = []
        self._render_period = math.inf
        self._render_next = 0.0
        self._render_channels = []
        self._render_manifest = []
        self._render_pub = self.node.create_publisher(TFMessage, POSES_TOPIC, _RELIABLE)

    @classmethod
    async def create(cls, **kwargs: typing.Unpack[SimKwargs]) -> typing.Self:
        simulator = await super().create(**kwargs)
        assert isinstance(simulator, cls)
        await simulator._start_render()
        return simulator

    async def _start_render(self) -> None:
        await self._render.setup()
        self.node.create_subscription(String, CAMERAS_TOPIC, self._on_cameras, _LATCHED)
        self.node.create_subscription(Clock, '/clock', self._on_clock, _CLOCK)
        self.node.create_timer(0.002, self._flush, clock=rclpy.clock.Clock(clock_type=rclpy.clock.ClockType.STEADY_TIME))

    def _namespaces(self) -> list[str]:
        return [robot.namespace for robot in self._rendered_robots.values()]

    def _on_cameras(self, msg: String) -> None:
        self._render_manifest = json.loads(msg.data)
        self._claim_cameras()

    def _claim_cameras(self) -> None:
        cameras = owned_cameras(self._render_manifest, self._namespaces())
        self._render_period = min((float(camera['period']) for camera in cameras), default=math.inf)
        channels = [camera_channel(camera) for camera in cameras]
        if channels == self._render_channels:
            return
        self._render_channels = channels
        coro = register_channels(self.node, channels, env=str(self._namespace), caller=self._render_caller())
        try:
            asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            loop = self.node.event_loop
            loop.call_soon_threadsafe(lambda: loop.create_task(coro))

    def _render_caller(self) -> str:
        return f'{self.node.get_fully_qualified_name()}/render'

    def _on_clock(self, msg: Clock) -> None:
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if not self._rendered_robots or not math.isfinite(self._render_period) or t + 1e-6 < self._render_next:
            return
        self._render_next = (math.floor(t / self._render_period + 1e-6) + 1) * self._render_period
        self._render_pending.append((rclpy.time.Time.from_msg(msg.clock), time.monotonic()))

    def _lookup(self, target: str, source: str, stamp: rclpy.time.Time, expired: bool) -> Transform | None:
        assert self._mechanism_tf_buffer is not None
        try:
            return self._mechanism_tf_buffer.lookup_transform(target, source, stamp).transform
        except tf2_ros.ExtrapolationException:
            if not expired:
                raise
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException):
            return None
        try:
            return self._mechanism_tf_buffer.lookup_transform(target, source, rclpy.time.Time()).transform
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None

    def _packet(self, stamp: rclpy.time.Time, expired: bool) -> list[TransformStamped]:
        transforms: list[TransformStamped] = []
        for robot in self._rendered_robots.values():
            base = self._lookup('map', robot.base_frame, stamp, expired)
            if base is None:
                continue
            placed = self._placed(Pose(position=Position(x=base.translation.x, y=base.translation.y, z=base.translation.z), orientation=Orientation(w=base.rotation.w, x=base.rotation.x, y=base.rotation.y, z=base.rotation.z)))
            transforms.append(entry(stamp, WORLD, robot.prim, pose_transform(placed)))
            for parent, child, link in robot.links:
                local = self._lookup(parent, child, stamp, expired)
                if local is not None:
                    transforms.append(entry(stamp, robot.prim, link, local))
        for name, pose in self._render_poses.items():
            transforms.append(entry(stamp, WORLD, name, pose_transform(pose)))
        self._render_poses = {}
        return transforms

    def _flush(self) -> None:
        if self._mechanism_tf_buffer is None:
            self._render_pending.clear()
            return
        while self._render_pending:
            stamp, queued = self._render_pending[0]
            try:
                transforms = self._packet(stamp, time.monotonic() - queued > _TF_WAIT_S)
            except tf2_ros.ExtrapolationException:
                return
            self._render_pending.pop(0)
            if transforms:
                self._render_pub.publish(TFMessage(transforms=transforms))

    async def _render_spawn(self, robot: Robot) -> None:
        try:
            robot_config = await arena_robots.Robot.RobotIdentifier(robot.model.name).resolve()
            served = render_robot(robot, robot_config, optim=declare(self.node, NodeParams.OPTIM).value, sensor_prefix='')
            body = robot.body_of(robot_config)
            prim = str(self._render._NS_ROBOT(robot.name))
            response = await self._render._clients.SpawnUrdf.call_timeout(
                SpawnUrdf.Request(
                    name=prim,
                    urdf_path=str(served.path),
                    robot_model=robot.model.name,
                    localization=False,
                    tf_prefix=robot.frame.tf(),
                    base_frame=body.base_frame,
                    odom_frame=robot.odom_frame(robot_config),
                    pose=self._placed(robot.pose).to_msg(),
                    cmd_vel_topic=self.node.service_namespace(robot.name, 'cmd_vel'),
                    joint_states_topic='',
                    odom_topic='',
                )
            )
            if response is None or not response.path:
                self._logger.error(f'render: isaac refused robot {prim!r}')
                return
            links = tuple((robot.frame.tf(parent), robot.frame.tf(child), child.replace('-', '_')) for parent, child in moving_links(served.description))
            self._rendered_robots[robot.sim_path] = RenderedRobot(prim, str(self.node.service_namespace(robot.name)), robot.frame.tf(body.base_frame), links)
            self._claim_cameras()
        except Exception as e:
            self._logger.error(f'render: {e!r}\n{traceback.format_exc()}')

    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        results = await super().robot_spawn(robots)
        await asyncio.gather(*(self._render_spawn(robot) for robot, ok in zip(robots, results, strict=True) if ok))
        return results

    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        names = [rendered.prim for robot in robots if (rendered := self._rendered_robots.pop(robot.sim_path, None)) is not None]
        if names:
            await self._render._clients.DeletePrims.call_timeout(DeletePrims.Request(names=names))
            self._claim_cameras()
        return await super().robot_delete(robots)

    async def spawn_walls(self, walls: Sequence[Wall], clear_existing: bool = True) -> bool:
        ok, _ = await asyncio.gather(super().spawn_walls(walls, clear_existing), self._render.spawn_walls(walls, clear_existing))
        return ok

    async def spawn_floors(self, floors: Sequence[Floor]) -> bool:
        ok, _ = await asyncio.gather(super().spawn_floors(floors), self._render.spawn_floors(floors))
        return ok

    async def remove_world(self) -> bool:
        ok, _ = await asyncio.gather(super().remove_world(), self._render.remove_world())
        return ok

    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().obstacle_spawn(obstacles), self._render.obstacle_spawn(obstacles))
        return ok

    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        for obstacle in obstacles:
            name, pose = self._render._placement(obstacle)
            self._render_poses[name] = self._placed(pose)
        return await super().obstacle_move(obstacles)

    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().obstacle_delete(obstacles), self._render.obstacle_delete(obstacles))
        return ok

    async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_spawn(pedestrians), self._render.pedestrian_spawn(pedestrians))
        return ok

    async def pedestrian_move(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_move(pedestrians), self._render.pedestrian_move(pedestrians))
        return ok

    async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_delete(pedestrians), self._render.pedestrian_delete(pedestrians))
        return ok

    async def pedestrian_update(self, pedestrians: Pedestrians) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_update(pedestrians), self._render.pedestrian_update(pedestrians))
        return ok

    async def spawn_box(self, name: str, size: tuple[float, float, float], pose: Pose, material: MaterialIdentifier | None = None, *, velocity: tuple[float, float, float] | None = None, comb: bool = False) -> bool:
        ok, _ = await asyncio.gather(
            super().spawn_box(name, size, pose, material, velocity=velocity, comb=comb),
            self._render.spawn_box(name, size, pose, material, comb=comb),
        )
        return ok

    async def move_box(self, name: str, pose: Pose) -> bool:
        self._render_poses[name] = self._placed(pose)
        return await super().move_box(name, pose)

    async def move_boxes(self, poses: Mapping[str, Pose]) -> bool:
        self._render_poses.update({name: self._placed(pose) for name, pose in poses.items()})
        return await super().move_boxes(poses)

    async def delete_box(self, name: str) -> bool:
        self._render_poses.pop(name, None)
        ok, _ = await asyncio.gather(super().delete_box(name), self._render.delete_box(name))
        return ok

    async def shutdown(self) -> None:
        await register_channels(self.node, [], env=str(self._namespace), caller=self._render_caller())
        await super().shutdown()


async def create(sim: str, **kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    """The simulator `sim` with its cameras drawn by a render-only Isaac Sim."""
    physics: type[BaseSim]
    if sim == 'flatsim':
        from arena_runtime.sim.flatsim_simulator import FlatsimSimulator

        physics = FlatsimSimulator
    elif sim == 'gazebo':
        from arena_runtime.sim.gazebo_simulator import GazeboSimulator

        physics = GazeboSimulator
    else:
        raise SimUnavailable(f'render:=isaac draws the cameras of sim:=flatsim or sim:=gazebo, not of sim:={sim}')
    simulator = typing.cast(type[Rendered], type(f'Rendered{physics.__name__}', (Rendered, physics), {}))
    return await simulator.create(**kwargs)
