"""A physics simulator whose world another simulator shows: spawns are mirrored visual only, poses stream once per camera frame."""

from __future__ import annotations

import asyncio
import json
import math
import time
import traceback
import typing
from collections.abc import Awaitable, Callable, Mapping, Sequence

import arena_robots.Robot
import attrs
import rclpy.clock
import rclpy.publisher
import rclpy.qos
import rclpy.subscription
import rclpy.time
import rclpy.timer
import tf2_ros
from arena_bringup.constants import SimSimulator
from arena_people_msgs.msg import PedestrianFrame
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.Time import Time
from arena_runtime_msgs.msg import LockstepChannel
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Transform, TransformStamped
from rosgraph_msgs.msg import Clock
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import Header, String
from tf2_msgs.msg import TFMessage

from arena_runtime.lockstep import register_channels
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import Ceiling, DynamicObstacle, Floor, Obstacle, Orientation, Pose, Position, Robot, Wall
from arena_runtime.sim import BaseSim, SimKwargs, SimUnavailable
from arena_runtime.sim._renderer import WINDOW_PERIOD_S, Renderer
from arena_runtime.sim._robot import render_robot

if typing.TYPE_CHECKING:
    from arena_simulation_setup.shared import Light
    from arena_simulation_setup.tree.assets.Material import MaterialIdentifier
    from arena_simulation_setup.utils.articulation import Values

    from arena_runtime.sim._articulation import ArticulatedObject, JointCommand
    from arena_runtime.sim.flatsim_simulator import FlatsimSimulator as _Physics
else:
    _Physics = object

WORLD = 'world'
_TF_WAIT_S = 0.25
_REST_S = 0.05
_PICTURE_TIMEOUT_S = 600.0
_PICTURE_WARN_S = 30.0
_PICTURE_STEP_S = 5.0
_CAPTURE = '/arena/viewport/capture'
_LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
_RELIABLE = rclpy.qos.QoSProfile(depth=100, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE)
_CLOCK = rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)
_RESEND = 3
_SCAN = 'sensor_msgs/msg/LaserScan'


class MovingBox(typing.NamedTuple):
    pose: Pose
    velocity: tuple[float, float, float]
    since: float

    def at(self, t: float) -> Pose:
        x, y, z = (p + v * (t - self.since) for p, v in zip(self.pose.position, self.velocity, strict=True))
        return Pose(position=Position(x, y, z), orientation=self.pose.orientation)


class RenderedRobot(typing.NamedTuple):
    entity: str
    namespace: str
    base_frame: str
    links: tuple[tuple[str, str, str], ...]


def entry(stamp: rclpy.time.Time, parent: str, child: str, transform: Transform) -> TransformStamped:
    """One pose of a packet: `child` is a spawned entity for parent `world`, else a link of the robot `parent`."""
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


def resend(poses: Mapping[str, tuple[Pose, int]]) -> dict[str, tuple[Pose, int]]:
    """The poses still due in the next packet, each sent until its count runs out."""
    return {name: (pose, count - 1) for name, (pose, count) in poses.items() if count > 1}


def next_frame(t: float, due: float, period: float) -> float | None:
    """Sim time of the frame after one sent at `t`, None while `t` lies within the period before `due`."""
    if due - period <= t + 1e-6 < due:
        return None
    return (math.floor(t / period + 1e-6) + 1) * period


def rests(clock: TimeMsg | None, seen: TimeMsg | None, queued: TimeMsg | None) -> bool:
    """Whether the clock stood still since it was `seen`, at a time no packet has been queued for."""
    return clock is not None and clock == seen and clock != queued


def frame_period(cameras: Sequence[Mapping[str, typing.Any]], cap: float) -> float:
    """Render period of an env with `cameras`: its shortest camera period above 0, `cap` at most, 33.3 ms without a camera."""
    return min((*(period for camera in cameras if (period := float(camera['period'])) > 0.0), cap if cameras else WINDOW_PERIOD_S))


def late_scans(cameras: Sequence[Mapping[str, typing.Any]], period: float, step: float) -> list[Mapping[str, typing.Any]]:
    """The lidars of `cameras` whose scans come later than due with a frame every `period` on a clock of `step`."""
    if period <= step + 1e-6:
        return []
    ratios = ((camera, float(camera['period']) / period) for camera in cameras if camera.get('type') == _SCAN and float(camera['period']) > 0.0)
    return [camera for camera, ratio in ratios if not math.isclose(ratio, round(ratio), abs_tol=1e-3)]


def scan_period(cameras: Sequence[Mapping[str, typing.Any]], period: float, step: float) -> float:
    """The longest render period up to `period` that has every scan of `cameras` on time, at the least the clock's `step`."""
    scan = min((float(camera['period']) for camera in late_scans(cameras, period, step)), default=0.0)
    parts = (scan / count for count in range(math.ceil(scan / period), math.ceil(scan / step)))
    return period if not scan else next((part for part in parts if not late_scans(cameras, part, step)), step)


def owned_cameras(manifest: Sequence[Mapping[str, typing.Any]], namespaces: Sequence[str]) -> list[Mapping[str, typing.Any]]:
    """The cameras of the renderer's manifest that publish under one of `namespaces`."""
    return [camera for camera in manifest if any(str(camera['topic']).startswith(namespace.rstrip('/') + '/') for namespace in namespaces)]


def camera_channel(camera: Mapping[str, typing.Any], render_period: float) -> LockstepChannel:
    """Hard lockstep channel of a rendered camera, covering its pipeline depth of frames."""
    return LockstepChannel(name=f'render{camera["topic"]}', topic=str(camera['topic']), type=str(camera.get('type', 'sensor_msgs/msg/Image')), period_s=max(float(camera['period']), render_period) * int(camera['depth']), hard=True)


class _Stamped(typing.Protocol):
    header: Header


async def first_pictures(node: ArenaMixinNode, channels: Sequence[LockstepChannel], step: Callable[[float], Awaitable[bool]], limit: float) -> set[str]:
    """`step` the held sim on by the longest period of `channels` until each sent a picture from after the call, the topics still silent after `limit` seconds."""
    arrived = asyncio.Event()
    begin = node.sim_time
    end = begin + Time.from_float(max(channel.period_s for channel in channels))
    missing = {channel.topic for channel in channels}

    def heard(topic: str, msg: _Stamped) -> None:
        if Time.from_msg(msg.header.stamp) > begin:
            missing.discard(topic)
            arrived.set()

    def listen(channel: LockstepChannel) -> rclpy.subscription.Subscription:
        def _cb(msg: _Stamped) -> None:
            node.event_loop.call_soon_threadsafe(heard, channel.topic, msg)

        return node.create_subscription(get_message(channel.type), channel.topic, _cb, 10)

    async def warn() -> None:
        waited = 0.0
        while True:
            await asyncio.sleep(_PICTURE_WARN_S)
            waited += _PICTURE_WARN_S
            node.get_logger().warning(f'waiting for the first picture of {", ".join(sorted(missing))} ({waited:g} s)')

    subscriptions = [listen(channel) for channel in channels]
    warning = asyncio.ensure_future(warn())
    try:
        async with asyncio.timeout(limit):
            while not all(subscription.get_publisher_count() for subscription in subscriptions):
                await asyncio.sleep(_REST_S)
            while missing and node.sim_time < end:
                if not await step(_PICTURE_STEP_S):
                    await asyncio.sleep(_REST_S)
            while missing:
                arrived.clear()
                await arrived.wait()
    except TimeoutError:
        node.get_logger().warning(f'no picture of {", ".join(sorted(missing))} within {limit:g} s, the episode starts without it')
    finally:
        warning.cancel()
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
    return missing


class Rendered(_Physics):
    """Physics simulator mixin whose visual side a renderer takes over from mirrored visual-only spawns."""

    RENDERER: typing.ClassVar[type[Renderer]]

    _render: Renderer
    _rendered_robots: dict[str, RenderedRobot]
    _render_poses: dict[str, tuple[Pose, int]]
    _render_moving: dict[str, MovingBox]
    _render_joints: dict[str, Values]
    _render_pending: list[tuple[rclpy.time.Time, float]]
    _render_period: float
    _render_next: float
    _render_clock: TimeMsg | None
    _render_seen: TimeMsg | None
    _render_queued: TimeMsg | None
    _render_channels: list[LockstepChannel]
    _render_note: str
    _render_register: asyncio.Lock
    _render_tasks: set[asyncio.Task[None]]
    _render_manifest: list[Mapping[str, typing.Any]]
    _render_undrawn: bool
    _render_silent: frozenset[str]
    _render_pub: rclpy.publisher.Publisher
    _render_timer: rclpy.timer.Timer | None

    def __init__(self, **kwargs: typing.Unpack[SimKwargs]) -> None:
        super().__init__(**kwargs)
        self._render = self.RENDERER(**kwargs)
        self._render._missing_materials = self._missing_materials
        self._rendered_robots = {}
        self._render_poses = {}
        self._render_moving = {}
        self._render_joints = {}
        self._render_pending = []
        self._render_period = declare(self.node, NodeParams.RENDER_DT).value or WINDOW_PERIOD_S
        self._render_next = 0.0
        self._render_clock = self._render_seen = self._render_queued = None
        self._render_channels = []
        self._render_note = ''
        self._render_register = asyncio.Lock()
        self._render_tasks = set()
        self._render_manifest = []
        self._render_undrawn = False
        self._render_silent = frozenset()
        self._render_pub = self.node.create_publisher(TFMessage, f'/{self._render.SIM_NAME}/render/poses', _RELIABLE)
        self._render_timer = None

    @classmethod
    async def create(cls, **kwargs: typing.Unpack[SimKwargs]) -> typing.Self:
        simulator = await super().create(**kwargs)
        assert isinstance(simulator, cls)
        await simulator._start_render()
        return simulator

    async def _start_render(self) -> None:
        await self._render.setup()
        self.node.create_subscription(String, self._render.cameras_topic, self._on_cameras, _LATCHED)
        self.node.create_subscription(Clock, '/clock', self._on_clock, _CLOCK)
        self._render_timer = self.node.create_timer(0.002, self._flush, clock=rclpy.clock.Clock(clock_type=rclpy.clock.ClockType.STEADY_TIME), autostart=False)
        self.node.create_timer(_REST_S, self._on_rest, clock=rclpy.clock.Clock(clock_type=rclpy.clock.ClockType.STEADY_TIME))

    def _namespaces(self) -> list[str]:
        return [robot.namespace for robot in self._rendered_robots.values()]

    def _on_cameras(self, msg: String) -> None:
        self._render_manifest = json.loads(msg.data)
        self._claim_cameras()

    def _claim_cameras(self) -> None:
        cameras = owned_cameras(self._render_manifest, self._namespaces())
        self._render_period = self._fit_scans(cameras)
        channels = [camera_channel(camera, self._render_period) for camera in cameras]
        if channels == self._render_channels:
            return
        self._render_channels = channels
        coro = self._register_render(channels)
        try:
            self._keep_render_task(asyncio.get_running_loop().create_task(coro))
        except RuntimeError:
            loop = self.node.event_loop
            loop.call_soon_threadsafe(lambda: self._keep_render_task(loop.create_task(coro)))

    def _fit_scans(self, cameras: Sequence[Mapping[str, typing.Any]]) -> float:
        """The render period for the claimed `cameras`, a changed or badly set one is named in the log."""
        wanted, step = declare(self.node, NodeParams.RENDER_DT).value, declare(self.node, NodeParams.SIM_DT_ROS).value
        shown = wanted or frame_period(cameras, self._render.render_cap())
        period = wanted or scan_period(cameras, shown, step)
        names = ', '.join(f"{camera['topic']} ({1.0 / float(camera['period']):g} Hz)" for camera in late_scans(cameras, shown, step))
        note = f'{self._render.SIM_NAME} draws a frame every {period * 1e3:.3g} ms, ' + ('sim.dt.render:= asks for it, scans come late: ' if wanted else f'{shown * 1e3:.3g} ms would be late for the scans of ') + names if names else ''
        if note and note != self._render_note:
            (self._logger.warning if wanted else self._logger.info)(note)
        self._render_note = note
        return period

    def _keep_render_task(self, task: asyncio.Task[None]) -> None:
        self._render_tasks.add(task)
        task.add_done_callback(self._render_tasks.discard)

    async def _register_render(self, channels: Sequence[LockstepChannel]) -> None:
        async with self._render_register:
            await register_channels(self.node, channels, env=str(self._namespace), caller=self._render_caller())

    def _render_caller(self) -> str:
        return f'{self.node.get_fully_qualified_name()}/render'

    def _on_rest(self) -> None:
        """Queue the poses a held sim stands at while a client captures the viewport, its capture waits for a frame of exactly that time."""
        clock = self._render_clock
        if clock is not None and rests(clock, self._render_seen, self._render_queued) and self.node.count_clients(_CAPTURE):
            self._queue(clock)
        self._render_seen = clock

    def _queue(self, clock: TimeMsg) -> None:
        self._render_queued = clock
        self._render_pending.append((rclpy.time.Time.from_msg(clock), time.monotonic()))
        self._flush()

    def _on_clock(self, msg: Clock) -> None:
        self._render_clock = msg.clock
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        due = next_frame(t, self._render_next, self._render_period)
        if due is None:
            return
        self._render_next = due
        self._queue(msg.clock)

    def _lookup(self, target: str, source: str, stamp: rclpy.time.Time, expired: bool) -> Transform | None:
        if self._mechanism_tf_buffer is None:
            return None
        try:
            return self._mechanism_tf_buffer.lookup_transform(target, source, stamp).transform
        except tf2_ros.ExtrapolationException:
            if not expired:
                raise
        except tf2_ros.TransformException:
            return None
        try:
            return self._mechanism_tf_buffer.lookup_transform(target, source, rclpy.time.Time()).transform
        except tf2_ros.TransformException:
            return None

    def _packet(self, stamp: rclpy.time.Time, expired: bool) -> list[TransformStamped]:
        transforms: list[TransformStamped] = []
        for robot in self._rendered_robots.values():
            base = self._lookup('map', robot.base_frame, stamp, expired)
            if base is None:
                continue
            placed = self._placed(Pose(position=Position(x=base.translation.x, y=base.translation.y, z=base.translation.z), orientation=Orientation(w=base.rotation.w, x=base.rotation.x, y=base.rotation.y, z=base.rotation.z)))
            transforms.append(entry(stamp, WORLD, robot.entity, pose_transform(placed)))
            for parent, child, link in robot.links:
                local = self._lookup(parent, child, stamp, expired)
                if local is not None:
                    transforms.append(entry(stamp, robot.entity, link, local))
        for carry in self._carried.values():
            hand = self._lookup('map', carry.hand, stamp, expired) if carry.welded else None
            if hand is not None:
                self._mirror([attrs.evolve(carry.obstacle, pose=Pose(Position(hand.translation.x, hand.translation.y, hand.translation.z), Orientation(hand.rotation.w, hand.rotation.x, hand.rotation.y, hand.rotation.z)) * carry.offset)])
        self._mirror([attrs.evolve(self._carry_objects[name], pose=pose) for name, (pose, _) in self._measured_poses().items()])
        self._render_poses.update({name: (self._placed(box.at(stamp.nanoseconds * 1e-9)), 1) for name, box in self._render_moving.items()})
        for name, (pose, _) in self._render_poses.items():
            transforms.append(entry(stamp, WORLD, name, pose_transform(pose)))
        self._render_poses = resend(self._render_poses)
        return transforms

    def _flush(self) -> None:
        while self._render_pending:
            stamp, queued = self._render_pending[0]
            try:
                transforms = self._packet(stamp, time.monotonic() - queued > _TF_WAIT_S)
            except tf2_ros.ExtrapolationException:
                if self._render_timer is not None and self._render_timer.is_canceled():
                    self._render_timer.reset()
                return
            self._render_pending.pop(0)
            if transforms:
                self._render_pub.publish(TFMessage(transforms=transforms))
        if self._render_timer is not None:
            self._render_timer.cancel()

    async def await_picture(self, step: Callable[[float], Awaitable[bool]]) -> None:
        """`step` the held sim until the drawn cameras and lidars show what was spawned since the last picture, at most _PICTURE_TIMEOUT_S."""
        channels = [channel for channel in self._render_channels if channel.topic not in self._render_silent]
        if not self._render_undrawn or not channels:
            return
        self._render_undrawn = False
        self._render_silent |= await first_pictures(self.node, channels, step, _PICTURE_TIMEOUT_S)

    async def _render_spawn(self, robot: Robot) -> None:
        try:
            robot_config = await arena_robots.Robot.RobotIdentifier(robot.model.name).resolve()
            served = render_robot(robot, robot_config, optim=declare(self.node, NodeParams.OPTIM).value, noiseless=self.ideal.noiseless, sensor_prefix='')
            if not all(await self._render.robot_spawn([robot])):
                self._logger.error(f'render: {self._render.SIM_NAME} refused robot {robot.name!r}')
                return
            base_frame, frames = self._render.robot_frames(served.description, robot.body_of(robot_config).base_frame)
            links = tuple((robot.frame.tf(parent), robot.frame.tf(child), self._render.link_entity(child)) for parent, child in frames)
            self._render_undrawn = True
            self._render_silent = frozenset()
            self._rendered_robots[robot.sim_path] = RenderedRobot(self._render.robot_entity(robot), str(self.node.service_namespace(robot.name)), robot.frame.tf(base_frame), links)
            self._claim_cameras()
        except Exception as e:
            self._logger.error(f'render: {e!r}\n{traceback.format_exc()}')

    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        results = await super().robot_spawn(robots)
        await asyncio.gather(*(self._render_spawn(robot) for robot, ok in zip(robots, results, strict=True) if ok))
        return results

    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        drawn = [robot for robot in robots if self._rendered_robots.pop(robot.sim_path, None) is not None]
        if drawn:
            await self._render.robot_delete(drawn)
            self._claim_cameras()
        return await super().robot_delete(robots)

    def _mirror(self, obstacles: Sequence[Obstacle]) -> None:
        """Show obstacles at their poses from the next packet on."""
        for obstacle in obstacles:
            name, pose = self._render._placement(obstacle)
            self._render_poses[name] = (self._placed(pose), _RESEND)

    def _unmirror(self, obstacles: Sequence[Obstacle]) -> None:
        for obstacle in obstacles:
            self._render_poses.pop(self._render._placement(obstacle)[0], None)

    async def _articulated_spawn(self, objects: Sequence[ArticulatedObject]) -> Sequence[bool]:
        for runtime in objects:
            self._render_joints.pop(runtime.name, None)
        ok, _ = await asyncio.gather(super()._articulated_spawn(objects), self._render.obstacle_spawn([part for runtime in objects for part in runtime.link_obstacles()]))
        return ok

    async def _articulated_drive(self, commands: Sequence[JointCommand]) -> Sequence[Values | None]:
        readings = await super()._articulated_drive(commands)
        for command, reading in zip(commands, readings, strict=True):
            runtime = command.runtime
            if reading is None or (reading == self._render_joints.get(runtime.name) and not command.place):
                continue
            self._render_joints[runtime.name] = reading
            self._mirror([runtime.link_obstacle(link, pose) for link, pose in runtime.link_poses({**runtime.current, **reading}).items()])
        return readings

    async def delete_objects(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        parts = [part for obstacle in obstacles if (runtime := self._articulated.get(obstacle.name)) is not None and runtime.physical for part in runtime.link_obstacles()]
        self._unmirror([*obstacles, *parts])
        ok, _ = await asyncio.gather(super().delete_objects(obstacles), self._render.obstacle_delete(parts))
        return ok

    async def spawn_walls(self, walls: Sequence[Wall], clear_existing: bool = True) -> bool:
        self._render_undrawn |= bool(walls)
        ok, _ = await asyncio.gather(super().spawn_walls(walls, clear_existing), self._render.spawn_walls(walls, clear_existing))
        return ok

    async def spawn_floors(self, floors: Sequence[Floor]) -> bool:
        self._render_undrawn |= bool(floors)
        ok, _ = await asyncio.gather(super().spawn_floors(floors), self._render.spawn_floors(floors))
        return ok

    async def spawn_ceilings(self, ceilings: Sequence[Ceiling]) -> bool:
        self._render_undrawn |= bool(ceilings)
        return await self._render.spawn_ceilings(ceilings)

    async def _spawn_lights(self, lights: Sequence[Light]) -> bool:
        return await self._render._spawn_lights(lights)

    async def _remove_lights(self, lights: Sequence[Light]) -> bool:
        return await self._render._remove_lights(lights)

    async def _apply_light(self, light: Light, level: float, alive: Sequence[bool]) -> None:
        await self._render._apply_light(light, level, alive)

    async def _move_light(self, light: Light, position: Position, yaw: float) -> None:
        await self._render._move_light(light, position, yaw)

    async def viewport_set_view(self, eye: tuple[float, float, float], target: tuple[float, float, float], fov: float = 0.0) -> bool:
        return await self._render.viewport_set_view(eye, target, fov)

    async def viewport_set_reference_frame(self, entity: str = '', pose: Pose | None = None, mode: str = 'full') -> bool:
        return await self._render.viewport_set_reference_frame(entity, pose, mode)

    def viewport_stream_view(self, pose: Pose, world_orientation: bool = False, fov: float = 0.0) -> bool:
        return self._render.viewport_stream_view(pose, world_orientation, fov)

    async def viewport_set_projection(self, projection: str) -> bool:
        return await self._render.viewport_set_projection(projection)

    def viewport_camera_pose(self) -> Pose | None:
        return self._render.viewport_camera_pose()

    async def remove_world(self) -> bool:
        ok, _ = await asyncio.gather(super().remove_world(), self._render.remove_world())
        return ok

    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        self._render_undrawn |= bool(obstacles)
        ok, _ = await asyncio.gather(super().obstacle_spawn(obstacles), self._render.obstacle_spawn(obstacles))
        return ok

    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        self._mirror(obstacles)
        return await super().obstacle_move(obstacles)

    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        self._unmirror(obstacles)
        ok, _ = await asyncio.gather(super().obstacle_delete(obstacles), self._render.obstacle_delete(obstacles))
        return ok

    async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        self._render_undrawn |= bool(pedestrians)
        ok, _ = await asyncio.gather(super().pedestrian_spawn(pedestrians), self._render.pedestrian_spawn(pedestrians))
        return ok

    async def pedestrian_move(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_move(pedestrians), self._render.pedestrian_move(pedestrians))
        return ok

    async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_delete(pedestrians), self._render.pedestrian_delete(pedestrians))
        return ok

    async def pedestrian_update(self, frame: PedestrianFrame) -> Sequence[bool]:
        ok, _ = await asyncio.gather(super().pedestrian_update(frame), self._render.pedestrian_update(frame))
        return ok

    async def spawn_box(self, name: str, size: tuple[float, float, float], pose: Pose, material: MaterialIdentifier | None = None, *, velocity: tuple[float, float, float] | None = None, comb: bool = False, in_wall: bool = False) -> bool:
        ok, _ = await asyncio.gather(
            super().spawn_box(name, size, pose, material, velocity=velocity, comb=comb, in_wall=in_wall),
            self._render.spawn_box(name, size, pose, material, comb=comb, in_wall=in_wall),
        )
        if velocity is not None:
            self._render_moving[name] = MovingBox(pose, velocity, self._sim_now())
        return ok

    def _sim_now(self) -> float:
        return self.node.sim_time.to_seconds()

    def _move_mirrored_box(self, name: str, pose: Pose) -> None:
        if (box := self._render_moving.get(name)) is not None:
            self._render_moving[name] = MovingBox(pose, box.velocity, self._sim_now())
        else:
            self._render_poses[name] = (self._placed(pose), _RESEND)

    async def set_box_velocities(self, velocities: Mapping[str, tuple[float, float, float]]) -> bool:
        now = self._sim_now()
        self._render_moving.update({name: MovingBox(box.at(now), velocity, now) for name, velocity in velocities.items() if (box := self._render_moving.get(name)) is not None})
        return await super().set_box_velocities(velocities)

    async def move_box(self, name: str, pose: Pose) -> bool:
        self._move_mirrored_box(name, pose)
        return await super().move_box(name, pose)

    async def move_boxes(self, poses: Mapping[str, Pose]) -> bool:
        for name, pose in poses.items():
            self._move_mirrored_box(name, pose)
        return await super().move_boxes(poses)

    async def delete_box(self, name: str) -> bool:
        self._render_poses.pop(name, None)
        self._render_moving.pop(name, None)
        ok, _ = await asyncio.gather(super().delete_box(name), self._render.delete_box(name))
        return ok

    async def shutdown(self) -> None:
        await self._register_render([])
        await asyncio.gather(super().shutdown(), self._render.shutdown())


def _adapter(sim: SimSimulator) -> type[BaseSim]:
    match sim:
        case SimSimulator.FLATSIM:
            from arena_runtime.sim.flatsim_simulator import FlatsimSimulator

            return FlatsimSimulator
        case SimSimulator.GAZEBO:
            from arena_runtime.sim.gazebo_simulator import GazeboSimulator

            return GazeboSimulator
        case SimSimulator.ISAAC:
            from arena_runtime.sim.isaac_simulator import IsaacSimulator

            return IsaacSimulator
        case SimSimulator.MUJOCO:
            from arena_runtime.sim.mujoco_simulator import MujocoSimulator

            return MujocoSimulator
    raise SimUnavailable(f'sim.physics:={sim.value} has no physics')


def _renderer(sim: SimSimulator) -> type[Renderer]:
    match sim:
        case SimSimulator.GAZEBO:
            from arena_runtime.sim.gazebo_simulator import GazeboRenderer

            return GazeboRenderer
        case SimSimulator.ISAAC:
            from arena_runtime.sim.isaac_simulator import IsaacRenderer

            return IsaacRenderer
        case SimSimulator.MUJOCO:
            from arena_runtime.sim.mujoco_simulator import MujocoRenderer

            return MujocoRenderer
    raise SimUnavailable(f'sim:={sim.value} cannot show the physics of another simulator')


async def create(sim: SimSimulator, physics: SimSimulator, **kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    """The simulator `physics` with everything visual shown by the simulator `sim`."""
    renderer, adapter = _renderer(sim), _adapter(physics)
    simulator = typing.cast(type[Rendered], type(f'Rendered{adapter.__name__}', (Rendered, adapter), {'RENDERER': renderer, 'RENDERED_SENSORS': renderer.SENSORS}))
    return await simulator.create(**kwargs)
