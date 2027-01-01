import array
import asyncio
import copy
import itertools
import os
import re
import traceback
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arena_mujoco_msgs.msg
import arena_robots.catalog
import arena_robots.Robot
import arena_robots.Sensor
import arena_simulation_setup.tree.assets.Material
import geometry_msgs.msg
import launch
import launch.event_handlers
import launch_ros
import numpy as np
import rclpy.task
import std_srvs.srv
from arena_bringup.constants import SimSimulator
from arena_mujoco_msgs.msg import (
    ArticulatedLink,
    Ceiling,
    Floor,
    JointCommand,
    JointDynamics,
    Light,
    LightState,
    Material,
    Prim,
    PrimVisual,
    Scale,
    Wall,
)
from arena_mujoco_msgs.srv import (
    AttachPrim,
    DeleteLights,
    DeletePrims,
    DetachPrim,
    DriveArticulated,
    EditPrims,
    SetLights,
    SetLoopRates,
    SetMapOffset,
    SpawnArticulated,
    SpawnCeilings,
    SpawnFloors,
    SpawnLights,
    SpawnPrims,
    SpawnUrdf,
    SpawnWalls,
    Step,
)
from arena_people_msgs.msg import Pedestrian, PedestrianFrame, SpawnPedestrian
from arena_people_msgs.srv import (
    DeletePedestrians,
    MovePedestrians,
    SpawnPedestrians,
)
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.Async import ClientWrapper
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.shared import Namespace
from arena_rclpy_mixins.Time import Time
from arena_robots.caps import BodySpec
from arena_robots.helpers import Helper
from arena_simulation_setup.shared import Light as LightDefinition
from arena_simulation_setup.shared import Obstacle as ObstacleDefinition
from arena_simulation_setup.shared import cct_to_rgb
from arena_simulation_setup.tree.assets.Material import MaterialIdentifier
from arena_simulation_setup.tree.Wall import WallSegment
from arena_simulation_setup.utils.articulation import Values
from arena_simulation_setup.utils.models import ModelType
from arena_simulation_setup.utils.models.meshes import MESH_MODEL_TYPES, collision_meshes, visual_meshes
from launch_ros.parameters_type import SomeParameterFile, SomeParametersDict
from std_msgs.msg import Header

from arena_assets import hulls
from arena_runtime._node import NodeInterface
from arena_runtime.flags import ObstaclesOptim, obstacles_optim_level
from arena_runtime.humans.wire import pedestrian_frame
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import Ceiling as CeilingDefinition
from arena_runtime.shared import (
    DynamicObstacle,
    Model,
    Obstacle,
    Pose,
    Position,
    Robot,
)
from arena_runtime.shared import Floor as FloorDefinition
from arena_runtime.shared import Wall as WallDefinition
from arena_runtime.sim import BaseSim, SimKwargs, SimLifecycle, step_link
from arena_runtime.sim._articulation import ArticulatedObject, command_fields, link_message
from arena_runtime.sim._articulation import JointCommand as ArticulatedCommand
from arena_runtime.sim._carry import Carry
from arena_runtime.sim._control import (
    effective_control_yaml,
    robot_controllers,
    state_publisher_node,
    true_pose_odom_node,
    twist_stamper,
)
from arena_runtime.sim._interface import MID_EPISODE, offset_pose, resolve_obstacle_box
from arena_runtime.sim._renderer import Renderer
from arena_runtime.sim._robot import render_robot, rendered_sensors
from arena_runtime.sim._urdf import transform_urdf_for_bridge
from arena_runtime.sim._walls import realize_renderable, sloped_box
from arena_runtime.sim.loop_rates import LoopConstraints, LoopRates

"""
MujocoHost is constructed once by arena_runtime_node and owns process-singleton resources for MuJoCo: the lifecycle (pause/unpause/cleanup/step) and its service clients.
MujocoSimulator is per-env on arena_env_node and adapts env-namespace state (per-robot publishers, env-prefixed entity names) over those shared resources.
"""

_SPAWN_ASSETS_TIMEOUT_S = 300.0
_URDF_MESH = re.compile(r'<mesh[^>]*\bfilename="([^"]+)"')
_RESEND_AFTER_S = 10.0
_PRIM_BATCH_WINDOW_S = 0.02
_WELD_REACH_M = 1.0


class RosStepLink:
    """mujoco/Step over the RMW. The runtime learns the new time from /clock."""

    feeds_clock = False

    def __init__(self, node: ArenaMixinNode, service: str) -> None:
        self._client = node.create_client_wrapper(Step, service)

    async def ensure(self) -> None:
        await self._client.ensure()

    async def step(self, n: int) -> float:
        res = await self._client.call_forever(Step.Request(n=n))
        if not res.success:
            raise RuntimeError(f"Step({n}) failed")
        return res.sim_time


class _PrimBatch:
    """Sends the prims of spawn_box calls that arrive within a short window as one SpawnPrims request."""

    def __init__(self, client: ClientWrapper, env_id: int) -> None:
        self._client = client
        self._env_id = env_id
        self._pending: list[tuple[Prim, asyncio.Future[bool]]] = []
        self._flush: asyncio.Task[None] | None = None

    async def submit(self, prim: Prim) -> bool:
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending.append((prim, future))
        if self._flush is None:
            self._flush = asyncio.create_task(self._send())
        return await future

    async def _send(self) -> None:
        await asyncio.sleep(_PRIM_BATCH_WINDOW_S)
        batch, self._pending, self._flush = self._pending, [], None
        try:
            res = await self._client.call_timeout(SpawnPrims.Request(env_id=self._env_id, prims=[prim for prim, _ in batch]))
        except Exception as e:
            for _, future in batch:
                if not future.done():
                    future.set_exception(e)
            return
        ret = list(res.ret) if res is not None else []
        for i, (_, future) in enumerate(batch):
            if not future.done():
                future.set_result(i < len(ret) and bool(ret[i]))


class MujocoHost(SimLifecycle):
    CONSTRAINTS = LoopConstraints(defaults=LoopRates(physics=0.002, render=0.02, ros=0.02), chain=('physics', 'ros', 'render'))

    def __init__(self, node: ArenaMixinNode) -> None:
        self._node = node
        self._logger = node.get_logger().get_child(type(self).__name__)
        self._pause_client: ClientWrapper = node.create_client_wrapper(
            std_srvs.srv.Trigger,
            "/mujoco/PauseSimulation",
        )
        self._unpause_client: ClientWrapper = node.create_client_wrapper(
            std_srvs.srv.Trigger,
            "/mujoco/UnpauseSimulation",
        )
        self._delete_prims_client: ClientWrapper = node.create_client_wrapper(
            DeletePrims,
            "/mujoco/DeletePrims",
        )
        self._step_link = step_link.create(node, lambda: RosStepLink(node, "/mujoco/Step"))
        self._loop_rates_client: ClientWrapper = node.create_client_wrapper(
            SetLoopRates,
            "/mujoco/SetLoopRates",
        )
        self.rates = self.CONSTRAINTS.defaults

    async def ensure_ready(self) -> None:
        await asyncio.gather(
            self._pause_client.ensure(),
            self._unpause_client.ensure(),
            self._delete_prims_client.ensure(),
            self._step_link.ensure(),
            self._loop_rates_client.ensure(),
        )

    def loop_constraints(self) -> LoopConstraints:
        return self.CONSTRAINTS

    async def apply_loop_rates(self, rates: LoopRates) -> None:
        res = await self._loop_rates_client.call_forever(SetLoopRates.Request(physics=rates.physics, render=rates.render, ros=rates.ros))
        if not res.success:
            raise RuntimeError(f"mujoco/SetLoopRates refused {rates}: {res.message}")
        self.rates = rates

    async def pause(self) -> bool:
        """Pause, resending the request until it is answered."""
        while (res := await self._pause_client.call_timeout(std_srvs.srv.Trigger.Request(), timeout_sec=_RESEND_AFTER_S)) is None:
            pass
        return res.success

    async def unpause(self) -> bool:
        while (res := await self._unpause_client.call_timeout(std_srvs.srv.Trigger.Request(), timeout_sec=_RESEND_AFTER_S)) is None:
            pass
        return res.success

    async def cleanup_namespace(self, prefix: str) -> int:
        env_id = int(prefix.rstrip("/").removeprefix("env_"))
        request = DeletePrims.Request(env_id=env_id, names=[prefix])
        while (res := await self._delete_prims_client.call_timeout(request, timeout_sec=_RESEND_AFTER_S)) is None:
            pass
        if not res.ret:
            return 0
        return 1 if res.ret[0] else 0

    @property
    def step_dt(self) -> float:
        """One ROS exchange, the whole tick a mujoco/Step request never splits."""
        return self.rates.ros

    async def step_seconds(self, seconds: float) -> float:
        n = max(1, round(seconds / self.step_dt)) * round(self.rates.ros / self.rates.physics)
        start = self._node.sim_time
        sim_time = await self._step_link.step(n)
        if self._step_link.feeds_clock:
            self._node.note_sim_time(Time.from_nanoseconds(round(sim_time * 1e9)))
            return (self._node.sim_time - start).to_seconds()
        target = start + Time.from_float((n - 0.5) * self.rates.physics)
        while not await self._node.await_sim_time(target, freeze_timeout=10.0):
            self._logger.warning(f"waiting on mujoco sim clock >= {target.to_seconds():.3f}s (at {self._node.sim_time.to_seconds():.3f}s)")
        return (self._node.sim_time - start).to_seconds()


async def _converted(meshes: Iterable[Path], actors: Iterable[Path], report: Callable[[str], object], stopped: Callable[[], bool]) -> None:
    from arena_mujoco.prepare import prepare

    await asyncio.to_thread(prepare, [path for path in meshes if path.is_file()], [path for path in actors if path.is_file()], report, stopped)


def _urdf_meshes(description: str) -> list[Path]:
    return [Path(name.removeprefix("file://")) for name in dict.fromkeys(_URDF_MESH.findall(description))]


def material_to_msg(material: arena_simulation_setup.tree.assets.Material.Material | None) -> arena_mujoco_msgs.msg.Material:
    if material is None:
        return Material()
    return Material(
        name=material.name,
        path=material.path,
    )


def _vector(velocity: tuple[float, float, float]) -> geometry_msgs.msg.Vector3:
    return geometry_msgs.msg.Vector3(x=float(velocity[0]), y=float(velocity[1]), z=float(velocity[2]))


def _shifted(point: geometry_msgs.msg.Point, shift: tuple[float, float, float]) -> geometry_msgs.msg.Point:
    return geometry_msgs.msg.Point(x=point.x + shift[0], y=point.y + shift[1], z=point.z + shift[2])


def sensor_messages(robot: Robot, view: arena_robots.Robot.RobotView, ns: str) -> list[arena_mujoco_msgs.msg.Sensor]:
    """The sensors the server publishes for `robot` under its namespace."""
    return [
        arena_mujoco_msgs.msg.Sensor(
            name=spec.name,
            type=str(spec.type),
            topic=arena_robots.Sensor.resolve_topic(spec, ns),
            frame=spec.frame,
            sensor=spec.sensor or '',
        )
        for spec in arena_robots.Sensor.simulated(view.effective_sensors(robot.resolved_request, frames=robot.frames))
    ]


class MujocoSimulator(BaseSim, NodeInterface):
    ARTICULATED_PHYSICS = True
    SIM_NAME = 'mujoco'
    STACKS_LEVELS = True
    OBJECT_POSES_TOPIC = '/mujoco/object_poses'

    def __init__(self, **kwargs: typing.Unpack[SimKwargs]) -> None:
        """Initialize MujocoSimulator"""
        super().__init__(**kwargs)

        env_prefix = f"env_{self._env_id}"
        self._NS_PRIM = Namespace(env_prefix)('Obstacles')
        self._NS_ROBOT = Namespace(env_prefix)('Robots')
        self._NS_WALL = Namespace(env_prefix)('Walls')
        self._NS_FLOOR = Namespace(env_prefix)('Floors')
        self._NS_CEILING = Namespace(env_prefix)('Ceilings')

        self.wall_counter = itertools.count()
        self.floor_counter = itertools.count()
        self._expected_pedestrians: tuple[DynamicObstacle, ...] = ()
        self._clients = types.SimpleNamespace(
            AttachPrim=self.node.create_client_wrapper(AttachPrim, "/mujoco/AttachPrim"),
            DeleteLights=self.node.create_client_wrapper(DeleteLights, "/mujoco/DeleteLights"),
            DeletePedestrians=self.node.create_client_wrapper(DeletePedestrians, "/mujoco/DeletePedestrians"),
            DeletePrims=self.node.create_client_wrapper(DeletePrims, "/mujoco/DeletePrims"),
            DetachPrim=self.node.create_client_wrapper(DetachPrim, "/mujoco/DetachPrim"),
            DriveArticulated=self.node.create_client_wrapper(DriveArticulated, "/mujoco/DriveArticulated"),
            EditPrims=self.node.create_client_wrapper(EditPrims, "/mujoco/EditPrims"),
            MovePedestrians=self.node.create_client_wrapper(MovePedestrians, "/mujoco/MovePedestrians"),
            SetLights=self.node.create_client_wrapper(SetLights, "/mujoco/SetLights"),
            SetMapOffset=self.node.create_client_wrapper(SetMapOffset, "/mujoco/SetMapOffset"),
            SpawnArticulated=self.node.create_client_wrapper(SpawnArticulated, "/mujoco/SpawnArticulated", timeout=_SPAWN_ASSETS_TIMEOUT_S),
            SpawnCeilings=self.node.create_client_wrapper(SpawnCeilings, "/mujoco/SpawnCeilings"),
            SpawnFloors=self.node.create_client_wrapper(SpawnFloors, "/mujoco/SpawnFloors"),
            SpawnLights=self.node.create_client_wrapper(SpawnLights, "/mujoco/SpawnLights"),
            SpawnPedestrians=self.node.create_client_wrapper(SpawnPedestrians, "/mujoco/SpawnPedestrians", timeout=_SPAWN_ASSETS_TIMEOUT_S),
            SpawnPrims=self.node.create_client_wrapper(SpawnPrims, "/mujoco/SpawnPrims", timeout=_SPAWN_ASSETS_TIMEOUT_S),
            SpawnUrdf=self.node.create_client_wrapper(SpawnUrdf, "/mujoco/SpawnUrdf"),
            SpawnWalls=self.node.create_client_wrapper(SpawnWalls, "/mujoco/SpawnWalls"),
        )
        self._late_cuts = ThreadPoolExecutor(max_workers=1, thread_name_prefix="late_cuts")
        self._prim_batch = _PrimBatch(self._clients.SpawnPrims, self._env_id)
        self._peds_publisher = self.node.create_publisher(PedestrianFrame, "/mujoco/arena_peds", 10)

        self._robot_prims: dict[str, str] = {}
        self._map_offsets: dict[str, tuple[float, float, float]] = {}
        self._box_centers: dict[str, tuple[float, float, float]] = {}
        self._welds: dict[tuple[str, str], str] = {}

    def robot_controllers(self, robot: Robot) -> list[str]:
        return robot_controllers(arena_robots.Robot.RobotIdentifier(robot.model.name).resolve_sync(), robot.resolved_assembly, policy=robot.policy)

    @staticmethod
    def _limited_joints(robot: Robot, view: arena_robots.Robot.RobotView) -> list[str]:
        """The joints the robot's parts ask command limits for in MuJoCo."""
        return [] if robot.resolved_assembly is None else view.limited_joints(robot.resolved_assembly, SimSimulator.MUJOCO.value)

    def robot_helpers(self, robot: Robot) -> list[Helper]:
        return twist_stamper(robot)

    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        async def impl(robot: Robot) -> bool:
            try:
                robot_config = await arena_robots.Robot.RobotIdentifier(robot.model.name).resolve()
                served = render_robot(robot, robot_config, optim=declare(self.node, NodeParams.OPTIM).value, noiseless=self.ideal.noiseless, sensor_prefix='', limited_joints=self._limited_joints(robot, robot_config))
                await _converted(_urdf_meshes(served.description), (), self._logger.info, self._stopped)
                rendered = rendered_sensors(served.description, self.RENDERED_SENSORS)

                robot_params = robot_config.model_params
                body = robot.body_of(robot_config)

                fq_name = self._NS_ROBOT(robot.name)
                ns = str(self.node.service_namespace(robot.name))

                control_spec = robot_params.control
                is_ros2_control = control_spec is not None and control_spec.is_ros2_control
                controller_odom = control_spec is not None and is_ros2_control and body.odom_topic != "odom" and not self.ideal.odom

                bridge_urdf_path = os.path.join('/tmp', f"arena_bridge_{robot.frame.sanitize()}.urdf")
                transform_urdf_for_bridge(
                    str(served.path),
                    {
                        'velocity': f"{ns}/mujoco/joint_commands_velocity",
                        'position': f"{ns}/mujoco/joint_commands_position",
                        'effort': f"{ns}/mujoco/joint_commands_effort",
                    },
                    f"{ns}/mujoco/joint_states",
                    bridge_urdf_path,
                )

                spawn_res = await self._clients.SpawnUrdf.call_timeout(
                    SpawnUrdf.Request(
                        env_id=self._env_id,
                        name=fq_name,
                        urdf_path=str(served.path),
                        robot_model=robot.model.name,
                        localization=robot_config.mobile is not None,
                        tf_prefix=robot.frame.tf(),
                        base_frame=body.base_frame,
                        odom_frame=robot.odom_frame(robot_config),
                        pose=self._placed(robot.pose).to_msg(),
                        cmd_vel_topic=self.node.service_namespace(robot.name, 'cmd_vel'),
                        joint_states_topic=self.node.service_namespace(robot.name, 'joint_states'),
                        odom_topic='' if controller_odom else self.node.service_namespace(robot.name, 'odom'),
                        tf_topic=self.node.resolve_topic_name('/tf'),
                        sensors=[sensor for sensor in sensor_messages(robot, robot_config, ns) if sensor.sensor not in rendered],
                    )
                )
                if spawn_res is None or not spawn_res.path:
                    self._logger.error(f"SpawnUrdf failed for {fq_name!r}: {'timeout' if spawn_res is None else 'spawn error, check mujoco log'}")
                    return False

                self._track_level(robot.sim_path, robot.pose)
                self._robot_prims[robot.sim_path] = spawn_res.path
                self._map_offsets.pop(robot.sim_path, None)
                if (offset := self._map_offset_request(robot.sim_path)) is not None:
                    offset_res = await self._clients.SetMapOffset.call_timeout(offset)
                    if offset_res is None or not offset_res.ok:
                        self._map_offsets.pop(robot.sim_path, None)
                        self._logger.error(f"SetMapOffset failed for {fq_name!r}: {'timeout' if offset_res is None else 'no odom entry, check mujoco log'}")
                        return False

                rsp_urdf_path = bridge_urdf_path if is_ros2_control else str(served.path)

                await self._launch_robot_stack(robot, robot_params, body, rsp_urdf_path)

                self._register_agent_robot(robot, robot_config)
                return True

            except Exception as e:
                self._logger.error(f"{repr(e)}\n{traceback.format_exc()}")
                return False

        return await asyncio.gather(*map(impl, robots))

    async def _launch_robot_stack(
        self,
        robot: Robot,
        robot_params: arena_robots.Robot.ModelParams,
        body: BodySpec,
        urdf_path: str,
    ) -> None:
        """Launch RSP, and (if ros2_control) controller_manager."""
        ns = str(self.node.service_namespace(robot.name))
        with open(urdf_path) as f:
            description = f.read()

        ld = launch.LaunchDescription()
        ld.add_action(launch_ros.actions.PushRosNamespace(namespace=ns))

        ld.add_action(state_publisher_node(description, robot.frame.tf()))

        control_spec = robot_params.control
        if control_spec is not None and control_spec.is_ros2_control:
            if not control_spec.controllers:
                raise ValueError(f"control.mode=ros2_control but no controllers declared for {robot.name}")

            robot_config = arena_robots.Robot.RobotIdentifier(robot.model.name).resolve_sync()
            control_prefix = robot_config.assembly.prefix if robot_config.assembly is not None else 'robot_'

            rendered_yaml = (
                effective_control_yaml(
                    robot.resolved_assembly,
                    robot_config,
                    robot.sim_path,
                    robot.frame.tf(),
                    sim=SimSimulator.MUJOCO,
                    urdf=robot.caps_of(robot_config).rendered_urdf(),
                    prefix=control_prefix,
                    planar=robot.planar_of(robot_config),
                    base_frame=robot.body_of(robot_config).base_frame,
                    odom_frame=robot.odom_frame(robot_config),
                    drives=robot.drives_of(robot_config),
                    policy=robot.policy,
                    limits=bool(self._limited_joints(robot, robot_config)),
                )
                if control_spec.config is not None
                else None
            )

            cm_params: list[SomeParameterFile | SomeParametersDict] = [{'use_sim_time': True}]
            if rendered_yaml is not None:
                cm_params.append(rendered_yaml)

            cm_node = launch_ros.actions.Node(
                package='controller_manager',
                executable='ros2_control_node',
                name='controller_manager',
                output='screen',
                parameters=cm_params,
            )
            ld.add_action(cm_node)
            if body.odom_topic != "odom" and not self.ideal.odom:
                ld.add_action(true_pose_odom_node(robot, robot_config))
            urdf_pub_node = launch_ros.actions.Node(
                package='arena_runtime',
                executable='urdf_publisher',
                name='urdf_publisher',
                output='screen',
                parameters=[{'robot_description': description}],
            )
            ld.add_action(
                launch.actions.RegisterEventHandler(
                    launch.event_handlers.OnProcessStart(
                        target_action=cm_node,
                        on_start=[urdf_pub_node],
                    )
                )
            )

        await self._track_robot_stack(robot.sim_path, ld)

    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        level = obstacles_optim_level(self.node)

        async def plan(obstacle: Obstacle) -> tuple[list[tuple[str, Path]], dict[Path, hulls.Shape], tuple | None]:
            """(visual name, mesh file) list, shape per collision mesh and bbox to spawn from, all empty without a usable asset."""
            box = await resolve_obstacle_box(obstacle)
            if level is ObstaclesOptim.BBOX and box is not None:
                return [], {}, box
            try:
                view = await obstacle.model.resolve()
                model = await view.model.get(MESH_MODEL_TYPES)
                meshes = visual_meshes(model)
                solids = dict.fromkeys(collision_meshes(model), view.collision)
            except Exception:
                self._logger.debug(traceback.format_exc())
                meshes, solids = [], {}
            return (meshes, solids, None) if meshes else ([], {}, box)

        plans = await asyncio.gather(*map(plan, obstacles))
        pieces = await self._cut({path: shape for _, solids, _ in plans for path, shape in solids.items()})
        await self._convert(path for meshes, _, _ in plans for _, path in meshes)
        masses = await asyncio.gather(*map(self._loose_mass, obstacles))

        req = SpawnPrims.Request(env_id=self._env_id)
        indices: list[int] = []
        skipped: list[str] = []
        centers: dict[int, tuple[float, float, float]] = {}
        for i, (obstacle, (meshes, solids, box)) in enumerate(zip(obstacles, plans, strict=True)):
            scale = (1.0, 1.0, 1.0) if obstacle.scale is None else (obstacle.scale.x, obstacle.scale.y, obstacle.scale.z)
            pose = self._placed(obstacle.pose)
            if not meshes:
                if box is None:
                    skipped.append(obstacle.name)
                    continue
                size, center = box
                centers[i] = (center[0] * scale[0], center[1] * scale[1], center[2] * scale[2])
                pose = offset_pose(pose, centers[i])
                scale = tuple(d * f for d, f in zip(size, scale, strict=True))
            req.prims.append(  # pyright: ignore[reportAttributeAccessIssue]
                Prim(
                    name=self._NS_PRIM(obstacle.name),
                    pose=pose.to_msg(),
                    scale=Scale(x=scale[0], y=scale[1], z=scale[2]),
                    mesh_path=str(meshes[0][1]) if meshes else "",
                    visuals=[PrimVisual(name=name, mesh_path=str(path)) for name, path in meshes[1:]],
                    colliders=[pieces[path] for path in solids],
                    is_static=True,
                    dynamic=masses[i] is not None,
                    mass=masses[i] or 0.0,
                )
            )
            indices.append(i)
        if skipped:
            self._logger.warning(f"no mesh or bounding box for {len(skipped)} obstacle(s), not spawned: {skipped[:5]}")

        results: list[bool] = [False] * len(obstacles)
        if req.prims and (response := await self._clients.SpawnPrims.call_timeout(req)) is not None:
            for i, ok in zip(indices, response.ret, strict=True):
                results[i] = bool(ok)
                name = self._NS_PRIM(obstacles[i].name)
                if ok and i in centers:
                    self._box_centers[name] = centers[i]
                else:
                    self._box_centers.pop(name, None)
                if ok and masses[i] is not None:
                    self._track_physics(obstacles[i])
        return tuple(results)

    def _stopped(self) -> bool:
        return self.node.stopping

    async def _cut(self, meshes: Mapping[Path, hulls.Shape]) -> dict[Path, str]:
        """File each mesh collides with: its convex pieces, cut now when nothing kept them. A running episode takes the hull of an uncut mesh, its pieces wait for the next one."""

        def cut() -> dict[Path, str]:
            readable = {path: shape for path, shape in meshes.items() if path.is_file()}
            found: dict[Path, Path | None] = {}
            if MID_EPISODE.get():
                found = {path: hulls.find(path, shape) for path, shape in readable.items()}
                late = [path for path, kept in found.items() if kept is None]
                if late:
                    self._logger.warning(f"{', '.join(path.name for path in late)} collide(s) as one hull in this episode, the exact shape is cut for the next one")
                    for shape in hulls.Shape:
                        self._late_cuts.submit(hulls.prepare, [path for path in late if meshes[path] is shape], shape, self._logger.info, stopped=self._stopped)
                    hulls.prepare(late, hulls.Shape.HULL, self._logger.debug, stopped=self._stopped)
                found = {path: kept or hulls.find(path, hulls.Shape.HULL) for path, kept in found.items()}
            else:
                for shape in hulls.Shape:
                    hulls.prepare([path for path, wanted in readable.items() if wanted is shape], shape, self._logger.warning, retry=False, stopped=self._stopped)
                if not self._stopped():
                    found = {path: hulls.find(path, shape) or hulls.fallback(path, shape) for path, shape in readable.items()}
            return {path: str(kept if (kept := found.get(path)) is not None and kept.is_file() else path) for path in meshes}

        return await asyncio.to_thread(cut) if meshes else {}

    async def _convert(self, meshes: Iterable[Path] = (), actors: Iterable[Path] = ()) -> None:
        """Have the meshes and pedestrian rigs the server loads converted in processes of their own, so that it does not stop for them."""
        await _converted(meshes, actors, self._logger.info, self._stopped)

    async def _articulated_spawn(self, objects: Sequence[ArticulatedObject]) -> Sequence[bool]:
        async def models(runtime: ArticulatedObject) -> dict[str, Model]:
            return {link: await view.model.get(MESH_MODEL_TYPES) for link, view in runtime.links.items()}

        linked = await asyncio.gather(*map(models, objects))
        shapes = [(await runtime.obstacle.model.resolve()).collision for runtime in objects]
        pieces = await self._cut({path: shape for models_, shape in zip(linked, shapes, strict=True) for model in models_.values() for path in collision_meshes(model)})
        await self._convert(path for models_ in linked for model in models_.values() for _, path in visual_meshes(model))

        def request(runtime: ArticulatedObject, models: Mapping[str, Model]) -> SpawnArticulated.Request:
            obstacle = runtime.obstacle
            links: list[ArticulatedLink] = []
            for link, joint in runtime.tree():
                meshes = visual_meshes(models[link]) if link in models else []
                message = link_message(ArticulatedLink(), runtime, link, joint, JointDynamics)
                message.mesh_path = str(meshes[0][1]) if meshes else ""
                message.visuals = [PrimVisual(name=name, mesh_path=str(path)) for name, path in meshes[1:]]
                message.colliders = [pieces[path] for path in collision_meshes(models[link])] if link in models else []
                links.append(message)
            scale = obstacle.scale
            return SpawnArticulated.Request(
                env_id=self._env_id,
                name=self._NS_PRIM(obstacle.name),
                pose=obstacle.pose.to_msg(),
                scale=Scale(x=1.0, y=1.0, z=1.0) if scale is None else Scale(x=scale.x, y=scale.y, z=scale.z),
                links=links,
            )

        requests = [request(runtime, models_) for runtime, models_ in zip(objects, linked, strict=True)]
        responses = await asyncio.gather(*(self._clients.SpawnArticulated.call_timeout(spawn) for spawn in requests))
        return [response is not None and bool(response.ret) for response in responses]

    async def _articulated_drive(self, commands: Sequence[ArticulatedCommand]) -> Sequence[Values | None]:
        messages = []
        for command in commands:
            fields = command_fields(command)
            messages.append(JointCommand(name=self._NS_PRIM(command.runtime.name), hold=[joint in command.hold for joint in fields["joints"]], **fields))
        request = DriveArticulated.Request(env_id=self._env_id, commands=messages)
        response = await self._clients.DriveArticulated.call_timeout(request)
        if response is None:
            return [None] * len(commands)
        return [dict(zip(reading.joints, reading.position, strict=True)) if reading.found else None for reading in response.readings]

    def _physics_name(self, obstacle: Obstacle) -> str:
        return str(self._NS_PRIM(obstacle.name))

    def _physics_pose(self, obstacle: Obstacle, pose: Pose) -> Pose:
        center = self._box_centers.get(self._NS_PRIM(obstacle.name))
        return pose if center is None else offset_pose(pose, (-center[0], -center[1], -center[2]))

    def _placement(self, obstacle: Obstacle) -> tuple[str, Pose]:
        name = self._NS_PRIM(obstacle.name)
        center = self._box_centers.get(name)
        return name, obstacle.pose if center is None else offset_pose(obstacle.pose, center)

    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return await self._move_entities([self._placement(o) for o in obstacles])

    async def pedestrian_move(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        req = MovePedestrians.Request(
            pedestrians=[
                Pedestrian(
                    name=p.sim_path,
                    pose=self._placed(p.pose).to_msg(),
                )
                for p in pedestrians
            ]
        )
        res = await self._clients.MovePedestrians.call_timeout(req)
        if res is None:
            return tuple(False for _ in pedestrians)
        return tuple(r == MovePedestrians.Response.SUCCESS for r in res.results)

    async def robot_move(self, robots: Sequence[Robot], *, stand: bool = False) -> Sequence[bool]:
        async def move_robot(robot: Robot) -> bool:
            try:
                if not await self._move_entity(self._robot_prims.get(robot.sim_path, self._NS_ROBOT(robot.name)), robot.pose, stand=stand):
                    return False
                self._track_level(robot.sim_path, robot.pose)
                return True
            except Exception as e:
                self._logger.error(f"Failed to move robot {robot.name}: {e}\n{traceback.format_exc()}")
                return False

        return await asyncio.gather(*map(move_robot, robots))

    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        names = [self._NS_PRIM(o.name) for o in obstacles]
        for name in names:
            self._box_centers.pop(name, None)
        return await self._delete_entities(names)

    async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        res = await self._clients.DeletePedestrians.call_timeout(DeletePedestrians.Request(names=[p.sim_path for p in pedestrians]))
        if res is None:
            return tuple(False for _ in pedestrians)
        return tuple(r == DeletePedestrians.Response.SUCCESS for r in res.results)

    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        names: list[str] = []
        for robot in robots:
            self._forget_agent_robot(robot.sim_path)
            self._map_offsets.pop(robot.sim_path, None)
            for key in [key for key in self._welds if key[0] == robot.name]:
                del self._welds[key]
            names.append(self._robot_prims.pop(robot.sim_path, self._NS_ROBOT(robot.name)))
        await self._stop_robot_stacks(r.sim_path for r in robots)
        return await asyncio.gather(*(self._delete_entity(name) for name in names))

    async def _carry_weld(self, carry: Carry) -> bool:
        body = self._robot_prims.get(carry.sim_path)
        if body is None:
            return False
        request = AttachPrim.Request(env_id=self._env_id, robot=body, joint=carry.joint, objects=[str(self._NS_PRIM(carry.obstacle.name))], reach=_WELD_REACH_M)
        response = await self._clients.AttachPrim.call_timeout(request)
        if response is None or not response.attached:
            return False
        self._welds[(carry.robot, carry.joint)] = body
        return True

    async def _carry_unweld(self, carry: Carry) -> Pose | None:
        body = self._welds.pop((carry.robot, carry.joint), None)
        if body is not None:
            await self._clients.DetachPrim.call_timeout(DetachPrim.Request(env_id=self._env_id, robot=body, joint=carry.joint))
        return None

    async def remove_world(self) -> bool:
        res = await self._clients.DeletePrims.call_timeout(DeletePrims.Request(env_id=self._env_id, names=[f"{ns}/" for ns in (self._NS_WALL, self._NS_FLOOR, self._NS_CEILING)]))
        return res is not None

    async def spawn_walls(self, walls: Sequence[WallDefinition], clear_existing: bool = True) -> bool:
        if clear_existing:
            await self.remove_world()
        self._logger.debug("Attempting to spawn walls")

        async def create_segment(wall_name: str, segment: WallSegment, shift: tuple[float, float, float]) -> Wall | Prim | None:
            end = segment.end.to_msg()
            end.z += segment.height
            try:
                material = material_to_msg(await self._material(segment.material))
                if (sloped := sloped_box(segment)) is not None:
                    (sx, sy, sz), pose = sloped
                    pose_msg = pose.to_msg()
                    pose_msg.position = _shifted(pose_msg.position, shift)
                    return Prim(name=wall_name, pose=pose_msg, scale=Scale(x=sx, y=sy, z=sz), mesh_path="", material=material, is_static=True)
                return Wall(
                    name=wall_name,
                    start=_shifted(segment.start.to_msg(), shift),
                    end=_shifted(end, shift),
                    material=material,
                    thickness=segment.width,
                )

            except Exception as e:
                self._logger.error(f"Failed to spawn wall: {e}\n{traceback.format_exc()}")
                return None

        async def create_obstacle(prim_name: str, obstacle: ObstacleDefinition, model: Model) -> Prim | None:
            try:
                meshes = visual_meshes(model)
                solids = collision_meshes(model)
                pieces = await self._cut(dict.fromkeys(solids, hulls.Shape.EXACT))
                await self._convert(path for _, path in meshes)
                prim = Prim(is_static=True)
                prim.mesh_path = str(meshes[0][1]) if meshes else ""
                prim.visuals = [PrimVisual(name=name, mesh_path=str(path)) for name, path in meshes[1:]]
                prim.colliders = [pieces[path] for path in solids]
                prim.name = prim_name
                prim.pose = self._placed(obstacle.pose).to_msg()
                prim.scale = Scale(x=1.0, y=1.0, z=1.0)
                return prim

            except Exception as e:
                self._logger.error(f"Failed to spawn wall obstacle: {e}\n{traceback.format_exc()}")
                return None

        async def create_wall(wall: WallDefinition) -> tuple[typing.Iterator[object], typing.Iterator[object]]:
            segments, obstacles = await realize_renderable(wall, MESH_MODEL_TYPES)
            shift = self._shift((wall.start.x + wall.end.x) / 2.0, (wall.start.y + wall.end.y) / 2.0)
            name = self._NS_WALL(self._realizer.realize(f"wall_{next(self.wall_counter)}"))
            return (
                (create_segment(f"{name}_{index}", segment, shift) for index, segment in enumerate(segments)),
                (create_obstacle(f"{name}_obj_{index}", obstacle, model) for index, (obstacle, model) in enumerate(obstacles)),
            )

        wall_futures = await asyncio.gather(*map(create_wall, walls))
        segment_futures, obstacle_futures = zip(*wall_futures, strict=False) if wall_futures else ((), ())

        walls_req = SpawnWalls.Request(env_id=self._env_id)
        prims_req = SpawnPrims.Request(env_id=self._env_id)
        segment_msgs = list(filter(None, await asyncio.gather(*itertools.chain.from_iterable(segment_futures))))
        walls_req.walls = [msg for msg in segment_msgs if isinstance(msg, Wall)]
        prims_req.prims = [msg for msg in segment_msgs if isinstance(msg, Prim)] + list(filter(None, await asyncio.gather(*itertools.chain.from_iterable(obstacle_futures))))

        walls_res = await self._clients.SpawnWalls.call_timeout(walls_req)
        prims_res = await self._clients.SpawnPrims.call_timeout(prims_req)
        res = bool(walls_res) and all(walls_res.ret) and bool(prims_res) and all(prims_res.ret)

        self._logger.debug("All walls spawned.")
        return res

    async def spawn_floors(self, floors: Sequence[FloorDefinition]) -> bool:
        self._logger.debug("Attempting to spawn floors")

        async def impl(floor: FloorDefinition) -> Floor | None:
            try:
                return Floor(
                    name=self._NS_FLOOR(floor.name),
                    x_length=floor.x_length,
                    y_length=floor.y_length,
                    pos=self._placed_point(floor.pos.to_msg()),
                    material=material_to_msg(await self._material(floor.material)),
                )

            except Exception:
                self._logger.error(f"Failed to spawn floor: {floor.name}\n{traceback.format_exc()}")
                return None

        floors_req = SpawnFloors.Request(env_id=self._env_id)
        floors_req.floors = list(filter(None, await asyncio.gather(*map(impl, floors))))
        floors_res = await self._clients.SpawnFloors.call_timeout(floors_req)

        res = bool(floors_res) and all(floors_res.ret)
        self._logger.debug("All floors spawned successfully.")
        return res

    async def spawn_ceilings(self, ceilings: Sequence[CeilingDefinition]) -> bool:
        self._logger.debug("Attempting to spawn ceilings")

        async def impl(ceiling: CeilingDefinition) -> Ceiling | None:
            try:
                pos = ceiling.pos.to_msg()
                pos.z = ceiling.z
                return Ceiling(
                    name=self._NS_CEILING(ceiling.name),
                    x_length=ceiling.x_length,
                    y_length=ceiling.y_length,
                    pos=self._placed_point(pos),
                    cast_shadows=ceiling.cast_shadows,
                    material=material_to_msg(await self._material(ceiling.material)),
                )

            except Exception:
                self._logger.error(f"Failed to spawn ceiling: {ceiling.name}\n{traceback.format_exc()}")
                return None

        ceilings_req = SpawnCeilings.Request(env_id=self._env_id)
        ceilings_req.ceilings = list(filter(None, await asyncio.gather(*map(impl, ceilings))))
        ceilings_res = await self._clients.SpawnCeilings.call_timeout(ceilings_req)

        res = bool(ceilings_res) and all(ceilings_res.ret)
        self._logger.debug("All ceilings spawned successfully.")
        return res

    def _light_msg(self, light: LightDefinition) -> Light:
        spec = light.spec
        fixtures = [] if spec.ambient else (light.fixtures if light.rig else [light.position])
        return Light(
            name=light.name,
            shape=spec.shape,
            cone_deg=spec.cone_deg,
            positions=[self._placed_point(position.to_msg()) for position in fixtures],
            direction=geometry_msgs.msg.Vector3(x=light.direction[0], y=light.direction[1], z=light.direction[2]),
            flux=light.lux if spec.ambient else light.lumens,
            color=cct_to_rgb(light.cct_K),
            cast_shadows=light.cast_shadows,
            level=0.0 if light.lit is False else light.dim,
            alive=light.alive(light.dead_fraction),
            intrinsic=light.intrinsic,
            rig=light.rig,
            glow=light.glow,
            owner=self._NS_PRIM(light.owner) if light.glow else "",
        )

    async def _spawn_lights(self, lights: Sequence[LightDefinition]) -> bool:
        res = await self._clients.SpawnLights.call_timeout(SpawnLights.Request(env_id=self._env_id, lights=[self._light_msg(light) for light in lights]))
        return res is not None and all(res.ret)

    async def _remove_lights(self, lights: Sequence[LightDefinition]) -> bool:
        res = await self._clients.DeleteLights.call_timeout(DeleteLights.Request(env_id=self._env_id, names=[light.name for light in lights]))
        return res is not None and all(res.ret)

    async def _move_light(self, light: LightDefinition, position: Position, yaw: float) -> None:
        state = LightState(name=light.name, move=True, position=self._placed_point(position.to_msg()), yaw=yaw)
        res = await self._clients.SetLights.call_timeout(SetLights.Request(env_id=self._env_id, states=[state]))
        if res is None or not all(res.ret):
            raise RuntimeError(f"light {light.name!r} did not move")

    async def _apply_light(self, light: LightDefinition, level: float, alive: Sequence[bool]) -> None:
        state = LightState(name=light.name, level=level, alive=list(alive))
        res = await self._clients.SetLights.call_timeout(SetLights.Request(env_id=self._env_id, states=[state]))
        if res is None or not all(res.ret):
            raise RuntimeError(f"light {light.name!r} did not take its state")

    async def spawn_box(self, name: str, size: tuple[float, float, float], pose: Pose, material: MaterialIdentifier | None = None, *, velocity: tuple[float, float, float] | None = None, comb: bool = False, in_wall: bool = False) -> bool:
        """Spawn a box as a single primitive Prim (empty mesh, scale = size), in its material when one is given, moving when `velocity` is given."""
        sx, sy, sz = size
        prim = Prim(
            name=name,
            pose=self._placed(pose).to_msg(),
            scale=Scale(x=sx, y=sy, z=sz),
            mesh_path="",
            comb=comb,
            in_wall=in_wall,
            is_static=velocity is None,
        )
        if velocity is not None:
            prim.velocity = _vector(velocity)
        if material is not None:
            prim.material = material_to_msg(await self._material(material))
        return await self._prim_batch.submit(prim)

    async def move_box(self, name: str, pose: Pose) -> bool:
        req = EditPrims.Request(env_id=self._env_id, prims=[Prim(name=name, pose=self._placed(pose).to_msg())], pose=True)
        self._clients.EditPrims.client.call_async(req)
        return True

    async def move_boxes(self, poses: Mapping[str, Pose]) -> bool:
        req = EditPrims.Request(env_id=self._env_id, prims=[Prim(name=name, pose=self._placed(pose).to_msg()) for name, pose in poses.items()], pose=True)
        self._clients.EditPrims.client.call_async(req)
        return True

    async def set_box_velocities(self, velocities: Mapping[str, tuple[float, float, float]]) -> bool:
        req = EditPrims.Request(env_id=self._env_id, prims=[Prim(name=name, velocity=_vector(velocity)) for name, velocity in velocities.items()], velocity=True)
        res = await self._clients.EditPrims.call_timeout(req)
        return bool(res) and all(res.ret)

    async def delete_box(self, name: str) -> bool:
        return await self._delete_entity(name)

    async def set_robot_pose(self, sim_path: str, pose: Pose) -> bool:
        prim_name = self._robot_prims.get(sim_path)
        if prim_name is None or not await self._move_entity(prim_name, pose):
            return False
        self._track_level(sim_path, pose)
        return True

    async def step(self, n: int = 1) -> bool:
        """Unused wall-clock fake, superseded by SimLifecycle.step_seconds."""
        del n
        raise NotImplementedError('use sim_lifecycle/step')

    async def _actor_file(self, pedestrian: DynamicObstacle) -> Path | None:
        try:
            return (await (await pedestrian.model.resolve()).model.get(ModelType.SDF)).path
        except Exception:
            self._logger.debug(traceback.format_exc())
            return None

    def pedestrian_expect(self, pedestrians: Sequence[DynamicObstacle]) -> bool:
        self._expected_pedestrians = tuple(pedestrians)
        return bool(pedestrians)

    async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        expected, self._expected_pedestrians = self._expected_pedestrians, ()
        actors = await asyncio.gather(*map(self._actor_file, (*pedestrians, *expected)))
        await self._convert(actors=filter(None, actors))
        items = [
            SpawnPedestrian(
                pedestrian=Pedestrian(
                    name=pedestrian.sim_path,
                    model_uri=str(actor or ''),
                    pose=self._placed(pedestrian.pose).to_msg(),
                ),
                model_ref=pedestrian.model.name,
            )
            for pedestrian, actor in zip((*pedestrians, *expected), actors, strict=True)
        ]
        req = SpawnPedestrians.Request(pedestrians=items[: len(pedestrians)], parked=items[len(pedestrians) :])
        res = await self._clients.SpawnPedestrians.call_timeout(req)
        if res is None or not pedestrians:
            return tuple(False for _ in pedestrians)

        success = tuple(r == SpawnPedestrians.Response.SUCCESS for r in res.results)

        await self.pedestrian_update(
            pedestrian_frame(
                [
                    Pedestrian(
                        name=ped.sim_path,
                        pose=ped.pose.to_msg(),
                    )
                    for status, ped in zip(success, pedestrians, strict=False)
                    if status
                ],
                Header(),
            )
        )

        return success

    async def pedestrian_update(self, frame: PedestrianFrame) -> Sequence[bool]:
        self._peds_publisher.publish(self._placed_peds(frame))
        return tuple(True for _ in frame.name)

    def _placed_peds(self, frame: PedestrianFrame) -> PedestrianFrame:
        """The pedestrians in the simulator frame, the message itself while the levels are not stacked."""
        if not self._realizer.placement().stacked:
            return frame
        placed = copy.deepcopy(frame)
        position = np.frombuffer(placed.position, dtype=np.float64).reshape(-1, 3)
        shifts = np.array([self._shift(x, y) for x, y, _ in position], dtype=np.float64).reshape(-1, 3)
        placed.position = array.array("d", (position + shifts).tobytes())
        return placed

    def _placed_point(self, point: geometry_msgs.msg.Point) -> geometry_msgs.msg.Point:
        """An abstract point in the simulator frame."""
        return _shifted(point, self._shift(point.x, point.y))

    def _map_offset_request(self, sim_path: str) -> SetMapOffset.Request | None:
        """The request that moves a spawned robot's map -> odom to the inverse of its level's shift, None while that is what the server holds."""
        prim_name = self._robot_prims.get(sim_path)
        dx, dy, dz = self._robot_shift(sim_path)
        offset = (-dx, -dy, -dz)
        if prim_name is None or self._map_offsets.get(sim_path, (0.0, 0.0, 0.0)) == offset:
            return None
        self._map_offsets[sim_path] = offset
        return SetMapOffset.Request(env_id=self._env_id, name=prim_name, translation=_vector(offset))

    def _publish_odom(self, sim_path: str) -> None:
        if (request := self._map_offset_request(sim_path)) is not None:
            self._clients.SetMapOffset.client.call_async(request).add_done_callback(lambda done: self._map_offset_done(sim_path, done))

    def _map_offset_done(self, sim_path: str, call: rclpy.task.Future) -> None:
        if call.cancelled() or call.exception() is not None or (result := call.result()) is None or not result.ok:
            self._map_offsets.pop(sim_path, None)
            self._logger.warning(f"SetMapOffset failed for {sim_path!r}, its map -> odom is stale")

    async def _delete_entity(self, name: str) -> bool:
        return (await self._delete_entities([name]))[0]

    async def _delete_entities(self, names: Sequence[str]) -> Sequence[bool]:
        """Delete prims of the env. A stopping env leaves them to the runtime, which removes the whole env once its node is gone."""
        if not names:
            return ()
        if self._stopped():
            return (True,) * len(names)
        res = await self._clients.DeletePrims.call_timeout(DeletePrims.Request(env_id=self._env_id, names=list(names)))
        if res is None:
            return (False,) * len(names)
        return tuple(res.ret)

    async def _move_entity(self, name: str, pose: Pose, *, stand: bool = False) -> bool:
        return (await self._move_entities([(name, pose)], stand=stand))[0]

    async def _move_entities(self, actions: Sequence[tuple[str, Pose]], *, stand: bool = False) -> Sequence[bool]:
        req = EditPrims.Request(
            env_id=self._env_id,
            prims=[
                Prim(
                    name=name,
                    pose=self._placed(pose).to_msg(),
                )
                for name, pose in actions
            ],
            pose=True,
            stand=stand,
        )

        response = await self._clients.EditPrims.call_timeout(req)
        if response is None:
            return [False] * len(actions)

        return response.ret

    async def setup(self):
        """
        Initialize all ROS 2 service clients and wait for their availability.
        """
        self._logger.info("Setting up MujocoSimulator service clients...")
        futures: list[typing.Awaitable] = []
        for client in self._clients.__dict__.values():
            client = typing.cast(ClientWrapper, client)
            self._logger.debug(f"Initializing service client: {client.client.srv_name}")
            futures.append(client.ensure())
        await asyncio.gather(*futures)

        self._logger.info("All service clients initialized and available.")

    @classmethod
    async def create(cls, **kwargs: typing.Unpack[SimKwargs]) -> "MujocoSimulator":
        self = cls(**kwargs)
        self._logger.info("Creating MujocoSimulator instance...")
        await self.setup()
        return self


class MujocoRenderer(Renderer, MujocoSimulator):
    """Render-only MuJoCo server, its robots carry nothing but the rendered sensors."""

    SENSORS = frozenset({'camera', 'depth', 'depth_camera', 'rgbd_camera', 'gpu_lidar', 'gpu_ray', 'lidar', 'ray'})

    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        async def impl(robot: Robot) -> bool:
            robot_config = await arena_robots.Robot.RobotIdentifier(robot.model.name).resolve()
            served = render_robot(robot, robot_config, optim=declare(self.node, NodeParams.OPTIM).value, noiseless=self.ideal.noiseless, sensor_prefix='')
            await _converted(_urdf_meshes(served.description), (), self._logger.info, self._stopped)
            rendered = rendered_sensors(served.description, self.SENSORS)
            response = await self._clients.SpawnUrdf.call_timeout(
                SpawnUrdf.Request(
                    env_id=self._env_id,
                    name=self.robot_entity(robot),
                    urdf_path=str(served.path),
                    robot_model=robot.model.name,
                    localization=False,
                    tf_prefix=robot.frame.tf(),
                    base_frame=robot.body_of(robot_config).base_frame,
                    pose=self._placed(robot.pose).to_msg(),
                    sensors=[sensor for sensor in sensor_messages(robot, robot_config, str(self.node.service_namespace(robot.name))) if sensor.sensor in rendered],
                )
            )
            if response is None or not response.path:
                return False
            self._robot_prims[robot.sim_path] = response.path
            return True

        return await asyncio.gather(*map(impl, robots))

    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return await self._delete_entities([prim for robot in robots if (prim := self._robot_prims.pop(robot.sim_path, None)) is not None])
