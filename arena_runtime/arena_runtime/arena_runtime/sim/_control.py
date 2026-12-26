"""Shared launch helpers for the ros2_control plane (Gazebo + Isaac)."""

import math
import os
import tempfile
import typing
from collections.abc import Mapping, Sequence

import launch_ros.actions
import yaml
from arena_bringup.constants import SimSimulator
from arena_robots.assembly import ResolvedAssembly
from arena_robots.caps import check_effort_drives
from arena_robots.catalog import Catalog, render_effective_control
from arena_robots.helpers import Helper
from arena_robots.policies import POLICY_CONTROLLER
from arena_robots.Robot import RobotIdentifier
from arena_robots.urdf_facts import drive_controller, drive_geometry

if typing.TYPE_CHECKING:
    from arena_robots.caps import DriveSpec, PlanarSpec
    from arena_robots.policies import PolicyAssemblySpec
    from arena_robots.Robot import RobotView

    from arena_runtime.shared import Robot


STATE_PUBLISH_HZ = 1000.0

_PLANAR_CONTROLLER_AXES = {'linear': 'linear.x', 'lateral': 'linear.y', 'angular': 'angular.z'}


def overlay_planar_limits(params: dict, planar: "PlanarSpec") -> dict:
    """A copy of a drive controller's parameters with the limit keys of every axis whose limit flag is true set from ``planar``, infinite limits skipped."""
    out = dict(params)
    for axis, prefix in _PLANAR_CONTROLLER_AXES.items():
        limits = {}
        if params.get(f'{prefix}.has_velocity_limits') is True and axis in planar.velocity:
            limits[f'{prefix}.min_velocity'] = planar.velocity[axis].min
            limits[f'{prefix}.max_velocity'] = planar.velocity[axis].max
        if params.get(f'{prefix}.has_acceleration_limits') is True and axis in planar.acceleration:
            limits[f'{prefix}.min_acceleration'] = -planar.acceleration[axis]
            limits[f'{prefix}.max_acceleration'] = planar.acceleration[axis]
        out.update({key: value for key, value in limits.items() if math.isfinite(value)})
    return out


def overlay_drive_frames(params: dict, base_frame: str, odom_frame: str) -> dict:
    """A copy of a drive controller's parameters with its base and odometry frames set."""
    return {**params, 'base_frame_id': base_frame, 'odom_frame_id': odom_frame}


def overlay_drive_geometry(params: dict, geometry: dict) -> dict:
    """A copy of a drive controller's parameters with the URDF-derived ``geometry`` written over them."""
    return {**params, **geometry}


def _with_planar_limits(control: dict, planar: "PlanarSpec") -> dict:
    out = dict(control)
    for name, section in control.items():
        if name == 'controller_manager' or not isinstance(section, dict) or not isinstance(section.get('ros__parameters'), dict):
            continue
        out[name] = {**section, 'ros__parameters': overlay_planar_limits(section['ros__parameters'], planar)}
    return out


def _with_frames(control: dict, base_frame: str, odom_frame: str) -> dict:
    drive = drive_controller(control)
    if drive is None:
        return control
    name, _, params = drive
    return {**control, name: {**control[name], 'ros__parameters': overlay_drive_frames(params, base_frame, odom_frame)}}


def _with_drive_geometry(control: dict, urdf: str) -> dict:
    drive = drive_controller(control)
    if drive is None:
        return control
    name, kind, params = drive
    return {**control, name: {**control[name], 'ros__parameters': overlay_drive_geometry(params, drive_geometry(urdf, kind, params))}}


def _prefix_frames(obj: object, frame_prefix: str) -> object:
    if isinstance(obj, dict):
        return {k: (f"{frame_prefix}{v}" if isinstance(k, str) and k.endswith("_frame_id") and isinstance(v, str) and "/" not in v else _prefix_frames(v, frame_prefix)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_prefix_frames(x, frame_prefix) for x in obj]
    return obj


def _with_params_file(control: dict, path: str) -> dict:
    """``control`` with `path` as the parameter file of every controller the manager loads."""
    cm = control.get('controller_manager')
    if not isinstance(cm, dict) or not isinstance(cm.get('ros__parameters'), dict):
        return control
    params = {k: ({**v, 'params_file': path} if isinstance(v, dict) and 'type' in v else v) for k, v in cm['ros__parameters'].items()}
    return {**control, 'controller_manager': {**cm, 'ros__parameters': params}}


def _with_optional_command_limits(control: dict, requested: bool) -> dict:
    """``control`` with the manager's command limits as ``requested`` unless it sets `enforce_command_limits` itself."""
    cm = control.get('controller_manager')
    if not isinstance(cm, dict) or not isinstance(cm.get('ros__parameters'), dict):
        return control
    return {**control, 'controller_manager': {**cm, 'ros__parameters': {'enforce_command_limits': requested, **cm['ros__parameters']}}}


def render_ros2_control_yaml(
    data: dict,
    sim_path: str,
    frame_prefix: str,
    *,
    limits: bool = False,
) -> str:
    """Render and write a ros2_control YAML to /tmp.

    Prefixes bare frame_id values and atomically replaces the file at a deterministic temp
    path. Returns the absolute output path. ``data`` is the caller's merged
    effective control dict.
    """
    out_path = os.path.join(tempfile.gettempdir(), f"arena_control_{sim_path.replace('/', '_')}.yaml")
    rendered = _prefix_frames(data, frame_prefix)
    if isinstance(rendered, dict):
        rendered = _with_params_file(rendered, out_path)
        rendered = _with_optional_command_limits(rendered, limits)
        rendered = {(k if k.startswith('/') else f'/**/{k}'): v for k, v in rendered.items()}

    fd, staged = tempfile.mkstemp(dir=os.path.dirname(out_path), prefix='.arena_control_', suffix='.yaml')
    try:
        with os.fdopen(fd, 'w') as f:
            yaml.safe_dump(rendered, f, sort_keys=False)
        os.chmod(staged, 0o644)
        os.replace(staged, out_path)
    except BaseException:
        os.unlink(staged)
        raise
    return out_path


def _strip_upper_body_controller(control: dict) -> dict:
    out = {k: v for k, v in control.items() if k != 'upper_body_controller'}
    cm = out.get('controller_manager')
    if isinstance(cm, dict) and isinstance(cm.get('ros__parameters'), dict):
        cm_params = {k: v for k, v in cm['ros__parameters'].items() if k != 'upper_body_controller'}
        out['controller_manager'] = {**cm, 'ros__parameters': cm_params}
    return out


def _with_policy_controller(control: dict, spec: "PolicyAssemblySpec") -> dict:
    """``control`` with a position controller of the policy's joints, the upper body controller dropped when the policy drives the whole body."""
    out = _strip_upper_body_controller(control) if spec.joint_scope == 'whole_body' else control
    cm = out['controller_manager']
    return {
        **out,
        'controller_manager': {**cm, 'ros__parameters': {**cm['ros__parameters'], POLICY_CONTROLLER: {'type': 'forward_command_controller/ForwardCommandController'}}},
        POLICY_CONTROLLER: {'ros__parameters': {'use_sim_time': True, 'interface_name': 'position', 'joints': list(spec.initial_positions)}},
    }


def effective_control_yaml(
    resolved: ResolvedAssembly | None,
    view: "RobotView",
    sim_path: str,
    frame_prefix: str,
    *,
    sim: SimSimulator,
    urdf: str,
    catalog: Catalog | None = None,
    prefix: str = 'robot_',
    planar: "PlanarSpec | None" = None,
    base_frame: str,
    odom_frame: str,
    drives: "Mapping[str, DriveSpec] | None" = None,
    policy: str | None = None,
    limits: bool = False,
) -> str:
    """Render+write the ros2_control YAML for one robot instance, merging
    ``resolved``'s placement control blocks into the chassis config with its
    ``sim`` overlay first. Robots without an assembly (``resolved`` is ``None``)
    take that chassis config unchanged. A ``planar`` spec overlays the drive controller's limit keys of every axis whose limit flag it sets, ``base_frame`` and ``odom_frame`` are written to its frame keys, and the geometry ``urdf`` measures overwrites its wheel keys. A controller claiming an effort-commanded joint of ``drives`` must command effort. ``limits`` asks the manager to enforce command limits."""
    base_control = _with_drive_geometry(_with_frames(view.control_config(sim.value), base_frame, odom_frame), urdf)
    if planar is not None:
        base_control = _with_planar_limits(base_control, planar)
    if resolved is None:
        merged = base_control
    else:
        merged, _ = render_effective_control(resolved, base_control, catalog if catalog is not None else Catalog(), prefix=prefix)
    policy_spec = view.resolve_policy(policy)
    if policy_spec is not None:
        merged = _with_policy_controller(merged, policy_spec)
    check_effort_drives(merged, drives or {})
    return render_ros2_control_yaml(merged, sim_path, frame_prefix, limits=limits)


def effective_controllers(
    resolved: ResolvedAssembly | None,
    controllers: Sequence[str],
    *,
    catalog: Catalog | None = None,
    prefix: str = 'robot_',
) -> list[str]:
    """``controllers`` plus every placement's extra controller name. Robots
    without an assembly (``resolved`` is ``None``) return ``controllers``
    unchanged."""
    if resolved is None:
        return list(controllers)
    _, extra = render_effective_control(resolved, {}, catalog if catalog is not None else Catalog(), prefix=prefix)
    return [*controllers, *extra]


def robot_controllers(robot_config: "RobotView", resolved: ResolvedAssembly | None, *, policy: str | None = None) -> list[str]:
    """Controller names the ros2_control plane spawns for this robot, empty when it is not ros2_control-driven."""
    control_spec = robot_config.model_params.control
    if control_spec is None or not control_spec.is_ros2_control:
        return []
    controllers = list(control_spec.controllers)
    policy_spec = robot_config.resolve_policy(policy)
    if policy_spec is not None:
        controllers = [*(c for c in controllers if c != 'upper_body_controller' or policy_spec.joint_scope != 'whole_body'), POLICY_CONTROLLER]
    prefix = robot_config.assembly.prefix if robot_config.assembly is not None else 'robot_'
    return effective_controllers(resolved, controllers, prefix=prefix)


def state_publisher_node(description: str, frame_prefix: str) -> launch_ros.actions.Node:
    """robot_state_publisher of `description` that puts every joint_states message on /tf."""
    return launch_ros.actions.Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            {'robot_description': description},
            {'frame_prefix': frame_prefix},
            {'publish_frequency': STATE_PUBLISH_HZ},
        ],
    )


def true_pose_odom_node(robot: "Robot", view: "RobotView") -> launch_ros.actions.Node:
    """Publishes `odom` from the drive controller's odometry at the robot's pose and frames in TF."""
    body = robot.body_of(view)
    return launch_ros.actions.Node(
        package='pose_to_tf',
        executable='pose_to_tf',
        name='pose_to_tf',
        output='screen',
        parameters=[
            {
                'use_sim_time': True,
                'parent_frame': robot.frame.tf(robot.odom_frame(view)),
                'child_frame': robot.frame.tf(body.base_frame),
                'pose_topic': '',
                'odom_in_topic': body.odom_topic,
            }
        ],
    )


def twist_stamper(robot: "Robot") -> list[Helper]:
    """`cmd_vel` (Twist) stamped onto the command topic of a ros2_control robot's drive controller, nothing for any other robot."""
    robot_config = RobotIdentifier(robot.model.name).resolve_sync()
    control_spec = robot_config.model_params.control
    if control_spec is None or not control_spec.is_ros2_control:
        return []
    body = robot.body_of(robot_config)
    return [
        Helper(
            'twist_stamper.twist_stamper:TwistStamper',
            'twist_stamper',
            {'use_sim_time': True, 'frame_id': robot.frame.tf(body.base_frame)},
            {'cmd_vel_in': 'cmd_vel', 'cmd_vel_out': body.cmd_vel_topic},
        )
    ]
