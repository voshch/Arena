import atexit
import contextlib
import json
import os
import tempfile
import time

import launch
import launch.event_handlers
import launch.substitutions
import launch.utilities
import launch_ros.actions
import yaml
from ament_index_python.packages import get_package_share_directory
from arena_bringup.actions import IsolatedGroupAction
from arena_bringup.defaults import DEFAULT_PHYSICS_DT_S, default_human
from arena_bringup.extensions.NodeLogLevelExtension import SetGlobalLogLevelAction, active_spec
from arena_bringup.substitutions import deprecated_launch_args
from arena_rclpy_mixins import launch_str_to_value
from arena_rclpy_mixins.launch_argument import LaunchArgument, forwarded
from arena_rclpy_mixins.shared import FrameNamespace
from arena_rclpy_mixins.stop_budget import launch_sigterm_timeout
from arena_runtime.env.constants.runtime import EPISODE_PARAMS, ArenaParams, EpisodeParams, HumanParams, RobotParams
from arena_runtime.env.task_layer import TASK_PARAM_PREFIX, mode_param
from arena_runtime.flags import expand_flag_namespace, truthy
from arena_runtime.hearing import nav2_overlay
from arena_runtime.ideal import IDEAL, IdealParams
from arena_runtime.ideal import resolve as resolve_ideal
from arena_runtime.node_params import TASK_LAYER, NodeParams
from arena_runtime.planner_selection import select_planner
from arena_runtime.sim.loop_rates import DEFAULT_ROS
from arena_simulation_setup import params as world_params
from launch.actions import (
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.substitutions import PathJoinSubstitution
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import ExecutableInPackage, FindPackageShare

_REGISTER_RETRY_SEC = 1.0
_REGISTER_LOG_INTERVAL_SEC = 10.0
_AUTO_ENV_ID = 0xFFFF
_HEARING_PREFIX = "robot.hearing."


def _allocate_env(env_id: int, ns: str) -> tuple[int, str, str, str, float, float, float]:
    import rclpy
    from arena_runtime_msgs.srv import RegisterEnv
    from rclpy.node import Node

    if not rclpy.ok():
        rclpy.init(args=[])

    node = Node(f"arena_env_launch_{os.getpid()}_{env_id}")
    logger = node.get_logger()
    try:
        cli = node.create_client(RegisterEnv, "/arena/register_env")

        start = time.monotonic()
        next_log = start + _REGISTER_LOG_INTERVAL_SEC
        while not cli.wait_for_service(timeout_sec=_REGISTER_RETRY_SEC):
            now = time.monotonic()
            if now >= next_log:
                logger.warning(f"waiting for /arena/register_env ({int(now - start)}s elapsed)")
                next_log = now + _REGISTER_LOG_INTERVAL_SEC

        req = RegisterEnv.Request()
        req.caller_id = f"/arena_env_launch_{os.getpid()}"
        req.env_id = env_id
        req.ns = ns

        while True:
            future = cli.call_async(req)
            start = time.monotonic()
            next_log = start + _REGISTER_LOG_INTERVAL_SEC
            while not future.done():
                rclpy.spin_until_future_complete(node, future, timeout_sec=_REGISTER_RETRY_SEC)
                now = time.monotonic()
                if not future.done() and now >= next_log:
                    logger.warning(f"waiting for /arena/register_env response ({int(now - start)}s elapsed)")
                    next_log = now + _REGISTER_LOG_INTERVAL_SEC
            resp = future.result()
            if resp is None:
                raise RuntimeError("/arena/register_env returned no response")
            if resp.success:
                return (resp.env_id, resp.ns, resp.sim, resp.physics, resp.render_dt, resp.physics_dt, resp.ros_dt)
            if "not ACTIVE" in resp.error_msg:
                time.sleep(_REGISTER_RETRY_SEC)
                continue
            raise RuntimeError(f"/arena/register_env failed: {resp.error_msg}")
    finally:
        node.destroy_node()


def _loop_dts(physics: float, ros: float) -> tuple[float, float]:
    """The physics step and ROS exchange period in seconds, the defaults for any the runtime left unresolved."""
    return physics if physics > 0.0 else DEFAULT_PHYSICS_DT_S, ros if ros > 0.0 else DEFAULT_ROS


def _on_env_node_exit(event: launch.events.process.ProcessExited, context: launch.LaunchContext) -> list[launch.LaunchDescriptionEntity]:
    """Shut the env launch down, failing it when arena_env_node exited non-zero on its own."""
    if event.returncode != 0 and not context.is_shutdown:
        raise RuntimeError(f"arena_env_node exited with code {event.returncode}")
    return [launch.actions.Shutdown(reason="arena_env_node exited")]


def generate_launch_description() -> launch.LaunchDescription:
    bringup_dir = get_package_share_directory("arena_bringup")

    ld_items = []
    LaunchArgument.auto_append(ld_items)

    log_level = LaunchArgument(
        name='log_level',
        default_value='warn',
        description='Per-node log level.',
    )

    env_id = LaunchArgument(
        name="env.id",
        default_value=str(_AUTO_ENV_ID),
        description="Requested env id (65535 = allocate one).",
    )

    managed = LaunchArgument(
        name="env.managed",
        default_value="false",
        description="true = the runtime reserved the env and env.id and env.ns are taken as given.",
    )

    ns = LaunchArgument(
        name="env.ns",
        default_value="",
        description="Env namespace (empty = allocate one).",
    )

    sim = LaunchArgument(
        name="sim",
        default_value="",
        description="Simulator of the env, matching the runtime's (empty = the runtime's).",
    )
    env_tf = LaunchArgument(
        name="env.tf",
        choices=["auto", "env", "global"],
        default_value="auto",
        description="Where the env's tf topics live.",
    )
    physics = LaunchArgument.from_param(ArenaParams.PHYSICS)
    render_dt = LaunchArgument.from_param(NodeParams.RENDER_DT, keep_default=True)
    loop_physics = LaunchArgument(
        name="sim.loop.physics",
        default_value="0.0",
        description="Physics step in seconds the runtime's simulator runs at (0 = the default).",
    )
    loop_ros = LaunchArgument(
        name="sim.loop.ros",
        default_value="0.0",
        description="ROS exchange period in seconds the runtime's simulator runs at (0 = the default).",
    )
    # human/mobile defaults derive from arena's authoritative `sim` (the RegisterEnv
    # response, or the sim arg arena passes for managed envs). Empty here means
    # "use arena_sim". User can still override by passing e.g. human:=dummy explicitly.
    human = LaunchArgument(
        name="human",
        default_value="",
        description="Pedestrian simulator of the env (empty = derived from the simulator).",
    )
    LaunchArgument.from_param(HumanParams.ROBOTS_VISIBLE)
    acoustics = LaunchArgument.from_param(ArenaParams.ACOUSTICS, keep_default=True)
    auditory_static_sounds = LaunchArgument(
        name="auditory.static_sounds",
        default_value="[]",
        description="YAML list of world-independent sounds.",
    )
    robot = LaunchArgument(name="robot", default_value="auto", description="Robot model of the env (auto = one that fits the planner).")
    tm_config = LaunchArgument(
        name=mode_param("config"),
        default_value="",
        description="Task config file, a path or a config name. Overrides task.robots.",
    )
    for param in EPISODE_PARAMS.values():
        LaunchArgument.from_param(param)
    LaunchArgument.from_param(EpisodeParams.RUN_SEED)
    scenario_file = LaunchArgument(
        name='task.scenario.file',
        default_value='',
        description='Scenario for the scenario task modes (empty = the task layer default).',
    )
    scenario_linger = LaunchArgument(
        name='task.scenario.linger_after_completion',
        default_value='false',
        description='Keep a completed scenario robot task running until its timeout.',
    )
    view_fov = LaunchArgument(
        name="view.fov_deg",
        default_value="60.0",
        description="Horizontal fov in degrees of the pedestrian views.",
    )
    LaunchArgument.from_param(TASK_LAYER)
    LaunchArgument(name=NodeParams.OPTIM.name, default_value=os.environ.get("ARENA_OPTIM", ""), description=NodeParams.OPTIM.description)
    world = LaunchArgument(name="world", default_value="map_empty", description="World the env starts in.")
    world_lighting = LaunchArgument.from_param(world_params.WORLD_LIGHTING, keep_default=True)
    world_levels = LaunchArgument.from_param(world_params.WORLD_LEVELS, keep_default=True)
    kg_derive = LaunchArgument.from_param(world_params.KG_DERIVE, keep_default=True)
    mobile = LaunchArgument(
        name="robot.mobile",
        default_value="",
        description="Mobile adapter kind (empty = derived from the simulator).",
    )
    planner = LaunchArgument(
        name="robot.planner",
        default_value="",
        description="Planner of any driver, resolved to the mobile driver and its setting (robot.mobile.planner searches the mobile drivers, robot.mobile.<driver>.<key> sets one).",
    )
    hearing = LaunchArgument.from_param(RobotParams.HEARING, keep_default=True)
    hearing_policy = LaunchArgument(
        name="robot.hearing.policy",
        choices=["belief", "listen", "full"],
        default_value="full",
        description="Hearing mask layers: belief only, plus the corner listen cap, plus yield.",
    )
    arm = LaunchArgument(
        name="robot.arm",
        default_value="moveit",
        description="Arm adapter kind.",
    )
    lift = LaunchArgument(
        name="robot.lift",
        default_value="direct",
        description="Lift adapter kind.",
    )
    gripper = LaunchArgument(
        name="robot.gripper",
        default_value="direct",
        description="Gripper adapter kind.",
    )
    record_dir = LaunchArgument.from_param(ArenaParams.RECORD_DIR, keep_default=True)
    record_auto = LaunchArgument(
        name="record.auto",
        default_value="true",
        description="Spawn the data recorder when record.dir is set.",
    )
    LaunchArgument(
        name="record.mode",
        default_value="",
        description="Recording mode override: parquet, hybrid, or mcap (empty = data_recorder_config.yaml).",
    )
    LaunchArgument(
        name="record.mcap_on_failure",
        default_value="",
        description="Keep the raw recording of episodes that did not end in SUCCESS or SKIPPED, in parquet and hybrid mode (true/false; empty = data_recorder_config.yaml).",
    )
    LaunchArgument(
        name="record.topics",
        default_value="",
        description="Rules choosing the recorded topics, separated by commas, the last match deciding: '^' excludes, then a topic glob and/or a [type] glob, such as '^[*Image],**/scan'. Quote the value. Presets: metrics, all (empty = all, the default topics).",
    )
    LaunchArgument(
        name="debug",
        default_value="",
        description="Comma-separated debug tokens.",
    )
    LaunchArgument.from_param(IDEAL, keep_default=True)
    for param in IdealParams.params():
        LaunchArgument.from_param(param)
    train_mode = LaunchArgument.from_param(NodeParams.ROBOT_TRAIN, keep_default=True)
    headless = LaunchArgument.from_param(NodeParams.HEADLESS, keep_default=True)
    parameter_file = LaunchArgument(
        name="task.params",
        default_value="",
        description="Env node ROS parameter YAML over the task layer's defaults (empty = none).",
    )

    def _build_env_actions(
        allocated_id: int,
        allocated_ns: str,
        arena_sim: str,
        arena_physics: str,
        render_period: float,
        physics_dt: float,
        ros_dt: float,
        context: launch.LaunchContext,
    ) -> list[launch.LaunchDescriptionEntity]:
        prefix_val = f"env_{allocated_id}"

        _label = f"arena env_{allocated_id}"
        with contextlib.suppress(OSError), open("/dev/tty", "w") as tty:
            tty.write(f"\033]0;{_label}\007\033]30;{_label}\007")
            tty.flush()

        def _restore_terminal_titles():
            with contextlib.suppress(OSError), open("/dev/tty", "w") as tty:
                tty.write("\033]0;\007\033]30;\007")
                tty.flush()

        atexit.register(_restore_terminal_titles)

        env_tf_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(env_tf.substitution))
        if env_tf_val == "auto":
            env_tf_val = "global" if arena_physics == "isaac" else "env"
        if env_tf_val == "env" and arena_physics == "isaac":
            raise RuntimeError(f"env.tf:=env is not supported with sim.physics {arena_physics}, its robot odom tf is published on /tf")
        env_ns = os.path.dirname(allocated_ns).strip("/")
        tf_namespace = f"/{env_ns}" if env_tf_val == "env" and env_ns else ""
        tf_remaps = [launch_ros.actions.SetRemap(topic, tf_namespace + topic) for topic in ("/tf", "/tf_static")] if tf_namespace else []

        human_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(human.substitution)) or default_human(arena_sim)
        acoustics_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(acoustics.substitution))
        hearing_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(hearing.substitution))
        hearing_policy_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(hearing_policy.substitution))
        if "auditory" in context.launch_configurations:
            raise RuntimeError(f"auditory:={context.launch_configurations['auditory']} is now acoustics:={context.launch_configurations['auditory']}, the auditory.* backend keys are unchanged")
        if hearing_val != "none" and acoustics_val == "none":
            raise RuntimeError(f"robot.hearing:={hearing_val} needs acoustics:=arena")
        mobile_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(mobile.substitution)) or {"dummy": "none"}.get(arena_sim, "nav2")
        arm_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(arm.substitution))
        lift_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(lift.substitution))
        gripper_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(gripper.substitution))
        static_sounds_val = launch.utilities.perform_substitutions(
            context,
            launch.utilities.normalize_to_list_of_substitutions(auditory_static_sounds.substitution),
        ).strip()
        if static_sounds_val not in ("", "[]") and acoustics_val == "none":
            launch.logging.get_logger("arena_runtime.env.launch").warning("auditory.static_sounds are inaudible with acoustics:=none, select an acoustics backend (acoustics:=arena) to hear them")

        human_launch = IncludeLaunchDescription(
            PathJoinSubstitution(
                [
                    FindPackageShare("arena_runtime"),
                    "launch",
                    "human",
                    "human.launch.py",
                ]
            ),
            launch_arguments={
                "simulator": human_val,
                "namespace": allocated_ns,
                "humansim.frame_id": FrameNamespace(prefix_val).tf("map"),
            }.items(),
        )

        environment_namespace = "/" + os.path.dirname(allocated_ns).strip("/")
        acoustics_actions: list[launch.Action] = []
        if acoustics_val != "none":
            acoustics_actions.append(
                launch.actions.GroupAction(
                    [
                        IncludeLaunchDescription(
                            PathJoinSubstitution(
                                [
                                    FindPackageShare("arena_runtime"),
                                    "launch",
                                    "acoustics",
                                    "acoustics.launch.py",
                                ]
                            ),
                            launch_arguments={
                                "simulator": acoustics_val,
                                "namespace": allocated_ns,
                                "environment_namespace": environment_namespace,
                            }.items(),
                        ),
                    ]
                )
            )

        hearing_actions: list[launch.Action] = []
        if hearing_val != "none":
            hearing_actions.append(
                launch.actions.GroupAction(
                    [
                        IncludeLaunchDescription(
                            PathJoinSubstitution(
                                [
                                    FindPackageShare("arena_runtime"),
                                    "launch",
                                    "hearing",
                                    "hearing.launch.py",
                                ]
                            ),
                            launch_arguments={
                                "frontend": hearing_val,
                                "policy": hearing_policy_val,
                                "namespace": allocated_ns,
                                "environment_namespace": environment_namespace,
                            }.items(),
                        ),
                    ]
                )
            )

        pedestrian_marker_node = launch_ros.actions.Node(
            package="rviz_utils",
            executable="hri_producer",
            name="hri_producer",
            namespace=os.path.dirname(allocated_ns),
            parameters=[
                {"use_sim_time": True},
                {"max_bodies": 32},
                {"view.fov_deg": view_fov.param_value(float)},
            ],
            output="screen",
        )

        declared = {a.name for a in ld_items}
        dotted_overrides: dict[str, object] = forwarded(context, (TASK_LAYER, *EPISODE_PARAMS.values(), EpisodeParams.RUN_SEED))
        for k, v in context.launch_configurations.items():
            if k in declared:
                continue
            if k.startswith((TASK_PARAM_PREFIX, "robot.")) and not k.startswith(_HEARING_PREFIX):
                # `robot.<cap>.<key>:=<val>` lands as a kwarg in
                # RobotManager._adapter_kwargs_for, overlaying the cap-file
                # YAML for the bound adapter.
                dotted_overrides[k] = launch_str_to_value(v)
        if hearing_val != "none" and not {"robot.mobile.params_overlay", "robot.mobile.nav2.params_overlay"} & dotted_overrides.keys():
            dotted_overrides["robot.mobile.params_overlay"] = nav2_overlay(hearing_val)
        planner_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(planner.substitution))
        explicit_mobile = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(mobile.substitution))
        selection = select_planner(planner_val, {"mobile": explicit_mobile}, dotted_overrides)
        for warning in selection.warnings:
            launch.logging.get_logger("arena_runtime.env.launch").warning(warning)
        for key in selection.consumed:
            del dotted_overrides[key]
        dotted_overrides.update(selection.settings)
        mobile_val = selection.drivers.get("mobile", mobile_val)

        scenario_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(scenario_file.substitution)).strip()
        if scenario_val:
            dotted_overrides["task.scenario.file"] = scenario_val

        parameter_file_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(parameter_file.substitution)).strip()

        tm_config_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(tm_config.substitution)).strip()
        if tm_config_val:
            if os.sep in tm_config_val:
                tm_config_val = os.path.abspath(tm_config_val)
            else:
                if not tm_config_val.endswith((".yaml", ".yml")):
                    tm_config_val += ".yaml"
                tm_config_val = os.path.join(bringup_dir, "configs", "tasks", tm_config_val)
            if not os.path.isfile(tm_config_val):
                raise FileNotFoundError(f"task.config: {tm_config_val} does not exist")

        dotted_overrides.update(expand_flag_namespace(context, "optim", launch_str_to_value))
        debug_flags = expand_flag_namespace(context, "debug", launch_str_to_value)
        dotted_overrides.update(debug_flags)

        # launch_ros.normalize_parameters turns list values into tuples and
        # yaml.dump emits them with !!python/tuple, which rcl drops silently.
        # Bypass by writing our own params yaml and passing the path.
        overrides_files: list[str] = []
        if dotted_overrides:
            fh = tempfile.NamedTemporaryFile(mode='w', prefix='arena_overrides_', suffix='.yaml', delete=False)
            yaml.safe_dump(
                {'/**': {'ros__parameters': dotted_overrides}},
                fh,
                default_flow_style=False,
            )
            fh.close()
            overrides_files.append(fh.name)

        ideal_parts = resolve_ideal(context)
        if active := [part for part, on in ideal_parts.items() if on]:
            launch.logging.get_logger("arena_runtime.env.launch").info(f"env_{allocated_id} is ideal in: {', '.join(active)}")

        arena_env_node = launch_ros.actions.Node(
            package="arena_runtime",
            executable="arena_env_node",
            namespace=os.path.dirname(allocated_ns),
            name=os.path.basename(allocated_ns),
            output="screen",
            sigterm_timeout=launch_sigterm_timeout(),
            parameters=[
                {
                    "use_sim_time": True,
                    **forwarded(context, (HumanParams.ROBOTS_VISIBLE, NodeParams.OPTIM)),
                    "sim": arena_sim,
                    "sim.physics": arena_physics,
                    "sim.dt.render": render_period,
                    "sim.dt.physics": physics_dt,
                    "sim.dt.ros": ros_dt,
                    "human": human_val,
                    "acoustics": acoustics_val,
                    **record_dir.str_param,
                    "robot.mobile_adapter": mobile_val,
                    "robot.hearing": hearing_val,
                    "robot.arm_adapter": arm_val,
                    "robot.lift_adapter": lift_val,
                    "robot.gripper_adapter": gripper_val,
                    **robot.str_param,
                    mode_param("config"): tm_config_val,
                    **world.str_param,
                    "world.lighting": world_lighting.param_value(str),
                    "world.levels": world_levels.param_value(str),
                    "kg.derive": kg_derive.param_value(str),
                    "auditory.static_sounds": auditory_static_sounds.param_value(str),
                    ArenaParams.PEDESTRIANS_HEAR.name: truthy(context.launch_configurations.get(ArenaParams.PEDESTRIANS_HEAR.name, "false")),
                    "robot.train": train_mode.param_value(bool),
                    "headless": headless.param_value(bool),
                    **ideal_parts,
                    "env_id": allocated_id,
                    "prefix": prefix_val,
                    "tf_namespace": tf_namespace,
                    "log_level": ParameterValue(active_spec(context), value_type=str),
                },
                *([parameter_file_val] if parameter_file_val else []),
                {
                    "task.scenario.linger_after_completion": scenario_linger.param_value(bool),
                },
                *overrides_files,
            ],
        )

        aiomonitor_port = 20101 + max(allocated_id, 0) * 10
        debug_window_cb = launch.event_handlers.OnProcessStart(
            target_action=arena_env_node,
            on_start=[
                ExecuteProcess(
                    cmd=[
                        "/usr/bin/x-terminal-emulator",
                        "-e",
                        f'bash -c "sleep 5; python -m aiomonitor.cli -p {aiomonitor_port}"',
                    ],
                    output="screen",
                )
            ],
        )

        topic_rules = context.launch_configurations["record.topics"]
        if topic_rules:
            from arena_evaluation.ingestion.rule_check import refuse_rules

            for line in refuse_rules(topic_rules, context.launch_configurations["robot"], allocated_ns):
                launch.logging.get_logger("env.launch").warning(line)

        data_recorder_process = launch.actions.ExecuteProcess(
            cmd=[
                ExecutableInPackage('record', 'arena_evaluation'),
                '--ros-args',
                '-p',
                'use_sim_time:=true',
                '-p',
                ['record_data_dir:=', record_dir.substitution],
                '-p',
                f'sim:={arena_sim}',
                '-p',
                f'sim.physics:={arena_physics}',
                '-p',
                ['world.lighting:=', world_lighting.substitution],
                '-p',
                ['kg.derive:=', kg_derive.substitution],
                *(['-p', f'record.mode:={json.dumps(recording_mode)}'] if (recording_mode := context.launch_configurations['record.mode']) else []),
                *(['-p', f'record.mcap_on_failure:={on_failure.lower()}'] if (on_failure := context.launch_configurations['record.mcap_on_failure']) else []),
                *(['-p', f'record.topics:={json.dumps(topic_rules)}'] if topic_rules else []),
                '-r',
                ['__ns:=/', allocated_ns],
                *(arg for topic in ("/tf", "/tf_static") if tf_namespace for arg in ('-r', f'{topic}:={tf_namespace}{topic}')),
            ],
            output='screen',
            condition=launch.conditions.IfCondition(launch.substitutions.PythonExpression(["'", record_dir.substitution, "' != '' and '", record_auto.substitution, "'.lower() in ('true', '1')"])),
        )

        shutdown_on_node_exit = RegisterEventHandler(
            OnProcessExit(
                target_action=arena_env_node,
                on_exit=_on_env_node_exit,
            )
        )

        env_actions: list[launch.LaunchDescriptionEntity] = [
            IsolatedGroupAction([*tf_remaps, *acoustics_actions, *hearing_actions, human_launch, pedestrian_marker_node, arena_env_node, data_recorder_process]),
        ]
        if truthy(debug_flags.get("debug.aiomonitor")):
            env_actions.append(launch.actions.RegisterEventHandler(debug_window_cb))
        env_actions.append(shutdown_on_node_exit)
        return env_actions

    def _make_env(context: launch.LaunchContext) -> list[launch.LaunchDescriptionEntity]:
        managed_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(managed.substitution)).lower() in ("true", "1")
        sim_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(sim.substitution))
        physics_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(physics.substitution))
        if managed_val:
            if not sim_val:
                raise RuntimeError("env.managed:=true requires sim:= (arena passes it automatically)")
            allocated_id = int(launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(env_id.substitution)))
            allocated_ns = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(ns.substitution)).lstrip("/")
            arena_sim = sim_val
            arena_physics = physics_val or sim_val
            render_period = float(launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(render_dt.substitution)))
            physics_dt = float(launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(loop_physics.substitution)))
            ros_dt = float(launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(loop_ros.substitution)))
        else:
            requested = int(launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(env_id.substitution)))
            ns_val = launch.utilities.perform_substitutions(context, launch.utilities.normalize_to_list_of_substitutions(ns.substitution))
            allocated_id, allocated_ns, arena_sim, arena_physics, render_period, physics_dt, ros_dt = _allocate_env(requested, ns_val)
            if sim_val and sim_val != arena_sim:
                raise RuntimeError(f"sim:={sim_val} requested but the arena runtime is running {arena_sim}; shut down the runtime or omit sim:=")
            if physics_val and physics_val != arena_physics:
                raise RuntimeError(f"sim.physics:={physics_val} requested but the arena runtime is running {arena_physics}, shut down the runtime or omit sim.physics:=")
        return _build_env_actions(allocated_id, allocated_ns, arena_sim, arena_physics, render_period, *_loop_dts(physics_dt, ros_dt), context)

    def _aliases(context: launch.LaunchContext) -> None:
        deprecated_launch_args(context)

    return launch.LaunchDescription(
        [
            OpaqueFunction(function=_aliases),
            *ld_items,
            SetGlobalLogLevelAction(log_level.substitution),
            OpaqueFunction(function=_make_env),
        ]
    )


if __name__ == "__main__":
    generate_launch_description()
