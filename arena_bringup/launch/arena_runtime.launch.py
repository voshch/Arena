import os

import launch
import launch.event_handlers
import launch_ros.actions
from arena_bringup.actions import IsolatedGroupAction, fail_without
from arena_bringup.defaults import SIM_ORDER, THEMES, anon_arg, default_physics, default_sim, gz_discovery_env, render_slot, unused_options
from arena_bringup.extensions.NodeLogLevelExtension import SetGlobalLogLevelAction
from arena_bringup.substitutions import deprecated_launch_args
from arena_rclpy_mixins.launch_argument import LaunchArgument
from arena_rclpy_mixins.stop_budget import launch_sigterm_timeout, parent_teardown_timeout_s
from arena_simulation_setup import params as world_params
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

_LOOP_KEYS = ('sim.dt', 'sim.dt.physics', 'sim.dt.render', 'sim.dt.ros')
_RUNTIME_OWNED = frozenset(
    {
        'anon',
        'log_level',
        'sim',
        'sim.flatsim.dynamics',
        'sim.flatsim.physics',
        'sim.isaac.physics',
        'sim.isaac.render.sync',
        'sim.isaac.render.write',
        'sim.physics',
        'sim.render.shared',
        'sim.render.slot',
        *_LOOP_KEYS,
        'sim.viewport.resolution',
        *(f'sim.isaac.viewport.{k}' for k in ('preset', 'scale', 'dlss', 'lighting', 'overlays', 'ceilings')),
        'use_sim_time',
        'viz.theme',
        'world',
        'headless',
        'lockstep',
        'lockstep.channels',
        'lockstep.rtf',
        'lockstep.paused',
        'lockstep.exact.ticks',
        'env.bootstrap_timeout',
        'env.heartbeat_timeout',
    }
)


def _gz_env(context: launch.LaunchContext) -> list[launch.Action]:
    env = gz_discovery_env(int(os.environ.get('ROS_DOMAIN_ID', '0')), context.launch_configurations.get('sim.render.shared', ''))
    return [launch.actions.SetEnvironmentVariable(k, v) for k, v in env.items()]


def generate_launch_description():
    ld_items = []
    LaunchArgument.auto_append(ld_items)

    log_level = LaunchArgument(
        name='log_level',
        default_value='warn',
        description='Per-node log level.',
    )

    sim = LaunchArgument(
        name='sim',
        default_value=default_sim(),
        description=f'simulator to see: window, cameras and every other visual sensor, default: arena settings sim, else the first installed of {", ".join(s.value for s in SIM_ORDER)}, else dummy',
    )

    LaunchArgument(
        name='sim.physics',
        default_value='',
        description='Simulator that runs the physics, the clock, odometry, contacts and IMUs. Empty = mujoco under sim:=isaac and sim:=gazebo when installed, else the same as sim.',
    )

    render_shared = LaunchArgument(
        name='sim.render.shared',
        default_value='',
        description='ROS domain of a running physics-off Gazebo or Isaac Sim to show the envs in instead of starting one (empty = start one).',
    )

    LaunchArgument(
        name='sim.render.slot',
        default_value='',
        description='Index of this runtime on the shared renderer, distinct per runtime: env ids start at 100 x slot, world slots at 1 km x slot along y (empty = 0).',
    )

    use_sim_time = LaunchArgument(
        name='use_sim_time',
        default_value='true',
        description='Use the simulation clock instead of wall time (false only for real robots).',
    )

    world = LaunchArgument(
        name='world',
        default_value='map_empty',
        description='World for the simulator to load.',
    )

    headless = LaunchArgument(
        name='headless',
        default_value='False',
        description='true = hide the simulator GUI.',
    )

    anon = LaunchArgument(
        name='anon',
        default_value=anon_arg(),
        choices=['true', 'false'],
        description="true = windows without Arena's name, logo and colors, default: arena settings anon.",
    )
    theme = LaunchArgument(
        name='viz.theme',
        default_value='auto',
        choices=list(THEMES),
        description='dark or light windows, auto = arena settings theme, else dark.',
    )

    for param in (world_params.WORLD_LIGHTING, world_params.WORLD_LEVELS, world_params.KG_DERIVE):
        LaunchArgument.from_param(param, keep_default=True)

    LaunchArgument(
        name='record.dir',
        default_value='',
        description='Episode recording directory (empty = no recording).',
    )

    LaunchArgument(
        name='record.auto',
        default_value='true',
        description='Spawn the data recorder per env when record.dir is set.',
    )

    LaunchArgument(
        name='record.mode',
        default_value='',
        description='Recording mode override: parquet, hybrid, or mcap (empty = data_recorder_config.yaml).',
    )

    LaunchArgument(
        name='record.mcap_on_failure',
        default_value='',
        description='Keep the raw recording of episodes that did not end in SUCCESS or SKIPPED, in parquet and hybrid mode (true/false; empty = data_recorder_config.yaml).',
    )

    LaunchArgument(
        name='record.topics',
        default_value='',
        description="Rules choosing the recorded topics, separated by commas, the last match deciding: '^' excludes, then a topic glob and/or a [type] glob, such as '^[*Image],**/scan'. Quote the value. Presets: metrics, all (empty = all, the default topics).",
    )

    for key, description in (
        ('sim.dt', 'Period in seconds of every simulator loop a sim.dt.<loop> key leaves empty. Empty keeps the simulator defaults, 0 is an error.'),
        ('sim.dt.physics', 'Physics step of the simulator that runs the physics in seconds, empty = sim.dt. 0 is an error.'),
        ('sim.dt.render', 'Render frame period of the simulator you see in seconds (camera frames), empty = sim.dt, 0 = every physics step, or the render default with another sim.physics.'),
        ('sim.dt.ros', 'Period in seconds of /clock and the ROS exchange of the simulator (joint states, sensors, commands), empty = sim.dt, else 0.02, 0 = every physics step.'),
    ):
        LaunchArgument(name=key, default_value='', description=description)

    LaunchArgument(
        name='lockstep',
        default_value='true',
        description='Start the lockstep scheduler at bringup.',
    )

    LaunchArgument(
        name='lockstep.channels',
        default_value='',
        description="Extra lockstep channels, name|topic|type|period_s|role entries separated by semicolons, {env} expanded per env.",
    )

    LaunchArgument(
        name='lockstep.rtf',
        default_value='1',
        description='Target real-time factor of the lockstep scheduler (0 or empty = as fast as the gates allow).',
    )

    LaunchArgument(
        name='lockstep.paused',
        default_value='false',
        description='true = the lockstep scheduler comes up paused.',
    )

    LaunchArgument(
        name='lockstep.exact.ticks',
        default_value='true',
        description='true = no step runs past a due tick of a channel registered as exact (learned planner ticks, plan requests), false = steps may pass one.',
    )

    LaunchArgument(
        name='env.bootstrap_timeout',
        default_value='',
        description='Seconds an env may take to become ready before eviction. Empty = node default.',
    )

    LaunchArgument(
        name='env.heartbeat_timeout',
        default_value='',
        description='Seconds of heartbeat silence before a ready env is evicted. Empty = node default.',
    )

    launch_sim = launch.actions.IncludeLaunchDescription(
        PathJoinSubstitution(
            [
                FindPackageShare('arena_bringup'),
                'launch',
                'simulator',
                'sim',
                'sim.launch.py',
            ]
        ),
        launch_arguments={
            **use_sim_time.dict,
            **sim.dict,
            **world.dict,
            'headless': headless.substitution,
            'anon': anon.substitution,
            'theme': theme.substitution,
            'sim.physics': launch.substitutions.LaunchConfiguration('sim.physics'),
            'sim.render.shared': render_shared.substitution,
            'sim.isaac.render.sync': launch.substitutions.LaunchConfiguration('sim.isaac.render.sync', default='false'),
            'sim.isaac.render.write': launch.substitutions.LaunchConfiguration('sim.isaac.render.write', default='fabric'),
        }.items(),
    )

    world_generator_node = launch_ros.actions.Node(
        package='arena_simulation_setup',
        executable='world_generator',
        name='world_generator',
        output='screen',
    )

    given_args: dict[str, str] = {}

    def _aliases(context: launch.LaunchContext) -> None:
        deprecated_launch_args(context)
        given_args.update(context.launch_configurations)

    def _check_recording(context: launch.LaunchContext) -> None:
        if mode := context.launch_configurations['record.mode']:
            from arena_evaluation.ingestion.topics import parse_recording_mode

            parse_recording_mode(mode)
        if rules := context.launch_configurations['record.topics']:
            from arena_evaluation.ingestion.rule_check import refuse_rules

            refuse_rules(rules, given_args.get('robot', ''))

    def _resolve_physics(context: launch.LaunchContext) -> None:
        configs = context.launch_configurations
        sim = configs['sim']
        given = configs['sim.physics']
        physics = configs['sim.physics'] = given or default_physics(sim)
        if not given and physics != sim:
            launch.logging.get_logger('arena').info(f'sim:={sim} shows the world, {physics} runs the physics. sim.physics:={sim} runs both in {sim}')
        for option, why in unused_options((key for key, value in given_args.items() if value), sim, physics).items():
            launch.logging.get_logger('arena').warning(f'{option}:={given_args[option]} has no effect under sim:={sim} sim.physics:={physics}, {why}')

    def _arena_runtime_node(context: launch.LaunchContext) -> list[launch.Action]:
        env_args = [f'{k}:={v}' for k, v in given_args.items() if k not in _RUNTIME_OWNED]
        params: dict = {'sim': sim.substitution, 'sim.physics': context.launch_configurations['sim.physics']}
        params.update({key: float(value) for key in _LOOP_KEYS if (value := context.launch_configurations.get(key, ''))})
        if context.launch_configurations.get('sim.render.shared', ''):
            params['sim.render.slot'] = render_slot(context.launch_configurations.get('sim.render.slot', ''))
        if isaac_physics := context.launch_configurations.get('sim.isaac.physics', ''):
            params['sim.isaac.physics'] = isaac_physics
        if env_args:
            params['env_args'] = env_args
        if context.launch_configurations.get('lockstep', 'false').lower() in ('true', '1'):
            params['lockstep.autostart'] = True
        channels = [c for c in context.launch_configurations.get('lockstep.channels', '').split(';') if c]
        if channels:
            params['lockstep.channels'] = channels
        if rtf := context.launch_configurations.get('lockstep.rtf', ''):
            params['lockstep.target_rtf'] = float(rtf)
        params['lockstep.paused'] = context.launch_configurations.get('lockstep.paused', 'true').lower() in ('true', '1')
        params['lockstep.exact.ticks'] = context.launch_configurations.get('lockstep.exact.ticks', 'true').lower() in ('true', '1')
        if bootstrap_timeout := context.launch_configurations.get('env.bootstrap_timeout', ''):
            params['bootstrap_timeout_sec'] = float(bootstrap_timeout)
        if heartbeat_timeout := context.launch_configurations.get('env.heartbeat_timeout', ''):
            params['heartbeat_timeout_sec'] = float(heartbeat_timeout)
        arena_runtime_node = launch_ros.actions.Node(
            package='arena_runtime',
            executable='arena_runtime_node',
            name='arena',
            namespace='',
            output='screen',
            sigterm_timeout=launch_sigterm_timeout(parent_teardown_timeout_s()),
            parameters=[params],
        )
        return [
            arena_runtime_node,
            launch.actions.RegisterEventHandler(
                launch.event_handlers.OnProcessExit(
                    target_action=arena_runtime_node,
                    on_exit=fail_without,
                )
            ),
        ]

    return launch.LaunchDescription(
        [
            launch.actions.OpaqueFunction(function=_aliases),
            launch.actions.OpaqueFunction(function=_gz_env),
            *ld_items,
            launch.actions.OpaqueFunction(function=_check_recording),
            SetGlobalLogLevelAction(log_level.substitution),
            launch.actions.OpaqueFunction(function=_resolve_physics),
            IsolatedGroupAction([launch_sim]),
            world_generator_node,
            launch.actions.OpaqueFunction(function=_arena_runtime_node),
        ]
    )


if __name__ == '__main__':
    generate_launch_description()
