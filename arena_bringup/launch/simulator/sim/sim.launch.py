import os

import launch.actions
import launch.conditions
import launch.substitutions

import launch
import launch_ros.actions
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from arena_rclpy_mixins.launch_argument import LaunchArgument
from arena_bringup.substitutions import SelectAction

from arena_bringup.actions import NeededProcess, gz_services_bridge
from arena_bringup.constants import SimSimulator
from arena_bringup.defaults import available_sims, installed_features


def _require_flatsim(context: launch.LaunchContext) -> None:
    try:
        get_package_share_directory('flatsim')
    except PackageNotFoundError as exc:
        raise RuntimeError('sim:=flatsim needs the flatsim package, install it with `arena feature flatsim install`') from exc


def _require_split(context: launch.LaunchContext) -> None:
    configs = context.launch_configurations
    sim, physics = configs['sim'], configs['sim.physics']
    if configs.get('sim.render.shared', '') and (sim not in (SimSimulator.GAZEBO.value, SimSimulator.ISAAC.value) or physics != SimSimulator.MUJOCO.value):
        raise RuntimeError(f'sim.render.shared shows the envs in a shared physics-off gazebo or isaac, it needs sim:=gazebo or sim:=isaac with sim.physics:=mujoco, not sim:={sim} sim.physics:={physics}')
    if sim == physics:
        return
    if sim in (SimSimulator.DUMMY.value, SimSimulator.FLATSIM.value):
        raise RuntimeError(f'sim:={sim} shows nothing, so sim.physics:={physics} cannot drive it')
    if physics == SimSimulator.DUMMY.value:
        raise RuntimeError(f'sim.physics:=dummy has no physics to drive sim:={sim}')
    installed = installed_features(os.environ.get('INSTALLED', ''))
    for name in (sim, physics):
        if name not in available_sims(installed):
            raise RuntimeError(f'sim:={sim} sim.physics:={physics} needs {name}, install it with `arena feature {name} install`')


def generate_launch_description():

    ld = []
    LaunchArgument.auto_append(ld)

    use_sim_time = LaunchArgument(
        name='use_sim_time',
        description='Use the simulation clock instead of wall time.',
    )

    headless = LaunchArgument(
        name='headless',
        default_value='False',
        description='true = hide the simulator GUI.',
    )

    anon = LaunchArgument(
        name='anon',
        default_value='false',
        choices=['true', 'false'],
        description="true = a simulator window without Arena's name and colors.",
    )

    theme = LaunchArgument(
        name='theme',
        default_value='auto',
        choices=['auto', 'dark', 'light'],
        description='The look of the Gazebo window, auto = arena settings theme, else dark.',
    )

    physics = LaunchArgument(
        name='sim.isaac.physics',
        default_value='physx',
        choices=['physx', 'newton'],
        description='Physics engine of Isaac Sim.',
    )

    world = LaunchArgument(
        name='world',
        description='World for the simulator to load.',
    )

    dynamics = LaunchArgument(
        name='sim.flatsim.dynamics',
        default_value='rigid',
        choices=['rigid', 'kinematic'],
        description='How walls and obstacles act on a robot in flatsim.',
    )

    flatsim_physics = LaunchArgument(
        name='sim.flatsim.physics',
        default_value='auto',
        choices=['auto', 'box2d', 'warp', 'batch'],
        description='Physics engine of flatsim.',
    )

    viewport_resolution = LaunchArgument(
        name='sim.viewport.resolution',
        default_value='',
        description='Render size of the simulator viewport and its captures, WxH (Isaac also takes dynamic). Empty keeps the simulator default.',
    )

    viewport = {
        key: LaunchArgument(
            name=f'sim.isaac.viewport.{key}',
            default_value=default,
            description=description,
        )
        for key, default, description in (
            ('preset', 'photoreal', 'Base render preset: photoreal | boring. GUI only.'),
            ('scale', '', 'Viewport resolution scale factor. Empty keeps the preset value.'),
            ('dlss', '', 'DLSS mode: auto | quality | balanced | performance, dlaa for DLSS antialiasing at full resolution, or off for no DLSS. Empty keeps the preset value.'),
            ('lighting', '', 'Lighting rig: lights_off | camera_light | stage_lights | colored_lights | default | grey_studio. Empty keeps the preset value.'),
            ('overlays', '', 'Viewport overlays to show, comma list of axis,grid,bbox or none. Empty keeps the preset value.'),
            ('ceilings', '', 'Room ceilings: auto | on | off. Empty is auto, hidden so the GUI looks into the rooms from above unless the world declares lights.'),
        )
    }

    render_sync = LaunchArgument(
        name='sim.isaac.render.sync',
        default_value='false',
        choices=['true', 'false'],
        description='Isaac waits for each frame of another simulator\'s physics instead of pipelining two, halving the render throughput.',
    )

    render_write = LaunchArgument(
        name='sim.isaac.render.write',
        default_value='fabric',
        choices=['fabric', 'usd'],
        description='Where Isaac writes the poses of another simulator\'s physics, Fabric or the USD stage.',
    )

    launch_renderer = SelectAction(launch.substitutions.LaunchConfiguration('sim'))
    launch_renderer.add(
        SimSimulator.ISAAC.value,
        NeededProcess(
            name='isaac',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature isaac launch render_only:=true headless:='),
                headless.substitution,
                launch.substitutions.TextSubstitution(text=' log_level:='),
                launch.substitutions.LaunchConfiguration('log_level', default='debug'),
                launch.substitutions.TextSubstitution(text=' viewport.resolution:='),
                viewport_resolution.substitution,
                launch.substitutions.TextSubstitution(text=' render_sync:='),
                render_sync.substitution,
                launch.substitutions.TextSubstitution(text=' render_write:='),
                render_write.substitution,
                *(
                    sub
                    for key, arg in viewport.items()
                    for sub in (launch.substitutions.TextSubstitution(text=f' viewport.{key}:='), arg.substitution)
                ),
            ]],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='20'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='log',
        ),
    )

    launch_renderer.add(
        SimSimulator.MUJOCO.value,
        NeededProcess(
            name='mujoco',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature mujoco launch render_only:=true headless:='),
                headless.substitution,
                launch.substitutions.TextSubstitution(text=' log_level:='),
                launch.substitutions.LaunchConfiguration('log_level', default='info'),
                launch.substitutions.TextSubstitution(text=' ${1:+viewport.resolution:="$1"}'),
            ], 'mujoco', viewport_resolution.substitution],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='5'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='screen',
        ),
    )

    launch_renderer.add(
        SimSimulator.GAZEBO.value,
        NeededProcess(
            name='gazebo',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature gazebo launch render_only:=true use_sim_time:='),
                use_sim_time.substitution,
                launch.substitutions.TextSubstitution(text=' headless:='),
                headless.substitution,
                launch.substitutions.TextSubstitution(text=' anon:='),
                anon.substitution,
                launch.substitutions.TextSubstitution(text=' theme:='),
                theme.substitution,
                launch.substitutions.TextSubstitution(text=' world:='),
                world.substitution,
                launch.substitutions.TextSubstitution(text=' ${1:+viewport.resolution:="$1"}'),
            ], 'gazebo', viewport_resolution.substitution],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='20'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='log',
        ),
    )

    launch_simulator = SelectAction(launch.substitutions.LaunchConfiguration('sim.physics'))

    launch_simulator.add(
        SimSimulator.DUMMY.value,
        launch.actions.GroupAction([
            launch_ros.actions.Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                arguments=['--frame-id', 'map', '--child-frame-id', 'dummy'],
            ),
        ])
    )

    launch_simulator.add(SimSimulator.FLATSIM.value, launch.actions.OpaqueFunction(function=_require_flatsim))
    launch_simulator.add(
        SimSimulator.FLATSIM.value,
        NeededProcess(
            name='flatsim',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature flatsim launch dynamics:='),
                dynamics.substitution,
                launch.substitutions.TextSubstitution(text=' physics:='),
                flatsim_physics.substitution,
            ]],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='20'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='screen',
        )
    )

    launch_simulator.add(
        SimSimulator.GAZEBO.value,
        NeededProcess(
            name='gazebo',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature gazebo launch use_sim_time:='),
                use_sim_time.substitution,
                launch.substitutions.TextSubstitution(text=' headless:='),
                headless.substitution,
                launch.substitutions.TextSubstitution(text=' anon:='),
                anon.substitution,
                launch.substitutions.TextSubstitution(text=' theme:='),
                theme.substitution,
                launch.substitutions.TextSubstitution(text=' world:='),
                world.substitution,
                launch.substitutions.TextSubstitution(text=' ${1:+viewport.resolution:="$1"}'),
            ], 'gazebo', viewport_resolution.substitution],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='20'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='log',
        )
    )

    launch_simulator.add(
        SimSimulator.ISAAC.value,
        NeededProcess(
            name='isaac',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature isaac launch headless:='),
                headless.substitution,
                launch.substitutions.TextSubstitution(text=' log_level:='),
                launch.substitutions.LaunchConfiguration('log_level', default='debug'),
                launch.substitutions.TextSubstitution(text=' physics:='),
                physics.substitution,
                launch.substitutions.TextSubstitution(text=' viewport.resolution:='),
                viewport_resolution.substitution,
                *(
                    sub
                    for key, arg in viewport.items()
                    for sub in (launch.substitutions.TextSubstitution(text=f' viewport.{key}:='), arg.substitution)
                ),
            ]],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='20'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='log',
        )
    )

    launch_simulator.add(
        SimSimulator.MUJOCO.value,
        NeededProcess(
            name='mujoco',
            cmd=['bash', '-c', [
                launch.substitutions.TextSubstitution(text='exec env PYTHONPATH="${ARENA_DIR:?run source arena first}/_meta${PYTHONPATH:+:$PYTHONPATH}" python3 -m arena_cli feature mujoco launch headless:='),
                headless.substitution,
                launch.substitutions.TextSubstitution(text=' anon:='),
                anon.substitution,
                launch.substitutions.TextSubstitution(text=' viewport:='),
                launch.substitutions.LaunchConfiguration('sim.mujoco.viewport'),
                launch.substitutions.TextSubstitution(text=' log_level:='),
                launch.substitutions.LaunchConfiguration('log_level', default='info'),
                launch.substitutions.TextSubstitution(text=' ${1:+viewport.resolution:="$1"}'),
            ], 'mujoco', viewport_resolution.substitution],
            sigterm_timeout=launch.substitutions.LaunchConfiguration('sigterm_timeout', default='5'),
            sigkill_timeout=launch.substitutions.LaunchConfiguration('sigkill_timeout', default='5'),
            output='screen',
        )
    )

    split = launch.substitutions.NotEqualsSubstitution(launch.substitutions.LaunchConfiguration('sim'), launch.substitutions.LaunchConfiguration('sim.physics'))
    shared = launch.substitutions.NotEqualsSubstitution(launch.substitutions.LaunchConfiguration('sim.render.shared', default=''), '')

    window = launch.substitutions.AndSubstitution(launch.substitutions.AndSubstitution(split, launch.substitutions.NotSubstitution(shared)), launch.substitutions.NotSubstitution(headless.substitution))

    shared_services = gz_services_bridge()

    LaunchArgument(
        name='sim',
        choices=launch_simulator.keys,
        description='Simulator to see.',
    )

    LaunchArgument(
        name='sim.physics',
        choices=launch_simulator.keys,
        description='Simulator that runs the physics.',
    )

    ld = launch.LaunchDescription([
        *ld,
        launch.actions.OpaqueFunction(function=_require_split),
        launch.actions.GroupAction([launch_renderer], condition=launch.conditions.IfCondition(launch.substitutions.AndSubstitution(split, launch.substitutions.NotSubstitution(shared)))),
        launch.actions.GroupAction([shared_services], condition=launch.conditions.IfCondition(launch.substitutions.AndSubstitution(shared, launch.substitutions.EqualsSubstitution(launch.substitutions.LaunchConfiguration('sim'), SimSimulator.GAZEBO.value)))),
        launch.actions.SetLaunchConfiguration('sim.mujoco.viewport', launch.substitutions.NotSubstitution(window)),
        launch.actions.SetLaunchConfiguration('headless', 'true', condition=launch.conditions.IfCondition(split)),
        launch_simulator,
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
