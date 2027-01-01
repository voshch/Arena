import atexit
import contextlib
import ctypes
import importlib.util
import itertools
import os
import pathlib
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, SomeSubstitutionsType
from launch.actions import ExecuteProcess, GroupAction, LogInfo, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.substitutions import PathJoinSubstitution

from arena_bringup.actions import NeededProcess, gz_services_bridge
from arena_bringup.defaults import THEMES, anon_arg, gz_discovery_env, resolve_theme
from arena_bringup.future import IfElseSubstitution, PythonExpression  # noqa
from arena_bringup.gazebo_gui import fixed_viewport_config, parse_resolution, window_config
from arena_bringup.reaper import descendants
from arena_rclpy_mixins.launch_argument import LaunchArgument

# Appended to gz's default gui.config so the ViewportCamera GUI plugin loads
# alongside the stock GUI (see _render_gui_config).
_VIEWPORT_GUI_PLUGIN = """\
<plugin filename="ViewportCamera" name="Arena viewport camera">
  <gz-gui>
    <title>Viewport camera</title>
    <property type="bool" key="showTitleBar">true</property>
    <property type="string" key="state">docked</property>
  </gz-gui>
</plugin>
"""


_PHYSICS_SYSTEMS = ('CarryWeld', 'ClockPublisher', 'ObjectPoses', 'RobotTeleport', 'gz-sim-physics-system', 'gz-sim-contact-system', 'gz-sim-imu-system')


def _prune_dead_ament_prefixes() -> None:
    """Drop AMENT_PREFIX_PATH entries whose package-index markers all dangle."""
    prefixes = [p for p in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep) if p]
    kept: list[str] = []

    for prefix in prefixes:
        index = os.path.join(prefix, 'share', 'ament_index', 'resource_index', 'packages')
        try:
            entries = os.listdir(index)
        except OSError:
            kept.append(prefix)
            continue
        if not entries or any(os.path.isfile(os.path.join(index, name)) for name in entries):
            kept.append(prefix)

    if len(kept) != len(prefixes):
        os.environ['AMENT_PREFIX_PATH'] = os.pathsep.join(kept)


_VGLRUN = '/opt/VirtualGL/bin/vglrun'
_GLXINFO = '/opt/VirtualGL/bin/glxinfo'
_VGL = [_VGLRUN, '-d', 'egl']
_XVFB_TIMEOUT = 10.0
_PR_SET_PDEATHSIG = 1
_GZ_STOP_S = 15.0
"""Time `gz sim` gets to stop: it gives its window 5 s and then its server 5 s, longer on a busy core, before it kills them."""
_SOFTWARE_RENDERERS = ('llvmpipe', 'softpipe', 'swrast')


def _renderer(prefix: list[str]) -> str:
    """GL renderer string the display gives a window, empty when GL fails."""
    try:
        out = subprocess.run([*prefix, _GLXINFO, '-B'], capture_output=True, text=True, timeout=20, check=False).stdout
    except subprocess.TimeoutExpired:
        return ''
    match = re.search(r'OpenGL renderer string: (.*)', out)
    return match.group(1) if match else ''


def _software(renderer: str) -> bool:
    return any(name in renderer for name in _SOFTWARE_RENDERERS)


def _gpu_renderer() -> str:
    """GPU renderer VirtualGL gives the GUI when the display renders GL in software, else empty."""
    if not os.environ.get('DISPLAY') or not os.path.exists(_VGLRUN):
        return ''
    if not _software(_renderer([])):
        return ''
    renderer = _renderer(_VGL)
    return '' if _software(renderer) else renderer


def _detach_until_parent_dies() -> None:
    """Leave the launch's session, so a terminal Ctrl-C passes this process by, and end with the launch."""
    os.setsid()
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


def _stop_window_with(gazebo: ExecuteProcess) -> RegisterEventHandler:
    """SIGINT to what gazebo started as the launch stops: gz waits for its window to close and never tells it."""

    def interrupt(_context) -> None:
        if gazebo.process_details is None:
            return
        for pid in descendants(gazebo.process_details['pid']):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGINT)

    return RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=interrupt)]))


def _private_display() -> str:
    """A display of an Xvfb this launch starts and ends at exit."""
    xvfb = shutil.which('Xvfb')
    if xvfb is None:
        raise RuntimeError("headless gazebo renders with ogre and needs an X display, but DISPLAY is empty and Xvfb is not installed")
    read, write = os.pipe()
    server = subprocess.Popen([xvfb, '-displayfd', str(write), '-screen', '0', '640x480x24', '-nolisten', 'tcp', '-nolisten', 'unix'], pass_fds=(write,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=_detach_until_parent_dies)
    os.close(write)
    atexit.register(server.terminate)
    with os.fdopen(read) as announced:
        number = announced.readline().strip() if select.select([announced], [], [], _XVFB_TIMEOUT)[0] else ''
    if not number:
        raise RuntimeError(f"Xvfb served no display within {_XVFB_TIMEOUT:.0f} s")
    return f":{number}"


_EGL_PROBE = """
import ctypes as c
egl = c.CDLL('libEGL.so.1')
egl.eglGetProcAddress.restype = c.c_void_p
query = c.CFUNCTYPE(c.c_uint, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))(egl.eglGetProcAddress(b'eglQueryDevicesEXT'))
display = c.CFUNCTYPE(c.c_void_p, c.c_uint, c.c_void_p, c.c_void_p)(egl.eglGetProcAddress(b'eglGetPlatformDisplayEXT'))
egl.eglQueryString.restype, egl.eglQueryString.argtypes = c.c_char_p, [c.c_void_p, c.c_int]
devices, count = (c.c_void_p * 16)(), c.c_int()
query(16, devices, c.byref(count))
displays = [d for device in devices[: count.value] if (d := display(0x313F, device, None))]
raise SystemExit(not any(egl.eglInitialize(c.c_void_p(d), None, None) and egl.eglQueryString(d, 0x3053) == b'NVIDIA' for d in displays))
"""


def _egl_renders() -> bool:
    """Whether EGL opens the NVIDIA GPU, which ogre2 needs to render headless."""
    try:
        return subprocess.run([sys.executable, '-c', _EGL_PROBE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _select_render_engine() -> str:
    """ogre2 renders PBR materials but needs a real GL device; ogre1 is the software-safe fallback.
    Forced-software GL (LIBGL_ALWAYS_SOFTWARE) segfaults ogre2's GL3Plus backend, so it pins ogre1."""
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE", "0").lower() in ("1", "true"):
        return "ogre"
    try:
        subprocess.run(["nvidia-smi"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    except Exception:
        return "ogre"
    return "ogre2"


def generate_launch_description():

    _prune_dead_ament_prefixes()

    use_sim_time = LaunchArgument(
        "use_sim_time",
        default_value='True',
        description="Use the sim clock.",
    )

    world = LaunchArgument(
        "world",
        default_value='',
        description="World name.",
    )

    headless = LaunchArgument(
        'headless',
        description='true = run the gz-sim server without the GUI.',
    )

    anon = LaunchArgument(
        'anon',
        default_value=anon_arg(),
        choices=['true', 'false'],
        description="true = a window without Arena's name and colors.",
    )

    theme = LaunchArgument(
        'theme',
        default_value='auto',
        choices=list(THEMES),
        description='A dark or light window, auto = arena settings theme, else dark.',
    )

    viewport_resolution = LaunchArgument(
        'viewport.resolution',
        default_value='',
        description='3D view size of the GUI, WxH: drops the docked panels and sizes the window to fit. Empty keeps the stock layout.',
    )

    # Injects PedSkeletonPlugin into the world SDF so gpu_lidar perceives
    # articulated pedestrians. ped_skeleton_enabled:=false to disable.
    ped_skeleton_enabled = LaunchArgument(
        'ped_skeleton_enabled',
        default_value='true',
        description='Enable pedestrian skeletal articulation plugin (PedSkeletonPlugin)',
    )

    render_only = LaunchArgument(
        'render_only',
        default_value='false',
        choices=['true', 'false'],
        description='true = show the physics of another simulator, with none and no clock here.',
    )

    # Set environment variables
    package_root = get_package_share_directory('arena_bringup')
    ss_root = get_package_share_directory('arena_simulation_setup')
    robots_root = get_package_share_directory('arena_robots')

    # Set paths for Gazebo, Physics Engine, and Resource

    # GZ_CONFIG_PATHS = [
    #     # os.path.join(get_package_share_directory('gz-sim10'), "gz"),
    #     # os.path.join(workspace_root, 'install', 'gz-tools2', 'share', 'gz'),
    # ]

    # GZ_SIM_PHYSICS_ENGINE_PATH = os.path.join(
    #     workspace_root, "build", "gz-physics7"
    # )

    staging_path = os.path.join(package_root, '..', 'staging')
    os.makedirs(staging_path, exist_ok=True)

    from arena_simulation_setup.staging import stage
    try:
        stage(staging_path)
    except Exception as exc:
        print(f'[gazebo.launch] model staging failed: {exc}', file=sys.stderr)

    GZ_SIM_RESOURCE_PATHS = [
        os.path.join(staging_path),
        robots_root,
        os.path.dirname(robots_root),
        os.path.join(ss_root, "assets", "Common", "Human", "arenian", "arenian.sdf"),
        os.path.join(ss_root, "assets", "Common", "Human", "arenian"),
    ]

    deps_file = os.path.join(staging_path, 'deps')
    if os.path.isfile(deps_file):
        with open(deps_file) as f:
            deps = f.readlines()
            for package in itertools.chain(deps, ('arena_simulation_setup',)):
                try:
                    package_path = get_package_share_directory(package.strip())
                    GZ_SIM_RESOURCE_PATHS.append(os.path.join(package_path, '..'))
                except BaseException:
                    pass

    GZ_SIM_RESOURCE_PATHS = [os.path.normpath(path) for path in GZ_SIM_RESOURCE_PATHS]

    for root, dirs, files in os.walk(os.path.join(ss_root, "gazebo_models")):
        for dir_name in dirs:
            if 'hospital' in dir_name.lower():
                GZ_SIM_RESOURCE_PATHS.append(os.path.join(root, dir_name))

    GZ_SIM_RESOURCE_PATHS_COMBINED = ":".join(GZ_SIM_RESOURCE_PATHS)

    # Update environment variables
    model_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    if model_path:
        GZ_SIM_RESOURCE_PATHS_COMBINED = f"{model_path}:{GZ_SIM_RESOURCE_PATHS_COMBINED}"
    os.environ["GZ_SIM_RESOURCE_PATH"] = GZ_SIM_RESOURCE_PATHS_COMBINED
    os.environ["GAZEBO_MODEL_PATH"] = GZ_SIM_RESOURCE_PATHS_COMBINED
    # os.environ["GZ_SIM_PHYSICS_ENGINE_PATH"] = GZ_SIM_PHYSICS_ENGINE_PATH

    desired_world = PathJoinSubstitution([
        ss_root,
        "worlds",
        world.substitution,
        "worlds",
        PythonExpression(['"', world.substitution, '.world"']),
    ])

    world_path = IfElseSubstitution(
        condition=PythonExpression(['not os.path.isfile("', desired_world, '")'], python_modules=['os']),
        if_value=PathJoinSubstitution([
            package_root,
            'configs',
            'gazebo',
            'empty.sdf',
        ]),
        else_value=desired_world,
    )

    def _load_render_engine_at_start(world_sdf_path: str) -> None:
        """Add the lidar nobody reads to the world SDF in place, gz loads its render engine once a sensor exists."""
        tree = ET.parse(world_sdf_path)
        world_el = tree.getroot().find('world')
        model_el = ET.parse(os.path.join(package_root, 'configs', 'gazebo', 'render_engine.sdf')).getroot().find('model')
        if world_el is None or model_el is None:
            raise RuntimeError(f'{world_sdf_path} holds no world or render_engine.sdf no model')
        world_el.append(model_el)
        tree.write(world_sdf_path, xml_declaration=True, encoding='utf-8')

    def _render_only_world(world_sdf_path: str) -> None:
        """Strip the physics of the world SDF in place, it then steps once per pose packet."""
        tree = ET.parse(world_sdf_path)
        world_el = tree.getroot().find('world')
        if world_el is None:
            raise RuntimeError(f'{world_sdf_path} holds no world')
        for plugin_el in world_el.findall('plugin'):
            if plugin_el.get('filename') in _PHYSICS_SYSTEMS:
                world_el.remove(plugin_el)
        for physics_el in world_el.findall('physics'):
            world_el.remove(physics_el)
        physics_el = ET.SubElement(world_el, 'physics', name='physics', type='ignored')
        ET.SubElement(physics_el, 'max_step_size').text = '0.001'
        ET.SubElement(physics_el, 'real_time_factor').text = '0'
        ET.SubElement(ET.SubElement(world_el, 'gz:policies'), 'include_server_config_plugins').text = 'false'
        ET.SubElement(world_el, 'plugin', filename='RenderPoses', name='arena_gz_plugins::RenderPoses')
        tree.write(world_sdf_path, xml_declaration=True, encoding='utf-8')

    def _inject_world_plugins(world_sdf_path: str, enabled: bool) -> str:
        """Path of a temp copy of the world SDF with ClockPublisher, CarryWeld, ObjectPoses, RobotTeleport and, when enabled, PedSkeletonPlugin in its <world>."""
        tree = ET.parse(world_sdf_path)
        root = tree.getroot()
        world_el = root.find('world')
        if world_el is None:
            raise RuntimeError(f"{world_sdf_path} has no <world>")

        clock_el = ET.SubElement(world_el, 'plugin')
        clock_el.set('filename', 'ClockPublisher')
        clock_el.set('name', 'arena_gz_plugins::ClockPublisher')
        carry_el = ET.SubElement(world_el, 'plugin')
        carry_el.set('filename', 'CarryWeld')
        carry_el.set('name', 'arena_gz_plugins::CarryWeld')
        ET.SubElement(world_el, 'plugin', filename='ObjectPoses', name='arena_gz_plugins::ObjectPoses')
        ET.SubElement(world_el, 'plugin', filename='RobotTeleport', name='arena_gz_plugins::RobotTeleport')
        if enabled:
            plugin_el = ET.SubElement(world_el, 'plugin')
            plugin_el.set('filename', 'PedSkeletonPlugin')
            plugin_el.set('name', 'arena_gz_plugins::PedSkeletonPlugin')
            enabled_el = ET.SubElement(plugin_el, 'enabled')
            enabled_el.text = 'true'
            ET.SubElement(plugin_el, 'topic_suffix').text = '/sim_peds'

        tmp = tempfile.NamedTemporaryFile(
            mode='wb', suffix='.sdf', delete=False,
            prefix='arena_world_',
        )
        tree.write(tmp, xml_declaration=True, encoding='utf-8')
        tmp.close()
        return tmp.name

    def _world_declares_lights(world_name: str, lighting: str) -> bool:
        """True when any level or zone of the named world declares a light under the world.lighting mode."""
        from arena_simulation_setup.tree.World import WorldIdentifier

        try:
            description = WorldIdentifier(world_name).resolve_sync().load(validate=False)
        except Exception as exc:
            print(f'[gazebo.launch] light check of world {world_name!r} failed: {exc}', file=sys.stderr)
            return False
        return any(
            level.lights or any(zone.ceiling is not None and zone.ceiling.lights is not None for zone in level.zones)
            for level in (level.with_lighting(lighting) for level in description.levels.values())
        )

    def _darken_scene(world_sdf_path: str) -> str:
        """Return a world SDF whose scene adds no ambient, sky or background light."""
        tree = ET.parse(world_sdf_path)
        scene = tree.getroot().find('world/scene')
        if scene is None:
            return world_sdf_path
        ambient = scene.find('ambient')
        if ambient is None:
            ambient = ET.SubElement(scene, 'ambient')
        ambient.text = '0 0 0 1'
        background = scene.find('background')
        if background is None:
            background = ET.SubElement(scene, 'background')
        background.text = '0 0 0 1'
        sky = scene.find('sky')
        if sky is not None:
            scene.remove(sky)
        tmp = tempfile.NamedTemporaryFile(mode='wb', suffix='.sdf', delete=False, prefix='arena_world_lit_')
        tree.write(tmp, xml_declaration=True, encoding='utf-8')
        tmp.close()
        return tmp.name

    def _render_gui_config(engine: str, resolution: str, branded: bool, theme: str) -> str:
        """Render a --gui-config temp file from the user's own ~/.gz layout (else the
        stock config) with the engine pinned, the ViewportCamera plugin ensured and, when branded, Arena's title and the colors of theme."""
        user_config = os.path.join(os.path.expanduser('~'), '.gz', 'sim', '10', 'gui.config')
        checked_in_config = os.path.join(package_root, 'configs', 'gazebo', 'gui.config')
        base = user_config if os.path.isfile(user_config) else checked_in_config
        try:
            with open(base) as f:
                content = f.read()
        except Exception as exc:
            print(f'[gazebo.launch] gui.config read failed ({base}): {exc}', file=sys.stderr)
            content = ''
        # The default pins ogre2, so match it to the engine actually selected.
        content = re.sub(r'<engine>[^<]*</engine>', f'<engine>{engine}</engine>', content)
        if resolution:
            content = fixed_viewport_config(content, parse_resolution(resolution))
        elif 'Arena viewport camera' not in content:
            # gz config is a flat list of top-level elements, so append the plugin verbatim.
            content = content.rstrip() + '\n\n' + _VIEWPORT_GUI_PLUGIN.strip() + '\n'
        content = window_config(content, branded, theme)
        tmp = tempfile.NamedTemporaryFile(
            mode='w', suffix='.config', delete=False, prefix='arena_gui_',
        )
        tmp.write(content)
        tmp.close()
        return tmp.name

    def _launch_gazebo(context, *args, **kwargs):
        resolved_world = context.perform_substitution(world_path)
        headless_val = context.perform_substitution(headless.substitution)
        skeleton_val = context.perform_substitution(ped_skeleton_enabled.substitution)
        skeleton_on = skeleton_val.lower() not in ('false', '0')
        if _world_declares_lights(context.perform_substitution(world.substitution), context.launch_configurations.get('world.lighting', 'authored') or 'authored'):
            resolved_world = _darken_scene(resolved_world)
        resolved_world = _inject_world_plugins(resolved_world, skeleton_on)
        atexit.register(pathlib.Path(resolved_world).unlink, missing_ok=True)
        engine = _select_render_engine()
        gz_args = resolved_world + f" -r --render-engine {engine}"
        gpu = ''
        display = ''
        if headless_val.lower() in ("true", "1"):
            gz_args += " -s"
            if engine == "ogre2":
                gz_args += " --headless-rendering"
                if _egl_renders():
                    _load_render_engine_at_start(resolved_world)
            elif not os.environ.get('DISPLAY'):
                display = _private_display()
        else:
            gz_args += f" --gui-config {_render_gui_config(engine, context.perform_substitution(viewport_resolution.substitution), context.perform_substitution(anon.substitution) == 'false', resolve_theme(context.perform_substitution(theme.substitution)))}"
            if engine == "ogre2":
                gpu = _gpu_renderer()
        if context.perform_substitution(render_only.substitution) == 'true':
            _render_only_world(resolved_world)
        gz_launch_path = os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        gz_launch_spec = importlib.util.spec_from_file_location('ros_gz_sim_gz_sim_launch', gz_launch_path)
        if gz_launch_spec is None or gz_launch_spec.loader is None:
            raise RuntimeError(f"cannot load {gz_launch_path}")
        gz_launch = importlib.util.module_from_spec(gz_launch_spec)
        gz_launch_spec.loader.exec_module(gz_launch)
        model_paths, plugin_paths = gz_launch.GazeboRosPaths.get_paths()
        gz_env: dict[SomeSubstitutionsType, SomeSubstitutionsType] = {
            'GZ_SIM_SYSTEM_PLUGIN_PATH': os.pathsep.join(
                [os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', ''), os.environ.get('LD_LIBRARY_PATH', ''), plugin_paths]
            ),
            'GZ_SIM_RESOURCE_PATH': os.pathsep.join([os.environ.get('GZ_SIM_RESOURCE_PATH', ''), model_paths]),
            **({'DISPLAY': display} if display else {}),
        }
        gz_bin = shutil.which('gz')
        if gz_bin is None:
            raise RuntimeError("gz not found on PATH")
        gz_args += ' --wait-for-assets'
        gz_server = NeededProcess(
            cmd=[*(_VGL if gpu else []), 'ruby', gz_bin, 'sim', *shlex.split(gz_args)],
            name='gazebo',
            output='screen',
            additional_env=gz_env,
            sigterm_timeout=str(_GZ_STOP_S),
        )
        return [
            LogInfo(msg=f"gazebo render engine: {engine} (ogre2 = PBR/textures, needs GPU)"),
            *([LogInfo(msg=f"display renders GL in software, gazebo goes through VirtualGL on {gpu}")] if gpu else []),
            *([LogInfo(msg=f"no display for headless ogre, gazebo renders on Xvfb {display}")] if display else []),
            gz_server,
            _stop_window_with(gz_server),
        ]

    gazebo = OpaqueFunction(function=_launch_gazebo)

    services_bridge = gz_services_bridge()
    domain = os.environ.get('ROS_DOMAIN_ID', '0')
    shared_env = gz_discovery_env(int(domain), domain) if os.environ.get('ARENA_RENDER_DOMAINS') else {}

    # Point gz-sim at <install>/lib so it can load PedSkeletonPlugin.
    try:
        arena_gz_plugins_lib = os.path.join(
            get_package_share_directory('arena_gz_plugins'), '..', '..', 'lib'
        )
        arena_gz_plugins_lib = os.path.normpath(arena_gz_plugins_lib)
    except Exception:
        arena_gz_plugins_lib = ''

    existing_plugin_path = os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', '')
    gz_plugin_path = (
        f"{arena_gz_plugins_lib}:{existing_plugin_path}"
        if arena_gz_plugins_lib and existing_plugin_path
        else (arena_gz_plugins_lib or existing_plugin_path)
    )

    # The ViewportCamera GUI plugin loads from the same <install>/lib via GZ_GUI_PLUGIN_PATH.
    existing_gui_plugin_path = os.environ.get('GZ_GUI_PLUGIN_PATH', '')
    gz_gui_plugin_path = (
        f"{arena_gz_plugins_lib}:{existing_gui_plugin_path}"
        if arena_gz_plugins_lib and existing_gui_plugin_path
        else (arena_gz_plugins_lib or existing_gui_plugin_path)
    )

    # Return the LaunchDescription with all the nodes/actions

    return LaunchDescription(
        [
            use_sim_time,
            world,
            headless,
            anon,
            theme,
            viewport_resolution,
            ped_skeleton_enabled,
            render_only,
            # SetEnvironmentVariable(
            #     "GZ_SIM_PHYSICS_ENGINE_PATH", GZ_SIM_PHYSICS_ENGINE_PATH
            # ),
            SetEnvironmentVariable(
                "GZ_SIM_RESOURCE_PATH", GZ_SIM_RESOURCE_PATHS_COMBINED
            ),
            SetEnvironmentVariable(
                "GZ_SIM_SYSTEM_PLUGIN_PATH", gz_plugin_path
            ),
            SetEnvironmentVariable(
                "GZ_GUI_PLUGIN_PATH", gz_gui_plugin_path
            ),
            GroupAction([SetEnvironmentVariable(name, value) for name, value in shared_env.items()], condition=IfCondition(render_only.substitution), scoped=False),
            gazebo,
            # robot_state_publisher,
            # joint_state_publisher,
            # spawn_robot,
            # IncludeLaunchDescription(
            #     PythonLaunchDescriptionSource(random_spawn_launch_file),
            #     condition=IfCondition(random_spawn_test),
            # ),
            GroupAction([services_bridge], condition=IfCondition(render_only.substitution)),
        ]
    )


if __name__ == "__main__":
    generate_launch_description()
