import re
import typing
from collections.abc import Mapping

import launch
import launch.event_handlers
import launch.events.process
import launch.launch_description_source
import launch_ros.actions


class IsolatedGroupAction(launch.actions.GroupAction):
    def __init__(self, actions: typing.Iterable[launch.Action], *args: object, **kwargs: object) -> None:
        return super().__init__(
            (
                launch.actions.PushEnvironment(),
                launch.actions.PushLaunchConfigurations(),
                *actions,
                launch.actions.PopLaunchConfigurations(),
                launch.actions.PopEnvironment(),
            ),
            *args,
            **kwargs,
        )


class _ClearLaunchConfigurations(launch.Action):
    def execute(self, context: launch.LaunchContext) -> None:
        remaps = context.launch_configurations.get('ros_remaps')
        context.launch_configurations.clear()
        if remaps:
            context.launch_configurations['ros_remaps'] = list(remaps)
        return None


class IsolatedIncludeLaunchDescription(launch.Action):
    """IncludeLaunchDescription with symmetric LaunchConfiguration scope.

    Substitutions in `args` are resolved against the parent context first, then the live
    launch_configurations dict is cleared so the child sees only the resolved `args`, the
    parent's SetRemap rules, and its own DeclareLaunchArgument defaults. Parent state is
    restored on exit. Use when the included launch reuses generic arg names (e.g.
    ``global_planner``) that would otherwise leak in from the parent context.
    """

    def __init__(
        self,
        source: launch.LaunchDescriptionSource | launch.SomeSubstitutionsType,
        *,
        args: Mapping[str, launch.SomeSubstitutionsType] | None = None,
    ) -> None:
        super().__init__()
        self._source = source
        self._args = dict(args) if args else {}

    def execute(self, context: launch.LaunchContext) -> list[launch.LaunchDescriptionEntity]:
        from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions

        resolved: dict[str, str] = {}
        for k, v in self._args.items():
            resolved[k] = v if isinstance(v, str) else perform_substitutions(context, normalize_to_list_of_substitutions(v))
        return [
            launch.actions.PushLaunchConfigurations(),
            _ClearLaunchConfigurations(),
            launch.actions.IncludeLaunchDescription(self._source, launch_arguments=list(resolved.items())),
            launch.actions.PopLaunchConfigurations(),
        ]


class IncludeLaunchDescriptionForward(launch.Action):
    """IncludeLaunchDescription that forwards every parent launch configuration to the child.

    `overrides` pin specific args (e.g. {'env.n': '0'}); they win over forwarded values.
    """

    def __init__(
        self,
        source: launch.launch_description_source.LaunchDescriptionSource,
        *,
        overrides: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._source = source
        self._overrides = dict(overrides) if overrides else {}

    def execute(self, context: launch.LaunchContext) -> list[launch.LaunchDescriptionEntity]:
        args = dict(context.launch_configurations)
        args.update(self._overrides)
        return [launch.actions.IncludeLaunchDescription(self._source, launch_arguments=args.items())]


def gz_services_bridge() -> launch_ros.actions.Node:
    """The ros_gz bridge of the gz world services through which the runtime spawns, removes, places and steps entities."""
    return launch_ros.actions.Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_services_bridge',
        output='screen',
        arguments=[
            '/world/default/create@ros_gz_interfaces/srv/SpawnEntity',
            '/world/default/remove@ros_gz_interfaces/srv/DeleteEntity',
            '/world/default/remove/blocking@ros_gz_interfaces/srv/DeleteEntity',
            '/world/default/set_pose@ros_gz_interfaces/srv/SetEntityPose',
            '/world/default/control@ros_gz_interfaces/srv/ControlWorld',
        ],
    )


def fail_without(event: launch.events.process.ProcessExited, context: launch.LaunchContext) -> None:
    """The `on_exit` of a process that never ends by itself: fail the launch, unless it is shutting down already."""
    if not context.is_shutdown:
        raise RuntimeError(f'{event.process_name} exited with code {event.returncode}')


class NeededProcess(launch.actions.ExecuteProcess):
    """A process that never ends by itself: when it does, the launch fails with its name, exit code and last errors."""

    _TAIL_CHARS = 20_000
    _LATE_OUTPUT_S = 0.5
    _ERROR = re.compile(r"error|fatal|abort|exception|fault|fail|unable|cannot|can't|couldn't|could not|what\(\)", re.IGNORECASE)
    _LAUNCH_FAILED = re.compile(r"Caught exception in launch[^:]*: ")
    _RUBY_DUMP = "[BUG]"
    _STACK_FRAME = re.compile(r"#\d+ ")
    _COLOR = re.compile(r"\x1b\[[0-9;]*m")

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(on_exit=self._on_exit, **kwargs)
        self._tail = ""

    def execute(self, context: launch.LaunchContext) -> list[launch.LaunchDescriptionEntity] | None:
        context.register_event_handler(launch.event_handlers.OnProcessIO(target_action=self, on_stdout=self._note, on_stderr=self._note))
        return super().execute(context)

    def _note(self, event: launch.events.process.ProcessIO) -> None:
        self._tail = (self._tail + event.text.decode(errors="replace"))[-self._TAIL_CHARS :]

    def _on_exit(self, event: launch.events.process.ProcessExited, context: launch.LaunchContext) -> list[launch.LaunchDescriptionEntity] | None:
        if context.is_shutdown:
            return None
        return [launch.actions.TimerAction(period=self._LATE_OUTPUT_S, actions=[launch.actions.OpaqueFunction(function=self._fail, args=[event])])]

    def _fail(self, context: launch.LaunchContext, event: launch.events.process.ProcessExited) -> None:
        if not context.is_shutdown:
            errors = self.last_errors(self._tail)
            raise RuntimeError(f"{event.process_name} exited with code {event.returncode}" + (f" ({errors})" if errors else ""))

    @classmethod
    def last_errors(cls, output: str) -> str:
        """The failure a nested launch named, else the last three error lines, else the last three lines."""
        lines = [line.strip() for line in cls._COLOR.sub("", output).splitlines() if line.strip() and not cls._STACK_FRAME.match(line.strip())]
        for line in reversed(lines):
            if named := cls._LAUNCH_FAILED.search(line):
                return line[named.end() :]
        dump = next((index for index, line in enumerate(lines) if cls._RUBY_DUMP in line), len(lines))
        lines = lines[: dump + 1]
        return " | ".join(([line for line in lines if cls._ERROR.search(line)] or lines)[-3:])
