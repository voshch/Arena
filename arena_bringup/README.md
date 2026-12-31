# arena_bringup

Top-level launch entry point for Arena, plus shared Python launch helpers,
task configs. Everything that ties together the simulator,
env node, and navigation stack lives here.

## Guides

- [Usage (BRINGUP.md)](BRINGUP.md) - minimum-viable invocations, common arg
  permutations, expected behavior.
- [Launch surface](launch/README.md) - full `arena_runtime.launch.py` argument table,
  top-level composition, and the `utils/` helpers.
- [Simulator dispatch](launch/simulator/sim/README.md) - `SelectAction`
  convention, per-sim subdirs (`gazebo/`, `isaac/`), adding a new simulator.
- Human simulator dispatch: see [`arena_runtime/arena_runtime/launch/human/README.md`](../arena_runtime/arena_runtime/launch/human/README.md)
  (alongside the env launch file).
- [Task configs](configs/tasks/README.md) - `TaskModeSpec` schema,
  fleet-manager allocation, examples.
- [Benchmark configs](../arena_evaluation/arena_evaluation/configs/README.md) - suites,
  contests, and how the runner consumes them.
- [Python helpers](README.md) - `LaunchArgument`, `SelectAction`,
  `IsolatedGroupAction`, YAML substitutions, and log-level extension.

## Internals

The `arena_bringup` Python package ([arena_bringup/README.md](README.md))
provides launch-time helpers used across all launch files in this package:

- **`SelectAction`** / YAML substitutions
  ([arena_bringup/substitutions.py](arena_bringup/substitutions.py))
- **`LaunchArgument`**, `LaunchArgument.from_param`, `forwarded`, `declared_arguments`
  ([arena_rclpy_mixins/launch_argument.py](../utils/arena_rclpy_mixins/arena_rclpy_mixins/arena_rclpy_mixins/launch_argument.py))
  (`description` is a required keyword)
- **`IsolatedGroupAction`**
  ([arena_bringup/actions.py](arena_bringup/actions.py))
- **`PythonExpression`** / **`IfElseSubstitution`**
  ([arena_bringup/future.py](arena_bringup/future.py))
- **`Overview`** / **`LaunchState`**
  ([arena_bringup/overview.py](arena_bringup/overview.py),
  [arena_bringup/launch_state.py](arena_bringup/launch_state.py))
  the terminal output of `arena launch` and the topics it reads, see [overview](BRINGUP.md#overview)
- **`NodeLogLevelExtension`** / **`SetGlobalLogLevelAction`**
  ([arena_bringup/extensions/NodeLogLevelExtension.py](arena_bringup/extensions/NodeLogLevelExtension.py))
