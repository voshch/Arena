# task_generator modules

`TM_Module` and its shipped subclasses. Modules run cross-cutting logic before
and after every episode reset without owning the robot or obstacle axes.

## `TM_Module` ABC

[`__init__.py`](__init__.py)

```python
class TM_Module(TaskMode):
    _task: "Task"

    def before_reset(self): ...
    def on_reset_plan(self, plan: ResetPlan) -> None: ...
    def after_reset(self): ...
    def episode_sounds(self) -> Sequence[Sound]: ...
    async def tick(self) -> None: ...
```

Every hook defaults to a no-op. Subclasses override only the ones they need.
`on_reset_plan` runs after the robot mode's reset and before the env applies the
plan, so a module can read or change any field of it. `episode_sounds` returns
the sounds a module adds to the episode, which the `sounds` module renders.
`after_reset` runs in name order, so only modules sorted before `sounds` can add
any. `tick` runs on every tick of the env after the robot mode's.
`_task` is the live `Task` instance. The `TaskContext` in `_ctx` gives modules
access to `world_manager`, `robots_manager`, `episode` and `interactive`.

Modules are instantiated in `Task.__init__` from the `task.modules` ROS param
(a comma-separated list of `Modes.TM_Module` values, plus the always-on ones). Each is
registered on `MODULE_MODES` in
[`tasks/registry.py`](../registry.py).

## Package structure

Each `TM_Module` subclass is a package:

- `__init__.py` (eager): declares `_NS` and (optionally) a `ParamGroup` schema, then registers the mode on `MODULE_MODES` (a `TaskModeRegistry` from `tasks/registry.py`) with `namespace=_NS` and `schema=<Group>`. Imported at node startup.
- `impl.py` (lazy): contains the class body. Imported only on first activation.

Parameters live under `task.<mode>.<leaf>`.

## Shipped modules

| Enum value | Class | File | `before_reset` | `after_reset` |
| --- | --- | --- | --- | --- |
| `callers` | `Mod_Callers` | [`callers/`](callers/) | drops the last episode's callers | attaches the `caller` entities and adds one call-out sound per robot |
| `clear_forbidden_zones` | `Mod_ClearForbiddenZones` | [`clear_forbidden_zones/`](clear_forbidden_zones/) | calls `world_manager.forbid_clear()` | - |
| `sounds` | `Mod_Sounds` | [`sounds/`](sounds/) | - | renders world-, scenario- and launch-declared `sound` semantic entities |
| `rviz_ui` | `Mod_OverrideRobot` | [`rviz_ui/`](rviz_ui/) | - | puts the robot and goal handles |
| `zone_edit` | `Mod_ZoneEdit` | [`zone_edit/`](zone_edit/) | - | puts one drag handle per zone polygon point |

### `Mod_Callers`

[`callers/impl.py`](callers/impl.py)

Always on, and idle unless the scenario lists
[`callers:`](../../../../arena_simulation_setup/AUTHORING.md#callers). It
switches the callers' sounds: their own calls, and an answer to every call-out
the acoustics report as heard, after the caller's delay. A found person falls
silent. Setting `sounding` of `callout_<robot>` plays one call-out of
`callout_s`, and the module switches it off again.

| Param | Default | Meaning |
| --- | --- | --- |
| `task.callers.callout_asset` | `greeting` | sound asset of a call-out |
| `task.callers.callout_db` | `70.0` | level in dB at 1 m |
| `task.callers.callout_s` | `2.0` | seconds a call-out sounds |
| `task.callers.callout_every_s` | `0.0` | seconds between two fixed call-outs, more than `callout_s`, the robots taking turns, 0 = only when something switches one on |

The robots' microphones hear the call-outs too, and a front-end that detects calls
also detects them, the more so as both default to the `greeting` asset. The
recorded `sounding` of `callout_<robot>` tells when.

### `Mod_ClearForbiddenZones`

[`clear_forbidden_zones/impl.py`](clear_forbidden_zones/impl.py)

Clears all dynamically forbidden map cells before each reset so obstacles
from the previous episode do not pollute free-cell sampling.

**Limitation (multi-level worlds):** `forbid_clear()` with no argument only clears the
global (single-level) map. Per-level forbidden zones written via `forbid(..., level_id=X)`
accumulate across resets and are not cleared by this module. This is a known gap for
multi-level worlds; a follow-up should extend `forbid_clear()` to accept `level_id="*"`
semantics that clears all per-level forbidden zones.

### `Mod_Sounds`

[`sounds/impl.py`](sounds/impl.py)

A pure renderer, not an owner of state. After each reset it resolves every
`sound` entity from the loaded world, the active scenario's episode-scoped
`sounds:` and the world-independent `static_sounds` launch configuration
through the realizer against the sound catalog
(`arena_simulation_setup.tree.assets.sound_catalog`), and every 0.1 s hands
one `SoundEmission` per resolved entity, built from the live
`sounding`/`volume_db` semantics the engine already tracks, to the acoustics
simulator's `emit_sounds`. The wire format and retired-source repeats belong
to the acoustics backend, a removed sound is simply no longer listed. With
`acoustics:=none` the noop backend drops them. It serves
`runtime/spawn_sound` and `runtime/remove_sound` (`arena_runtime_msgs/srv`)
for RViz-driven runtime sources. Toggling a declared sound is a `SetSemantic`
write, not a module service. A runtime sound not attached to a TF frame gets a
drag handle with a Remove menu. Dragging moves the source in place while the
handle moves, so it keeps its entity name and keeps playing.

### `Mod_OverrideRobot`

[`rviz_ui/impl.py`](rviz_ui/impl.py)

Subscribes to `<arena_env_node>/initialpose` (`PoseWithCovarianceStamped`),
`<arena_env_node>/goal_pose` (`PoseStamped`), and
`<arena_env_node>/clicked_point` (`PointStamped`), all namespaced under
the env node so multiple instances do not cross-talk. Forwards
set-position and set-goal calls to `Task.set_robot_position` /
`set_robot_goal`; a clicked point calls `_ctx.episode.force_reset()`. Provides
interactive RViz-based control without modifying the active task mode.

It also puts drag handles on the node's marker server (the Handles display).
Every robot gets a `robot/<robot>` handle in its base TF frame, so rviz
carries it along with the robot. Dropping it teleports the robot there and the
handle snaps back onto it. Robots whose task mode has no goal editor of its own
(see `TM_Robots.goal_editing_robots`) also get a `goal/<robot>` handle at the
first go-to of their current task. On release it sends that robot alone a
single go-to through `Task.submit_task`. The goal handle moves through
`RobotManager.watch`, which fires after every teleport and every dispatched
task. Handles are rebuilt after every reset and on every fleet change. Each
robot keeps one palette color ([arena_runtime's `env/colors.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/colors.py))
for its robot and goal handles, its guided waypoints and its Plan and Trail
displays.

### `Mod_ZoneEdit`

[`zone_edit/impl.py`](zone_edit/impl.py)

Off unless listed in `task.modules`. After every reset it puts one handle per
zone polygon point of every loaded level. Dragging a point rewrites it in the
world the world manager holds, so placement by zone name follows at once, and
republishes the world overlay (the World display, off by default). Floors are
not respawned, they catch up when the world reloads. Each point's menu has
"Save world to <dir>", which loads the world from disk, moves the changed zone
polygon points and writes it back through `WorldView.save`, the canonical
format 2 writer, with its `kg.yaml` and preview maps
([`zone_edit/zone_corners.py`](zone_edit/zone_corners.py)). Nothing is written
when no point moved. The next reset that applies the world reloads it,
because the world manager compares the `world.yaml` and `kg.yaml`
mtimes. A world resolved from a download cache is saved into that cache.

## Adding a module

1. Create `tasks/modules/<name>/` as a package.
2. In `__init__.py`: declare `_NS = _REGISTRY_NAMESPACE("<name>")`, define a `ParamGroup` subclass if the module has tunable parameters (see [tasks/README.md](../README.md#tm-package-structure)), then register the loader with `@MODULE_MODES.register(Modes.TM_Module.<NAME>, namespace=_NS, schema=<Group>)`.
3. In `impl.py`: define the class extending `TM_Module`; override the hooks it needs.
4. Add `<NAME> = "<name>"` to `Modes.TM_Module` in [`modes.py`](../../modes.py).
5. `declare_mode_schemas(layer, node)` picks up your schema automatically at node init.
