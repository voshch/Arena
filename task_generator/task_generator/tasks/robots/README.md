# task_generator robots

Task-dispatch side of Arena's robot stack. This is the runtime counterpart
to [`arena_robots`](../../../../arena_robots/README.md): that package ships
per-robot config (URDFs, model_params, mappings) and the launch halves of
navigation adapters; this dir owns the Python that turns scenario-level
intent into goals sent at a specific robot through its bound adapter.

## Guides

- [Navigation adapters](../../../../arena_runtime/arena_runtime/arena_runtime/env/adapters/README.md): `Adapter` ABC, `AdapterCtx`,
  registration, how `RobotManager` binds one, dispatch and teardown flow,
  adding a new adapter. Paired with the launch-side
  [`arena_robots/launch/adapters/README.md`](../../../../arena_robots/arena_robots/launch/adapters/README.md).
- [Fleet manager](#fleet-manager) (below): `TaskModeSpec` schema,
  allocation rules, the `null` sink and `composite` fan-out.

## Package structure

Each `TM_Robots` subclass is a package:

- `__init__.py` (eager): declares `_NS` and (optionally) a `ParamGroup` schema, then registers the mode on `ROBOTS_MODES` (a `TaskModeRegistry` from `tasks/registry.py`) with `namespace=_NS` and `schema=<Group>`. Imported at node startup.
- `impl.py` (lazy): contains the class body. Imported only on first activation.

Parameters live under `task.<mode>.<leaf>`. Mode names are shared across the
three axes; e.g. `task.scenario.file` is read by both `TM_Robots.scenario` and
`TM_Obstacles.scenario`, which intentionally load the same scenario file.

`reset()` computes the next episode and returns a `ResetPlan`: one `RobotReset`
per robot in `robots` (its `start_pose`, `task` and `humans`) and the
`forbidden_zones`. `EpisodeNode` submits the tasks, forbids the zones and places
the robots.

## Mid-episode assignment

`tick(ended, assigned)` runs every sim tick of a running episode after the
robots are judged. `ended` maps a robot name to the `PhaseState` that ended on
this tick, `assigned` holds the robots given a task from outside (RunTask,
SubmitTask) since the last tick, and the base class does nothing. A mode reassigns a robot from there through
`RobotManager.submit_task` (drops the robot's unfinished phases and appends the
new ones), `RobotManager.stop_task` or `move`. `explore` hands a robot whose task
just ended a fresh random goal and teleports a robot that ran into
`task.episode.timeout`, except a robot assigned from outside, which it leaves
alone until the next reset. Its `done` is always `False`. `guided` assigns from
its own goal clicks. `TM_Composite.tick` hands each sub-mode the part of `ended`
and `assigned` that belongs to its robots, runs every sub-mode even when one
raises, then raises the first error. A robot's runner state is reachable as
`ctx.robots[name].runner` (`active_state`, `outcomes`).

## Level selection

`TM_Robots` is level-agnostic: it places robots on the whole compacted map (all loaded
levels), with start and goal sampled anywhere. Which levels exist is set at load time
(`world:=name` loads all, `world:=name[0,3]` loads only 0 and 3), not per reset.

Crossing floors is handled below the task mode, in `RobotManager.submit_task`:
[`route_phases`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/elevator_routing.py) expands the explicit
`via` entries of a `GoToPhase` (elevator or stair half names), then, when the goal is on a
different level than the one the robot ends up on, the fewest-hop route over the elevators
and the stairs the robot climbs (`WorldManager.level_hops`). A tie in hop count goes to the
route with fewer elevator rides. Each ride becomes a door-aligned approach leg
(`ElevatorLegPhase`), an `ElevatorRidePhase` and a door-aligned exit leg. The ride is a
goto phase whose `target` is the boarding cabin, whose dispatch pose sits at the cabin's
back wall and whose `until` atom is `robot in <destination cabin>`, so it is met once the
robot has boarded and the elevator has delivered it, and replay judges it like any other
phase. The starting level comes from the `start` pose a task mode passes along with the
request (a reset submits before the robot is moved there), or from the robot's live pose
when none is given. The mechanism shim teleports the robot across while it waits inside
the cabin.

A stair is routable only through a boarding half (one with `to`: every stair half, the
boarding half of an escalator) and only for a robot whose mobile cap lists its kind in
`climbs` (see the [robots README](../../../../arena_robots/arena_robots/robots/README.md)).
A robot without it never routes through stairs, and a `via` naming a stair it does not
climb, or an exit-only escalator half, is an error. A stopped escalator stays routable, the
robot walks it. Each crossing becomes three phases, all in the abstract frame:

1. a `StairsLegPhase` on the axis outside the boarding mouth, facing the seam, 1 m or the
   robot radius plus 0.1 m out, met within 0.25 m once facing the seam within 0.3 rad
2. a `StairsRidePhase` with its dispatch pose past the trigger line (`STAIRS_SEAM_INSET`
   before the seam) as deep as the robot's disc fits 0.05 m short of the seam wall, at least
   0.05 m past the line, and a tolerance of half that overshoot, so a planner stopping within
   it has crossed. Its `target` is the partner half, so it arrives once the runtime has teleported
   the robot there
3. a `StairsLegPhase` on the axis outside the partner's mouth, facing out, met only with the
   robot centre 0.1 m past the mouth

Steps and treads are solid geometry every sensor sees, the robot climbs them under its own
physics and its planner gets no hint that they are passable. A ramp stays on its level, so a
goal across it is an ordinary goto, though nav2 can stall on the slope
([Ramps](../../../../arena_simulation_setup/AUTHORING.md#ramps)).

## Task modes (`TM_Robots` subclasses)

`TM_Robots` ([`__init__.py`](__init__.py)) is the base: one instance drives
all robots in its scope, exposing `reset`, `tick`, `set_position`, `set_goal`,
and an async `done` flag. A robot gets only the phases it supports: `Task.reset_robots` passes each
planned task through `RobotManager.supported`, and modes submit through `submit_supported`, which
leave out every phase no bound adapter of the robot accepts (a hold needs none), so an armless robot
gets no reach phase. Shipped modes:

| Kind | File | Behavior |
| --- | --- | --- |
| `random` | [`random/`](random/) | one random reachable goal and one start per robot per episode, each drawn from the whole map, or from the zone (`task.robots_random.goal_zone`, `task.robots_random.start_zone`) or the disc (`task.robots_random.goal_center_x`/`goal_center_y` within `goal_radius`, `start_center_x`/`start_center_y` within `start_radius`, 1.5 m by default) when one is declared. Goals keep the clearance of the biggest robot (its radius plus `task.episode.spawn.robot_clearance`) from walls, obstacles and the outer edge of the zones, and may lie closer to each other than that. A goal is reached inside its target disc, the goal tolerance `task.episode.goto_pose.tolerance.radius` (1.0 m by default), never by entering the zone it was sampled from. With `task.robots_random.hold_s` above 0, each robot must stay in that disc for `hold_s` seconds after reaching its goal, before its arm phases. Parameters live under `task.robots_random.*`, since `task.random.*` belongs to the obstacles mode |
| `explore` | [`explore/`](explore/) | extends the `random` base on the whole map, without the `task.robots_random.*` areas and hold; in `tick`, a robot whose task just ended gets a fresh random goal and a timed-out robot is teleported |
| `guided` | [`guided/`](guided/) | external controller drives the goal sequence. 2D Nav Goal clicks append waypoints, which show as numbered drag handles with Delete, Insert after and Clear chain menus |
| `stationary` | [`stationary/`](stationary/) | robot stays parked without goal dispatch, at `pos_x`/`pos_y`/`pos_theta` or a free pose sampled per episode |
| `scenario` | [`scenario/`](scenario/) | reads `start`/`goal` pairs from the world's scenario YAML. A robot past the `robots:` entries, or on an entry without `phases`, stays parked, and an episode with only parked robots runs until `task.episode.timeout` |
| `search` | [`search/`](search/) | `scenario` for a hidden human: each robot gets one goto judged on the human (`task.search.target`, default the scenario's only human) within `task.search.radius` (1.5 m), with `task.search.line_of_sight` also without a wall between them and with `task.search.dwell_s` for that long without a break, judge-only (`dispatch: false`), so neither the human's pose nor any other goal reaches the planner and a search driver owns the robot's navigation. Reads `task.scenario.file`, runs with `task.obstacles:=scenario`, refuses scenario robot phases. Example: [`hospital_1/scenarios/search_caller`](../../../../arena_simulation_setup/worlds/hospital_1/scenarios/search_caller/scenario.yaml) |
| `characterization` | [`characterization/`](characterization/) | open-loop maneuver sweep: publishes exact `cmd_vel` profiles through the rated envelope of the robot instance's effective caps (no nav goals), tags each maneuver with `characterization_phase` markers, odom stall watchdog |
| `null` | [`composite.py`](composite.py) | idle sink for robots unallocated by the fleet manager |
| `composite` | [`composite.py`](composite.py) | fan-out: each sub-TM sees a scoped `TaskContext` covering only its allocated robots |

Modes are registered by `Modes.TM_Robots` enum value in
[`tasks/registry.py`](../registry.py). `null` and `composite` are not in
the enum, they are only reachable via `set_tm_robots_composite`.

## Adding a TM_Robots mode

1. Create `tasks/robots/<name>/` as a package.
2. In `__init__.py`: declare `_NS = _REGISTRY_NAMESPACE("<name>")`, define a `ParamGroup` subclass if the mode has parameters (see [tasks/README.md](../README.md#tm-package-structure)), and register it on `ROBOTS_MODES` with `schema=<Group>`.
3. In `impl.py`: define the class extending `TM_Robots`; override `reset` to return a `ResetPlan`.
4. Add `<NAME> = "<name>"` to `Modes.TM_Robots` in [`modes.py`](../../modes.py).
5. `declare_mode_schemas(layer, node)` picks up your schema automatically at node init.

`reset` runs with the sim paused and fills these fields of the plan, leaving the
obstacle fields to the obstacle mode:

| Field | Meaning |
|---|---|
| `robots` | A `RobotReset` per robot. A robot left out keeps its adapter's own placement. |
| `robots[name].start_pose` | Where the robot starts. |
| `robots[name].task` | The `TaskRequest` it runs. Without one it stays parked. |
| `robots[name].humans` | Names its task may refer to. |
| `forbidden_zones` | Zones later placement keeps out of, in the map frame. |

`reset` submits nothing and moves nothing: `EpisodeNode` submits the tasks, forbids
the zones, resets the obstacle mode and places the robots, in that order. Sampling
through `get_positions_on_map` still reserves what it samples at once. In a
`composite`, each sub-mode's zones apply before the next sub-mode resets, so list
modes with declared positions first. `ResetPlan.merge` is last-one-wins: a later
plan's `RobotReset` replaces that robot's whole entry, its other fields add up.
Assign during the episode with `RobotManager.submit_task` and `move`.

## Request types

`TM_Robots` subclasses build `TaskRequest` values and hand them to
`RobotManager.submit_task`. The types live in
[`arena_simulation_setup.shared.task`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/task.py)
so scenario YAML, runtime generators, the episode record and arena_evaluation
share one definition. [`request.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/request.py) re-exports them with
`kind_of(phase) -> TaskKind`, the action kind an adapter dispatches.

- `TaskPhase`: one step. Every phase takes `on_failure`
  (`continue` | `stop_task` | `abort_episode`), `until` (clauses joined by
  ` or `, each atoms of the `conditions:` grammar joined by ` and ` with an
  optional ` for <seconds>` dwell; the phase completes once any clause has
  held, its atoms together, for its dwell, counted from arrival for a goto,
  or a structured condition node with `for:` holds, numeric comparisons and
  `some`/`each` over a field family, see
  [worlds/README.md](../../../../arena_simulation_setup/worlds/README.md)),
  `conditions` (clauses judged over the phase only),
  `text` (an authored instruction overriding the rendered one) and `ref`
  (the reference behavior per cap that `robot.<cap>:=scripted` drivers realize,
  ignored by every other adapter, see
  [worlds/README.md](../../../../arena_simulation_setup/worlds/README.md)).
- `LoopPhase(phases, until?)`: the phases repeated in order; the `until` is
  judged on every tick and, once it holds, drops the running phase and
  continues with the phase after the loop.
- `GoToPhase(pose | target, tolerance_radius?, tolerance_angle?, tolerance_height?, hold_time?, signal?, dispatch?)`:
  navigate to a pose, or to a zone, door, elevator or pedestrian by name. A
  zone target dispatches to a free map cell inside the zone with the robot's
  spawn clearance, a door or elevator to a point inside its polygon, and a
  `pose` authored next to the name (`{goto: pharmacy, pose: [4.0, 27.5, 0.0]}`)
  is kept as the dispatch pose.
  A drone's authored `z` is measured above its landed base position at
  the goal. The runtime adds the model offset and local footing for
  dispatch. Literal drone goals check vertical error against
  `tolerance_height` in metres (default 0.1). A height of 0 commands
  landing and other heights must lie in the drone's flight band.
  A pedestrian target dispatches to a standoff pose 0.8 m short of the
  pedestrian on the robot's side, facing them, taken from the judge's sample
  when the phase starts (`standoff_pose` in the task runner).
  Arrival on a named zone is `robot in <zone>`, on a pedestrian
  `robot within tolerance_radius of <ped>`. `hold_time` is the park time
  (stationary within 5 cm and 5 degrees) before the phase counts as met. With
  a `signal` such as `arrived` the robot itself ends the phase by sending that
  signal (read from `Adapter.signal`) and is judged against the tolerance at
  that moment: within it the phase is met, elsewhere the phase fails and the
  episode is aborted as `signaled <signal> <d> m from goal`. `submit_task`
  rejects a signal the robot's adapter cannot send (`Adapter.signals`). A robot
  under its floor meets nothing: once its base has been more than 0.5 m below
  its level's floor, or below the stair or ramp under it where that leads down,
  for 0.5 s, the running phase fails and the episode is aborted as
  `<robot> fell through the floor, <d> m below it` (`FallMonitor`), also after
  its last phase. Flatsim and dummy have no heights, so nothing falls there. With
  neither pose nor target the phase holds the robot where it stands once the
  reset has placed it.
  With `dispatch: false` the phase is judged as usual but never sent to the
  robot's adapter, so no planner sees its pose and another node drives the
  robot (the `search` mode uses it). A learned planner that needs a goal stands
  still until a phase sends it one, and the env warns about it.
- `FollowPhase(target, distance?, lost_after?, noise?, delay?, until)`:
  follow a named pedestrian until the required condition holds. `distance`
  is the following distance in metres (default 1.2); `lost_after` is how
  many seconds the robot may spend without seeing the pedestrian before the
  phase fails as `lost` (default 10.0). Both must be finite and positive.
  `noise` (m) and `delay` (s) shape the position the planner observes
  (default 0). The `scenario` mode's `follow.noise` and `follow.delay`
  params set them on every follow phase of a scenario. For example:
  `{follow: nurse, distance: 1.2, lost_after: 10.0, until: "nurse in pharmacy for 2"}`.
- `ReachPhase`, `PlayGesturePhase`: arm phases, completed by their action
  result. A reach pose's `frame` (the base frame by default) is a robot link,
  put under the robot's TF prefix unless it already carries it, an episode
  object (`chest`) or one of its articulated links (`chest/drawer02_44`),
  resolved once at dispatch at the object's current joint values. Every reach
  plans against the episode's objects within the arm's `scene_radius`.
  `motion: linear` moves the tool along a straight line (Pilz LIN) instead of
  a free OMPL path, and a linear reach in an object's frame may touch that
  object with the arm. `speed` in (0, 1] scales velocity and
  acceleration. `relative: true` adds the target to the current tool pose in
  `frame`. `stop` takes the `until` grammar and, unlike `until` (judged after
  the action ends), meets the phase on the tick it holds while the arm still
  moves and cancels the motion, for example a push that ends once
  `{field: chest.openness.prismatic_joint_left_02, le: 0.02}` holds. A reach
  whose arm stalls or reports a non-finite joint state fails as
  `arm blocked` or `arm state not finite`. Any phase that ends while its
  action still runs (a `stop`, a loop `until`, an abort) cancels the action
  before the next phase is dispatched.
- `GraspPhase(action, object?, instance?)`: closes or opens a gripper (`action`
  `close` or `open`, YAML `{grasp: close, object: cup_1}`), completed by the
  `GripperCommand` action result. A close with an `object` is met only once
  the `Sample` shows the robot holding it (`Sample.holding`, the `robot holds
  <object>` atom). A sample without `holding` leaves it unmeasured and the
  close is judged on the action alone. An open, or a close without `object`,
  is met when the action returns. A close that stalls on an object counts as
  returned.
- `TaskRequest(phases, conditions?)`: ordered phase list plus clauses judged
  over the whole request.

Unset tolerances, hold time and signal take the `task.episode.goto_pose.*` launch
parameters at submit. Phase indices are episode-wide: a second `submit_task`
appends its phases and marks the unfinished ones of the previous request
dropped. A `LoopPhase` is expanded at submit: its first iteration takes the
indices where the loop stands, every further iteration is appended at the end
of the list when the previous one ends, and the loop's `until` is judged on
every tick a loop phase is active. Once it holds, the running phase and the
rest of its iteration are marked dropped and the phase after the loop becomes
active. A loop without `until` repeats until the episode ends. Everything is judged by the task runner
([`env/robot_manager/task_runner.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/task_runner.py))
on the node's 30 Hz sim tick from a `Sample` of robot poses, ped positions and
semantic fields, with the same predicate code arena_evaluation replays offline
([`shared/judge.py`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/judge.py)).
The robot's progress is published as a `robot` semantic entity (`phase`, `met`,
`failed`, `dropped`, `violated`), its judged pose on `<robot_ns>/task_pose` (`z` the height of
its base above its level's floor plane, 0 on flatsim and dummy, stamped
`<prefix>/map`, the flattened env-local frame the judge and the compacted world
share, the env's map frame less the env offset, published once the episode's reset has landed the robot and a phase is
active), and the resolved phases in `EpisodeRecord.phases` together with
`map_poses`, the realized map-frame goto pose per phase.
[`shared/render.py`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/render.py)
renders any phase list to one instruction sentence per phase, and
[`shared/route.py`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/route.py)
words a goto as walking directions through the world's doors and openings.

## Fleet manager

[`fleet_manager.py`](fleet_manager.py) resolves episode-level
`task_modes:` entries (from scenario config) to the live
`RobotManager` instances.

### `TaskModeSpec`

```yaml
task_modes:
  - kind: random              # TM_Robots kind (or "null")
    produces: goto_pose       # default; matched against robot.accepts
    assignments: [jackal_0]   # pin specific robots by name; [] = pool
    config: { ... }           # pass-through to the TM loader
```

### Allocation (`FleetManager.match`)

1. **Pinned first.** Every `name` in each spec's `assignments` must exist in
   the robot set and must not appear on multiple specs. The spec's
   `produces` kind must be in that robot's `accepts`; otherwise error.
2. **Pool next.** Each unpinned robot joins the first unpinned spec whose
   `produces` is in the robot's `accepts`. Greedy / first-fit, specs
   earlier in the list get priority.
3. **Null sink.** If a spec with `kind == "null"` exists, every still-
   unallocated robot joins it. Without a null spec, unallocated robots
   receive no TM (they sit idle).

Result: `dict[TaskModeSpec, list[RobotManager]]`, one entry per spec, in
the input order.

### Composite wiring

[`Task.set_tm_robots_composite`](../task.py) takes the `FleetManager`
allocation and:

1. For each `(spec, robots)` pair, resolves the loader:
   `Modes.TM_Robots(spec.kind)` via the standard registry,
   falling back to `get_extra_tm_loader(spec.kind)` for sentinel kinds
   (`null`).
2. Builds a scoped `TaskContext` via `_scoped_ctx` that exposes only the
   allocated robots through `ctx.robots`.
3. Instantiates one sub-TM per spec and wraps them all in
   [`TM_Composite`](composite.py), whose `done` is `all(sub.done)` and
   whose `tick` / `set_position` / `set_goal` fan out.

Entry point: the `task.config` node param, read by
`Task.create` and at every reset. A set config takes precedence over
`task.robots`. The composite is rebound when the config path changes or the
fleet's robot names differ from the last allocation.

## Integration points

- **`RobotManager`** ([`env/robot_manager/robot_manager.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/robot_manager.py)):
  one per spawned robot. Owns the bound adapters, the task runner with this
  episode's phases, the goal-republish loop, and the tf-backed `pose`
  property. Entry points used from here: `submit_task`, `stop_task`, `move`,
  `is_done`, `accepts`.
- **`RobotsManager`** ([`env/robot_manager/robots_manager.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/robots_manager.py)):
  diff-driven fleet lifecycle. Parses the `robot` ROS param (comma-
  separated list of robot names, `model[count]`, or `.yaml` setup refs),
  reconciles against existing `RobotManager` instances, and creates /
  destroys / updates to match. Reset-time entry is `set_up`.
- **`TaskContext.robots`**: the mapping `TM_Robots` subclasses iterate;
  `TM_Composite` replaces it with a scoped view so each sub-TM only sees
  its fleet slice.
