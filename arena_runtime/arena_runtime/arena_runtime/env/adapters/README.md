# Navigation adapters (env Python half)

The env layer's `Adapter` ABC composes an `arena_robots.bringup.Bringup` and
an `arena_robots.clients.Client`. It maps scenario Phases to arena IDL goals
and dispatches them through the Client, the same path any external consumer
uses. See [arena_robots/DRIVING.md](../../../../../arena_robots/DRIVING.md) for
the public API.

## The `Adapter` ABC

Defined in [`__init__.py`](__init__.py):

```python
@register_adapter
class MyAdapter(Adapter):
    kind       = "my_stack"              # matches Bringup.kind
    accepts    = frozenset({TaskKind.GOTO_POSE})
    bringup_cls = MyBringup
    client_cls  = GotoPoseClient

    async def dispatch_phase(self, phase, robot) -> None:
        goal = GotoPose.Goal()
        goal.target = self._phase_to_pose_stamped(phase)
        await self.client.send_goal(goal)
```

The base class constructor builds `self.bringup` (from the robot's
`instance_request`, so it sees the instance's cap overrides) and `self.client` from
`bringup_cls` / `client_cls`; subclasses only implement `dispatch_phase`. Adapters
read caps through `self.rm.caps`, the instance's effective caps.

Goto completion is judged by the task runner from the robot pose. Gesture and
reach phases complete on `self.client.is_done()`, and `on_phase_tick(phase, robot)` runs every
judge tick while a phase is active, with the phase as `dispatch_phase` received it (Nav2
uses it to redispatch a finished action while the judge has not seen the robot arrive,
never while `robot.waiting`). Mobile adapters inherit
[`MobileAdapter`](mobile/__init__.py), whose `on_reset` teleports the robot
to `ctx.start_pose`. `RobotManager.reset` teleports a robot without a mobile adapter (a
stationary base) there itself before the adapter hooks run. Subclass overrides chain `super().on_reset(...)` before
any post-teleport work. The episode's first phase is dispatched before `on_reset`
runs, so an override that cancels the in-flight action sends `robot.active_dispatch_phase()`
again after the teleport (rosnav_rl, external, drl) or redispatches it on a later tick (Nav2).
`before_start()` runs last in the reset, the sim still held, before the episode's
start time is taken. `DrlAdapter` steps the sim there to the next sample of the
sensor its planner ticks with, so the episode starts on that beat whatever number
of steps the reset took. In a fleet every such step moves the sim for all robots:
`hold_start()` runs on every robot before the first is reset and `on_start()` on
every robot after the last `before_start()`, and `DrlAdapter` keeps its planner
from acting in between and has it count its ticks from the start.
`cancel_goals()` cancels every client's in-flight goal, `RobotManager.stop_task` calls it on
each bound adapter. `await cancel_and_wait(kinds)` cancels the in-flight goals of the clients
of those task kinds (all by default) and waits for the servers to answer, at most 5 s.
`RobotManager` awaits it for a phase that ends before its action does (a reach `stop`, a loop
`until` exit) before it dispatches the next phase, and for every adapter when a failure policy
or an episode abort stops the task. A goto that ended by arriving keeps its planner goal.
`Client.cancel()` returns the cancel future of the goal, None without one.

For a `FollowPhase`, `update_follow_goal(phase, target, robot)` receives the
observed map-frame position of the pedestrian on every tick it is seen. The base
hook sends nothing, so a planner that takes the pedestrian itself reads `target`.
A planner that takes point goals turns it into a standoff goal `distance` short
of the pedestrian with `standoff_goal`, which emits only once the goal moves
0.2 m or turns 15 degrees, and `RobotManager.publish_goal` puts it on
`<ns>/goal_pose`. An adapter that replaces its action goal sends it with
`_resend_follow`, so the judge tick does not wait for the server: a goal the
server rejects or never answers is logged and resent on the next due tick, and
one accepted after the follow ended is cancelled. `cancel_goals()` and
`cancel_and_wait()` stop the `drl` planner when they end a follow.

## MoveIt arm scene

Before every `ReachPhase` dispatch the `moveit` arm adapter rebuilds the arena-owned collision
objects of the arm's MoveIt scene through `<arm ns>/apply_planning_scene`: one diff that removes
the ids of the previous dispatch (tracked per mount) and adds the current ones, so reset needs no
sync and a base that moved between reaches is followed. Ids are `arena/<entity>` for a static
object and `arena/<entity>/<link>` for each link of an articulated one, `<entity>` the obstacle
name as the scenario authors it. Only the env's static and articulated obstacles enter, no walls,
pedestrians or robots, and objects whose bounds lie farther than the arm cap's `scene_radius` from
the base are left out. A static object stands where the simulator last put it, so a box a robot
carried and set down enters at its resting pose, not where it was spawned.

Objects are expressed in the robot's MoveIt root frame, the root link of its
`robot_description`, posed from the base TF in the map frame because the SRDFs carry no virtual
joint and the planning frame moves with the base. Geometry lives in
[`arm/scene.py`](arm/scene.py):

- An articulated object takes the collision meshes and origins of its built bundle URDF
  (`<model>.urdf`, meshes under `links/<link>/`), each link posed by URDF forward kinematics at
  the joint values the simulator holds for the entity now (the state behind its `q.<joint>`
  fields). The obstacle scale multiplies the link translations and the vertices.
- A rigid object takes the annotated `bounding_box` as one box. A box that encloses the origin of
  another object (more than 1 cm inside) is a rack or shelf whose box is no solid and stays out,
  the objects it holds stay in.
- OBJ files are read by a standard-library reader (`v` and `f` lines, `i`, `i/j` and `i/j/k`
  corners, negative indices, fan triangulation).

### Carried objects

An object a robot's gripper holds (`EnvironmentManager.carry_offsets`) is not a world object of that
arm's scene: the same diff attaches it to the arm's `tip_link` as an `AttachedCollisionObject`
(`touch_links` are the TF frames below the tip link, so the fingers may touch it) at its pose in
the hand frame at the grasp, and leaves its ids out of the world part. Every reach of the arm is
planned with the object moving with the hand. When the gripper lets go, the next dispatch detaches
it and it is a world object again.

### Object frames

A `ReachPhase.frame` naming an episode entity (`chest`) or one of its links (`chest/<link>`)
is resolved at dispatch into a `PoseStamped` in the robot base frame: robot pose and entity pose
in the map frame, the URDF link frame at the current joint values, then the authored target in
that frame. With `relative: true` the offset is rotated into the base frame instead of composed.
Any other frame keeps `reach_frame`. A reach in an entity's frame sets the goal's
`contact` to the object ids of all its links, so the arm may touch that object and nothing else.
The frame is a snapshot at dispatch: a link frame moves with its joint afterwards, so a target
meant to stay put is given in the entity frame.
A reach dispatched before the entity its frame names is registered (an episode's first phase
dispatches before the episode objects spawn) is sent from a background task once the entity
appears, at most 10 s of wall time later. A cancel or the next dispatch drops that task.

## Existing kinds

| File | Bringup | Client |
|---|---|---|
| `nav2.py` | `Nav2Bringup` | `GotoPoseClient` |
| `meshnav.py` | `MeshNavBringup` | `GotoPoseClient` |
| `none.py` | `NoneBringup` | `GotoPoseClient` |
| `external.py` | `ExternalBringup` | `GotoPoseClient` |
| `direct_flight.py` | `DirectFlightBringup` | `GotoPoseClient` |
| `scripted.py` | `ScriptedBringup` | `GotoPoseClient` |
| `arm/scripted.py` | `ScriptedArmBringup` | `ReachPoseClient`, `PlayGestureClient` |
| `gripper/scripted.py` | `ScriptedGripperBringup` | none |
| `lift/scripted.py` | `ScriptedLiftBringup` | none |
| `drl.py` | `DrlBringup` | `GotoPoseClient` |
| `vla.py` | `DrlBringup` | `GotoPoseClient` |

Select `robot.mobile:=direct_flight` for `point_drone` in Gazebo. The
adapter sends a map-frame `PoseStamped` on `<robot_ns>/goal_pose` and
the controller publishes body-yaw-frame twists on `<robot_ns>/cmd_vel`.
Gazebo bridges the twists to the model's VelocityControl plugin.
`<robot_ns>/odom` exposes the absolute base height and
`<robot_ns>/task_pose` records altitude relative to the landed pose.
The lidar publishes on `<robot_ns>/lidar` and `<robot_ns>/lidar/points`.

Follow goals use the mobile adapter as follows:

| Adapter | Follow behavior |
|---|---|
| `nav2` | Sends an action goal, then updates it through `GoalUpdater` on `<ns>/goal_update` with the `follow_point` interplanner; other interplanners cancel and resend at most every 0.5 s. Resends at most once a second while no goal runs and none arrived. |
| `drl` | Resets the planner once for the phase, then publishes live goals on `<ns>/goal_pose`. |
| `meshnav` | Cancels and resends the action goal at most every 0.5 s, and once a second while no goal runs and none arrived. |
| `rosnav_rl`, `external` | Publish live goals on `<ns>/goal_pose`. |
| `vla` | Supplies the follow instruction at reset when revealed; it inherits the DRL goal stream, subject to the planner's revealed inputs. |
| `none`, `manual` | Judged only; no follow command is sent. |

`VlaAdapter` is a `DrlAdapter` for planners that declare `goal_inputs`
(see [arena_planners/planners/README.md](../../../../../arena_planners/planners/README.md)).
It reveals the goal inputs `robot.mobile.goal` selects, falls back to
`robot.mobile.instruction` for goals without one, and refuses robots without
an `image` sensor. A goto without authored `text` is worded by
[`shared/route.py`](../../../../../arena_simulation_setup/src/arena_simulation_setup/shared/route.py):
`robot.mobile.wording:=route` gives walking directions from the robot's pose
through the world's doors and openings ("Walk through the main hallway, then
take the door on your left into the pharmacy."), `robot.mobile.wording:=goal`
names the target ("Go to the pharmacy."). Unset, a bare pose gets directions
and a named target is named. A pose the zones do not cover falls back to its
coordinates. `EpisodeRecord.phases` keeps the instruction and its source per
phase.

While a phase holds at its goal (`hold_time`, `until`), `DrlAdapter` cancels the
planner through its edge node, which zeroes `cmd_vel`, since a learned policy has
no stop of its own and the park judge wants the robot still. It redispatches the
phase if the robot leaves the tolerance before the hold ends.

`park_arms` (parked once per bring-up) commands each arm to its `stow` pose over
3 s, stretched by the largest factor a `joint_limits` override slows a chain joint
below its joint_limits file `max_velocity`, then waits that long plus 1 s of sim time.

`DrlAdapter` (and so `VlaAdapter`) can send the signals its planner lists
under `signals:` in `planner.yaml`. For a goto phase with a `signal`, it
passes the expected signal to the planner in the reset payload and ends the
phase when that signal arrives: within the phase's tolerance it succeeds,
otherwise the episode fails as `signaled <signal> <d> m from goal`.
`RobotManager.submit_task` rejects a phase whose signal the robot's adapter
cannot send.

`ExternalBringup` reads `goal_topic`, `cmd_vel_topic`, `launch_file`,
`requires`, and `extra` from `caps.yaml > mobile > external:`, configure them
there, not as constructor arguments.

The `scripted` kind of each cap (`robot.mobile:=scripted`, `robot.arm:=scripted`,
`robot.gripper:=scripted`, `robot.lift:=scripted`) is realized by an
[arena_script](../../../../../utils/arena_script/README.md) driver node that its bringup
launches. The driver reads the `ref:` block of the active task phase for its cap from the
latched `<robot_ns>/task_phase` topic, which `RobotManager` publishes for every phase kind, also
for `dispatch: false` phases, and commands the cap from it. `ScriptedAdapter` (mobile)
forwards the phase goal through the goal-window passthrough as for `external`. For a
`FollowPhase` it publishes each standoff goal on `<robot_ns>/task_phase` with
`RobotManager.publish_follow_goal`, unless the phase's `ref.mobile` names a route of its own.
`ScriptedArmAdapter` sends reach and gesture phases to the task server's actions, which
hold them open until the driver reports the reference done. `ScriptedGripperAdapter` and
`ScriptedLiftAdapter` extend the `direct` adapters and accept no phase. Every episode a
scripted adapter drives carries the integrity reason `scripted_driver`
(`arena_runtime.env.adapters.INTEGRITY_REASON`), contest preflight refuses a scripted
contestant, and the benchmark runner fails a contestant step as soon as one of its episode
records carries that reason. Each scripted adapter returns the status
topic of each of its cap's drivers (`<robot_ns>/script/<cap>/status`, or
`<robot_ns>/script/<cap>/<mount>/status` per mount when the cap has several) from
`Adapter.recorded_topics()`, and the env node publishes them with the backends' rows and each
robot's `<robot_ns>/task_phase` on the latched `state/recorded_topics` manifest, again
whenever the fleet changes.

`MeshNavAdapter` (`robot.mobile_adapter:=meshnav`, needs `arena feature meshnav
install`) plans with MeshNav (Move Base Flex mesh navigation) on a triangle mesh
of every walkable floor, elevator cabin, stair and escalator. Before bringup it
builds the mesh of the spawned world in the simulator frame with
[`shared/navmesh.py`](../../../../../arena_simulation_setup/src/arena_simulation_setup/shared/navmesh.py),
bridging height steps up to the robot's `meshnav.max_step` and closing the doors
that never open for the robot (`mechanism_map.static_shut_doors`: no activation
distance, or a locked gate it is not authorized for, unless a pressure plate
drives the door or an `unlock_on` regime unlocks it), and writes it once as
`<tmp>/arena_meshnav/<hash>.ply`, one file per distinct mesh. Goals are placed on
their level and sent in the robot's `odom` frame, which is the simulator frame.
Its `routes_levels` is set, so `RobotManager.submit_task` routes its goals with
the stair kinds the robot climbs as `walks` of `elevator_routing.route_phases`:
elevator rides get their legs and ride phase as for nav2, while stairs and
escalators get no phases and the mesh plans over them. Before sending a goal the
adapter looks up the mesh vertices nearest to the robot and the goal, and when
they lie in separate components (no stair, escalator or door joins them, and no
ride was inserted) it logs a warning and fails the phase through
`RobotManager.fail_phase` instead of sending a goal MBF cannot reach. Ride phases
are exempt, and so is any point more than 1 m from the mesh.

## Adding a new adapter kind

1. Create `arena_robots/bringup/<kind>.py`: `Bringup` subclass with `kind`,
   `requires`, and `launch_description()`.
2. Add handler(s) in `arena_robots/task_server_handlers/<task_kind>/<kind>.py`,
   then register a lazy loader in the per-kind `__init__.py`:
   `@HANDLERS.register((TaskKind.GOTO_POSE, "<kind>"))`
   The loader imports the module and returns the handler class, so its msgs
   deps are only pulled when the bringup is selected at runtime.
3. Create `arena_runtime/env/adapters/<kind>.py`: `Adapter`
   subclass with `kind`, `accepts`, `bringup_cls`, `client_cls`, and
   `dispatch_phase`.
4. Eager-import the new module from `RobotManager.__init__` so registration
   fires before `get_adapter` runs.
5. Set `mobile: <kind>` (or `adapters: {mobile: <kind>}`) in the scenario robot entry or `robot_setup.yaml`.

## Lift and gripper adapters

`lift` and `gripper` adapters own a ROS command surface. `lift` accepts no task phase
(`accepts=()`, no client). `gripper: direct` accepts `TaskKind.GRASP` (see below), `gripper: none` accepts nothing. `robot.lift` / `robot.gripper` (default `direct`) select the kind for every robot
advertising the cap, `adapters: {lift: none}` in a robot setup file overrides one robot.

| Cap | Kind | Command topic under `<robot_ns>` | Type | Effect |
|---|---|---|---|---|
| `lift` | `direct` | `lift/<instance>/command` | `std_msgs/Float64` | height clamped to the instance's `limits: [lower, upper]` (unclamped without it), published on `<controller>/commands` (`Float64MultiArray`) |
| `gripper` | `direct` | `gripper/<instance>/command` | `control_msgs/GripperCommand` | position clamped between `positions.open` and `positions.close`, `max_effort` capped at the instance's (0 = the instance's), sent as a `GripperCommand` goal to `<controller>/gripper_cmd` |
| both | `scripted` | as `direct` | as `direct` | `direct` with the driver commanding the cap from the phase `ref` |
| both | `none` | - | - | binds nothing |

`direct` echoes the clamped command on `lift/<instance>/applied` and `gripper/<instance>/applied`
(same types, transient-local). A command on the topic is fire and forget: the adapter does not await
the result. A `GraspPhase` (`close` or `open`) sends the same kind of goal with the instance's
`positions.close` or `positions.open` and its `max_effort`, the sole gripper unless the phase names an
`instance`, and the phase ends when the `GripperCommand` action returns: a goal that reaches its position
or stalls (a close on an object) is a success, any other abort or cancel fails the phase.
An `open` first detaches whatever the instance's joint carries. A `close` with an `object` attaches it once the goal succeeds, through `EnvironmentManager.grasp_attach` with the TF frame of the tip of the gripper's arm, and fails the phase when the object is not within reach (every simulator carries the object with the hand, see [attach on grasp](../../sim/README.md#attach-on-grasp)). `gripper: none` has no adapter for the kind, so the phase fails as unsupported. `<instance>` is the instance key of the `lift` / `gripper` section of `caps.yaml`, or the mount name
for component caps. The `robots_lift` and `robots_gripper` MCP tools publish these commands and
return the echo. Topic names and clamping live in
[`arena_robots/actuators.py`](../../../../../arena_robots/arena_robots/arena_robots/actuators.py).

## Declaring visualization displays

Adapters surface displays to any visualizer (rviz, rerun, ...) through
`AdapterDisplayHint` entries. The base `Adapter` already declares
`ROBOT_MODEL` + `ODOM`, and `MobileAdapter` adds `POSE` (goal) + `PATH`
(plan), so subclasses only declare adapter-owned displays.

```python
from arena_viz import DisplayKind, StyleSpec

@AdapterMeta.attach(
    accepts={TaskKind.GOTO_POSE},
    bringup=MyBringup,
    client=GotoPoseClient,
    cap="mobile",
    displays=[
        AdapterDisplayHint(
            name="Local Plan",
            topic="{ns}/local_plan",
            topic_type="nav_msgs/Path",
            kind=DisplayKind.PATH,
            style_json=StyleSpec(color=(255, 0, 0), line_width=0.05).to_json(),
        ),
    ],
)
class MyAdapter(MobileAdapter):
    ...
```

`{ns}` and `{robot}` in `topic` / `style_json` are substituted at manifest
publish time. `kind` is a canonical [`DisplayKind`](../../../../../utils/arena_viz/arena_viz/kinds.py)
value; each visualizer ships a renderer per kind. `style_json` is a
serialized [`StyleSpec`](../../../../../utils/arena_viz/arena_viz/style.py),
viz-neutral fields (color, alpha, line_width, enabled) plus an `extra`
escape hatch keyed by visualizer (`extra={"rviz": {"Color Scheme": "costmap"}}`)
for the rare per-viz nudge. `robot_colored=True` replaces the style's color with
the robot's own color from
[`env/colors.py`](../colors.py), which its handles
share, so one robot's paths and handles read as one color.

## Opting into the collision tracker

`CollisionTrackerNode` (in
[`env/robot_manager/collision_tracker.py`](../robot_manager/collision_tracker.py))
is mounted by `MobileAdapter` whenever the mobile cap declares a `footprint`
or a `polygons_dict`. It publishes two topics under the robot namespace each
tick (sim-time gated):

| Topic | Type | Content |
|---|---|---|
| `<robot_ns>/collision_monitor_state` | `nav2_msgs/CollisionMonitorState` | Scalar `polygon_name` + `action_type` for the most severe active polygon. Computed from the true positions of the robot, the static geometry and the pedestrians: it reads no sensor, moves nothing and is not a decision of nav2's `collision_monitor`, whose message type it borrows. |
| `<robot_ns>/collision_events` | `arena_robots_msgs/CollisionEvents` | Footprint contacts, the single definition of a collision: at most one `CollisionEvent` for the top-ranked static geometry the footprint touches (held until the footprint is 1 cm clear of it, so a slide along a wall is one contact) plus one per pedestrian disc it intersects. `kind` is one of the `KIND_*` constants; `obstacle_id` is the static name, `<wall>` for an authored wall, the door's name for a door leaf (kind `wall`), `<map>` for map occupancy with nothing authored behind it, or the pedestrian name. `distance` is reserved for future signed-clearance reporting; v1 is intersect-only and always emits `0.0`. Under `fail_on_collision` a non-empty message ends the episode with outcome `collision`, so that outcome implies a non-empty message in the bag. Without a `footprint` the topic is not published. |

Static geometry is one query of `EnvironmentManager.collision_grid`
(see [env/README.md](../README.md)), kept in sync by the
spawn/respawn pipeline, so the tracker needs no per-episode refresh hook.
Door leaves join that query on every tick from `EnvironmentManager.door_leaves`,
each at its current plan position (closed, part open or open) and ranked as a
wall. A lifting or teleporting leaf counts until it is fully open, and only
doors on the robot's floor count.
`EnvironmentManager.static_polygons` only supplies the reported centroid.
Pedestrians are read from the `arena_peds` topic (`PedestrianFrame`).
For the point drone, the tracker skips the pedestrian's body and device
when the bottom of the collision sphere reaches or clears the person's
head. It obtains the head height from the pedestrian's agent type and
adds the height of their feet. If the body definition cannot be resolved,
the tracker uses the planar contact test.

An adapter that does not subclass `MobileAdapter` mounts the node in
`__init__` and adds it to the env node's executor:

```python
class MyMobileAdapter(Adapter):
    def __init__(self, robot_manager: RobotManager, **bringup_kwargs: object) -> None:
        super().__init__(robot_manager, **bringup_kwargs)
        mobile = self.rm.caps.mobile
        self._collision = CollisionTrackerNode(self.rm, mobile.polygons_dict, footprint=mobile.footprint)
        self.rm.node.executor.add_node(self._collision)

    def release(self) -> None:
        super().release()
        self._collision.shutdown()
```

`Adapter.teardown` runs `release` on the executor's thread when the robot is
removed. An adapter destroys there every node, publisher, subscription and client
it created: destroyed from the event loop, one whose callback is running raises
`InvalidHandle` in the executor.

[`mobile/test_collision.py`](mobile/test_collision.py) is a `MobileAdapter`
subclass that drives a constant forward cmd_vel, for exercising the tracker.
