# arena_runtime sim interface

With pictures: [Simulators](../../../../SIMULATORS.md), [Gazebo](gazebo_simulator/README.md).

`BaseSim` and the four sub-interfaces it combines. Implementations are
registered in `SimulatorRegistry` and instantiated by key at runtime. See also
[human simulator](../../../../arena_runtime/arena_runtime/arena_runtime/humans/README.md) for the pedestrian-logic counterpart
(`BaseHumanSimulator`).

## Sub-interfaces

Defined in [`_interface.py`](_interface.py):

### `ObstacleITF`

[`_interface.py`](_interface.py)

| Abstract method | Signature |
| --- | --- |
| `obstacle_spawn` | `(Sequence[Obstacle]) -> Sequence[bool]` |
| `obstacle_move` | `(Sequence[Obstacle]) -> Sequence[bool]` |
| `obstacle_delete` | `(Sequence[Obstacle]) -> Sequence[bool]` |

### `PedestrianITF`

[`_interface.py`](_interface.py)

| Abstract method | Signature |
| --- | --- |
| `pedestrian_spawn` | `(Sequence[DynamicObstacle]) -> Sequence[bool]` |
| `pedestrian_move` | `(Sequence[DynamicObstacle]) -> Sequence[bool]` |
| `pedestrian_delete` | `(Sequence[DynamicObstacle]) -> Sequence[bool]` |
| `pedestrian_update` | `(PedestrianFrame) -> Sequence[bool]` |

`pedestrian_expect(Sequence[DynamicObstacle]) -> bool` announces the people that sources with a limit may spawn during the episode. By default it does nothing, MuJoCo prepares their bodies with the next `pedestrian_spawn`.

### `RobotITF`

[`_interface.py`](_interface.py)

| Abstract method | Signature |
| --- | --- |
| `robot_spawn` | `(Sequence[Robot]) -> Sequence[bool]` |
| `robot_move` | `(Sequence[Robot], *, stand: bool = False) -> Sequence[bool]`, `stand` also puts the joints at their initial positions (MuJoCo and Isaac, every episode reset asks for it) |
| `robot_delete` | `(Sequence[Robot]) -> Sequence[bool]` |

Gazebo spawns a robot from its URDF with the `<dynamics damping>` of the joints ros2_control commands by position set to 0 (`_free_position_joints`), where Isaac and MuJoCo drop it, so the damping cannot hold an arm back from its trajectory. It zeroes the attribute rather than dropping it because urdfdom rejects a `<dynamics>` with neither damping nor friction.

Every simulator loads the URDF of a robot from `render_robot` in [_robot.py](_robot.py), which calls `arena_robots.served_urdf.serve` with the robot's resolved request and frames, the xacro arguments of the robot (its attributes and `extra`, plus `sim_path`, `namespace` and `gazebo_controllers` in Gazebo), the `optim` parameter, the sensor kinds served without noise (`ideal.sensors.*`) and the sensor topic patches of its effective sensors. It returns the XML (`description`) and the file it is written to (`path`). Gazebo's robot bridge takes its topic mappings from the plugins of the canonical URDF (`Sensor.plugin_bridge_rows`) and the effective sensors (`Sensor.bridge_rows`).

A simulator reads the `ideal.*` parts of its env from `BaseSim.ideal` in [__init__.py](__init__.py) when it spawns a robot: `ideal.noiseless` names the sensor kinds served without noise, and `ideal.odom` asks for ground truth odometry. A simulator that adds noise of its own checks the same parts there.

### Attach on grasp

[`_interface.py`](_interface.py), [`_carry.py`](_carry.py)

`MechanismITF` carries what a closed gripper holds.

| Method | Signature |
| --- | --- |
| `grasp_attach` | `(Robot, joint: str, obj: str, hand: str) -> bool` |
| `grasp_detach` | `(Robot, joint: str) -> None` |
| `held_objects` | `() -> Mapping[str, frozenset[str]] \| None` |
| `object_poses` | `() -> Mapping[str, ObjectPose]` |

`grasp_attach` carries the world object `obj` (an authored name) with the gripper joint `joint` of the robot until `grasp_detach`, and answers `False` when no such object is within reach. `hand` is the TF frame of the tip of the gripper's arm (the arm the gripper cap names, else the robot's only arm, empty without one). `held_objects` maps each robot name to the authored names its grippers carry, and `None` means the simulator does not measure holding: the env node then leaves `Sample.holding` unset and the `robot` entity without a `holding` field. The gripper adapter calls them through `EnvironmentManager`.

One carry policy in [`_carry.py`](_carry.py) serves every simulator. Each authored name maps to the obstacle spawned or moved as `world_<name>` or `<name>`. The obstacle is carried when its annotated bounding box is within 0.05 m of `hand` or of a TF frame below it, the fingers and tool center (its origin within 0.3 m without a bounding box), and its pose in the `hand` frame at the attach is the carry's offset. `grasp_detach` sets it down upright at its yaw below where it is, on the highest annotated box top within 3 m under its box center that lies at most 2 cm above its bottom, else on the floor of the robot (the map height of its TF root, 0 without one), and logs where. A robot delete drops its carries, and `before_reset_episode` puts each obstacle carried since the last reset back where it rested before its first attach. A simulator holds the obstacle through five hooks:

| Hook | Default | Gazebo | Isaac | MuJoCo | flatsim |
| --- | --- | --- | --- | --- | --- |
| `_carry_weld(carry)` at the attach | `False` | `CarryWeld` plugin | `/isaac/WeldPrim` | `/mujoco/AttachPrim` | default |
| `_carry_unweld(carry)` at the release and the reset | `None` | `CarryWeld` plugin | `/isaac/WeldPrim` | `/mujoco/DetachPrim` | default |
| `_carry_lift(obstacles)` at an attach without a weld | no-op | respawns the model from its SDF as a static one without collisions | default | default | removes the outline |
| `_carry_follow(obstacles)` on each tick an unwelded one moved | `obstacle_move` | default | default | default | no-op |
| `_carry_drop(obstacles)` at the release and the reset | `obstacle_move` | respawns a lifted model at the new pose | default | default | adds the outline at the new pose |

A weld holds the obstacle at its attach pose in the frame of the robot body that carries `hand` on every physics step, its collisions off, until the unweld or the deletion of the robot or the obstacle, and the unweld returns the pose the simulator left it at (the hand frame times the offset when it returns `None`). Without a weld the mechanism tick (30 Hz sim time) places the obstacle at the hand frame times the offset. Gazebo's `CarryWeld` world plugin of `arena_gz_plugins` (`/world/default/carry_weld`) resolves the last segment of `hand` to the link it is attached to, sets the model's world pose and zeroes its velocity each PreUpdate, and gives its collisions bitmask 0. Isaac's server holds the prim to the nearest rigid body at or above the prim named by the last segment of `hand` and switches off its colliders' `collisionEnabled`. MuJoCo's server (see [arena_mujoco](../../../../arena_mujoco/README.md#attach-on-grasp)) carries the obstacle with the body that holds the gripper joint, within 1 m of its geometry, its collision off.

`object_poses` gives the map pose of every framed object with the sim time it holds at (`None` for now), by authored name: a loose obstacle, one of interest (`spawn_objects` asks the asset's `of_interest` and the entry's `interest`), one `frame_objects` named since the last `before_reset_episode`, and one a gripper has carried, until it is deleted. A loose obstacle is a physics body whose pose comes from the simulator (`_measured_poses`) on its `OBJECT_POSES_TOPIC`, one `tf2_msgs/TFMessage` stream per simulator that sends the bodies that moved at most every 30 ms of sim time and all of them every second, keyed by `_physics_name` and mapped back to the obstacle pose by `_physics_pose`. Every simulator spawns an obstacle whose asset annotates a `mass` (`_loose_mass`) as a free rigid body of that mass and every other one static. Gazebo rewrites the SDF for it, `<static>` from the mass and on each link a share of the mass with the box inertia of the asset's bounding box, and reads `/gazebo/object_poses` from the `ObjectPoses` world plugin of `arena_gz_plugins`, which sends every non-static model without joints. MuJoCo, Isaac and flatsim read `/mujoco/object_poses`, `/isaac/object_poses` and `/flatsim/object_poses`, flatsim on its box2d engine only and in the plane, keeping z, roll and pitch. An env subscribes once it spawned its first loose object. A loose object let go of falls or rests where physics has it, no `settle`. Every other obstacle is a static body, so a welded one is at the hand frame times its offset and any other where the runtime last put it. Under split rendering the simulator that runs the physics answers, the renderer spawns every obstacle static and the render pose stream carries the measured poses. The env node broadcasts them as TF, see [env/README.md](../env/README.md#object-frames).

### `WorldITF`

[`_interface.py`](_interface.py)

| Abstract method | Signature |
| --- | --- |
| `spawn_walls` | `(Sequence[Wall]) -> bool` |
| `spawn_floors` | `(Sequence[Floor]) -> bool` |
| `remove_world` | `() -> bool` (default raises `NotImplementedError`) |

### `MechanismITF`

[`_interface.py`](_interface.py): door, elevator and stair orchestration. Provides concrete default implementations driven by an internal sim-time tick loop ([`_mechanism_shim.py`](_mechanism_shim.py)) on top of four box/robot primitives. Any simulator that implements the primitives gets door animation, elevator rides, and ped/robot teleport for free, and simulators with native support can override the four top-level methods.

| Default method | Signature | Purpose |
| --- | --- | --- |
| `spawn_doors` | `(Sequence[Door]) -> bool` | spawn door geometry + register runtime; starts the tick loop |
| `remove_doors` | `(Sequence[str]) -> bool` | delete door geometry by name |
| `spawn_elevators` | `(Sequence[Elevator]) -> bool` | spawn cabin walls + synthesized door per elevator |
| `remove_elevators` | `(Sequence[str]) -> bool` | delete cabin geometry + synthesized door by name |
| `spawn_stairs` | `(Sequence[Stairs]) -> bool` | spawn the boxes of each stair or escalator half, register its runtime and `stairs`/`escalator` semantics |
| `remove_stairs` | `(Sequence[str]) -> bool` | delete stair boxes and runtimes by name |
| `remove_mechanisms` | `() -> bool` | remove every stair, elevator and door (world swap) |
| `stop_mechanisms` | `() -> None` | cancel the tick loop (call on shutdown) |
| `attach_human_simulator` | `(HumanSimulator) -> None` | bind the human-sim Protocol that supplies ped positions + ped teleport |
| `spawn_objects` | `(Sequence[Obstacle]) -> Sequence[bool]` | spawn obstacles, an articulated one as a physics model or its link obstacles (see [Articulated objects](#articulated-objects)) |
| `move_objects` | `(Sequence[Obstacle]) -> Sequence[bool]` | move obstacles, an articulated one reset to the initial values of its `joints` |
| `delete_objects` | `(Sequence[Obstacle]) -> Sequence[bool]` | delete obstacles, an articulated one with its link obstacles and semantics |

| Primitive (override required for default behavior) | Signature |
| --- | --- |
| `spawn_box` | `(name, size, pose, material=None, *, velocity=None, comb=False, in_wall=False) -> bool` |
| `move_box` | `(name, pose) -> bool` |
| `move_boxes` | `(Mapping[str, Pose]) -> bool` (optional, defaults to one `move_box` per entry) |
| `delete_box` | `(name) -> bool` |
| `set_robot_pose` | `(sim_path, pose) -> bool` |

A wall, floor, ceiling or box whose material no source has, or whose bucket cannot be reached, spawns with its collision in plain gray. `BaseSim._material` logs one warning per material with the places it looked in.

In Gazebo a robot placed by `robot_move` or `set_robot_pose` stands still, base and joints, through the `RobotTeleport` world plugin of `arena_gz_plugins` (`/world/default/robot_teleport`). An older build without it logs one warning, and robots keep their velocity through gz's `set_pose`. A placement waits at most 5 s for gz and is tried up to 4 times. A teleport carries its send time and the plugin drops it once it is 4 s old, so it lands while the caller still waits or not at all.

Robot tracking is not a primitive to override: call `_register_agent_robot(robot, view)` on spawn and `_forget_agent_robot(sim_path)` on remove, and the base class serves `robot_discs()` / `robot_pose()` from TF.

A simulator reads the base frame and the `cmd_vel` and odom topics of a robot it spawns from `Robot.body_of(view)`, the instance's effective `body` caps. The control mode, config, controllers, sensors and `z_offset` stay with the resolver on `view.model_params`.

Lights follow the same pattern. `spawn_lights(lights)` and `remove_lights()` keep the light table, and every tick pushes each `light` semantic entity whose output changed, after moving frame-anchored and link-riding lights that moved more than 2 cm or 0.02 rad. A simulator renders lights by overriding four no-op hooks:

| Light hook | Signature | Purpose |
| --- | --- | --- |
| `_spawn_lights` | `(Sequence[Light]) -> bool` | create the light entities, dome and sun replacing the default lighting |
| `_remove_lights` | `(Sequence[Light]) -> bool` | delete them and restore the default lighting |
| `_apply_light` | `(light, level, alive) -> None` | render at `level` in 0..1 with the per-fixture alive mask |
| `_move_light` | `(light, position, yaw) -> None` | place a frame-anchored or link-riding light, its direction turned by `yaw` |

A light with `glow` also makes that material of its `owner` entity emit the light's color at `level`: Gazebo recolors the model's `glow_<material>` visual over `/world/default/material_color`, Isaac sets the material's emissive color on the session layer, MuJoCo sets the emission and color of the placement's own glow materials before each render.

The `HumanSimulator` Protocol the shim consumes from the attached human-sim:

| Method | Signature |
| --- | --- |
| `pedestrian_discs` | `() -> Iterable[tuple[str, tuple[float, float], float]]` (sync, ground truth: name, xy, radius) |
| `pedestrian_teleport` | `(Mapping[str, tuple[float, float]]) -> bool` (async) |
| `elevator_doors_changed` | `(Mapping[str, bool]) -> None` (async, cabin name to door open) |
| `stairs_changed` | `(Mapping[str, bool]) -> None` (async, escalator half name to running) |

Optional, looked up with `getattr` so human sims without it keep working:

| Method | Signature |
| --- | --- |
| `set_mechanism_walls` | `(key: str, segments: list[((x0, y0), (x1, y1))] \| None) -> None` (map frame, `None` removes the set) |

The shim calls it with `elevator:<name>` (back and side cabin walls) at elevator spawn and `None` at removal,
and with `door:<name>` (the door segment) only when a door changes between "cannot open for pedestrians"
(gate effectively locked with no authorized agent near, or `activation_distance <= 0` with no pressed plate
driving it) and "can open".

The attachment happens in `BaseHumanSimulator.__init__` (see [human simulator](../../../../arena_runtime/arena_runtime/arena_runtime/humans/README.md)). Without an attached human-sim, the shim still drives doors against `robot_discs` alone and logs a no-op for ped teleports.

Pedestrians ride like robots: the shim counts a ped inside a cabin footprint as an occupant, and when the cabin door has closed behind it the ride hands the destinations to `pedestrian_teleport`. An empty cabin opens for a robot or ped outside within `activation_distance` of its door, a cabin with an occupant only for one within `CABIN_DOOR_THRESHOLD` (0.6 m), so riders queuing for the next trip do not hold a loaded cabin. The shim also tells the human-sim which cabin doors are passable: each tick it collects the cabins whose door turned `open` or left `open` since the last report, starting from closed at spawn and including the close an episode reset causes, and sends them in one `elevator_doors_changed` call, nothing on ticks without a change.

#### Shim behaviour

- Door kinds: `sliding` (slides along start->end), `sliding_split` (boxes `<door>_a` and `<door>_b`, the span
  halves, part from the middle by half the span each, a synthesized cabin door's kind unless its elevator's
  `door_kind` says otherwise), `sliding_top`
  (lifts), `teleport` (drops away, after `transition_time` for a door that fell back to teleport at load) and `hinged` (rotates about `start` by `swing_direction * progress * 90 deg`).
  Sliding and hinged slabs are tested against agent discs: an opening step holds when the slab would enter an
  agent (the swing arc of a hinged door, the wall pocket past the end of a sliding one, either pocket of a split
  one), so an agent pressed against a half-open sliding slab
  does not stop it, and a blocked close re-triggers the door and sets `close_blocked` (semantic
  `blocked_close`) until the remaining path is clear.
- Elevators: the cabins linked through their destinations form a group served by one car, which starts at
  the group's first cabin by name and returns there on reset (`_CarState` per cabin: `present`, `departing`,
  `absent`, `arriving`). Only the cabin holding the car opens its door, so at most one door per group is open,
  and a tick with two is reported as an incident. A call at a cabin without the car (an agent in the call
  radius, or anyone shut inside) waits in `call_since`, and the idle car fetches the oldest call with an empty
  trip. `destination` may hold several realized cabin names (comma separated). A loaded departure goes to
  `_ElevatorRuntime.current_destination()`: the written `target` if set, else round-robin (one step per
  departure). `capacity` (live occupants) suppresses outside calls when full.
  `call_mode: edge` makes outside calls edge-triggered (newcomer in the call radius, or a shut idle cabin),
  so agents waiting in the lobby do not hold a boarded car's door open, while an empty car stays open for
  them instead of closing and reopening. `level` (default) re-fires every tick.
  Door holds are bounded: outside callers keep a loaded car open at most `hold_time` after its first boarder
  entered, an empty car stops answering them once a call elsewhere has waited `hold_time`, and arrivals hold
  the door at most `TELEPORT_GRACE` (10 s sim time) while a call waits, riding along if still inside when
  the car leaves. A recall fetches the car to the recalled cabin and holds it there open.
- Failed rides: a refused/raising robot or ped teleport releases the riders at once (source unsealed, the
  destination stops waiting), and the riders left in the source cabin call the car back. A silent failure is
  released after `TELEPORT_GRACE` (10 s sim time) with a warning.

#### Stairs and escalators

A stair half ([`Stairs`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/world.py)) arrives realized: name prefixed, position in the map frame, `to` naming the partner half on the other level. Its side linings, side walls, seam wall and solid rails come in as ordinary walls through `Level.all_walls`, the open rails and an escalator's skirt brushes through `Level.closed_walls`, each line following the walking surface, so a sloped segment (end higher than start) spawns as boxes pitched along it, stacked in strips (`upright_strips`) thin enough that their ends stand within `WALL_LEAN` (1 cm) of vertical. `spawn_stairs` adds the solid geometry agents walk on, each box in the material of its surface (`Stairs.material_of`).

| Half | Boxes | Velocity |
| --- | --- | --- |
| stairs | `<name>/step_<i>`, one per `steps()` box, solid from the floor (or the well bottom) to the tread, with `risers` set a tread plate on `<name>/riser_<i>` | static |
| escalator | `<name>/base_<i>` from `base()`, slabs just under the treads along the ramp and under the landing | static |
| escalator | `<name>/plate_<i>` from `plates()`, landing plates flush with the floor over the pit before each mouth, spawned with `comb` | static |
| escalator | `<name>/tread_<k>` from `treads(0.0)`: step blocks, or planks on a `belt` | `tread_velocity` |

Objects dressing a staircase (`Stairs.static_models()`, a surface `model` per box plus the staircase's `models`) spawn through `obstacle_spawn` as `<name>/model_<part>`, the ones riding treads (`Stairs.tread_models`) move with them through one `obstacle_move` per tick, and `remove_stairs` deletes them through `obstacle_delete`. A simulator that cannot load a model skips it.

Under `world.levels:=stack` both halves of a pair are joined (`Stairs.joined`): the bottom half spawns the whole stair from mouth to mouth (`Stairs.whole_stair()`, one tread loop, a landing at each end), the top half spawns nothing, and the halves stay for membership, semantics and the pedestrian simulation. A box spawned with a velocity, zero included, is a gravity-free body that moves at it and carries what stands on it through contact friction. Isaac's `Wall` and `Prim` and MuJoCo's `Prim` carry this as `is_static` (default true), which the adapters set from `velocity is None`. `tread_velocities` gives each tread the belt speed along the axis and the climb of its top, level over a step escalator's landing, and the shim sends a tread's new velocity when it changes. The treads never touch the base, the floor, the side walls or each other. They pass through the landing plates, which `comb` makes possible: Gazebo gives comb boxes collide bitmask `0x01` and moving boxes `0xfffe`, MuJoCo gives both contype 1 and conaffinity 0, and Isaac needs nothing since PhysX makes no contacts between its kinematic treads and static boxes.

| Simulator | Moving box |
| --- | --- |
| Gazebo | non-static 1000 kg model with gravity off and the `VelocityControl` system, `set_box_velocities` publishes `/model/<name>/cmd_vel` in the model frame |
| Isaac | `Wall.velocity` with `is_static` false: a kinematic rigid body the server advances by `RigidBodyView.set_kinematic_targets` every physics step, `EditPrims` with `velocity` changes it, a pose edit teleports it |
| MuJoCo | `Prim.velocity` with `is_static` false: a free joint body with `gravcomp = 1` whose qvel the server sets before every step, `EditPrims` with `velocity` changes it |
| flatsim | an ordinary box that follows `move_boxes`, Box2D boxes carry nothing |
| dummy | `spawn_stairs` is a no-op |

Isaac spawns every box through `SpawnWalls`, which carries yaw only, and sets the full orientation of a tilted box (escalator base, belt planks) with a follow-up `EditPrims`. The well of a top half sinks to `-rise/2`, so the Gazebo, Isaac and MuJoCo ground planes lie at z = -3 m, under the level floors.

Under `world.levels:=stack` the simulator frame differs from the abstract one the rest of the env uses. `Realizer.placement()` gives the shift of every level, and a simulator with `STACKS_LEVELS` (Gazebo, Isaac, MuJoCo) places each pose it receives by the level whose abstract bounds hold it: walls, floors and ceilings through their spawn pose, boxes, entities, lights and robot teleports directly. It publishes each robot's `map -> odom` itself as the inverse shift of the level the robot stands on, updated on a teleport and on `robot_changed_level`, which the shim calls when a robot walks past the seam of a joined pair (`Stairs.joined`, no teleport there). Pedestrians reach the simulator on `sim_peds`, the placed copy of `arena_peds`, which the Gazebo pedestrian plugin reads. The Isaac and MuJoCo viewports take a robot frame from `map` minus that robot's map offset, and publish `camera_pose` plus the offset of the robot they track.

Each tick the shim then:

- Counts the robots (`robot_discs`) and pedestrians (`pedestrian_discs`) inside each half's footprint.
- Teleports robots across boarding seams: a robot on a half with a spawned partner (`Stairs.boards` and the `to` half among the spawned stairs) that stands past `Stairs.crossed` goes through `set_robot_pose` to `Stairs.landing(partner, x, y, yaw, travel, partner_travel)`, roll and pitch kept. The landing lies on the partner tread at the spot matching the robot's spot on its own tread, at most `STAIRS_LANDING_BACKOFF` short of the partner's trigger line, heading away from its seam, and z changes by the difference of the two tread tops, so the robot keeps its clearance. Both halves then hold the robot latched until it is seen outside their trigger band, so a stale pose on the source or a robot standing at the landing never sends it back, while a robot that walks back through the partner's seam crosses again. A refused or raising teleport is one incident (`<sim_path>: stair teleport '<from>' -> '<to>' failed: <reason>`) and is retried only after the robot left the trigger band. A half whose partner is not spawned (outside a `level_filter`, or dropped at load) lands nowhere and logs one info line at spawn, an exit-only escalator half never teleports. Pedestrians are teleported by the human simulator, the shim only observes their jump.
- Runs escalator belts: `travel` advances by `Stairs.belt * dt` (towards the seam on a boarding half, mouth-ward on an exit half or one whose partner was dropped) and every spawned tread is re-posed to `treads(travel)`, where the velocity took it, all treads of all halves in one `move_boxes` call. Every tread stays on the stair: one that runs off the far end comes back at the mouth sunk `Stairs.sink` (1 mm on steps) through the landing plate (`STAIRS_PLATE` thick, flush with the floor, over a pit the floor opens for it), slides out just below the floor and rises into place once clear of the plate. On a whole stair the wrap itself happens under the plates at both ends. A stopped escalator keeps `travel` and gets zero tread velocities through `set_box_velocities`, a restarted one its belt velocity again. Gazebo sends that call as one gz `/world/default/set_pose_vector` request run off the event loop and drops a tick's batch while the previous one is still in flight, Isaac and MuJoCo send one fire-and-forget `EditPrims` with every tread, flatsim skips the treads it never spawned. The stairs_demo world (four escalator halves of nine treads) costs one request and 36 poses per tick, which take about 0.2 ms of tick time to compute, instead of 36 `SetEntityPose` calls per tick (1080 per second at 30 Hz).
- Reports `running` changes of escalator halves to the human simulator in one `stairs_changed` call, starting from running at spawn and including the restart an episode reset causes.

A ramp also goes through `spawn_stairs`, as one `Stairs` of kind `ramp` with no partner. It spawns a static `<name>/base_0` slab with its top on the walking surface, or nothing with `floor` off. It has no seam, so the shim moves nobody on it. `EnvironmentManager` drops ramps on a simulator without `STACKS_LEVELS` (flatsim, dummy), so they are plain floor there, with no semantics. The human simulator's `footing` gives the height a body stands at on every spawned stair half and ramp, with the treads where the shim's `stair_travel` has moved them: `RobotManager` adds it to a robot's spawn and teleport poses through `EnvironmentManager.footing`, and `EnvironmentManager` to the z of every world and episode object it spawns or moves.

Semantic kinds `stairs`, `escalator` and `ramp` attach to every spawned half or ramp on gazebo, isaac, mujoco and flatsim:

| Field | Kind | Type | Meaning |
| --- | --- | --- | --- |
| `occupants` | stairs, escalator, ramp | continuous | agents inside the half's footprint, robots by sim path and pedestrians by name |
| members | stairs, escalator, ramp | | those agents, robots first |
| `just_crossed` | stairs, escalator, ramp | predicate | true for the one tick after a robot teleport through this half's seam, or after a pedestrian on this half shows up on its partner, never on a ramp |
| `running` | escalator | discrete, writable | `true` (initial) or `false`, a write sets both halves of the pair, a stopped belt freezes its treads |
| `direction` | escalator | discrete | `up` when the boarding half of the pair is the bottom one, `down` when it is the top one, on both halves, empty without a boarding half |

An episode reset puts every belt back at rest and running, and clears latches, members and `just_crossed`.

#### Articulated objects

The human simulator places every static obstacle through `spawn_objects`,
`move_objects` and `delete_objects` ([`_articulation.py`](_articulation.py)),
which hand a plain obstacle unchanged to the simulator's `obstacle_*` verb.
An obstacle whose object annotation carries `articulation:` and that has link
bundles (`links/<link>/` under the object) spawns as a physics model in a
simulator with `ARTICULATED_PHYSICS` (MuJoCo, Isaac, Gazebo, see below) and
otherwise (flatsim, dummy) expands into one static obstacle per link bundle, named and sim-pathed `<obstacle>__<link>`, its model the link
bundle, posed at `obstacle.pose * link_pose` with the link translation scaled
componentwise by `obstacle.scale` and the scale kept on the link. Each call
sends all its obstacles to the simulator in one batch. Links without meshes
have no bundle and no obstacle. These simulators move joints through the
`obstacle_move` they already have, flatsim places each outline at the z span
of the link box through its full pose.

Each articulated obstacle keeps initial (`articulation.resolve(obstacle.joints)`),
current and target joint values. A `move_objects` call, which is how the human
simulator re-places a known obstacle at an episode reset, takes the new pose and
`joints`, resets current and target to the new initial values and moves every
link. On the mechanism tick each joint steps toward its target at its speed and
the links whose pose changed go to `obstacle_move` in one batch per tick. A step
that would put a moving link's footprint (its link box through the object and
link pose, projected to xy) onto a robot or pedestrian disc holds the whole
object for that tick and marks it `blocked`, it resumes once clear. The
`articulated` semantic kind is attached under the env-prefixed obstacle name on
spawn and detached on delete, its `reset()` returns the joints to their initial
values and the next tick places the links, see
[AUTHORING.md](../../../../arena_simulation_setup/AUTHORING.md#articulated-objects)
for its fields. A light whose `owner` is an articulated obstacle and whose
`link` names one of its non-root links rides on that link: `_apply_lights`
carries its spawn pose through the link motion at the current joint values
(`link_light_pose`) and moves it through `_move_light` with the yaw of that
motion, on the same tick that steps the joints.

A physics simulator implements `_articulated_spawn` and `_articulated_drive`.
`make_physical` derives each link's mass, center and principal moments from
its box (`link_inertias`: the articulation's `masses` entry for the link,
the root's being the asset's `mass` less the listed links where it has one,
else `DENSITY` 150 kg/m3 clamped to `MASS_RANGE`, a link without a box a point
of its listed mass or 0.05 kg at its joint) and each movable joint's
`JointDynamics` (`joint_dynamics`): the friction, damping, armature and
spring the joint's `dynamics` authors, a `friction_coefficient` taken as
that many times the weight the joint moves. What it leaves out comes from
the joint's role (`ANGULAR_ROLES`, `LINEAR_ROLES`), else from its kind
(`ANGULAR`, `LINEAR`), with a default friction raised to `HOLD_MARGIN` times
the worst static gravity load over the joint's range. The drive effort is
`EFFORT_PER_FRICTION` times the friction plus the spring's pull across the
range plus the damping at the joint's speed, with the kind's floor, its
stiffness saturates at the tuning's gap and its damping is critical on the
inertia the joint moves. A link material reaches the simulators as
`surface`: static and dynamic friction, an unset one taking the other's
value or `SURFACE_FRICTION`, and restitution. `_articulated_spawn`
builds the model from them, its root fixed at the obstacle pose and the
links nested at the model frame, contacts within the object and with the
floor off. `move_objects` and `delete_objects` hand the object itself to
`obstacle_move` and `obstacle_delete` (Gazebo respawns a moved one) and
place its joints at the initial values. On each tick `_articulated_drive`
gets one `JointCommand` per object: a semantic write
(`ArticulatedObject.command`) marks the joints it moves as driving, each
driving joint's reference ramps toward its target at the joint's speed but
at most `LEAD` (0.25 s of motion) ahead of the joint, and a joint within its
settle gap leaves the drive and is set onto its target (`place`). A joint
no semantic write drives whose `latch` holds (`Articulation.latch_holds`)
and that sits within `LATCH_CATCH` (0.01 rad, 5 mm) of its closed value is driven toward
closed and held there (`JointCommand.hold`): MuJoCo locks its range at the
reference within `HOLD_SLACK`, in the model and the spec, until the hold
lets go, and Gazebo and Isaac, whose messages carry no hold, keep only the
drive of bounded effort. The
reading that comes back is the current value, clamped into each joint's
range, a joint no drive holds takes its target along, and `blocked` holds
while a driving joint lags its reference by `LAG_BLOCKED` of the lead. A
command whose placement got no reading is placed again on the next tick.

| Simulator | Model | Drive and reading |
| --- | --- | --- |
| MuJoCo | `/mujoco/SpawnArticulated`: one body tree with hinge or slide joints (damping, friction loss, armature, joint stiffness at `springref`), explicit inertia, the link meshes and their convex pieces at the material's dynamic friction and a contact `solref` from its restitution, contacts excluded within the object and with the world body | `/mujoco/DriveArticulated`: one position actuator per joint, gains switched in the compiled model and the spec, `qpos` read back in the same call |
| Isaac | `/isaac/SpawnArticulated`: a fixed-base articulation of rigid bodies referencing the link USDs, their meshes colliding through convex decomposition, revolute or prismatic joints with drives that carry the spring toward its rest while off, a bound physics material per link with one, self collision off, floor colliders filtered | `/isaac/DriveArticulated`: DOF gains, friction efforts, armature and targets through the articulation view once physics has parsed it |
| Gazebo | an SDF model with the root joined to the world, link geometry from the link SDFs with the material's dynamic friction (`mu`, `mu2`) and restitution, joints with damping, friction and `spring_stiffness` at `spring_reference`, moving links masked off the floor (`collide_bitmask`) | the `ArticulatedDrive` system of arena_gz_plugins on `/model/<name>/articulated/command` and `/state` (gz transport, `gz.msgs.Double_V`) |

### `SimLifecycle`

[`_interface.py`](_interface.py): process-singleton host counterpart to `BaseSim`. Owned by `arena_runtime_node` (one instance per process), drives sim-wide pause/unpause and namespace cleanup that cuts across env-scoped simulators.

| Abstract method | Purpose |
| --- | --- |
| `pause` / `unpause` | toggle the underlying sim clock |
| `cleanup_namespace(prefix)` | delete all entities under `prefix`, return count removed |
| `ensure_ready` | block until the sim's services are reachable |
| `ensure_reachable` | the same for a sim the launch started as renderer, starting nothing (default: `ensure_ready`) |

Registered in `LifecycleRegistry` alongside `SimulatorRegistry` ([`__init__.py`](__init__.py)).

`arena_runtime_node` wraps the registered `SimLifecycle` in a liveness-accounting
proxy: two consecutive `pause`/`unpause` failures (`False` or raised) or step
failures mark the sim dead, published latched on `state/sim`
([`SimState.msg`](../../../arena_runtime_msgs/msg/SimState.msg)), see the
[arena_runtime README](../README.md) topic table.
With a renderer beside the physics simulator the runtime offers its env
services only once both are reachable. While it waits for the renderer it says
so once a minute, with the renderer's `slow_start` hint, and it fails when the
renderer is not reachable within `COMPILE_LIMIT_S`. Gazebo loads its
render engine only once a sensor exists, which takes from under a second to more
than a minute on a busy machine. A headless
launch whose EGL opens the GPU adds the `render_engine` model of
`configs/gazebo/render_engine.sdf`, one lidar nobody reads, so it does so at its
own start, and `GazeboHost` counts as reachable once that lidar's gz topic
`/gazebo/render/ready` has a publisher. After 180 s it warns and goes on. A world without that model is not waited for.
Adapters signal a dead transport (a timed-out service call, not a genuine
rejection) by raising [`SimUnavailable`](_interface.py) instead of returning
`False`. `cleanup_namespace` should let it propagate. `arena_runtime_node` never
retries or recovers a dead sim on its own.

## `BaseSim`

[`__init__.py`](__init__.py)

```python
class BaseSim(NodeInterface, ObstacleITF, PedestrianITF, RobotITF, WorldITF, MechanismITF, abc.ABC):
```

Overridable hooks (concrete default no-ops):

| Method | Purpose |
| --- | --- |
| `before_reset_episode()` | episode-boundary hook before every reset, for sim work that must not ride the mid-episode pause path; default no-op |
| `after_reset_episode()` | episode-boundary hook after every reset; default no-op. Gazebo steps the held world one sensor period, the longest robot laser period, waiting up to 2 s for `/clock` to confirm each step, so every robot sensor publishes for the new episode |
| `step(n=1)` | advance simulation by `n` ticks; default no-op returns `True` |

Gazebo, Isaac and MuJoCo launch each robot's stack (robot_state_publisher, controller_manager, urdf_publisher) through `BaseSim._track_robot_stack`, which stops the stack of the robot's previous spawn first, and `robot_delete` stops it through `BaseSim._stop_robot_stacks`. The `twist_stamper` of a ros2_control robot, which stamps `cmd_vel` for its drive controller, comes from `robot_helpers(robot)` and runs in the robot's [helper process](../../../../arena_robots/arena_robots/launch/adapters/README.md#the-helper-process). Isaac and MuJoCo remap the drive controller's odom topic to `odom` on the controller_manager. Isaac's `remove_world` calls `ResetWorld` for the legacy `/World/Walls`, `Doors`, `Floors` and `Elevators` roots and `DeletePrims` for the env's own `env_<id>/Walls`, `Floors` and `Ceilings` roots.

## Lockstep

`SimLifecycle.step_seconds(seconds) -> float` advances a held sim by an exact
sim-time delta, quantized to whole steps of `SimLifecycle.step_dt`, the sim's
own step: the physics step in Gazebo, flatsim and dummy, one ROS exchange in
MuJoCo, one rendered frame in Isaac (see [Loop periods](#loop-periods)). The
lockstep ledger steps in the same quantum. The base raises `NotImplementedError`.
Gazebo sends one `ControlWorld` request with `pause=True` and `multi_step=n`
(both fields in the same message, else gz free-runs). A step of more than one
tick first raises gz `real_time_factor` so the limiter does not pace it, and
the next unpause restores it. A single-tick step leaves the factor alone. A step
returns once `/clock` carries its target, and the next unpause first waits for
`/world/default/stats` to report gz paused at or past that target, since gz undoes
an unpause that lands while a batch is still running. An unpause then waits up to
2 s for `/clock` to move and resends itself up to three times while it stays
frozen and no pause came after it. A pause does not drop queued `multi_step`
iterations, and gz pauses itself when they run out, so after an unpause the host
watches the stats until the clock has run 10 s and unpauses gz again whenever
two reports show it paused with no pause or step called since. Isaac calls
`/isaac/StepSimulationN` and awaits `/clock` reaching the projected target.
MuJoCo asks for the physics steps of `seconds / step_dt` ROS exchanges, at
least one, in one request over the [step link](#step-link) (the server
publishes `/clock` and drains its sensor and control pumps every ROS exchange
tick of sim time inside the call). A socket reply sets the runtime's clock to
the time it carries, over `/mujoco/Step` the host awaits `/clock` reaching the
last step. Its pause, unpause
and namespace cleanup calls are idempotent and are resent every 10 s until
answered, so a request or reply lost in transit cannot hold an env forever.
The dummy host adds the delta to its synthetic clock, so `sim:=dummy` runs the
whole control plane without a physics engine. The flatsim host steps its server over the
step link, over ROS as `control_world` with `multi_step`, and holds the time the
server returns, from a socket reply at once, over ROS once `/clock` reaches it
(see [flatsim backend](#flatsim-backend)). The
dummy, flatsim and gazebo hosts are what
[`tests/ros/`](../../tests/ros/) exercises (gazebo against a headless gz server on an empty world), the gate math itself is
[`lockstep_gates.py`](../lockstep_gates.py) and has ROS-free unit tests.

`arena_runtime_node` exposes it as `sim_lifecycle/step` (valid only while holds are
active and no unpause window is open), plus the lockstep control plane
driving the [`LockstepScheduler`](../lockstep.py). Every adapter advances at
least one physics step for any positive delta, so a delta below half a step
is exactly one step. The env node steps that way to teleport robots
during a reset hold (see the [manager README](../../../../arena_runtime/arena_runtime/arena_runtime/env/README.md)).

Components self-register their data channels via
`sim_lifecycle/lockstep/register` (LockstepRegister: `caller`, `env`,
`channels[]` of `{name, topic, type, period_s, hard}`, a `type` without a
`std_msgs/Header header` is refused). Re-registering under
a `caller` replaces its set, an empty `channels[]` clears it, per-env
registrations drop when their env despawns (the channels of an evicted env are refused until a new env takes its namespace), every registration under a
robot's namespace drops when the robot is torn down (`lockstep/drop`, the
task_server beats of a robot despawned mid-goal), and registrations merge into a
running lockstep live. `register_channels` asks again up to three times while a
request goes unanswered, and an env whose hard channel stays unanswered records
it in each episode's integrity. The arena_humansim adapter self-registers `engine`
(one engine dt) and `peds` (`RENDER_LAG_FRAMES` + 1 engine dt, both hard). Every
`arena_peds` is stamped `RENDER_LAG_FRAMES` engine dt behind the sim clock, and
removing all agents publishes an empty roster at the engine's last stamp, so
`peds` is covered whenever `engine` is. The hunav adapter self-registers `roster` (hard).
The arena_auditory `array_renderer` registers `audio/<robot>` (hard, one
render block, 20 ms for `auditory.array.spec:=four_mic`) and renders off
`/clock` for the same reason as the humansim engine below.
`robot.hearing:=srp|seld` also registers `hearing/<robot>` per fleet robot
(hard, one front-end hop, `LockstepHeartbeat` stamped with the audio
consumed), and the arena_hearing stack registers `belief/<robot>` and
`policy/<robot>` per fleet robot (hard, their publish periods) so the sim
never runs ahead of a belief grid or a speed mask.
The arena_robots task_server registers per-robot beats only while a goal is
active: `nav/<robot>` (hard, pulsed per cmd_vel) during goto_pose for both
nav2 (one controller period) and the goal-window passthrough stacks whose
control loop Arena does not own (rosnav_rl/external, fixed 0.25 s liveness
period, action held open until arrival), `reach/<robot>` and
`gesture/<robot>` (hard, pulsed per JTC controller_state) during reach_pose
/ play_gesture. The arena_planners bridge (`robot.mobile:=drl`) registers
`planner/<robot>` (hard, no keepalive) for the lifetime of its run loop,
with the period snapped to a whole number of physics steps and every pulse
stamped with the observation time its action was computed for, so a
lockstep run steps exactly one planner tick per action: obs at the frozen
boundary, action, step. The `none`, `manual`, and `test_collision` bringups
keep fire-and-forget goto_pose and stay ungated. `arena cam ... --lockstep` registers `cam`
(hard, 1/fps) for the take when a lockstep run is active and, recording or live, films each
frame at the tick the run froze on for it before beating that stamp, so the
take is gated like any other producer and frame-exact at any target rtf. With no
run active it holds and steps the sim itself. A camera server (`arena cam serve`) registers
`cam` under its env for each take and never holds the sim. Beats republish
`LockstepHeartbeat` coverage stamps, and a wall-clock grace watchdog publishes
forward keepalives through legitimately silent phases (MoveIt planning,
nav2 recovery behaviors), pacing the sim at wall rate so a producer that
itself needs sim time to pass cannot freeze the sim. Training-mode robots have no task_server and stay
outside the gate set.
Producers publish with `header.stamp` reflecting the sim time they have
actually covered. A hard channel is satisfied at sim time `T` when its
latest stamp is newer than `T - period_s`, compared at the clock's
nanosecond resolution, `T` being the step's time as `/clock` shows it: a
simulator that keeps whole-nanosecond steps (Gazebo at `sim.dt` 1/30) falls
behind the ledger's sum of steps by a fraction of a nanosecond per step,
so the scheduler waits up to 1 s for the step's clock before the gate and
logs when it does not come. The gate asks whether the producer has covered the
clock, never whether it landed on a window boundary, so a producer whose
own grid is phased against the ledger's cannot deadlock the run. Windows
only pick the step sizes the scheduler takes: each step is a whole number of
`physics_dt` steps up to the earliest due channel, moved on to each later
due while no channel it passes would be left due for longer than its own
period minus the fastest active period, so every channel due inside that
span, across all envs, shares one tick. No step runs past a due tick of a channel
registered `exact` (the learned planners' `planner/<robot>` and the replan beat `plan`), and its next tick
falls one period after its latest stamp. An exact channel needs a stamp newer than one period by
more than the rounding of the clock (0.1 us), so its producer answers every due tick and takes a
period as over up to 1 us early. The launch arg
`lockstep.exact.ticks:=false` registers exact channels like the others. A covered hard channel's next check
falls at its latest stamp plus `period_s`, so one beat never covers more
than one period past its stamp, even when physics steps overshoot the due
tick. A tick that comes a step or more past a channel's due schedules its
next check from the earlier of its due and its latest stamp, so a late tick
does not push the channel off its grid. A producer driven by the sim
clock registers `period_s` equal to its own tick length, which paces the
sim to the producer's true coverage. An elapsed-based rate loop registers
a period strictly above its interval. The arena_humansim engine ticks off
`/clock` itself rather than an rcl timer, so a clock the gate is holding
still owes it the tick the gate is waiting for, and it answers a repeated
clock, which the gate sends while it waits, with its last frame. The env sends
it every robot's pose once per sim step, as soon as TF holds it, and a tick
takes the newest one up to its own time. Both wait at most 5 s of wall time,
and the sim waits with them through the engine channel. A producer
that beats from an rcl timer on the sim clock (the hearing belief and policy
nodes) gets it from `TimeNode.create_timer`, which drops the `EventsExecutor`'s
repeated dispatch of a ready timer, so the timer never runs a period past the
clock the gate holds, and stamps from `TimeNode.sim_time`, which already holds
the time that fired the timer. These producers, the hearing front-ends and every
`LockstepBeat` publish their beat through `ClockEcho`, so like the engine they
answer a repeated clock with their last beat and one lost message does not hold
the gate.

`sim_lifecycle/lockstep/start` (LockstepStart: `target_rtf`, `ungated`, `driven`)
starts a run or reconfigures one in place, and a start with the running
config only resumes it: `target_rtf` of 0 is unpaced
while gates hold the pace and wall rate while no channel is registered,
`ungated` free-steps ignoring every gate. A paced run sleeps against a wall
schedule of the sim time it advanced, so a tick that overruns its share is
repaid from the slack of the next ones, up to 0.25 s of wall time, and a pause,
foreign hold or rebase restarts the schedule. Hard channels freeze-and-wait: the
scheduler will not advance past a tick until every hard channel has a
`header.stamp` covering it, so the weakest hard producer sets the pace by
design. `soft` channels are observed and reported only. The scheduler also
idles while a foreign hold is open (episode resets) and rebases its window
grid to whatever sim time passed meanwhile. A hold granted during a run with
no unpause window open is answered once the step in flight has finished (at
most 10 s wall), and the run takes no step after the grant. An unpause window never unpauses
the sim during a run: the scheduler keeps stepping for it, also under a
foreign hold or `pause`, gated on every hard channel except those registered
in the window holder's env, which stay subscribed and keep their latest stamp
for when the window closes. A failed step is retried under the run's hold
after 1, 2, 4, 8 and 16 s, rebasing on the clock first, and a sixth
consecutive failure ends the run and counts one lifecycle failure.
A `driven` run is unpaced and steps only for requests and open unpause
windows: `sim_lifecycle/lockstep/advance` (LockstepAdvance: `seconds`)
queues sim time, rounded up to whole physics steps, steps it in one call
and answers with the seconds advanced once every hard channel that came due
inside it covers its last tick. Requests run in order, a foreign hold delays them, and a stop,
reconfigure or crash fails the pending ones. arena_training's lockstep envs
step the sim this way, one request per vec step, and gate on their own
observation streams.
`sim_lifecycle/lockstep/stop` ends the run and restores the pre-run
pause state and gz `real_time_factor`, responding as soon as the hold is
released (the guard against a draining gz chunk re-pausing the world runs
in the background). `sim_lifecycle/lockstep/pause` /
`sim_lifecycle/lockstep/resume` freeze and unfreeze the clock within a run
without ending it. Status is the latched `/arena/state/lockstep` topic
(LockstepStatus): `active`, `paused`, `ungated`, `driven`, `target_rtf`,
`pending` (sim seconds owed to advance requests),
`measured_rtf`, `tick`, `registrations`, `waiting_on`, `arrived`, and the
run's cumulative counters: `gated_ticks` (ticks that waited on a hard
channel) and `counts` (per channel topic, the ticks it was `due` on and
the messages `received`), both reset when a run starts. A stall that lasts
10 s logs two warnings. The first names each channel it waits on with its env,
its last stamp and how long ago it arrived, the stamp it needs, and the nodes
that publish its topic. The second gives the length once the channel is back,
was dropped, or the run was stopped, and the publishers at that time. A producer
that never sent reads "nothing received since it registered", one that hung
after sending keeps its publisher and an old last stamp. A node that shut down
leaves the ROS graph at once, a killed one only when its DDS lease ends (120 s),
so until then it reads like a hung one. For a Gazebo sensor the publisher is the
bridge, so a silent one in the graph can mean that Gazebo itself hangs, that the
sensor stopped rendering, or that the bridge no longer passes messages on.

`lockstep.autostart`/`lockstep.channels`/`lockstep.target_rtf`/
`lockstep.paused` params are read once at bringup (launch args
`lockstep`, `lockstep.rtf`, `lockstep.paused` and `lockstep.channels:="..."`,
by default a run starts unpaused at rtf 1, `arena train` starts none), registering the channels under
caller `launch`. Channel specs are `name|topic|type|period_s|hard-or-soft`
with `{env}` expanded per env. CLI: `arena lockstep run [rtf:=N] [ungated]`
(blocks, ctrl-c pauses), `on [rtf:=N] [ungated]`, `off`, `pause`, `resume`,
`status`, and `arena lockstep gate [engine|peds|<spec> ...]` to register
extra channels under caller `cli`.

### Step link

MuJoCo and flatsim take their steps over the link [step_link.py](step_link.py)
builds from `ARENA_STEP_LINK` in the runtime's environment. `socket` sends each
request over the UNIX seqpacket socket `/tmp/arena-step-<ROS_DOMAIN_ID>.sock`,
waiting until the physics server binds it, `ros` calls the server's ROS service
(`/mujoco/Step`, flatsim's `control_world`), and `auto` (default) waits in
`ensure_ready` for the ROS service, then gives the socket 7 s (the server's 5 s
takeover wait and 2 s) to appear and answer a zero-step request, retrying a
refused connect, and keeps the socket when it does, else falls back to ROS with
a warning. `auto` chooses once. Any other value raises. Both servers bind
the socket at start unless `ARENA_STEP_LINK=ros`. A link `feeds_clock` when its
reply carries the new sim time (the socket): the host passes it to
`note_sim_time` and returns without waiting for `/clock`. Over ROS, and in
`auto` before it chose, the host waits for `/clock`. The socket link drops its
connection on any connection error (reset, broken pipe, short read, a step
canceled mid-request) and reconnects on the next step, so it survives a
physics server restart, and its steps, connect included, run one at a time
under one lock. It warns every 10 s while no server takes its connect or a step
stays unanswered, and fails a step with `SimUnavailable` on a connection error,
which the lockstep retries. The reply time is rounded to the nanosecond, as the
server stamps `/clock`.

## Loop periods

Every simulator runs up to three loops: the physics step, the render frame
(camera images) and the ROS exchange (joint states, sensors, commands, `/clock`).
`sim.dt:=<s>` asks for one period for all three, `sim.dt.physics`,
`sim.dt.render` and `sim.dt.ros` override one each. `arena_runtime_node` takes
them as the `sim.dt*` params and resolves them in
[loop_rates.py](loop_rates.py) against the `LoopConstraints` of the simulator's
lifecycle host (`loop_constraints()`), then runs the simulator at the result
through `apply_loop_rates()`. Nothing given keeps the defaults below and calls
nothing.

`sim.dt.ros:=0` and `sim.dt.render:=0` ask for every physics step and settle
last, at the finest period the constraints leave. With another `sim.physics`,
`sim.dt.render:=0` keeps the render default instead. `sim.dt:=0` and
`sim.dt.physics:=0` are errors. Whatever the ros period, `/clock` also goes out at
the end of every step request and at every pause, and it never runs finer than the
physics step.

The resolution is best effort. Each period the launch gives is kept unless it
conflicts with one of higher priority, physics first, then render, then ros, and
moves to the nearest period that fits. A physics step it leaves out stays at the
default, and the given periods round to whole steps of it. Each other period it
leaves out starts from the default and moves to fit the given ones. A period
below 1 us is an error. Every move is a warning of
`arena_runtime_node` naming the period, the value used and the rule.

| | default physics / render / ros | constraint | applied through |
| --- | --- | --- | --- |
| MuJoCo | 0.002 / 0.02 / 0.02 s | ros a whole multiple of physics, render of ros (cameras render on every n-th tick) | `/mujoco/SetLoopRates` |
| Isaac | 0.004 / 0.02 / 0.02 s | render a whole multiple of physics, ros of render (the exchange graphs tick through an `IsaacSimulationGate` every n-th frame), an odd number of physics steps per frame under `sim.isaac.physics:=newton` | `/isaac/SetLoopRates` |
| Gazebo | 0.0333 s for all | physics and render in one loop, both follow the first given one, ros any period from the physics step up | gz `/world/default/set_physics` `max_step_size`, `ClockPublisher` `/world/default/clock_period` for `/clock` |
| flatsim | the server's `physics_dt` for physics and render, the larger of 0.02 s and `physics_dt` for ros | physics and render fixed at server start, a different request only warns, ros any period from the physics step up | the server's `ros_dt` |
| dummy | 0.0333 s for all | as Gazebo | the synthetic clock |

`arena_runtime_node` exposes the physics step and ROS period it resolved as its
params `sim.loop.physics` and `sim.loop.ros` (nan until resolved), and hands them
to every env, in the `physics_dt` and `ros_dt` of the `RegisterEnv` response or, for
the envs it spawns, as the `sim.loop.physics` and `sim.loop.ros` launch args (0 =
the default).

Under Gazebo `/clock` comes from the arena_gz_plugins `ClockPublisher` in the world
itself, whose period `arena_runtime_node` sets on `/world/default/clock_period`. No
relay node sits between gz and `/clock`.

A ROS exchange faster than the render frame is not possible in Isaac: the ROS
graphs tick on the app frame, so a faster exchange would need them driven from
the physics step (`OnPhysicsStep`), outside the render.

## Robot control and physics per simulator

| | MuJoCo | Isaac | Gazebo |
| --- | --- | --- | --- |
| physics step | `sim.dt.physics`, default 0.002 s | `sim.dt.physics`, default 0.004 s, five per rendered frame of 0.02 s (`sim.dt.render`), one solver substep under newton | `sim.dt.physics`, default 0.0333 s (`empty.sdf` `max_step_size`) |
| lockstep quantum | the physics step | the rendered frame | the physics step |
| position servo | PD with the `drives` kp and kd of the robot's caps (default revolute kp 100 N m/rad per N m of effort and kd kp/20, prismatic sized for a 2 mm sag and critically damped), force clamped to the effort | the same drive | gz_ros2_control position mode: velocity target `0.1 x update_rate x error`, force clamped to the effort |
| servo rate (revolute) | 20 per s | 20 per s | 2 per s per 10 Hz of the controller manager's `update_rate` (20 per s at go1's 200 Hz, 5 per s at 50 Hz) |
| gravity compensation | none | none | none |
| joint armature | `max(URDF, min(0.2, effort / 50))` kg m^2 | URDF | URDF |
| command and joint state exchange | every `sim.dt.ros` of sim time (default 0.02 s) | every `sim.dt.ros` (default one rendered frame, 0.02 s) | every physics step |
| camera rate | URDF `update_rate`, checked every `sim.dt.render` | the divisor of the render rate nearest the URDF `update_rate` (a 30 Hz camera runs at 25 Hz at 50 Hz render) | URDF `update_rate` |
| `odom` with `odom_topic: odom`, or of any robot under `ideal.odom` | ground truth from the free joint | ground truth from the base pose, twist differenced | `pose_to_tf` from the model pose, twist differenced |
| `odom` of a robot with a drive controller | the controller's speed at the pose and frames in TF | the same | the controller's speed at the model pose |
| command interfaces | position, velocity, effort | position, velocity, effort | position, velocity, effort |
| effort-commanded joint (`drives.<joint>.command: effort`) | motor actuator applying the commanded effort, a position servo with the joint's `drives` gains holds the spawn pose until the first finite effort command | zero-gain drive after the same spawn hold | effort command, gz_ros2_control's `hold_joints` until a controller claims the joint |

The gains are the `drives` fact block of the instance's caps, derived from the URDF unless a robot's caps.yaml or an instance override sets them, and travel to the simulators as `kp`, `kd` and `effort` params of the served URDF's ros2_control joints.

In Gazebo a joint below its URDF position limit gets no servo force (DART 6.13 `JointConstraint::update` handles it as a limit only), so a loaded position joint that a spawn transient pushes onto its limit stays there. A robot's URDF limits therefore sit outside the range its caps command. The same holds past the URDF velocity limit: under `sim.physics:=gazebo` a loaded lift that gravity drives past its velocity limit drops to its lower stop and ignores every later command, as TIAGo's torso (0.07 m/s) rests at -0.05 m below its `[0.0, 0.35]` lift range.

## Sim-paused invariant

The sim is paused for the entire body of `EpisodeNode._reset_episode`. Only
node-discovery and lifecycle signals are observable while the sim is paused;
tf, costmap, and sim-clock topics are not advancing, except for the single
physics steps a robot teleport takes through `sim_lifecycle/step` until TF
shows the robot landed. `switch_controller` is the
one controller_manager call that needs the sim to tick (on both gz_ros2_control
and Isaac's `ros2_control_node`, whose update loops follow sim time), so
controller activation lives inside the robot bring-up unpause window.

## Registered implementations

[`__init__.py`](__init__.py): `SimulatorRegistry` maps
`SimSimulator` keys to async factory functions:

| Key | Class | File | Notes |
| --- | --- | --- | --- |
| `dummy` | `DummySimulator` | [`dummy_simulator.py`](dummy_simulator.py) | no-op entity verbs; `DummyHost` publishes a synthetic `/clock` (wall time minus paused time plus stepped time, also while paused) and supports `step_seconds` |
| `flatsim` | `FlatsimSimulator` | [`flatsim_simulator/flatsim_simulator.py`](flatsim_simulator/flatsim_simulator.py) | client of the flatsim server (2D Box2D, no renderer), one world for every env. `FlatsimHost` pauses and steps the server, which owns `/clock`. Optional feature |
| `gazebo` | `GazeboSimulator` | [`gazebo_simulator/gazebo_simulator.py`](gazebo_simulator/gazebo_simulator.py) | Gazebo (Ignition) via gz-transport. Discovery runs on a port pair per ROS domain (`GZ_DISCOVERY_MSG_PORT` = 5500 + 2 x `ROS_DOMAIN_ID`, `GZ_DISCOVERY_SRV_PORT` one above, below the DDS port blocks), set by `source arena`, by the `arena launch` / `arena env` supervisor for every process it spawns, and by `arena_runtime.launch.py` for everything it starts, so forks and lanes never receive each other's gz discovery. A shell that changes `ROS_DOMAIN_ID` after sourcing re-exports both before calling the `gz` CLI. `pose_to_tf` turns the bridged model pose into `odom -> base` and republishes a ros2_control robot's controller odometry on `odom` with that pose and those frames, so the pose follows teleports and the twist stays the wheel reading. A robot with no controller odometry (`odom_topic: odom`, go1 and a1) gets, as every robot does under `ideal.odom`, the pose itself on `odom` with the twist differenced between consecutive poses in the base frame, the ground truth MuJoCo and Isaac publish for it. A jump faster than 20 m/s or 20 rad/s, a teleport, reads as standing still, in Isaac's differenced twist too. With the GUI on a display that renders GL in software (Xvfb, xrdp) and VirtualGL reaching a GPU, `gz sim` runs under `vglrun -d egl`, so ogre2 renders on the GPU instead of llvmpipe, and `arena feature gazebo install` installs VirtualGL |
| `isaac` | `IsaacSimulator` | [`isaac_simulator.py`](isaac_simulator.py) | Isaac Sim integration |
| `mujoco` | `MujocoSimulator` | [`mujoco_simulator.py`](mujoco_simulator.py) | MuJoCo server over the `/mujoco` services, see [arena_mujoco](../../../../arena_mujoco/README.md) |

Flatland and Unity have stubs (commented out) in `__init__.py`; they are not
active. The active simulator is selected by `node.conf.Arena.SIM` and
instantiated via `SimulatorRegistry.get(key, **kwargs)`.

## Split rendering

`sim` is the simulator to see and `sim.physics` the one that runs the physics,
MuJoCo by default under `sim:=isaac` and `sim:=gazebo` when installed.
When they differ, [`render.py`](render.py) builds the env's simulator as the
physics adapter with the `Rendered` mixin on top, and one physics-off instance
of the visible simulator, shared by every env, shows its world:

- Walls, floors, obstacles, boxes, pedestrians and the links of articulated
  objects are spawned in both simulators. Ceilings, lights and the viewport go
  to the visible one alone, its adapter being a `Renderer`
  ([`_renderer.py`](_renderer.py)). Robots spawn there from the same URDF
  without dynamics or control.
- `Renderer.SENSORS` names the URDF sensor types the visible simulator draws,
  `RENDERED_SENSORS` on the physics adapter. The physics side loads the URDF
  without them (`without_rendered_sensors` in [`_robot.py`](_robot.py), written
  beside the served URDF as `<sha>.physics.urdf`), so each topic has one
  publisher. Isaac draws color and depth cameras and `gpu_lidar` lidars, Gazebo
  and MuJoCo draw cameras and every lidar and ray type.
- Once per render period of sim time, on `/clock`, the env publishes one pose
  packet on `/<sim>/render/poses` (`tf2_msgs/TFMessage`, every entry stamped
  with that tick): each robot from TF at the stamp as `world -> <robot>`, each
  link behind a joint that is not fixed as `<robot> -> <link>`, and every
  obstacle, door leaf, articulated link, carried object or box moved since the
  last packet as `world -> <name>`. A lookup waits up to 0.25 s of wall time
  for TF to reach the stamp, then takes the latest. The render period is
  `sim.dt.render`, else the period of the env's fastest camera or lidar, at most
  what `Renderer.render_cap` allows, and 33.3 ms when the env has neither. The
  cap is 33.3 ms, none under Isaac. Under Gazebo, while its window is closed and
  the rate of its fastest drawn sensor is a multiple of the others', it is that
  sensor's period. A period that would draw a lidar's scan later than its
  due time (25 Hz at 33.3 ms) is shortened until every scan fits, at the least to
  the `/clock` period, since a learned planner waits for each scan. A
  `sim.dt.render` that does not fit is kept and logged as a warning.
- The visible simulator's cameras and lidar scans arrive as a latched JSON
  list of `topic`, `type` (`sensor_msgs/msg/Image` when absent), `period` and
  `depth` on `Renderer.cameras_topic`. The env claims the ones under its
  robots' namespaces and registers each as a hard lockstep channel
  `render<topic>` with period `max(period, render period) x depth`, so
  lockstep waits for the frame or scan of a packet before it runs `depth`
  sensor periods ahead.
- A renderer loads what it draws with the first picture, which can take minutes. A
  reset that spawned something waits for that picture before its episode starts
  (`await_picture`).

The visible simulator writes no `/clock`: the physics simulator's host owns
pause, step and time. Of the visible simulator's `SimLifecycle` the runtime
calls only `cleanup_namespace`, after the physics simulator's, when an env is
evicted or cleaned up. Gazebo steps its own clock to the stamp of each packet
(`RenderPoses` in arena_gz_plugins).

Several runtimes can share one physics-off Gazebo (`sim.render.shared` and
`sim.render.slot` in [BRINGUP.md](../../../../arena_bringup/BRINGUP.md)). Each
runtime keeps its own ROS domain, physics and lockstep. The shared Gazebo lists
their domains in `ARENA_RENDER_DOMAINS`, takes the pose packets of all of them
and steps its clock to the earliest head stamp once each domain holds a packet,
and a runtime that stops publishing for 30 s no longer holds the others back.
A runtime behind the shared clock (it joined late or restarted) runs at an
offset to it, and its render bridge goes through `render_restamp` of
arena_gz_plugins, which moves every frame back by that offset, so every
runtime's frames carry its own stamps. A Gazebo of one runtime has no offset,
and the env node warns when its plugin publishes one, which an arena_gz_plugins
older than the runtime does with several envs. A runtime's entities are
named `env_<100 x slot + i>` and placed from 1 km x slot along y, which keeps
the runtimes apart in the one world. A shared physics-off Isaac
(`render_domains:=`) serves the same runtimes with one ROS node per domain: it
renders the head packet of every domain in one frame and publishes each camera,
lidar and pedestrian in the domain of the runtime that spawned it, with that
runtime's stamp.

## flatsim backend

`sim:=flatsim` runs the [flatsim](../../../../flatsim/README.md) server, one
process for the whole runtime, started by `sim.launch.py` through
`arena feature flatsim launch`. It is an optional feature
(`arena feature flatsim install`): arena_runtime does not depend on it, and
selecting the sim without it fails with the install hint. The server owns
`/clock`, steps one world that holds every env at its realizer offset, as
Gazebo and Isaac do, and publishes each robot's
`map -> odom`, `odom -> base`, Odometry, zero joint states for the base joints and sensor
messages. Its interface is documented in the flatsim README, the notes here
are what Arena sends it.

- [`FlatsimHost`](flatsim_simulator/flatsim_simulator.py): `pause` and `unpause` are
  `control_world` calls. `step_seconds` steps over the [step link](#step-link)
  in chunks of at most one sim second, the server takes the steps before it answers, and the
  call returns once arena_runtime_node's own clock carries the returned time.
  `cleanup_namespace` deletes every entity, floor and robot whose name starts
  with the env prefix `env_<id>/`.
- [`FlatsimSimulator`](flatsim_simulator/flatsim_simulator.py): the per-env client. It
  keeps no world of its own. Spawns and deletes are service calls, pedestrians
  go out on `/flatsim/discs` and door and cabin moves on `/flatsim/poses`
  without waiting for an answer, as Gazebo's `move_box` does, since the
  mechanism moves every door on every tick.
- Geometry: wall segments and obstacle footprints are static outlines, sent in
  one call per spawn. Doors are boxes behind the four mechanism primitives,
  pedestrians are discs fed by `pedestrian_update`. Stairs steps and treads are
  boxes like any other, so a planar robot cannot climb them.
- Levels: floors define level slabs. A robot collides and casts rays only
  against the level containing its z. The shipped multi-level worlds lay their
  levels side by side in xy at one z, so an elevator ride there is an xy
  teleport within one level. An entity that ends within 0.05 m above its level
  floor, such as an elevator cabin floor, is no obstacle.
- Robots: body from the `body.outline` of the instance's caps (the convex hull of the base, fixed-link and wheel collision geometry in the rendered URDF, of every link at the standing pose for a robot with a walking policy, at most 8 vertices), the mobile cap footprint with a logged warning for a robot without collision geometry, driven by the Twist on
  `<robot>/cmd_vel` through a [drive model](flatsim_simulator/planar.py) read from
  the `planar` block of the `mobile` section of the robot's `caps.yaml`, the same keys for every
  robot (read from the instance's effective caps, so a per-robot override of `mobile.planar` or `mobile.limits` applies): per-axis (linear, lateral, angular) velocity bounds and acceleration from `limits`,
  gain, a first-order `lag`, a `traction` cap on planar acceleration, the
  `pivot` x the body turns about (`front` or `rear` in the file, the wheel joint x of the URDF) and the command `timeout`. A diff drive has
  lateral bounds `[0, 0]`. A robot without the block is unbounded and moves
  sideways only when `is_holonomic`. The base controller does not run. The
  cap's `min_turning_radius` bounds the turn rate of a car-like base at its
  forward speed over that radius. The adapter launches `robot_state_publisher`,
  the server gets the URDF and the tf topic of the env.
- Arm, torso and gripper joints: a ros2_control robot with controllers besides its
  base controller and `joint_state_broadcaster` gets a `controller_manager` on `mock_components/GenericSystem`
  (`mock_arm_hardware` in [_urdf.py](_urdf.py)), which keeps only the position-commanded
  and mimic joints, so those joints track their commands kinematically and the same
  `control.yaml` controllers load, except `policy_controller`: a legged robot drives as a
  base, its bringup gets `run_policy:=false` and no policy runs. The server leaves these
  joints out of its joint states.
- Odometry: the pose is the exact body pose. The twist is the wheel reading,
  the body twist divided by the gain and taken at the pivot, so it tracks the
  command like a wheel-odometry twist does while the IMU reports the body rate.
- `sim.flatsim.dynamics:=rigid|kinematic`: a runtime argument, the same for
  every env. `rigid` (default) lets walls and obstacles stop or push the robot
  while pedestrians touch it without pushing, `kinematic` lets it pass through.
  Collision events come from the env node's collision tracker in both.
- `sim.flatsim.physics:=auto|box2d|warp|batch`: a runtime argument, the engine
  of the server. `box2d` steps on the CPU, `warp` runs physics and every ray cast
  on the GPU, `batch` runs flatsim's batched Warp core on the GPU or the CPU,
  `auto` takes `warp` when GPU passthrough is on, else `box2d`.
- Sensors: `laserscan`, `pointcloud`, `imu` and `contact` specs, each at its
  own update rate rounded to whole physics steps, and every sensor publishes
  once more when an episode reset ends (`republish`). Lidar and camera geometry
  comes from the URDF `<sensor>` block backing the spec (the mobile cap's
  `laser` block when there is none), the mount from the joint chain. Rays
  respect height: a beam hits an entity only where the entity's z extent
  holds it, so one cast per azimuth yields the scan and every ring of a 3D
  lidar cloud. A downward beam that meets nothing first returns its level
  floor, so a costmap raytraces through the voxels it crosses as it would on a
  real floor. Depth and RGB-D cameras yield a decimated cloud, images are not
  produced. The IMU reports yaw, yaw rate and the body acceleration of the
  last step plus gravity. Contacts list the entities the footprint touches.
- Lockstep: no channel is registered, so the other producers set the strides.
  A step is complete when the service answers, every message of it is already
  published.

## Drive limits of a ros2_control base

For every robot with a mobile cap, Gazebo,
MuJoCo and Isaac overlay the base controller's limit keys from the instance's
effective `planar` (its velocity and acceleration read from `limits`)
(`overlay_planar_limits` in [_control.py](_control.py)): `linear.x`, `linear.y` and
`angular.z` `min_velocity`, `max_velocity`, `max_acceleration` and
`min_acceleration`, written for every axis whose `has_velocity_limits` or
`has_acceleration_limits` flag the controller sets and never an infinite limit (the
key stays unset, which the controllers read as unbounded). `effective_control_yaml` reads the chassis config from `RobotView.control_config(sim)`, the `control.yaml` overlaid key by key with `control.<sim>.yaml`. `control.yaml` carries the flags and no limit values.

The same function writes the drive controller's frames (`base_frame_id` from the instance's `body.base_frame`, `odom_frame_id` from its `mobile.odom_frame`, `overlay_drive_frames` in [_control.py](_control.py), the `control*.yaml` files do not carry them) and the drive controller's geometry from the instance's canonical URDF over its parameters (`overlay_drive_geometry` in [_control.py](_control.py), measured by `arena_robots.urdf_facts.drive_geometry`): `wheel_radius` and `wheel_separation` for diff drive, `kinematics.wheels_radius` and `kinematics.sum_of_robot_center_projection_on_X_Y_axis` for mecanum, `wheel_radius`, `wheel_positions_x` and `wheel_positions_y` for swerve, and those plus `wheel_angles` for omni, in every simulator including flatsim's mock controllers. `control.yaml` does not carry them.

`render_ros2_control_yaml` names the file it writes as the `params_file` of every controller in the `controller_manager` section, so each controller node loads its own section of that file. It also sets `enforce_command_limits` in that section: false, so the controller manager does not limit commands, unless the robot's `limits` request asks for it (true or a joint list, see [setup files](../../../../arena_robots/arena_robots/config/setup/README.md#command-limits)). A control config that sets the key itself wins. A joint list also puts `<limits enable="false"/>` on every other `<ros2_control>` joint of the served URDF.

## Adding a new simulator

1. Subclass `BaseSim`; implement all abstract methods from the four
   sub-interfaces. Define `SIM_NAME` (`ClassVar[str]`), consumed by
   `MechanismITF.__init__` to tag semantics with the simulator key.
   `before_reset_episode`/`after_reset_episode`/`step` default to no-ops,
   override only if the simulator needs episode-boundary or stepped-sim work.
2. Implement the four `MechanismITF` primitives (`spawn_box` with its
   `velocity`, `comb` and `in_wall` keywords, `move_box`, `delete_box`, `set_robot_pose`)
   to get door, elevator and stair animation out of the box, override
   `move_boxes` when the simulator can move many boxes in one request, and call `_register_agent_robot` on spawn / `_forget_agent_robot`
   on remove so the door gate can see the simulator's robots. Override
   `spawn_doors`/`remove_doors`/`spawn_elevators`/`remove_elevators` only if
   the simulator has native door support that supersedes the shim, and call
   `await self.stop_mechanisms()` from `shutdown` if you use the defaults.
3. Register a lazy async factory:

```python
@SimulatorRegistry.register(SimSimulator.MY_SIM)
async def lazy_mysim(**kwargs: typing.Unpack[SimKwargs]) -> BaseSim:
    from .my_sim import MySimulator
    return await MySimulator.create(**kwargs)
```

4. Add `MY_SIM = "my_sim"` to `SimSimulator` in `arena_bringup/constants.py`.

Build a robot's robot_state_publisher with `_control.state_publisher_node`, whose `publish_frequency` of 1000 Hz puts every joint_states message on /tf instead of rsp's 20 Hz default.
