# Worlds

Each world is a directory under `arena_simulation_setup/worlds/<name>/`. The
directory name is the canonical identifier consumed by `WorldIdentifier`.

## Directory layout

```
worlds/<name>/
|-- world.yaml          # the world, every level (format: arena-world/2)
|-- kg.yaml      # optional KG (format: arena-kg/1)
|-- map/
|   |-- <level_id>.png  # preview map per level, written by touch_world
|   `-- <level_id>.yaml
|-- scenarios/
|   `-- <scenario>/
|       |-- scenario.yaml     # Scenario (format: arena-scenario/2)
|       |-- scenario.json     # alternative; ScenarioView tries .yaml first
|       |-- <agent_type>.yaml # optional scenario-local arena_humansim agent types
|       `-- <task layer files> # optional, read by the active task layer
`-- assets/
    `-- <domain>/
        `-- <asset_type>/
            `-- <name>/       # world-local asset; overrides network-fetched assets
```

A scenario folder may carry the files of a task layer beside `scenario.yaml`, so
switching the scenario between episodes switches the layer's configuration with
it. The `casper` layer reads `goal.json`, `team.yaml`, `scene.yaml` and
`casper.yaml` from the folder of `task.scenario.file`, see
[arena_casper](../../task_layers/casper/arena_casper/README.md).

A world without `format:` in its `world.yaml`, or with one
`<level_id>/world.yaml` per level, is format 1 and loads through the legacy
loader with a deprecation warning. `touch_world <name> --migrate` rewrites it
as format 2, see [AUTHORING.md](../AUTHORING.md#format-1-worlds).

## `world.yaml` schema

| scope | key | content |
| --- | --- | --- |
| world | `format` | `arena-world/2`, required |
| world | `layout` | `spread` by default, every level a floor plan of its own, or `stacked`, every level at its `elevation` over one shared floor plan, see [AUTHORING.md](../AUTHORING.md#stairs-and-escalators) |
| world | `defaults` | `floor` (material or `false`), `ceiling` (mapping or `false`), `wall` (`{kind}` or `{material}`), `door` (any door field but `name`, `span`, `semantics`), inherited where an item does not set the key |
| world | `schedules`, `signals` | standalone semantic entities, see [AUTHORING.md](../AUTHORING.md#m2-kinds-params-and-timelines) |
| world | `levels` | list of levels, each with a unique `id`, written out or linked as `{from: <world>[:<level id>], id, prefix}` (a world name or a `./` path under this world, see [AUTHORING.md](../AUTHORING.md#linked-levels)) |
| level | `elevation` | floor height in metres, by default a storey of 3 m per level before it |
| level | `zones` | `name`, `polygon`, `floor`, `ceiling`, `walls`, `semantics` |
| level | `walls` | `{path, closed, kind or material}` polylines |
| level | `doors` | see [Door fields](#door-fields) |
| level | `elevators` | see [Elevator fields](#elevator-fields) |
| level | `stairs` | stairs up from this level, see [Stairs fields](#stairs-fields) |
| level | `escalators` | escalators up from this level, see [Stairs fields](#stairs-fields) |
| level | `objects` | static obstacles, the scenario `objects:` schema |
| level | `humans` | pedestrians, the scenario `humans:` schema |
| level | `lights` | fixtures and ambient lights, see [AUTHORING.md](../AUTHORING.md#lights) |
| level | `sounds` | standalone sounds, see [AUTHORING.md](../AUTHORING.md#m2-kinds-params-and-timelines) |
| level | `microphones` | see [microphones](#microphones) |
| level | `pedestrian_walls` | `true` by default, `false` drops the occupancy-detected pedestrian collision walls (robot collision tracking reads the map regardless) |

```yaml
format: arena-world/2
levels:
- id: '0'
  zones:
  - name: central_hallway          # required, unique across the world
    polygon: [[8, 0], [12, 0], [12, 34.2], [8, 34.2]]   # open ring, interior is floor
    floor: Concrete_Smooth          # MaterialIdentifier: Name, Domain/Name, [Name, {modifiers}], false for none
    ceiling:                        # false for an open zone
      height: 3.0                   # top height (m), derived from the walls when absent
      material: Concrete_Smooth
      cast_shadows: false
      lights: {fixture: panel, spacing: 2.4, lumens: 3600}   # ceiling rig
    walls: outline                  # walls along the polygon, or {outline: true, open_to: [zone], kind|material}
    semantics: [{state: max_speed, value: 1.5}]
  walls:
  - {path: [[8, 0], [9.25, 0]], material: Plaster_Wall}
  - {path: [[0, 25.1], [8, 25.1]], kind: patient_room_walls}   # WallIdentifier name
  doors:
  - {name: main_hallway_entrance, span: [[9.25, 0], [10.75, 0]], kind: sliding, material: Aluminum_Anodized}
```

A wall path without `kind` generates plain wall segments with its
`material` (or the `wall` default). A path with `kind: <name>` is resolved via
`WallIdentifier(name)` at simulation time, see
[tree/Wall.py](../src/arena_simulation_setup/tree/Wall.py) and
[shared/walls.py](../src/arena_simulation_setup/shared/walls.py). Repeated
walls are merged and every door cuts the walls it lies on, the runtime reads
the result from `Level.all_walls`.

### `Door` fields

| key | default | meaning |
| --- | --- | --- |
| `name` | required | unique within the world |
| `span` | required | opening endpoints `[[x, y], [x, y]]`. A `sliding` leaf opens past the second point by its own length. A leaf that would rest on another door's span opens past the first point instead, or as `teleport` when both sides are taken, snapping open and closed after its `transition_time` |
| `kind` | `sliding` | `sliding`, `sliding_split` (two half-span leaves part from the middle, each opening past its own end by half the span, a `sliding` leaf when either pocket rests on another door's span), `sliding_top`, `teleport`, `hinged`. A door that loads as another kind than it is written with logs a warning, once per process, naming it and the doors in its way |
| `width` | `0.1` | metres |
| `height` | `2.0` | metres |
| `material` | door default | `MaterialIdentifier` |
| `activation_distance` | `3.0` | scalar or `[a, b]`, stored as a 2-tuple, only `max()` of the two drives the trigger radius |
| `transition_time` | `1.0` | seconds to fully open/close |
| `hold_time` | `2.0` | seconds held open after trigger clears |
| `semantics` | `[]` | attaches a scripted kind, see AUTHORING.md |

### `Elevator` fields

| key | default | meaning |
| --- | --- | --- |
| `name` | required | unique across the world |
| `position` | required | cabin center |
| `size` | `[2.0, 2.0, 2.0]` | cabin `[x, y, z]` |
| `door_side` | inferred | cabin face the door opens on (`+x`, `-x`, `+y`, `-y`), inferred from the nearest wall (<= 1 m) at load when absent, `+x` without one |
| `door_kind` | `sliding_split` | cabin door kind, any [door](#door-fields) `kind` |
| `material` | elevator default | `MaterialIdentifier` |
| `destinations` | `[]` | names of the cabins a ride goes to, on any level. The runtime rides to the first |
| `activation_distance` | `3.0` | metres, the reach of an outside call while the cabin is empty; a cabin with a rider aboard reopens only for a body within 0.6 m of its door |
| `transition_time` | `1.0` | seconds |
| `hold_time` | `2.0` | seconds |
| `travel_time` | `3.0` | seconds between levels |
| `accept_outside_calls` | `true` | whether hallway buttons can summon the cabin |
| `recall_on` | `null` | regime name. While asserted, refuses calls and holds the cabin door open |
| `semantics` | `[]` | attaches a scripted kind, see AUTHORING.md |

### `Stairs` fields

A `stairs:` (fixed) or `escalators:` (moving) entry is one whole staircase
from its level up to another. See
[AUTHORING.md](../AUTHORING.md#stairs-and-escalators) for incline guidance,
how it splits into halves and opens floors, dressing and staircase kinds.

| key | default | meaning |
| --- | --- | --- |
| `name` | required | unique across the world, `<name>_bottom` and `<name>_top` name its halves |
| `kind` | none | a staircase kind (`<domain>/Stairs/<name>/<name>.yaml`, the repo ships `stairs`, `escalator`, `belt_escalator`) whose keys the entry takes, its own keys winning |
| `mouth` | required | middle of the open lower end, also for `direction: down` |
| `mouth_side` | `-x` | side the stair is entered from (`+x`, `-x`, `+y`, `-y`), it runs away from it |
| `size` | `[5.2, 1.4]` | `[length, width]` of the whole staircase in metres, length along the walking direction, width between the side walls' center lines, both positive. The length and the rise set the incline |
| `to` | required | id of the level the stair reaches, above its own, or its own id for a stair between two floors of it |
| `exit` | none | spread worlds only and required there: middle of the open upper end on the `to` level, refused on a staircase on its own level |
| `base` | `0` | a staircase on its own level (`to` its own level id) only: height of its mouth |
| `rise` | required there | a staircase on its own level only: how far it climbs from `base`, positive |
| `floor` | `true` | `false` builds only its side walls (and a seam wall between levels), for a scanned staircase. Walkers then stand on its ramp line |
| `direction` | `up` | escalators only: `up` or `down` |
| `speed` | `0.5` | escalator belt speed along the axis in m/s, positive |
| `style` | `steps` | escalator treads: `steps` (moving step blocks) or `belt` (an inclined conveyor of moving planks), both level with the floor over a `landing_length` landing at each mouth. Stairs take only `steps` |
| `tread` | `0.28` | step depth in metres a half aims for, positive: it takes `round(length / 2 / tread)` treads, stretched to fit |
| `landing_length` | `0.8` | level run at each mouth of an escalator, in `[0, length / 2)`. Stairs ignore it |
| `plank` | `0.03` | thickness of a belt escalator's moving planks, positive |
| `headroom` | `2.1` | clearance under the upper floor below which a stacked stair opens it, positive |
| `material` | `Marble` | `MaterialIdentifier` of every part of the staircase a key below does not set |
| `surfaces` | none | `{steps, risers, landings, fixture, brushes}`, a material each, or `{material, model}` for all but `brushes` to put an object on every box of that surface: treads, stair risers, escalator landing plates, escalator base plus side linings and seam wall, escalator skirt brushes (default `Carpet_Charcoal`) |
| `sides` | `1.0` m high in `material` | `{left, right}` seen walking up, each `{kind or material, height}`, `height` above the walking surface, 0 for no side wall |
| `rails` | none | list of `{across, kind or material, height, solid}`: `across` is `left`, `right` (8 cm inside the sides) or metres left of the axis, `material` defaults to the staircase's, `height` (default 0.9) is the top of a plain 5 cm bar, `solid: true` blocks the floor plan |
| `models` | none | list of `{model, at, yaw}`: objects such as splat captures in the staircase frame, `at` `[along, across, z]` from the middle of the mouth on the lower floor, `yaw` from the axis |

The world's top-level `layout` (`stacked` or `spread`, default `spread`) and
each level's `elevation` (default a storey of 3 m per level) set the rise.

### `Ramps` fields

Floor heights within one level, with no seam, teleport or route. See
[Ramps](../AUTHORING.md#ramps).

| key | default | meaning |
| --- | --- | --- |
| `name` | required | unique across the world, a place for `robot in` atoms and zone references |
| `mouth` | required | `[x, y]` middle of the low end, in the level frame |
| `mouth_side` | `-x` | side the low end faces: `+x`, `-x`, `+y` or `-y` |
| `size` | required | `[length, width]` in meters, length along the slope |
| `base` | `0` | height of the low end |
| `rise` | `0` | height gained over the length, not negative, 0 for a level deck |
| `floor` | the world's `defaults.floor` | slab material, `true` for the default material, `false` for no slab |
| `sides` | none | `{left, right}` seen walking up, each `{kind or material, height}`, a wall where `height` is positive |

### `microphones`

A level list of audio listeners for the acoustics pipeline:

```yaml
microphones:
- zone: lobby       # required, must reference a zone in this level
  placement: ceiling # required, free-form. "ceiling" is validated against the zone's ceiling
  position: [4.0, 2.0, 2.4]
  frame: map          # default map. with map, position must fall inside the zone polygon
  index: 1             # default 1, disambiguates duplicates, must be >= 1
```

`(zone, placement, index)` forms the listener id
`microphone:zone:<zone>:<placement>:<index>` and must be unique across the
whole world. See `WorldMicrophone` in
[tree/World/model.py](../src/arena_simulation_setup/tree/World/model.py).

### `kg.yaml`

The optional KG: zone types, descriptions and purposes, which zone holds
which thing, which door joins which zones, relations and intent constraints,
see [AUTHORING.md](../AUTHORING.md#kg). A world that links levels
also reads the `kg.yaml` of every world it links from.

## Semantic annotations

Door and elevator state is intrinsic: every spawned door and elevator
publishes its full state/predicate vocabulary (the kind's
`DISCRETE`/`CONTINUOUS`/`PREDICATES` in
[arena_runtime `_semantics.py`](../../arena_runtime/arena_runtime/arena_runtime/sim/_semantics.py))
with no annotation required. An `Elevator`'s fire-recall regime is a
first-class `recall_on: <regime>` field, not a semantics annotation:

```yaml
elevators:
- name: 1_elevator
  position: {x: 5.0, y: 0.0, z: 0.0}
  destinations: [2_elevator]
  recall_on: alarm
```

An optional `semantics:` list can still be added to any `doors:` entry,
`elevators:` entry, or to a zone itself. On a door
or elevator entry it attaches a *scripted* kind (`gate`, `pressure_plate`),
not door/elevator state. Each item is either a preset or a primitive, parsed
into a `SemanticCfg`
([shared/semantics.py](../src/arena_simulation_setup/shared/semantics.py)):

```yaml
doors:
- name: north_fire_door
  span: [[4.0, 1.55], [4.0, 2.45]]
  semantics:
  - {preset: gate, params: {authorized: [], unlock_on: alarm}}
zones:
- name: lobby
  polygon: [...]
  semantics:
  - state: max_speed
    value: 1.5
  - predicate: quiet
    value: true
  - predicate: restricted
    value: false
```

A preset (e.g. `{preset: gate}`) expands to the fixed set of states and
predicates that kind's runtime handler tracks. Any other keys on the preset
item (e.g. `distance`) apply as overrides to every expanded primitive, except
`value`, which is rejected on a multi-primitive preset: a `params:` key named
after one of the expanded primitives becomes that primitive's `value` instead.
Expansion happens at parse time, the list keeps the items as authored, so a
written world keeps its presets. Annotating a door/elevator entry with a field from that mechanism's own
published vocabulary (e.g. `{state: progress}` on a door) is rejected at
world-load time: remove the annotation, the field publishes on its own.

A primitive is `{state: <name>, ...}` or `{predicate: <name>, ...}`, with
optional keys:

| key | default | meaning |
| --- | --- | --- |
| `value` | `null` | literal for zone annotations; omitted/`null` means runtime-derived for doors/elevators |
| `binding` | `kinematic` | `joint` is reserved and raises a parse error in v1 |
| `trigger` | `proximity` | `contact` is reserved and raises a parse error in v1 |
| `distance` | `-1.0` | proximity radius in metres; `< 0` inherits the entity's `activation_distance` |

Zone semantics have a seed vocabulary (`max_speed` continuous state,
`quiet`/`restricted` predicates) that is inert in v1: parsed and published,
with no runtime behavior. Author-defined state/predicate names beyond the
seed are accepted verbatim.

Every item omits an empty `semantics:` list when written.

Presets with no door/elevator geometry of their own (`signal`, `schedule`,
`sound`) instead attach to a standalone `signals:`/`schedules:` entry of the
world or a `sounds:` entry of a level. `occupancy_cap`
attaches directly to a `zones:` entry.

### Annotated reference worlds

`hospital_1` and `reception` carry zone `semantics:` annotations and are the
reference for authoring new ones: throughput corridors/lobbies get
`max_speed`, wards/waiting/rest rooms get `quiet`, staff-only or hazard rooms
get `restricted`. Their doors carry no annotation: door state publishes on
its own.

| World | Zones |
| --- | --- |
| `hospital_1` | `max_speed`: `central_hallway`, `reception`, `sub_hallway`. `quiet`: `patient_ward`, `nurse_resting_room`, `waiting_area`, `doctors_resting_room`. `restricted`: `exam_room_1`, `pharmacy`, `operating_room`, `laboratory` |
| `reception` | `restricted`: `destination` (behind the counter). `quiet`: `entrance` (waiting chairs) |

## `map/` directory

A preview `map/<level_id>.png` + `map/<level_id>.yaml` per level can be
rendered with `touch_world` (see [scripts/touch_world](../scripts/touch_world))
for inspection, and `debug.map_source:=disk` loads them. They are not required
at runtime: the runtime renders its own map from `world.yaml` in-process, so
editing `world.yaml` is enough. Use `touch_world --all` to also rewrite the
canonical `world.yaml`.

`map.world.yaml` is a Gazebo world file and is not produced by `touch_world`,
it is hand-authored.

## `scenarios/<name>/` schema

Resolved by `World.scenario` property which returns a per-world
`ScenarioIdentifier` class
([tree/World/view.py](../src/arena_simulation_setup/tree/World/view.py)).
`ScenarioView.load()` tries `scenario.yaml` first, then `scenario.json`.
A scenario the folder does not have is looked up on the asset store, see
[AUTHORING.md](../AUTHORING.md#scenarios-on-the-asset-store).
A scenario `generate_scenario` wrote carries its `GENERATED_MARKER` header, see
[generative/scenario](../src/arena_simulation_setup/generative/scenario/README.md).

```yaml
format: arena-scenario/2
objects:
  - name: desk_1
    model: Office/Table_Work_Security             # ObjectIdentifier
    pose: [x, y, yaw]
humans:
  - name: agent_1
    model: Hospital/nurse_female_caucasian_young # PedestrianIdentifier
    agent: {agent_type: adult, desired_velocity: 1.4}
    pose: [4.0, 2.0, 0.0]          # yaw in radians
    waypoints:
    - [4.0, 2.0, 0.0]
robots:
  - name: ""                     # optional, robot name, platform naming when empty
    model: ""                    # optional, robot model, every entry having one declares the fleet
    start: [x, y, yaw]           # required. [x,y], [x,y,yaw], {x,y,yaw} or a zone name
    level: ""                    # optional, multi-level worlds
    goal_level: ""               # optional, level for goto phases
    phases:                      # ordered. each entry is one of:
      - {goto: [x, y, yaw]}      #   navigate to pose (same formats as start)
      - {goto: kitchen}          #   navigate into a zone, door, elevator or to a pedestrian by name
      - {gesture: wave}          #   arm gesture, "random" allowed, optional instance: <mount>
      - {reach: stow}            #   arm reach: named target, "random", or a pose (optional frame:)
      - {grasp: close, object: cup_1}  #   gripper close or open, optional instance: <name>, a close with object is met once the robot holds it
      - {until: "door_1.open == true"}  # hold where the robot is until the atom holds
      - {loop: [{goto: [x, y, yaw]}, {goto: [x, y, yaw]}], until: "robot sees caller within 12 and caller plays beckon for 0.5"}
    conditions: []               # optional, clauses judged over this robot's whole phase list
```

Every phase also takes `until: "<clause>[ or <clause>...]"` with a clause being
`<atom>[ and <atom>...][ for <seconds>]` (` or ` binds loosest, a ` for ` dwell
belongs to its clause, ` and ` binds tightest; the phase completes once any
clause has held, every atom together, for its dwell, after arrival for a goto),
`hold_time: <s>` (park time at a goto goal), `dispatch: false` (a goto judged but never sent to a planner), `conditions:` (clauses judged
over this phase only), `text:` (instruction for language-conditioned planners)
`on_failure: continue | stop_task | abort_episode` and `ref:` (below). A `loop:` entry repeats
its phases in order; its `until` is judged on every tick, drops the running
phase the moment it holds and continues with the entry after the loop (without
`until` the loop runs until the episode ends). A loop takes only `until` and
`text`.
A pose given as a bare string samples a point inside that zone with identity
orientation, and a named `goto` is judged met by zone membership rather than by
distance to the sampled point. Which robot model and adapter runs is not part of
the scenario, see
[arena_robots setup](../../arena_robots/arena_robots/config/setup/README.md).
Schema: [tree/World/Scenario.py](../src/arena_simulation_setup/tree/World/Scenario.py).

`ref:` on a phase states the reference behavior a scripted driver realizes for
it, one block per cap (`mobile`, `arm`, `gripper`, `lift`). Only caps launched
with `robot.<cap>:=scripted` read their block, every other cap and the judge
ignore it, and a `loop:` entry takes none. The grammar is
[shared/ref.py](../src/arena_simulation_setup/shared/ref.py).

```yaml
phases:
- goto: [25.875, 73.516, -1.571]
  dispatch: false
  ref:
    mobile:
      speed: 0.75                # cruise m/s, > 0, default 0.5
      lookahead: 0.8             # > 0, default 0.8
      path: {frame: world, points: [[25.9, 80.0]]}   # frame world|start|goal, the goal is appended
      track: walk.csv            # t,x,y,yaw CSV next to scenario.yaml, exclusive with path
      timing: arc                # arc|time, only with track
      events:
      - when: robot faces ped_0 and robot within 2.5 of ped_0
        do: [{stop: 2.0}]
    gripper:
      events: [{at: 3.0, do: [{set: close}]}]
- reach: handover
  ref:
    arm:
      speed: 1.0                 # time scale of the reference clock, > 0
      poses:                     # or track: <t,joint...> CSV, exclusive
      - {named: ready, duration: 2.0}
      - {joints: {fr3_joint1: 0.3}, duration: 1.5}   # omitted joints keep the previous value
    lift:
      events: [{when: "robot within 1.0 of ped_0", do: [{set: 0.3}]}]
```

`arm`, `gripper` and `lift` take `instance:` (the mount name, empty for the only
one) and take either one block or a list of blocks, at most one per instance,
the instance named in every block of a list:

```yaml
ref:
  arm:
  - {instance: left, poses: [{named: ready, duration: 2.0}]}
  - {instance: right, track: wave.csv}
```

A cap with no block of its own acts from the task itself. A scripted base
drives straight to the goal of a `goto` and, when the judge checks a heading
(`tolerance_angle` above 0), turns in place to the goal yaw. A scripted arm
moves to the named pose of a `reach: <pose>` over the larger of 1 s and the
largest joint distance at 0.5 rad/s, and plays the keyframes of a `gesture:`
(the arm's own override or the library gesture). A Cartesian reach needs
`ref.arm`. A complete scenario with all three is
[map_empty/scenarios/scripted_ref](map_empty/scenarios/scripted_ref/scenario.yaml).

An event has exactly one of `when:` (a condition, string or structured) and
`at:` (seconds since the phase began) plus a non-empty `do:`, fires at most once
per phase, and queues its actions first in, first out. Actions per cap:

| Action | Caps | Meaning |
| --- | --- | --- |
| `{stop: <s>}`, `{stop: {until: <condition>}}` | all | mobile: brake and hold. arm: hold the reference clock. gripper, lift: wait before the next action |
| `{go: <s>}` | all | run for s seconds before the next action |
| `{speed: <x>}` | mobile, arm | cruise m/s, time scale, > 0 |
| `{offset: <m>, toward or away: <ped>, over: <m>}` | mobile | lateral path offset ramped over a travel distance |
| `{set: <value>}` | gripper, lift | gripper: `open`, `close` or a position. lift: a height |

An action a cap does not take is a parse error naming its location.


A scenario without `format:` is format 1 (`static:`/`dynamic:`, the older
`obstacles:` wrapper, `goal:`, `start_floor`/`goal_floor`) and loads through
the legacy loader with a deprecation warning.

The `agent:` block configures the arena_humansim backend. `agent_type` is
either a built-in type (`adult`, `elder`) or a scenario-local agent-type YAML
file referenced by relative path (`agent_type: ./doctor.yaml`) for scripted
behavior (sequences, interactions, needs), see
`humansim/arena_humansim/config/agent_types/README.md` and the
`hospital_1/scenarios/showcase` scenario for a worked example.

`objects` (`Obstacle`) also takes `light: {lit, light_on, dim}` for the lights its
object annotation carries (see [AUTHORING.md](../AUTHORING.md#lights)), `scale: [x, y, z]` (default identity),
`level` (multi-level worlds) and a `humansim:` block (`type`, `capacity`,
`interaction_radius`, `formation`, `satisfies`, `seats`) that becomes its
humansim `WorldObject` info. An articulated object (one whose annotation
carries `articulation:`) takes `joints:`, its initial joint values at every
episode start: a state name (`joints: open`), an openness in [0, 1] for every
opening part (`joints: 0.5`), raw joint values, each a number (radians or
meters) or a state name naming that joint (`joints: {door: open, drawer: 0.2}`),
or values by family, a fraction for `openness` and `pos`, a detent name for
`setting`, a raw value for `q` (`joints: {openness: {door: 1.0}, setting: {dial:
high}}`). One mapping does not mix family keys and joint names. Joints left out start at the `closed` state, else at 0 within
their limits. The same key applies to level `objects`. The
`assets_articulation` MCP tool lists an object's joints, states, detents and
field families, the
[`articulated` semantic kind](../AUTHORING.md#articulated-objects) changes
them during the episode. `interest: true` gives an object a TF frame
`map -> <env>/<name>` for its whole life, as a loose (annotation `mass`) or
articulated asset and an object named in a task phase have one, an articulated
one also `map -> <env>/<name>/<link>` per link (see
[env/README.md](../../arena_runtime/arena_runtime/arena_runtime/env/README.md#object-frames)).
A scenario object takes `on: <object>` in place of `pose`
and an optional `volume: <index>` to rest on a place volume of another object,
or `near: <object or robot>` to stand beside one
(see [AUTHORING.md](../AUTHORING.md)), level `objects` refuse `on` and `near`.
`humans` (`DynamicObstacle`) also takes
`velocity` (m/s, default `1.0`), `waypoint_mode` (`repeat`, `reverse`, `once`,
`random`), `level`, the humansim `agent:` block and a `hunav:` block for the
HuNav backend. A human's `track: ./<file>.csv` names a recorded track beside the
scenario ([shared/track.py](../src/arena_simulation_setup/shared/track.py)), which `human:=replay` plays in
place of simulating the pedestrian, and `prespawn: true` stands it on its first pose until the track begins.
Its `stays:` list the timed legs of each continuous stay of that track (`start`, entry `pose` and `velocity`,
`legs: [[x, y, speed, dwell], ...]`), which the scenario importers write for a path follower.
Under `human:=arena_humansim` the pedestrian enters with its first stay's `velocity`, at rest without stays.
Any other key fails the load. A waypoint is `[x, y[, z]]`,
`{x, y[, z][, level]}` or a zone name.

`sounds` is a list of `Sound` entries, same schema as a world level's
`sounds:` but episode-scoped (attached at reset, gone at the next one).

`lights` is a list of local `Light` fixtures, same schema as a world level's
`lights:` but episode-scoped, with `attach` naming one of the scenario's
own `objects`. `dome` and `sun` stay in the world.

Every placed entry (object, human, waypoint, sound, light, robot `start`)
sits on one floor by the same rule. A zone name as its `pose`, `position` or
waypoint samples the zone wherever it lies, whatever the entry's `level`.
Otherwise its point is local to its own `level`, else to the level of what
holds it (a waypoint's human, an attached sound's or light's object), else to
the sole level the env runs. Entries a world level lists sit on that level
and take no `level`.

`timeline` is a list of scripted `set` and `stimulus` actions fired on
`at`/`every`/`when` triggers. See [AUTHORING.md, Scenario timelines](../AUTHORING.md#scenario-timelines).

`callers` lists the humans who call on and off through one of the scenario's
sounds and may answer a robot's call-out. See [AUTHORING.md, Callers](../AUTHORING.md#callers).

`regions` is a mapping of name to source/sink spawner consumed by the
arena_humansim backend:

```yaml
regions:
  entrance_source:
    type: source                  # source | sink
    polygon:                      # CCW corners [x, y]
      - {x: 9.25, y: 0.2}
      - {x: 10.75, y: 0.2}
      - {x: 10.75, y: 1.2}
      - {x: 9.25, y: 1.2}
    config:
      rate_profile:                # source only: list of {t, rate} keyframes
        - {t: 0.0, rate: 1.5}
      max_concurrent: 5             # source only, default -1 (unbounded)
      max_total: 50                 # source only, default -1 (unbounded)
      agent:                        # source only, spawn template
        agent_type: adult             # built-in name or ./relative.yaml
        desired_velocity: {min: 1.0, max: 1.5}  # or a scalar
        agent_radius: 0.35
        behavior_tree: default
        sink_affinity:
          - {sink: reception_sink, weight: 1.0}

  reception_sink:
    type: sink
    ref: lobby                    # instead of polygon:, takes the named zone's polygon
    config:
      absorption_radius: 0.5        # sink only, default 0.5
      capacity: -1                  # sink only, default -1 (unbounded)
```

An unrecognized `type` is rejected when the region is spawned.

`conditions` is a list of episode success/failure clauses:

```yaml
conditions:
- {op: eventually, p: "robot in pharmacy", text: "Reach the pharmacy."}
- {op: never, p: "robot in operating_room", text: "Stay out of the operating room."}
- {op: before, p: "robot in central_hallway", q: "robot in pharmacy", text: "Take the hallway before the pharmacy."}
- {op: never_during, p: "robot in exam_room_1", q: "exam_room_1_door/0.open == false", text: "Never be in the exam room while its door is closed."}
```

| key | meaning |
| --- | --- |
| `op` | `always`, `never`, `eventually`, `before`, or `never_during` |
| `p` | first condition, a text atom or a structured node, required |
| `q` | second condition, required for `before`/`never_during`, rejected (parse error) with any other `op` |
| `text` | human-readable description, optional |

An atom is one of these bare forms (no `env_N/` prefix): `<entity>.<field> ==
<value>` (an entity field test), `<subject> in <zone>` (zone membership),
`<subject> within <r> of <subject>` (planar distance), `<subject> sees <subject>
[within <r>]` (planar distance at most `r`, default 12, and no wall cell of the
world's rendered wall grid on the segment between them, doors open), `<robot>
faces <subject> [cone <deg>]` (the bearing from the robot to the subject lies
within half the cone of the robot's heading, default 180, the half-plane in
front, false at zero distance, no wall check), `<ped> plays <clip>` (the
pedestrian publishes that gesture clip), `<robot> holds <object>` (the robot's
gripper holds that entity, unresolved while the simulator does not measure
holding, which is every simulator but MuJoCo) and `not <atom>`. A subject is
`robot` (the robot being judged), another robot's name or a pedestrian's name. A
`within` subject and the right side of `faces` may also be a point `x,y` (no
spaces). The left side of `faces` is a robot, a pedestrian there leaves the atom
undecided.
Every robot is also an entity of kind `robot` with the fields `phase`, `met`,
`failed`, `dropped` and `violated`, so `robot_1.phase == 2` is a valid atom,
and `holding` (the comma-joined objects its gripper carries) where the simulator
measures holding.
A world entity (zone, door, elevator, schedule, sound) is named
`<name>/<level>`, or `<name>` alone when no other level has one. An object,
of a level or of the scenario, is named as authored, and a scenario object
takes the name over from a level object of the same name: one of the same
model and scale moves the level object, another model replaces it in the
simulator, and the level object returns to its own pose once no episode object
holds the name.
An entity field test splits `<entity>.<field>` at the first dot, so dotted
fields such as `fridge.openness.door == 1` work.

Where a text atom fits, so does a structured node, written as YAML or JSON and
saved back in the form it was read:

| node | holds when |
| --- | --- |
| `{field: <entity>.<field>, <op>: <value>}` | the field compares true, `<op>` one of `eq`, `ne`, `lt`, `le`, `gt`, `ge`, or `within: [lo, hi]` (inclusive) |
| `{some: <entity>.<family>, <op>: <value>}` | any member of the family compares true |
| `{each: <entity>.<family>, <op>: <value>}` | every member compares true |
| `{all: [<node>, ...]}`, `{any: [<node>, ...]}`, `{not: <node>}` | every, any, or not the inner node |
| `{subject: s, in: zone}`, `{subject: s, near: other, radius: r}`, `{subject: s, sees: other, range: r}`, `{subject: s, faces: other, cone: deg}`, `{subject: s, plays: clip}`, `{subject: s, holds: object}` | as the text atoms of the same meaning |
| a text string | as the text grammar, `a and b for 3 or c` included |

Any node takes `for: <seconds>`: it holds once its inner node has held that
long without a break. A family is every field named `<family>.<member>` of the
entity, such as the `openness.<joint>` fields of an articulated object (see
[AUTHORING.md](../AUTHORING.md#articulated-objects)), so a condition covers
parts it does not name. An empty family makes `some` and `each` false. `eq`
and `ne` compare numbers within 1e-6 and strings exactly, `le`, `ge` and
`within` are inclusive within 1e-6 and `lt` and `gt` their complements, and
`lt`, `le`, `gt`, `ge` and `within` take numbers only. A field or entity that
is missing leaves a test unknown: `not` keeps unknown, `all` is false on any
false and else unknown on any unknown, `any` is true on any true and else
unknown on any unknown, an unknown resets a `for` timer, and a phase is never
met on unknown. When the world resolves, loading the scenario and the MCP
`worlds_scenario_validate` check every field and family a condition names,
every object's `joints:` and every timeline `set` against the articulated
objects of the scenario and its world. A timeline `when` takes a condition
too.

```yaml
conditions:
- {op: always, p: {each: chest.openness, le: 0.05}, text: "Keep the chest closed."}
robots:
- start: [1.0, 1.0, 0.0]
  phases:
  - {goto: kitchen, until: {some: fridge.openness, ge: 0.9, for: 2}}
  - {until: {all: [{field: oven.setting.dial, eq: "off"}, "robot in kitchen"]}}
```

Clauses take an optional `on_failure` (`continue` by default, `stop_task`,
`abort_episode`). An episode condition decided only when the episode ends, such as an
`eventually` that never held, fails the episode under `abort_episode` unless the episode
already failed for another reason. Conditions are judged online at the node tick and replayed
offline by arena_evaluation with the same code.
Schema: [shared/conditions.py](../src/arena_simulation_setup/shared/conditions.py).

## `assets/` directory

World-local assets take precedence over network-fetched assets because
`DynamicPaths.WORLD / 'assets'` is registered before `NetResolver` for every
domain asset type, followed by the `assets/` of every world a level links to
(`DynamicPaths.LINKED`, see `DynamicPaths.as_resolvers` in
[tree/__init__.py](../src/arena_simulation_setup/tree/__init__.py)).

Layout mirrors the network structure: `assets/<domain>/<asset_type>/<name>/`.
A world that ships a custom `Wall` preset places it at
`assets/Common/Wall/<name>/<name>.yaml`.

## How `WorldIdentifier` resolves a name

Resolvers run in order, first hit wins
([tree/World/view.py](../src/arena_simulation_setup/tree/World/view.py), bottom of file):

1. Each `ARENA_WORLD_PATH` root (colon-separated env var), if set.
2. The writable local root `$ARENA_ASSETS_DIR_LOCAL/worlds` (default
   `$ARENA_DIR/_assets/_local/worlds`), a `LocalResolver` that reads the variable
   again at every use. It is also the only write target
   (`resolve_write_path()` / `resolve_write_sync()`), so every saved world lands
   here: the world generator node, `save_generated`, `WorldView.save` on a
   `resolve_write_sync()` view and the `worlds` MCP tools. A world written here
   under the name of a shipped world shadows the shipped one.
3. `ASS_DIR / 'worlds'`, the worlds shipped in this package, existence-checked.
4. One `NetResolver` per world source (`WORLD_BUCKETS` entries, then
   `ARENA_BUCKETS`, default `arena-public`), fetching into `$ARENA_ASSETS_DIR/<source>/<name>/`, by default
   under `$ARENA_DATA_DIR/assets`, outside the checkout.
   A world keys off its bare name, so the worlds bucket is itself the namespace.

Worlds not shipped in this package are hosted on the asset store
(`ARENA_ASSETS_URL`, default `https://storage.arena-rosnav.org`) under the sources
named by `WORLD_BUCKETS` and `ARENA_BUCKETS` and pulled on demand. `default` in those lists stands for
`arena-public`, a world cannot be named like a model domain folder or a benchmark folder (`suites`, `contests`, `manifests`), and `arena-internal` needs `ARENA_ASSETS_TOKEN` or a gcloud login. `arena asset find world <name>`
prints every resolver's verdict for a name (which one hit, which were
shadowed). `arena asset pull world <name>` fetches one into the local cache, and
`arena asset expire world <name>` makes the next use download it again.
`arena asset push world <name>` publishes a locally-authored world after a
preflight that checks every asset it references would resolve for someone
else, sends only the files the store lacks and says how many were already
there. `arena asset rm world <name>` removes a published world and its cached
copy, and `arena asset browse arena-public` walks the store by folders.

`arena asset import world houseexpo <plan id>` writes one HouseExpo floor plan
as `houseexpo_<plan id>` into the imported worlds root
(`$ARENA_ASSETS_DIR_IMPORTED/worlds`, else `$ARENA_ASSETS_DIR/_imported/worlds`),
which `WorldIdentifier` reads after the `ARENA_WORLD_PATH` roots and before the
shipped worlds. The plan's vertex ring is the free space and its outline the
walls, so interior walls are the slits of the ring, doors are its gaps and
there are no door entries. Zones are the upstream room boxes clipped to the
floor, named `<room type>_<n>` after the n-th box of that category
(`living_room_0`): a smaller box owns what it shares with a larger one, a box
listed under several categories is one room named after the first of them by
name with all of them in `description`, a piece narrower than 0.3 m joins the
zone beside it, and floor under no box becomes `area_<n>`. All 35,126 plans
come in one 25 MB archive, downloaded once into
`$ARENA_ASSETS_DIR/.import/houseexpo` and indexed there, and a bare
`arena asset import world houseexpo` lists the plan ids. The repository is MIT
licensed and its plans are built on SUNCG, so the registry lists the source
with license verdict `unclear`.

`arena asset import world procthor <split>/<index>` (such as `val/0`) writes one
ProcTHOR-10K house as `procthor_<split>_<index>` into the same imported worlds
root, with zones named by room type, the walls cut around every door hole and
the furniture imported through the `ai2thor` object source and placed as static
entities. An openable door becomes a `hinged` door, as it swings in AI2-THOR, a
doorframe without a door leaf stays an opening, and a door that does not open
stays wall.

`arena asset import world sidewalkbench <scene>` (such as `ucla_crosswalk`) writes
one SidewalkBench scanned sidewalk scene as `sidewalkbench_<scene>` into the same
imported worlds root. Its zones are `sidewalk` and `crosswalk` (a layer with
several pieces gets `<zone>_<i>`), cut from the 0.1 m semantic grid with the
crosswalk keeping the cells both layers label. Walls are outlines of the collision
mesh between 0.3 m and 1.5 m above the local ground, so the sidewalk edge is no
wall and driving off it is a judged failure. The world holds one object at the
scene center, a world-local splat bundle whose Gaussians Isaac renders and
whose collider is the mesh. Heights are shifted so the ground under the first
route start is z = 0. Each route becomes a scenario `straight_<i>`, `curve_<i>`,
`crosswalk_<i>` or `long_<i>` with the robot start, a `goto` to the goal, the
cones within 3 m of the route and its pedestrians.

`WorldIdentifier('hospital_1').resolve()` returns a `WorldView`
wrapping whichever of the above resolved first. Call `view.load()` to parse
`world.yaml` (and `kg.yaml`) into a `World`.

## Shipped worlds

![hospital_1 from above, with the roof off](https://arena-rosnav.org/static/media/docs/hospital_1.webp)

| Name | Notes |
|---|---|
| `airport` | Airport terminal layout |
| `backyard` | Walled garden with a house behind it for the CASPER barbecue party, prep, grill and drinks tables |
| `backyard_b` | `backyard` variant with the house on two sides, a south gate, meat and fish grills and prep tables for salad and vegetables |
| `hospital_1` | Multi-zone hospital with patient rooms, reception, hallways |
| `hospital_2` | Hospital variant |
| `map_empty` | Single open zone, with one-robot `goto` scenarios from (15, 11.5) facing +x: `goal_ahead` 3 m ahead, `goal_behind` 2 m behind, `goal_left` and `goal_right` 2.5 m to the side, `goal_diagonal` 3 m ahead and 3 m left |
| `office_1` | Office floor plan |
| `reception` | Reception area |
| `stairs_demo` | Two levels joined by a stair, an up escalator on a belt and a down escalator on steps |
| `ramp_demo` | One level with a 24 m ramp up to a level deck, a robot and two walkers shuttling over it |
| `lever_door_testbed` | A room and a hall joined by a latched lever door, scenarios `pose_1` to `pose_3` for the arena_robots `lever_door_opener` on MuJoCo |

### Curated Worlds

Hosted on the asset store and pulled on demand. Launch one with `arena launch world:=curated/<name>`.

| Name | Rooms | Notes |
|---|---|---|
| `curated/hospital_a` | 13 | Hospital floor with patient ward, operating room and laboratory, same room plan as `hospital_1` |
| `curated/hospital_b` | 60 | Large hospital with operating rooms, ICU and 18 patient rooms |
| `curated/hospital_c` | 34 | Long hospital wing with triage, imaging and 12 patient rooms |
| `curated/hospital_d` | 14 | Small ward with 8 patient rooms |
| `curated/hotel_a` | 25 | Hotel floor with restaurant, bar, conference room and guest rooms |
| `curated/hotel_b` | 14 | Small hotel with breakfast room, lobby and 4 suites |
| `curated/office_a` | 12 | Office floor with cafeteria and meeting rooms, same room plan as `office_1` |
| `curated/office_b` | 26 | Large office with open work area, conference and huddle rooms, cafe |
| `curated/office_c` | 19 | Office with 6 private offices and 3 meeting rooms |
| `curated/residential_a` | 32 | Large house with 5 bedrooms, library and media room |
| `curated/residential_b` | 14 | Family home with 3 bedrooms |
| `curated/residential_c` | 8 | Small home with 3 bedrooms |

The store also holds the worlds of the benchmark suites under `suites/`, see [benchmark](../../arena_evaluation/arena_evaluation/arena_evaluation/benchmark/README.md).
