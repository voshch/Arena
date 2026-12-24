# Cam: viewport-camera control

`arena_cam` is a standalone ROS 2 client that drives the Arena viewport
cameras over the `/arena/viewport/*` contract: services `set_view`,
`set_reference_frame`, `set_projection`, `capture`, stream topic `cmd_view`, and
feedback topic `camera_pose`. It lets you script camera moves (flybys,
orbits, tracking, dolly-zoom) against a LIVE sim from Python or a YAML
shot file, and fly the same cameras from the keyboard (see
[Driving interactively](#driving-interactively)). The wire namespace is
`/arena/viewport/*`; the Python/CLI surface is named `cam`.

## Mental model

A `Camera` is a chain of verbs queued into a timeline. `.play()` connects
to the live sim, runs every action in order, then disconnects.

Poses are expressed in the CURRENT reference frame. `add("track", ...)` attaches
the reference to a sim entity so any verb authored AFTER it runs in that
entity's moving frame: an `orbit` authored after `add("track", entity="env_0/jackal/base_link")`
orbits the robot even while it drives. A shot that sends a pose before any verb of its
own sets a reference starts in the world frame, whatever an earlier shot, `view_set` or
`drive` left the camera following. `latch`, `cutaway` and `projection` alone act on the
camera as it is.

`look` (alias `cut`) is one-shot: it snaps the camera via the `set_view`
service and returns, releasing the camera to manual control. Streamed verbs
(`orbit`, `move_to`, `flyby`, `dolly`, `dolly_zoom`, `hold`, `pan`, `tilt`,
`zoom`) publish on `cmd_view` at 60 Hz and hold the camera for their full
duration.

The reference modes control how much of a tracked entity's rotation the
camera offset inherits:

| mode | what is inherited |
| --- | --- |
| `full` | full 6-DOF pose |
| `yaw` | position + yaw only (no pitch/roll) |
| `position` | position only |

`add("latch")` freezes the reference at its current world pose, stopping
tracking without a visible jump. `add("world")` resets the reference to
the origin.

The `camera_pose` feedback topic seeds the starting position of the cursor,
so `move_to`, `dolly`, and similar verbs glide smoothly from wherever the
camera currently sits.

Streamed verbs stamp each keyframe `now + 0.3s` (`LEAD`) and publish at
best-effort depth 64. The plugin buffers keyframes in a deque and each render
frame interpolates the local pose at clock-now between the two bracketing
entries (lerp position, slerp orientation, clamped at the ends). Publish rate
and transport jitter do not drive smoothness: gaps up to ~300 ms are
invisible because keyframes lead the clock. Trade-off: the live view trails
real time by ~LEAD (0.3 s), acceptable for scripted playback but not for
zero-latency interactive flying.

---

## Python API

There is one generic entry point on `Camera`:

```python
cam.add(name, **params)   # chainable, returns self
```

`name` may be a verb (atomic) or a camera asset (composite). Verbs are resolved
first; if the name is not a verb, it resolves through the global camera asset tiers.
An unknown name raises `ValueError` listing both vocabularies. The call
shape is identical regardless of whether the name is a verb or a shot.

```python
from arena_cam import Camera

cam = Camera()
cam.add("projection", "perspective")
cam.add("look", eye=(8, 8, 6), target=(0, 0, 0.5))
cam.add("track", entity="env_0/jackal/base_link", mode="yaw")
cam.add("orbit", radius=4, elevation_deg=30, sweep_deg=360, duration=8, ease="inout")
cam.add("hold", duration=2)
cam.play()
```

```python
# shots expand transparently at the same call site
cam = Camera()
cam.add("establishing", radius=8)
cam.play()
```

All angle arguments are **radians**. fov is the horizontal field of view in radians (0 = keep current).
`sweep_deg` / `start_deg` are accepted as degree conveniences on verbs that
support them.

### Verb reference

**Discrete verbs** snap the camera immediately via a service call and
return. **Streamed verbs** publish on `cmd_view` for their full duration.

#### Discrete

**`look` / `cut`** -- `eye=(6,6,3)`, `target=(0,0,0.5)`, `fov=0.0`
One-shot framing in the current reference frame. Calls `set_view` and
releases the camera to manual control. `fov` in radians, 0 leaves it
unchanged.

**`track`** -- `entity`, `mode="full"`
Attach the reference frame to a TF frame (e.g. `"env_0/jackal/base_link"`), the
name every backend resolves and the one the fleet advertises as `base_frame`. A
backend-native name is accepted as well and tried first: a gz entity name
(`env_0/jackal`) or an Isaac prim path (`/World/env_0/Ground`). Under Isaac a
prim path only fits static stage entities: physics moves bodies in Fabric, not
in USD, and a robot's root Xform never leaves its spawn pose, so robots there are
tracked by their TF frame. `mode` is `"full"`, `"yaw"`, or `"position"`. All
subsequent verbs run in this entity's frame.

**`world`** -- no params
Reset the reference frame to the world origin.

**`latch`** -- no params
Freeze the reference at its current world pose. Stops tracking without
a visible camera jump.

**`reference`** -- `pose=((0,0,0),(1,0,0,0))`, `mode="full"`
Pin the reference frame to a constant world pose. `pose` is
`((x, y, z), (w, x, y, z))`. Bare `reference` equals `world`.

**`projection`** -- string `"perspective"` (default) or `"orthographic"`, OR dict `{projection: ...}`
Set the Gazebo camera projection mode via `set_projection`.

**`cutaway`** -- `depth=1`
Hide the walls between the camera and the floor in the lower half of its picture, in Gazebo and
MuJoCo. `depth` counts the walls hidden along each line of sight, nearest first, so 1 opens the
room in front and a large number clears everything before the point the view centers on. A wall
goes whole, with the windows and frames built into it, door leaves and elevator cabin panels count
as walls, and a wall the view passes over stays. The choice follows the camera until `cutaway
depth=0` shows every wall again, also after the take. Only the viewport's picture changes: robot
cameras, lidar, pedestrians and physics keep every wall. `arena cam cutaway depth=1 --sim` sets it
for the live view. Isaac and rviz have no cutaway and keep their walls with a warning.

#### Streamed

**`hold`** -- `duration=2.0`
Keep the current framing for `duration` seconds.

**`move_to`** -- `eye=(6,6,3)`, `target=(0,0,0.5)`, `duration=4.0`, `ease="inout"`, `fov=None`, `world_orientation=False`
Glide from the current pose to look from `eye` toward `target` over
`duration` seconds. `fov` in radians, `None` keeps the current value.

**`orbit`** -- `radius=None`, `elevation_deg` or `elevation=None`, `center=(0,0,0)`, `sweep_deg` or `sweep` (default 2π), `start_deg` or `start_angle=None`, `duration=8.0`, `ease="inout"`, `look_height=0.0`, `fov=None`, `world_orientation=False`
Sweep azimuth on a sphere of `radius` around `center`, always looking at it, so
the subject keeps a constant distance. `elevation` is the angle above the
horizontal (0 = level ring, +90° straight down); the aim point is
`(center_x, center_y, center_z + look_height)`. `radius`, `elevation` and
`start_angle` left `None` take the current camera's distance, elevation and
angle around `center`, so a bare `orbit` sweeps a full circle from where the
camera sits. Negative sweep goes clockwise.

**`dolly`** -- `distance=2.0`, `duration=2.0`, `ease="inout"`
Move along the view axis. Positive `distance` pushes toward the target,
negative pulls back.

**`dolly_zoom`** -- `target=(0,0,0.5)`, `from_fov=None`, `to_fov=1.2`, `duration=3.0`, `ease="inout"`
Vertigo (Hitchcock) effect: change fov while dollying so `target` stays
the same apparent size in frame. Both fov values are radians. `from_fov=None`
takes the current fov if a verb set one, else `FOV_DEFAULT` (1.047).

**`flyby`** -- `eyes=[(6,-6,3),(6,6,3),(-6,6,3)]`, `target=(0,0,0.5)`, `fov=None`, `duration=8.0`, `ease="inout"`, `world_orientation=False`
Catmull-Rom spline through `eyes` (a list of `(x,y,z)` waypoints, prepended
with the current cursor position), looking at `target` throughout.

**`pan`** -- `sweep_deg` or `sweep` (default π/2), `duration=4.0`, `ease="inout"`
Rotate the view in place horizontally: eye fixed, yaw sweeps, pitch held.

**`tilt`** -- `sweep_deg` or `sweep` (default π/6), `duration=4.0`, `ease="inout"`
Rotate the view in place vertically: eye fixed, pitch sweeps, yaw held.

**`zoom`** -- `from_fov=None`, `to_fov=0.6`, `duration=2.0`, `ease="inout"`
Change fov only, eye and aim fixed. fov cannot be read back from the sim, so
`from_fov=None` takes the current fov if a verb set one, else `FOV_DEFAULT`
(1.047).

**`pov`** -- `face`, `duration=10.0`, `fov=None`, `clip_near=None`
Look through a pedestrian's eyes: track its `face_<id>` frame in `full` mode and
hold the camera at the face origin (the sellion) looking along the face's x axis.
`face` is a face id (`env_0_agent_1`), its frame name (`face_env_0_agent_1`) or a
bare agent number when exactly one env has it. `fov=None` takes the central-vision
fov from the face's `view`, and the view's `clip_near` (or `clip_near` in m when given) hides the pedestrian's own
head for the segment, restored to each camera's default afterwards. When the segment
ends the reference is latched where the face last was, since the face frame stops being published once
nobody watches it (see [Pedestrian faces](#pedestrian-faces)).

`ease` choices: `linear`, `in`, `out`, `inout` (default), `sine_inout`.

**`play()`**
Connect to the live sim, run the timeline, disconnect. Blocks until done.

---

## Shots

A shot is a named, parametrized, reusable composite that expands to a flat
list of atomic actions. From the call site it looks identical to a verb:
`cam.add("establishing", radius=8)`. Internally, resolution checks verbs
first, then shots; the caller never needs to know which it is.

### Shot schema

```yaml
params:                          # defaults; override at the call/include site
  radius: 6.0
  duration: 10.0

projection: perspective          # optional; desugars to a leading `projection` step
reference:                       # optional; desugars to a leading track/latch/reference step
  entity: env_0/jackal/base_link
  mode: yaw

timeline:                        # list of single-key steps {name: params}
  - look:  { eye: ["${radius}", "${radius}", 4], target: [0, 0, 0.5] }
  - orbit: { radius: "${radius}", elevation_deg: 30, sweep_deg: 360, duration: "${duration}" }
  - hold:  { duration: 2 }
```

`projection:` and `reference:` are header shortcuts: they desugar into
leading timeline steps, so the effective schema is just `params:` plus a
flat `timeline:`. A step's `name` key may be a verb OR another shot, so a
"meta-shot" can include other shots in its timeline.

### `${param}` substitution

Inside a shot's timeline, a value that is exactly the string `"${key}"` is
replaced by the parameter's value, preserving type (a list stays a list, a
number stays a number). A string with `${key}` embedded in surrounding text
is interpolated as text. Params come from the shot's `params:` defaults,
merged with (overridden by) params passed at the call or include site. A
missing key is a `ValueError`.

### Recursion and cycles

Resolution is eager: a shot is flattened to atomic actions at author time
(package import for YAML shots, `Camera.add` for inline). A shot may
include another shot in its timeline; that nested shot is itself expanded
recursively. Cycles are detected at load time and raise `ValueError`
("shot cycle: a -> b -> a").

### Camera assets

A shot lives in a camera asset, the `camera` asset kind (`arena asset find camera`).
One asset is one YAML file: a `timeline:` for one camera, or a `cameras:` map for a
whole [rig](#rigs). It resolves through the Arena tiers, the most specific first:

| tier | where |
| --- | --- |
| scenario | `worlds/<world>/scenarios/<scenario>/cameras/<name>.yaml` |
| world | `worlds/<world>/assets/Common/Camera/<name>/<name>.yaml`, then the same under linked worlds |
| global | `Common/Camera/<name>/<name>.yaml` under the local root, the imported root and `arena_simulation_setup/assets`, then the network buckets |

`arena cam` is blind to scenarios: with no world loaded a name resolves through the
global tiers. Scenario and world assets play through the task generator, see
[Playing with the episode](#playing-with-the-episode). A step name resolves through
the local tiers only, so a network asset a timeline names is pulled first. An asset
may not shadow a verb name. Four ship with Arena:

- `establishing` -- a single-take orbit with a look, orbit, and hold.
- `overhead` -- a top-down hold.
- `shoulder` -- over the robot's shoulder.
- `tour` -- a meta-shot: includes `establishing`, sets a reference, then
  runs `dolly` and `pan` verbs.

### Context tokens

An asset never names an env. These tokens fill in per camera at send time, from that
camera's env, so one asset works in every env:

| token | value |
| --- | --- |
| `${env}` | `env_<n>` |
| `${robot}` | base frame of the env's first robot |
| `${robot.<name>}` | base frame of the named robot |
| `${human.<name>}` | TF frame of the named pedestrian's body |
| `${face.<name>}` | face id of the named pedestrian, for `pov` |

They work in `track`'s `entity`, a `reference` entry's `entity`, a mount's `frame`,
`--mount` and `pov`'s `face`. An rviz camera reads its own env, the sim camera its
server's env or `--env N` (default 0). A token also works as a param default
(`subject: "${robot}"`), and a param passed by that name replaces it. A token with
no value in the env stops the take with an error naming what the env has.

### Slices

A step that names a camera asset takes `slice: [from, to]` in seconds and plays
only that part of it, so a timeline composes from parts of other assets:

```yaml
timeline:
  - establishing: { radius: 8, slice: [2.0, 6.0] }
  - tour: { slice: [10.0, null] }
```

`null` means the end of the asset, and a `to` past its end stops there. Anything
that ends before `from` is skipped but leaves its end state: references and
projections apply, moves leave the cursor where they end. A move the slice cuts plays
that part of its own curve, so a slice of an eased move keeps its easing. Slices nest.
`slice` is refused on a verb and as a `params:` default.

### Rigs

A `cameras:` map replaces `timeline:` and names several cameras, each with its own
timeline or a mount on a TF frame:

```yaml
params: { duration: 20.0 }
projection: perspective
live: chase
cameras:
  wide:
    timeline:
      - look: { eye: [8, 8, 6], target: [0, 0, 0.5] }
      - hold: { duration: "${duration}" }
  chase:
    source: sim
    reference: { entity: "${robot}", mode: yaw }
    timeline:
      - look: { eye: [-2.0, 0.0, 1.0], target: [2.0, 0.0, 0.0] }
      - hold: { duration: "${duration}" }
  nose:
    mount: { frame: "${robot}", at: [0.2, 0.0, 0.6], pitch: 0.0, fov: 1.047 }
```

`params` and `projection` are shared. `reference`, `timeline`, `mount` and `source`
are per camera. `source` is `sim` or `viz`, unset means every selected surface, and
a mount films through the sim camera. A rig needs one camera with a timeline. A
`projection`, `cutaway` or `latch` verb in a rig camera is refused, since a surface shares one
projection and one wall cutaway and cannot hold a latched reference between cameras, and a `pov` in a rig
ends in the world frame instead of latching. A rig is a root only, a timeline cannot
name one.

`--record --lockstep` films every camera at the same sim time, exact under the cam's own
hold and to within one physics step riding a run, where the first capture can land just
before the step ends: the sim advances once per frame, then each camera swaps in its
reference and captures, into its own file
`<take>-<camera>`, or `<take>-<camera>-<surface tag>` through several surfaces. A
camera that ends early holds its last pose, so every file has the same frame count.
Each camera adds a capture per frame, and the take's last log line counts frames off
the first camera's sim time and the largest offset, 0 when they are aligned. Live playback shows only the
camera `live:` names, by default the first with a timeline.

---

## Extending: the verb registry and shots

A new verb is one `@primitive("name")`-decorated class in `camera.py` that
owns its name, its `from_params` parsing, and its behaviour. Adding a verb
means writing one decorated class; it becomes usable from `Camera.add`, shot
YAML, and the CLI with no other edits. The registry lives in `registry.py`
(`PRIMITIVES`).

A new shot is a YAML file in any tier of [Camera assets](#camera-assets). The
name must not shadow a verb name.

Skeleton for a new streamed verb:

```python
from .registry import primitive
from .camera import _Cursor, _ParamSource, _pick, _Segment

@primitive("my_verb")
class _MyVerb(_Segment):
    def __init__(self, duration: float = 2.0, ease: str = "inout") -> None:
        super().__init__(duration, ease, False)

    @classmethod
    def from_params(cls, params: _ParamSource) -> "_MyVerb":
        return cls(**_pick(params, ("duration", "ease")))

    def plan(self, cursor: _Cursor):
        # return (sampler, end_cursor)
        ...
```

For a discrete verb, subclass `_Action` and implement `run(node, cursor)` instead
of `plan`.

---

## Shot YAML

A shot file describes a `Camera` timeline declaratively. Load and run it
with `load_shot`:

```python
from arena_cam import load_shot
load_shot("my_shot.yaml").play()
```

`load_shot` treats the argument as a file path. The registry name form is
for `Camera.add` and the CLI.

### Schema

```yaml
params:                          # optional; shot parameter defaults
  radius: 5.0

projection: perspective          # optional, perspective|orthographic

reference:                       # optional; one of:
  entity: env_0/jackal/base_link #   track a TF frame (or a native entity name)
  mode: yaw                      #   full|yaw|position (default full)
# --- OR ---
reference:
  latch: true                    #   freeze at current world pose
# --- OR ---
reference:
  pose:                          #   pin to a constant world pose
    - [x, y, z]                  #   position
    - [w, x, y, z]               #   quaternion
  mode: full

timeline:                        # list of single-key maps {name: params}
  - look:   { eye: [8, 8, 6], target: [0, 0, 0.5], fov: 1.0 }
  - orbit:  { radius: 4, elevation_deg: 30, sweep_deg: 360, duration: 8, ease: inout }
  - hold:   { duration: 2 }
```

Each timeline step is a single-key map `{name: params}` where `name` is a
verb or a shot name. Steps are routed through `Camera.add`, so every
registered verb and shot works in YAML automatically. All angles are
**radians** except the degree conveniences (`sweep_deg`, `start_deg`,
`elevation_deg`) on `orbit`, `pan`, and `tilt`. fov is always radians.

### Timeline verb parameters

Every param except `track`'s `entity` and `pov`'s `face` has a default (`arena cam show <verb>`
prints them), so each verb runs bare.

| verb | required | optional |
| --- | --- | --- |
| `look` / `cut` | | `eye`, `target`, `fov` (rad, default 0) |
| `track` | `entity` | `mode` |
| `world` | | |
| `latch` | | |
| `reference` | | `pose`, `mode` |
| `projection` | | string value |
| `cutaway` | | `depth` (default 1) |
| `hold` | | `duration` |
| `move_to` | | `eye`, `target`, `duration`, `ease`, `fov`, `world_orientation` |
| `orbit` | | `radius`, `elevation` (rad) or `elevation_deg`, `center`, `sweep` (rad) or `sweep_deg`, `start_angle` (rad) or `start_deg`, `duration`, `ease`, `look_height`, `fov`, `world_orientation` |
| `dolly` | | `distance`, `duration`, `ease` |
| `dolly_zoom` | | `target`, `from_fov`, `to_fov`, `duration`, `ease` |
| `flyby` | | `eyes` (list of [x,y,z]), `target`, `fov`, `duration`, `ease`, `world_orientation` |
| `pan` | | `sweep` (rad) or `sweep_deg`, `duration`, `ease` |
| `tilt` | | `sweep` (rad) or `sweep_deg`, `duration`, `ease` |
| `zoom` | | `from_fov`, `to_fov`, `duration`, `ease` |
| `pov` | `face` | `duration`, `fov` |

### Full example

```yaml
projection: perspective

reference:
  entity: env_0/jackal/base_link
  mode: yaw

timeline:
  - look:   { eye: [6, 0, 3], target: [0, 0, 0.5] }
  - orbit:  { radius: 5, elevation_deg: 35, sweep_deg: 360, duration: 10, ease: sine_inout }
  - pan:    { sweep_deg: 45, duration: 2 }
  - latch:  {}
  - move_to: { eye: [12, 12, 8], target: [0, 0, 0], duration: 4 }
  - hold:   { duration: 2 }
```

---

## CLI

`arena cam` wraps the console script `cam = arena_cam.cli:main`.
The interface is fully generic: one positional name dispatches verbs, shots,
and files uniformly.

### `arena cam <name> [key=value ...] [--sim] [--viz [ENV_ID]] [--env N] [--lockstep] [--fps N] [--record [FILE] [-f] [--mount SPEC ...]]`

Run a verb, a shot, or a YAML file against the live sim. Params are bare
`key=value` tokens, everything the launcher itself needs is a `--flag`, and flags
may sit anywhere on the line.

- `<name>` is a verb name, a shot name, or a path to a `.yaml`/`.yml`
  file. A `.yaml`/`.yml` suffix, a `/` in the name, or an existing file
  on disk routes the argument through `load_shot`; otherwise it is a
  registry lookup (verbs first, then shots).
- `key=value` tokens are params passed to the verb or shot. Every verb runs
  bare (only `track` needs `entity=`), `arena cam show <name>` prints the
  defaults. An unknown name or a missing required param exits with a one-line
  message.
- Target flags select which viewport cameras the shot drives:
  - no flag drives everything (the sim GUI camera and every env's rviz camera);
  - `--sim` drives only the sim GUI camera (`/arena/viewport/*`);
  - `--viz` drives every rviz camera, `--viz <env_id>` just one;
  - the flags compose, e.g. `--sim --viz 0`.

  The sim camera is in world coordinates. Each rviz camera is per-env, so a shot
  in absolute coordinates is localized into each env's frame (the registry
  `reference` offset) before being sent. Once a shot sets a reference frame,
  poses are relative to it and go out as authored, and only the reference pose
  itself is localized.
- `--lockstep` gates the take frame by frame, see [Live lockstep](#live-lockstep).
  `--fps` (default 30) sets its frame rate.
- `--env N` is the env of the sim camera, what its context tokens read (default 0).
- `--record [FILE]` renders the take to a video instead of playing it live, see
  [Recording](#recording). `-f` qualifies it and is rejected without it. Every
  selected camera is recorded, one file each.
- `--mount FRAME[@X,Y,Z[,PITCH]]` (repeatable) and `--mount-fov RAD` add cameras fixed
  on TF frames to a lockstep recording, see [Mounted cameras](#mounted-cameras).

```
arena cam look eye=8,8,6 target=0,0,0.5
arena cam orbit radius=4 elevation_deg=30 sweep_deg=360 duration=8
arena cam establishing radius=8
arena cam tour duration=12 --sim
arena cam shots/my_shot.yaml radius=5 --viz 0
arena cam orbit radius=4 duration=8 --record
```

**Param coercion** for `key=value` tokens:

- `true` / `false` become `bool`.
- A token containing commas becomes a tuple of coerced parts
  (e.g. `eye=8,8,6` becomes `(8.0, 8.0, 6.0)`).
- Otherwise: try `float`, else keep as `str`.

Limitation: `key=value` covers scalars and x,y,z tuples. List-of-points
params (e.g. `flyby` `eyes`) and deep nesting are file-only. Use
`arena cam show <name>` to check whether a name needs a file.

### Live lockstep

Live playback runs on the wall clock and has no sync guarantee against the sim.
`--lockstep` is what gives one, recording or not:

```
arena cam orbit radius=4 duration=8 --lockstep --fps 30
```

With a lockstep run active the cam rides it as hard channel `cam` at 1/fps: the sim
freezes at each frame, the pose goes out on `cmd_view`, and a beat releases the next
tick, so the shot's time is sim time. With no run it takes its own hold and steps the
sim by 1/fps per frame. Either way the sim runs no faster than the camera. A `look`
stays a `set_view` call, and it takes no frame.

### `arena cam serve [--env N] [--sim] [--fps N] [--setup REQUEST] [--record DIR]`

Run one env's camera server, see [Playing with the episode](#playing-with-the-episode).
`--record DIR` records every labeled take, see [Recording with the episode](#recording-with-the-episode).

### `arena cam list`

Print the full catalog: verbs and global camera assets.

```
arena cam list
```

### `arena cam show <name>`

Print a verb's constructor params, or a shot's `params:` and `timeline:`.

```
arena cam show orbit
arena cam show establishing
```

---

## Playing with the episode

`viz.cam:=<request>` plays a camera asset at every episode start, on `arena launch`
or as `cam:=<request>` on `arena viz`:

```
arena launch world:=hospital task.obstacles:=scenario viz.cam:=wide
arena viz cam:=0
```

The cam stays blind to scenarios, the task generator tells it what to play. Each env
gets a camera server, `arena cam serve --env N --setup <request>`, which drives that
env's rviz camera, and env 0's also drives the sim camera. It sets `cam.setup` on the
env's task generator, which at each episode start picks the asset for the running
world and scenario and sends it, with every asset it reaches, to
`/arena/env_<n>/cam/play` (`arena_cam_msgs/srv/Play`). A scenario swap so changes the
shot with no further step. Stopping viz stops the servers and clears `cam.setup`.

The request picks, in order:

1. the asset named exactly that, through every tier
2. else, for a non-negative integer, that index
3. else index 0, with a warning naming the request and the pick

An index counts the sorted names of the most specific tier that has any: the
scenario's, else the world's with linked worlds, else the global ones. Adding a file
can shift an index, so use names for a stable pick. A number never reaches the
network tier. With no asset at all the env plays nothing and says so.

A new play cancels the running take, and each take starts in the world frame. A take
that finishes leaves the camera where it ended. With a lockstep run active a take
rides it as hard channel `cam`, registered under the env so it drops at despawn. With
no run it plays on the wall clock, and a server never holds the sim. `cam/stop`
(`std_srvs/Trigger`) ends the running take. `<node>/cam/play` on the task generator
takes a request and forwards it, which is what `view_play` calls.

### Recording with the episode

`viz.cam.record:=DIR` (`cam.record:=DIR` on `arena viz`) has each camera server record
every take it plays, one file per camera, while a lockstep run is active:

```
arena launch sim:=isaac lockstep:=true task.obstacles:=scenario viz.cam:=three_view viz.cam.record:=egobench
```

A relative `DIR` lands under `$ARENA_DATA_DIR/recordings`. The task generator labels each
play `<world>/<scenario>/ep<NNN>` (`<world>/ep<NNN>` with no scenario) in the `take` field
of `Play`, and the server files the take at `DIR/env_<N>/<label>-<camera>.mp4`, `<N>` the
env's index. A take records
under `<label>.partial-<camera>.mp4` and gets its final name once every camera finished,
so a take a new episode cut short keeps only `.partial` files, which the next take of that
label records over. A label whose final files exist plays without recording, and with no lockstep run the server logs once and plays
only. Only the play at an episode start carries a label, so a `view_play` during the
episode only plays, and cuts the episode's take short.
Every env of a fleet records into its own `env_<N>` directory. Only env 0's server drives the
sim camera, so the other envs record their rviz cameras and skip a rig filmed through the sim
camera, such as `three_view`.

---

## Driving interactively

`arena cam drive` opens an rqt panel that flies the same cameras from the
keyboard, over the same selection a shot uses (no flag drives everything,
`--sim` and `--viz [ENV_ID]` narrow it).

```
arena cam drive               # every viewport camera
arena cam drive --sim         # the sim GUI camera only
arena cam drive --viz 0       # env 0's rviz camera
arena cam drive --record      # record the flight from the start
```

The panel drives the camera while its window is active and releases it as soon as
the window is not, so there is nothing to take or hand back. Keys set a target
velocity each axis damps toward, so a held key accelerates and a released one
coasts down. `Space` stops the motion without releasing. While the panel is idle
it mirrors the live camera pose, so the readout stays true and `P` captures where
the camera actually is.

| key | fly | orbit (`Tab` toggles) |
| --- | --- | --- |
| `W` / `S` | dolly along the view axis | elevation over the focus |
| `A` / `D` | truck left / right | azimuth about the focus |
| `Q` / `E` | down / up along world Z | radius (true subject distance) |
| arrows | look (yaw / pitch) | pan the focus |
| `Shift` / `Ctrl` | boost / crawl | boost / crawl |
| `[` / `]` | fov | fov |

Anywhere: `F` frames the target entity, `Shift+F` cycles its reference mode
(`full` / `yaw` / `position`), `H` returns to the world frame, `1` / `3` / `7`
snap to front / right / top, `Space` brakes, `P` captures a still to
`$ARENA_SCREENSHOTS_DIR` (default `$ARENA_DATA_DIR/screenshots/`, the same
directory the Gazebo GUI and Isaac Kit screenshot buttons are forwarded to).
Keys are ignored while a text field has
focus, so the target box stays typeable.

`R` starts and stops a take, `--record [FILE]` starts one as soon as the cameras
are found, and `--fps N`, `--lockstep` and `-f` apply to every take of the session. Each camera writes its own file under
`$ARENA_DATA_DIR/recordings/` exactly as a scripted take does, a bare take is named
`drive_<YYYYmmdd-HHMMSS>`. A driven take is a scripted take whose one segment is
steered by the held keys, so everything under [Recording](#recording) applies,
`--lockstep` included. Each recorded frame flies the camera one frame period, which
makes the flight run in video time: it feels slow in the panel while captures are
slower than the frame rate, and plays back smooth.

`[` / `]` are a held axis like the movement keys, not a step: fov ramps at
0.5 rad/s while held, so a tap moves it by a degree or two.

Framing sets the reference frame to the entity and orbits its local origin, so the
camera follows it as it drives. The target picker lists live robot frames
(`env_0/jackal/base_link`) and pedestrian faces (`face_env_0_agent_1`); any other TF
frame or native entity name can be typed in. `F` on a face looks through it instead
of orbiting: `full` reference on the face, camera at its origin looking forward in fly
mode, fov and near clip from the face's view. The keys then move the eye within the head frame, `H`
leaves. While the panel is open it subscribes every env's face roster, which keeps
hri_producer working for those envs.

Two behaviours differ from scripted playback:

- **Lead.** Keyframes lead by 30 ms instead of 0.3 s, trading jitter tolerance for
  responsiveness. Raise the panel's lead slider if a loaded GUI stutters. What is
  left on top of that is the GUI's own frame time: rviz only moves the camera on a
  render frame, so a heavy scene adds its frame interval to the lead.
- **Release.** Streaming is continuous while engaged, including at rest, because the
  plugin takes the camera back after ~400 ms of silence. Releasing is just stopping
  the stream; the camera stays where it was left.

The horizon never tilts and no roll is produced. fov stays untouched until a fov key
is pressed, so the panel never overrides the sim's own value by default.

---

## Recording

`Camera.record(out=None, fps=30, lockstep=False)` is the offline sibling of
`play()`: it renders the timeline to a video by capturing each frame at an exact
pose through the `capture` service and piping it into `ffmpeg`, so the result is
smooth and deterministic regardless of render speed. A bare `out` name lands
under `$ARENA_DATA_DIR/recordings/` and an absolute or slash-bearing path is used
as given. The suffix picks the container (`tour.mkv`, `tour.webm`), none means
`.mp4`. No name at all means `take_<YYYYmmdd-HHMMSS>`, a colon-free stamp that
survives NTFS, exFAT and URLs. Every selected camera is recorded at once, each
to its own file: a lone camera keeps the name, several get a tag before the
suffix, `tour-sim.mp4` for the sim camera and `tour-viz0.mp4` for env 0's rviz.
While a shot leaves the fov open, a multi-camera take films at `FOV_DEFAULT` so
the cameras share one lens instead of each keeping its own.
Recording onto an existing file errors, so a take is never silently clobbered.
Pass `force=True` (CLI: `-f` / `--force`) to overwrite it.

```python
cam = Camera()
cam.add("orbit", radius=4, elevation_deg=30, sweep_deg=360, duration=8)
cam.record("orbit", fps=30)        # -> $ARENA_DATA_DIR/recordings/orbit.mp4
cam.record()                       # -> $ARENA_DATA_DIR/recordings/take_20260918-143012.mp4
cam.record("orbit", fps=30, lockstep=True)  # physics-lockstep take
```

On the CLI, `--record [FILE]` switches a run to recording. Bare `--record` names
the file after the verb, shot, or file stem plus the stamp. `--fps` (default 30)
and `--lockstep` qualify it:

```
arena cam tour --record tour --fps 30
arena cam orbit radius=4 duration=8 --record           # recordings/orbit_20260918-143012.mp4
arena cam orbit radius=4 duration=8 --record orbit --lockstep
arena cam shots/my_shot.yaml --record                   # recordings/my_shot_20260918-143012.mp4
arena cam tour --record tour --sim --viz 0              # recordings/tour-sim.mp4 + tour-viz0.mp4
```

`--record` takes an optional FILE, so a `key=value` token right after a bare
`--record` would be read as the file name. The CLI rejects that; write
`--record=FILE` or put `--record` after the params.

A streamed segment emits `round(duration * fps)` frames, a discrete `look` /
`cut` one frame, and the state-only verbs (`track`, `world`, `latch`,
`reference`, `projection`) none. The first captured frame fixes the video size
(odd dimensions are padded to even), so keep the viewport size fixed during a
take: a resize stops the recording at the last good frame.

A failed capture is retried on the same frame, up to 3 attempts. A capture that
still fails, a resize, a lockstep hold or step that fails, or an ffmpeg error
stops the take at the last good frame, logs the reason, and makes `arena cam`
exit 1 (`Camera.record` returns False), so a short or empty file never counts as
a finished take.

Recording is camera-locked by default: the camera path is deterministic but the
scene advances at the sim's own rate, so pause the sim first for a fully
reproducible take. Pass `lockstep=True` (CLI: `--lockstep`) for physics-lockstep
recording instead: with a lockstep run active the cam rides it as a hard channel
gated at `1/fps`, and without one it takes its own sim hold and steps physics by
`1/fps` between frames. Either way a frame is captured only once the scene has
reached that sim time. Lockstep works under Gazebo and Isaac, filmed from the sim
camera or from an rviz camera. rviz has no scene time of its own, so it gates on
`/clock` and draws one more update before the grab. Under PhysX, Isaac renders a
due capture at once, expect about a second per frame. Under Newton it waits out
an idle grace after each step, expect several seconds per frame.

### Mounted cameras

A mount is a camera fixed on a TF frame, such as a robot's base link, filmed next to
the take's own cameras at the same instants. Each one writes its own file, tagged by
its frame with `/` turned into `_`, and the take's cameras then carry their `-sim` /
`-viz<env>` tags.

```
arena cam pov face=1 duration=30 --sim --record pass --lockstep --mount env_0/jackal/base_link@0.2,0,0.6
# recordings/pass-sim.mp4 + pass-env_0_jackal_base_link.mp4
```

`FRAME@X,Y,Z,PITCH` places the camera at `X,Y,Z` m in the frame (x forward, z up),
looking along the frame's x axis tilted down by `PITCH` rad. Position and pitch
default to 0, `--mount-fov` (rad, default 1.047) sets the fov of every mount. In
Python, `Camera.record(..., mounts=[Mount(frame, fov, at, pitch)])`.

A mount is a [rig](#rigs) camera, in a file a `mount:` entry. It films through the
sim camera, so it needs that selected and `--lockstep`. On every recorded frame the
sim camera is captured as usual, then for each mount it is referenced to the mount's
frame and captured at the mount pose with its default near clip and at the sim
camera's frame time. A mount's frames therefore show the scene at the same sim time
as the take's. The take's last log line counts frames whose stamp differs from the
first camera's and the largest offset, 0 when they are aligned. Each mount adds a capture per
frame, so a take with one mount runs about twice as long. A timeline that films next
to a mount cannot `latch`, a surface cannot hold a latched reference between cameras.

---

## Pedestrian faces

hri_producer (rviz_utils) publishes, per env:

| topic / frame | what |
| --- | --- |
| `<env_ns>/humans/faces/tracked` | `hri_msgs/IdsList` of face ids, the body ids (`env_0_agent_1`) |
| `<env_ns>/humans/faces/<id>/view` | `arena_people_msgs/FaceView`: central-vision `CameraInfo` in `gaze_<id>` and `clip_near` |
| `face_<id>` | REP-155 face: origin between the URDF eyes, x forward, z up, parent `map` |
| `gaze_<id>` | the same origin in the optical convention (z forward, y down) |

The frames go onto the global `/tf`, where every viewport backend resolves them, and
also onto `<env_ns>/humans/tf` when the env remaps its `/tf`. A face's frames and
view are published only while its `view` has a subscriber, and the
whole roster only while `faces/tracked` (or `humans/tf`) has one, so `pov` and the
panel hold both. The fov is the launch argument `view.fov_deg` of hri_producer (default 60, a central
cone, not the full human field). `clip_near` is its `view.clip_near` (default 0.15 m):
the face origin sits inside the rendered head, whose nose, brow and hair reach a few
cm ahead of it, while a gesturing hand is 0.3 m or more away.

Every viewport message (`set_view`, `cmd_view`, `capture`) carries `clip_near` in m:
0 keeps the camera's current near clip, `< 0` restores its default. `cam` stamps its
current value on each, which is 0 except inside a `pov`.

---

## Requirements

rviz and all simulators host the `/arena/viewport/*` contract (`set_view`,
`set_reference_frame`, `set_projection`, `capture`, plus the `cmd_view` /
`camera_pose` topics), Gazebo and MuJoCo also `set_cutaway`:

- **Gazebo**, under `/arena`, via the `ViewportCamera` GUI system plugin. It is a
  GUI plugin, so nothing exists in headless mode (`gz sim -s`).
- **rviz**, under each env's namespace, via the `rviz_viewport_control` view
  controller that [rviz_config.py](../../rviz_utils/rviz_utils/scripts/rviz_config.py)
  writes into the generated config. Drives the rviz camera, so it works under
  every simulator.
- **Isaac**, under `/arena`, via the `isaac_utils.viewport` node the sim process
  starts. GUI only, `--headless` starts none. Robots are tracked by TF frame
  there, see `track`.

Every backend implements `capture`. The rviz capture renders offscreen at the
panel's size, so it also works while the window is covered. Isaac answers from a
spinner thread of its own and grabs the viewport's LdrColor AOV after the pose has
settled for a few renders, so a capture costs a handful of frames.
`Cam` waits up to 10 seconds for the services and logs an error if they are
absent.

---

## MCP domain

`arena_cam.mcp` contributes the `view` domain to the Arena MCP server.
`python3 -m arena_mcp ls view` lists its tools. They drive the sim viewport
(`/arena/viewport`) by default and an env's rviz camera with `surface: rviz`,
through the same addressing (`surfaces`) and look-at math (`curves`) as `cam`.

A view is `eye` and `target`, or `top_down` meters above `target`, optionally
following a robot by its base frame (`follow`, `mode` as in `track`). Poses are
in the env frame and are shifted by the env's registry `reference` for the sim
viewport, the way `cam` localizes shots. While following, they are relative to
the robot. `view_available` reports which viewports are up, the node serving
each and the simulator, and names the missing Gazebo GUI when that is why none
is up.

`view_capture` without a view renders the camera's live pose, so it returns
what the user sees in the sim GUI, the Gazebo GUI included (a GPU read-back, no
screen grab). While a `view_set` follows a robot it renders that shot instead. It
needs a camera this process has aimed with `view_set` or a `view`: `camera_pose` does not
tell whether another process left the camera following a robot, so it asks for the view.

`view_play` plays a camera asset live on an env's cameras through its task
generator, so world and scenario assets resolve, and needs a camera server
(`viz.cam` or `arena cam serve`). It takes the request of
[Playing with the episode](#playing-with-the-episode) and rides an active lockstep run.

`view_record` runs `arena cam <name> --record --lockstep` as a job
(`jobs_status`, `jobs_wait`), which rides an active lockstep run or steps the sim
itself. The job result lists the written files, one per camera of a rig.
`arena://view/shots` lists the verbs and global camera assets it takes.
