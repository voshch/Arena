# Arena bringup usage

Most Arena sessions start with `arena launch`. It is a bash composite that
either:

- **brings up a fresh runtime** if none exists (sim + `arena_runtime_node` via
  `arena_runtime.launch.py`, then waits for `/arena/register_env`), or
- **attaches additively** to an already-running runtime, with a sim-mismatch
  check on `sim:=`.

Either way it then spawns `env.n` envs and, unless
`headless:=true` (or explicit `viz:=false`), runs `arena viz --all` so each
env gets a rviz window.

For the decoupled flow (runtime stays up, envs and viz come and go), the
three underlying verbs can be used independently. See
[CLI verbs](#cli-verbs) below.

The full argument surface for `arena_runtime.launch.py` and
`env.launch.py` is in [launch/README.md](launch/README.md).

---

## Three-verb model

| Verb | Launch file | What it starts |
|---|---|---|
| `arena runtime [args]` | `arena_runtime.launch.py` | Sim + `arena_runtime_node`, no envs, refused while a runtime is up on the ROS domain |
| `arena env [args]` | `env.launch.py` | One env; waits for `/arena/register_env` (10s warning cadence if runtime is absent) |
| `arena viz [target]` | (ros2 run) | Attaches rviz to a running env; see [arena viz](#arena-viz) |

`arena launch` orchestrates all three (skipping the runtime step if one is
already up, and refusing `env.n:=0` then) and is the canonical entry point
for most sessions. When an env
it started fails (its `arena_env_node` exits non-zero, a configure error for
example), it stops everything it started and exits with that env's exit code.
An env that shuts down cleanly (`arena env <id> down`) does not
fail it: a launch that started the runtime keeps running, an attached one ends
with 0 once none of its children is left. When the runtime evicts an env for
missing heartbeats (`env.heartbeat_timeout`), or an env that runs its own
episodes gives up (its robots crashed, or failed to reset, in three episodes in
a row), the launch names it with the reason and its log file, and exits with 1
if no env is left. When a simulator or renderer process ends by itself, the
runtime names it with its exit code and last error lines, and the launch ends with a
nonzero exit code.

---

## Minimum-viable invocations

### 1. Smoke check - dummy sim, empty map

No physics engine. Useful for verifying that the ROS graph comes up without
hardware or GPU. The `sim` argument defaults to the installed simulator (see
[sim:=](#sim)), so pass `sim:=dummy` explicitly for this plumbing-only mode.

```bash
arena launch \
    sim:=dummy \
    world:=map_empty \
    robot:=jackal \
    task.robots:=explore \
    task.obstacles:=random
```

| Arg | Implication |
|---|---|
| `sim:=dummy` | No physics engine, a `map->dummy` static TF is published instead. Explicit, the default is the installed simulator. |
| `world:=map_empty` | Loads the empty map from `arena_simulation_setup` |
| `robot:=jackal` | Single jackal; `mobile` adapter defaults to `none` (dummy sim has no nav2) |
| `task.robots:=explore` | Robot gets fresh random goals continuously |
| `task.obstacles:=random` | Random static/dynamic obstacles placed each episode |

The `human` arg defaults to `dummy` when `sim=dummy`, so pedestrians stay
idle until driven from a `human_steering` panel. `arena launch` auto-attaches
one per env (suppressed by `headless:=true`), and `arena human` re-attaches.
`human.steering:=true` forces the panel on any backend (possess engine-driven
peds), `human.steering:=false` suppresses it.

---

### 2. Gazebo + jackal + random obstacles

```bash
arena launch \
    sim:=gazebo \
    world:=map_empty \
    robot:=jackal \
    robot.mobile.controller:=mppi \
    task.robots:=explore \
    task.obstacles:=random
```

| Arg | Implication |
|---|---|
| `sim:=gazebo` | Starts gz-sim 10 (ogre renderer), on MuJoCo physics when installed, else its own dart physics. `human` defaults to `arena` (arena_humansim) |
| `world:=map_empty` | Resolved to `arena_simulation_setup/worlds/map_empty/worlds/map_empty.world`; falls back to `configs/gazebo/empty.sdf` if absent |
| `robot.mobile.controller:=mppi` | MPPI controller; `mobile` adapter defaults to `nav2` for gazebo, the override lands as ROS param `robot.mobile.controller` and is forwarded to nav2's bringup |
| `headless` | Omitted → `false` (sim GUI visible, rviz shown). Pass `headless:=true` to hide the sim GUI (viz also suppressed unless `viz:=true` is set explicitly) |
| `lockstep:=false` | Free-run the sim instead of the default lockstep scheduler, which advances it tick by tick, gated on every registered hard channel, from bringup on. `arena train` brings the runtime up without it. Toggle later with `arena lockstep on\|off` |
| `lockstep.paused:=true` | The autostarted lockstep comes up paused (frozen at tick zero) until `arena lockstep resume` |
| `lockstep.exact.ticks:=false` | Let a step run past a due tick of an exact channel (learned planner ticks, plan requests). The default `true` stops the sim at every one of them |
| `lockstep.channels:="a;b"` | Semicolon-separated `name\|topic\|type\|period_s\|hard-or-soft` entries registered under caller `launch`, extra channels, producers self-register their own. `{env}` expands per env |
| `lockstep.rtf:=N` | Target real-time factor for the lockstep scheduler, default 1, 0 or empty = unpaced (wall rate while no channel is registered) |
| `env.bootstrap_timeout:=N` | Seconds an env may spend never-ACTIVE before eviction, measured from reservation, empty = node default (never) |
| `env.heartbeat_timeout:=N` | Seconds of wall-clock heartbeat silence before a ready env is evicted, empty = node default (30) |

To suppress the arena_humansim node when no human obstacles are needed,
add `human:=dummy` to the command above.

---

### 3. Gazebo + jackal + HumanSim

```bash
arena launch \
    sim:=gazebo \
    world:=map_empty \
    robot:=jackal \
    human:=arena \
    tm_robots:=explore \
    tm_obstacles:=random
```

`human:=arena` starts the `arena_humansim` node (subsystem mode) in the
env namespace. Human pedestrian models are managed by the
arena_humansim adapter; the `tm_obstacles` mode controls non-human obstacles
separately.

---

### 4. Isaac + multi-robot via task.config

Isaac must be installed and `arena feature isaac` must be set up before launch.

```bash
arena launch \
    sim:=isaac \
    world:=map_empty \
    task.config:=$(ros2 pkg prefix arena_bringup)/share/arena_bringup/configs/tasks/default.yaml \
    task.obstacles:=random \
    headless:=true
```

| Arg | Implication |
|---|---|
| `sim:=isaac` | Runs `arena feature isaac launch` via bash. `mobile` adapter defaults to `nav2` |
| `sim:=mujoco` | Runs `arena feature mujoco launch` via bash (out-of-process MuJoCo server, CPU physics, ray-cast lidar, kinematic pedestrians, needs `arena feature mujoco install`). `human` defaults to `arena`, tf is `global` like isaac |
| `task.config:=<path>` | Structured `TaskModeSpec` YAML; overrides `task.robots`. Use to split a fleet across multiple task modes |
| `headless:=true` | Sim GUI hidden; rviz suppressed (no GUI at all) |

Multi-robot fleet with two modes:

```bash
cat > /tmp/fleet.yaml << 'EOF'
task_modes:
  - kind: scenario
    produces: GOTO_POSE
    assignments: [jackal_0]
    config: {}
  - kind: explore
    produces: GOTO_POSE
    assignments: []
    config: {}
EOF

arena launch \
    sim:=isaac \
    world:=map_empty \
    robot:=jackal \
    task.config:=/tmp/fleet.yaml \
    task.obstacles:=random \
    headless:=true
```

`jackal_0` follows a scenario; every other jackal explores. See
[configs/tasks/README.md](configs/tasks/README.md) for the full schema.

---

### 5. Multiple parallel environments

```bash
arena launch \
    sim:=gazebo \
    world:=map_empty \
    robot:=jackal \
    env.n:=3
```

| Arg | Implication |
|---|---|
| `env.n:=3` | Three envs under `arena/env_0/arena_env_node`, `arena/env_1/...`, `arena/env_2/...`. `arena_runtime_node` self-orchestrates the fleet via `/arena/spawn_env`. |
| `env.tf` | Omitted -> `auto`. Each env's tf traffic goes to `/arena/env_<N>/tf` and `/arena/env_<N>/tf_static` (`env`) or to the shared `/tf` and `/tf_static` (`global`). `auto` = `global` under `sim.physics:=isaac`, `env` otherwise, so `env` under `sim:=isaac` with its default MuJoCo physics. Frame names are the same either way. The task generator reports the chosen namespace in its `tf_namespace` param, empty for `global`. |

Slot positions are placed by the shelf packer in `arena_runtime_node` based on each env's `WorldExtent`; spacing is governed by the `slot_buffer` ROS parameter on `arena_runtime_node` (default 5 m).

---

### 6. Runtime / client mode (dynamic envs)

The runtime (`arena_runtime_node`) and the simulator can be launched without any
envs, then envs and viz can be added or removed at will.

```bash
# Terminal 1: runtime only.
arena runtime sim:=gazebo world:=map_empty
```

Then attach pieces from other terminals:

```bash
# Add an env. Multiple invocations stack (different robot/task each).
arena env robot:=jackal task.robots:=explore task.obstacles:=random

# Or use arena launch, which detects the existing runtime and attaches
# additively rather than bringing up a fresh one. Errors on sim:= mismatch.
arena launch sim:=gazebo env.n:=1 robot:=burger task.robots:=random

# Attach rviz to an existing env (auto-pick, by id, or all).
arena viz
arena viz 0
arena viz --all
```

`arena env` and `arena viz` both wait forever (10s warning cadence) if the
runtime or env isn't up yet, so terminal ordering doesn't matter.

The same session fits in one terminal with `--bg`, which detaches each piece
and returns:

```bash
arena runtime --bg sim:=gazebo world:=map_empty   # supervisor detached, log under ~/.ros/log
arena env --bg robot:=jackal                      # the runtime spawns and owns the env, prints its id
arena viz --bg 0                                  # rviz detached, closing the window stops it
arena env 0 down                                  # shut env 0 down through its lifecycle
arena runtime down                                # stop every --bg launch and viz of this ROS domain
```

`arena launch --bg` detaches the whole composite the same way. `arena env
--bg` waits for `/arena/spawn_env`, then until the env reaches ACTIVE, and the
env lives until `arena env <id> down` or until the runtime stops.
`arena runtime down` sends SIGINT to each background launch and viz (recorded
under `/tmp/arena-bg/<ROS_DOMAIN_ID>/`), again up to three times while one
survives, and refuses when none runs. A foreground runtime stops with Ctrl-C,
or with `arena runtime down --all`, which also stops the untracked foreground
runtimes and supervisors of this ROS domain.

On the first SIGINT `arena launch` stops its children in order: it stops lockstep,
SIGINTs each env launch and viewer and waits up to 20 s for them while the
simulator still runs, despawns the envs the runtime spawned (`arena env --bg`) and
waits up to 20 s for their processes to end (one on another machine only while its
node answers within 1 s), then SIGINTs the runtime launch with its
simulator and waits up to `ARENA_SHUTDOWN_TIMEOUT` (30 s), then SIGTERMs and SIGKILLs the process
groups still alive. What a launch that exited left running gets its own SIGINT, SIGTERM after 5 s and
SIGKILL after 8 s. A second Ctrl-C sends SIGTERM to every group, a third SIGKILL.
Last it ends whatever the launch left behind in any process group and names it. A process that even
outlives SIGKILL is named too, and the exit code is then nonzero.

To remove an env's sim entities by id, call the cleanup service (or use
`arena cleanup <env_id>`, see [CLI verbs](#cli-verbs)).

---

### 7. RL training mode

```bash
arena train sim:=gazebo world:=map_empty robot:=jackal \
    train_config:=/path/to/train_config.yaml
```

Training includes `arena_runtime.launch.py` directly (runtime-only, no
auto-spawn). `train_agent.py` reads `n_envs` from the YAML and spawns envs
via `/arena/spawn_env`.

---

## headless and viz

RViz and MuJoCo open with their side panels hidden, the arrows at the edges of the RViz view and `Tab` and `Shift+Tab` in MuJoCo bring them back.

| Arg | Default | Meaning |
|---|---|---|
| `headless` | `false` | `true` = hide the sim GUI (server-only mode for Gazebo) and the steering window of `robot.mobile:=manual`. Implicitly sets `viz:=false` unless `viz:=true` is explicit. |
| `viz` | `true` | Controls whether `arena viz --all` is called after envs come up. Ignored when `headless:=true` unless overridden. |
| `overview` | `arena settings overview` | `true` shows the steps and a live overview in a terminal, `false` the full output of every part. See [overview](#overview). |
| `anon` | `arena settings anon` | `true` leaves Arena's name, logo and colors out of every window the launch opens, `false` shows them. See [anon](#anon). |
| `human.steering` | `auto` | Per-env `human_steering` panel. `auto` = attach when the resolved `human` backend is `dummy` (and not headless). `true` = always attach, wins over `headless`. `false` = never. |
| `human.robots.visible` | `true` | `false` = pedestrians of the `arena` human backend are not told where the robots are and walk as if none were there. Possessed pedestrians stay visible to the crowd. |
| `humansim.<arg>` | engine default | Any launch arg of the `arena` human backend. The prefix is stripped and the arg is forwarded to [arena_humansim.launch.py](../humansim/arena_humansim/launch/arena_humansim.launch.py), e.g. `humansim.local_planner:=orca`, `humansim.local_planner.relaxation_time:=0.7` or `humansim.global_planner.resolution:=0.1` (finer planning grid, opens 1 m doors to pedestrians), or `humansim.local_planner_params:='{"kind_gains": {"human_robot": {"strength_scale": 0.75, "range_scale": 0.65}}}'` (half the default human-robot SFM gains, written as `humansim.local_planner_params: '{"kind_gains": ...}'` in a contest entry). The same keys work per episode as `QueueEpisode.human_params`, except `local_planner_params`, which is fixed at node start. `mode`, `use_sim_time`, `rviz`, and `namespace` are pinned. |
| `humansim.markers` | `1` | Debug marker level of the `arena` human backend: `0` = off (also hides its rviz panels), `1` = agent bodies, headings and infrastructure, `2` = adds goals, paths, waypoints, vision cones and force vectors. Lower it to cut per-tick marker cost in crowded scenarios. |
| `viz.view` | `map` | Camera view in rviz: `map` (TopDownOrtho), `robot` (Orbit on robot base), `robot3p` (ThirdPersonFollower on robot base). |
| `viz.viewport.resolution` | panel size | Size of the rviz viewport capture, `WxH`, independent of the window. Empty renders at the render panel size. |
| `viz.robot` | `0` | Robot index in the fleet for `viz.view:=robot*`. `all` spawns one rviz window per robot. Ignored when `view=map`. |
| `viz.theme` | `arena settings theme` | `auto`, `dark` or `light` look of every window, see [viz.theme](#viztheme). |
| `viz.cam` | off | Camera asset to play at every episode start: a name resolved scenario, then world, then global, else an index into the most specific tier, else its first asset. Starts one `arena cam serve` per env, see [Playing with the episode](../utils/arena_cam/arena_cam/README.md#playing-with-the-episode). |
| `viz.cam.record` | off | Directory every `viz.cam` take is recorded into, one file per camera at `env_<N>/<world>/<scenario>/ep<NNN>-<camera>.mp4`, relative to `$ARENA_DATA_DIR/recordings`. Needs `lockstep:=true`, cameras filmed through the sim camera record on env 0 only, see [Recording with the episode](../utils/arena_cam/arena_cam/README.md#recording-with-the-episode). |

Examples:

```bash
# Sim GUI visible, rviz shown (default)
arena launch sim:=gazebo

# Sim GUI hidden, no rviz
arena launch sim:=gazebo headless:=true

# Sim GUI hidden, rviz shown (explicit override)
arena launch sim:=gazebo headless:=true viz:=true

# Sim GUI visible, no rviz
arena launch sim:=gazebo viz:=false
```

---

## arena viz

Attaches rviz to one or more running envs after launch (out-of-band).

```bash
arena viz                              # auto-pick if exactly one env is running
arena viz <env_id>                     # match by env id (last path component)
arena viz --ns <ns>                    # explicit namespace
arena viz --all                        # one rviz window per running env
arena viz view:=robot3p                # third-person follower on robot 0
arena viz 1 view:=robot robot:=-1      # orbit the last robot of env 1
arena viz --all robot:=all             # all envs, every robot, one window each
```

Any `key:=value` is forwarded straight to
[rviz_config.launch.py](../utils/rviz_utils/launch/rviz_config.launch.py). Under
`arena launch` the same tokens take a `viz.` prefix to disambiguate from
runtime args; `arena viz` accepts the prefixed form too. The launch file
declares `view` and `robot` as ROS params on the rviz_config node.

Waits forever for a matching env to appear (10s warning cadence), mirroring
`arena env`'s wait for the runtime. Once at least one env is up: a single
match with no arg auto-picks; multiple matches with no arg print the list

### Backend selection

`rviz_utils` and [`rerun_utils`](../utils/rerun_utils) both consume the same
[`arena_viz`](../utils/arena_viz) manifest. Pick one (or both) via the
`backend:=` token; the default comes from `$ARENA_VIZ_BACKEND` (falling
back to `rviz`).

```bash
arena viz                                 # rviz (default)
arena viz 0 backend:=rerun                # rerun web viewer against env_0
arena viz --all backend:=rviz,rerun       # both side by side, every env
ARENA_VIZ_BACKEND=rerun arena viz --all   # rerun as the session default
```

Backend-specific knobs pass straight through:

| Backend | Args | Notes |
|---|---|---|
| `rviz` | `view:=map\|robot\|robot3p`, `robot:=<int>\|all`, `viewport.resolution:=WxH` | `robot:=all` fans out one window per robot. |
| `rerun` | `web_port:=<int>`, `grpc_port:=<int>`, `memory_limit:=<size>`, `max_rate_hz:=<float>` | Ports default to 9090/9876, auto-bumped per env under `--all` to avoid collisions. `memory_limit` is what the gRPC server buffers for viewers that connect later (default 512MiB), `max_rate_hz` caps updates per topic and tf frame (default 30, 0 = uncapped). Requires `pip install 'rerun-sdk>=0.38'` once. |

Rerun opens a browser-based viewer (no X server, container-friendly); for
the default `web_port:=9090` go to `http://localhost:9090/`. In a container with a network of its own the ports move to the next free ones on the host, the bridge logs the link.
and exit non-zero with a hint to use `--all` or `<env_id>`.

---

## arena robot

Add, remove, and list robots in a running fleet at runtime, on top of the
launch-time `robot:=` seed.

```bash
arena robot jackal                        # spawn one jackal (unique auto name)
arena robot jackal mobile.adapter:=manual # per-instance adapter selection
arena robot jackal count:=2               # two jackals
arena robot rm jackal_0                   # despawn by name
arena robot ls                            # list the current fleet
arena robot paths 'jackal[top=arm/ur5e]'  # list the cap override paths of an entry
```

`<key>:=<value>` tokens describe the robot and are forwarded to the spawn
service: `name` sets the instance name, `count` spawns that many, and every
other key reaches `Robot.parse` (e.g. `mobile.adapter:=`, `arm:=`). `--flags` control
the command. Target an env with `--env <id>` or `--ns <ns>` (required when more
than one env is running); `arena robot ls --all` lists every env.

`arena robot paths <entry>` needs no ROS network and no running env. It prints one
row per cap override path of a `robot:=` entry (a model, or `<model>[...]` with its
parts and overrides applied): `<path>`, a kind (`value`, `list`, `map`, or `unset`
for a typed field or adapter block the cap file leaves out) and the effective value
(`-` when unset). Paths of a part placed through assembly.yaml end in `brackets of
<mount>: <relative>`, the relative path is what goes inside that part's bracket
(`top=arm/ur5e[stall_time=2.0]`). Quote the entry, `[` is a shell glob class. An
unknown model lists the models and exits 1, an invalid override prints the entry
form and exits 1, the bare verb lists the models and exits 2.

Spawns and despawns apply on the next episode reset. By default the command
waits until the robot appears in / disappears from `state/robots` (10s warning
cadence); `--nowait` returns as soon as the request is accepted (printing the
assigned name).

---

## Common options

```bash
log_level:=debug     # verbose output from all nodes
use_sim_time:=false  # real-time clock (unusual, only for real robots)
complexity:=2        # AMCL (position unknown); 3 = SLAM
record.dir:=/tmp/arena_run  # enable data recording (record.auto:=false keeps the recorder off)
task.episode.fail_on_collision:=true  # abort the episode as FAILED when the robot footprint contacts a wall, static obstacle, pedestrian or held device (default false)
```

### sim:=

Default is `arena settings sim [auto|dummy|<simulator>]`, read by every launch when it starts. `auto` (the default setting) takes the first installed simulator in `SIM_ORDER` ([defaults.py](arena_bringup/defaults.py)), or `dummy` when none is installed. A setting naming a simulator that is no longer installed falls back to `auto` with a warning. Valid values:

| Value | Meaning |
|---|---|
| `gazebo` | gz-sim 10, ogre renderer, on MuJoCo physics when installed, else dart (`sim.physics:=gazebo` always takes dart). `human` defaults to `arena` (arena_humansim). |
| `isaac` | Isaac Sim via `arena feature isaac launch`. `mobile` defaults to `nav2`. |
| `flatsim` | [flatsim](../flatsim/README.md) server, 2D Box2D with no renderer, one world for every env. Needs `arena feature flatsim install`. Odom, tf, laserscans, point clouds, IMU and contacts are computed from geometry, it shows nothing, so `sim:=isaac sim.physics:=flatsim` (or another simulator to see) gives it camera images. `human` defaults to `arena`, `mobile` to `nav2`. |
| `dummy` | No physics engine; a static `map->dummy` TF is published. For plumbing-only checks (no GPU, no controllers). The default when no simulator is installed. |

`ARENA_STEP_LINK` in the environment picks how the runtime steps MuJoCo and
flatsim, and must be the same for the runtime and the server: `auto` (default)
the server's UNIX socket when it answers, else ROS, `socket` the socket only,
`ros` ROS only, and the server then serves no socket. See
[Step link](../arena_runtime/arena_runtime/arena_runtime/sim/README.md#step-link).

### sim.physics:=

`sim:=` is the simulator you see: the window, lights, ceilings, doors, pedestrians, cameras and other visual sensors. `sim.physics:=` is the one that runs the physics: robot dynamics, ros2_control, odometry, tf, joint states, IMU, contacts and `/clock`. Without it MuJoCo runs the physics of `sim:=isaac` and `sim:=gazebo` when installed, and the launch logs one line that says so. Otherwise a simulator runs its own. `sim.physics:=gazebo` under `sim:=gazebo`, or `sim.physics:=isaac` under `sim:=isaac`, runs both in one simulator.

| `sim.physics` \ `sim` | `isaac` | `gazebo` | `mujoco` |
|---|---|---|---|
| `flatsim` | yes | yes | yes |
| `gazebo` | yes | native | yes |
| `isaac` | native | yes | yes |
| `mujoco` | yes | yes | native |

`sim:=flatsim` and `sim:=dummy` show nothing and take no other physics. A simulator that is not installed fails at launch with the command that installs it. An option that has no effect under the chosen pair warns at launch. See [sim/README.md](../arena_runtime/arena_runtime/arena_runtime/sim/README.md#split-rendering).

| Key | Default | Meaning |
|---|---|---|
| `sim.render.shared` | empty | `sim:=gazebo` or `sim:=isaac` with `sim.physics:=mujoco` only. ROS domain of a physics-off renderer that shows several runtimes. Gazebo: started by `arena feature gazebo launch render_only:=true` with `ARENA_RENDER_DOMAINS` set in its environment before it starts, the comma separated ROS domains of every runtime it shows (`ARENA_RENDER_DOMAINS=7,8,9 ROS_DOMAIN_ID=99`), read once when its plugins load, and it takes the gz discovery ports and `GZ_PARTITION=arena-<domain>` of its own `ROS_DOMAIN_ID`. The runtime starts no Gazebo, only its gz services bridge, and the runtime launch and the supervisor (and so every env launch) take the gz discovery ports of that domain (`GZ_DISCOVERY_MSG_PORT` 5500 + 2 x domain, `GZ_DISCOVERY_SRV_PORT` one above) and `GZ_PARTITION=arena-<domain>` instead of their own. Isaac: started by `arena feature isaac launch render_only:=true render_domains:=7,8,9`, the runtime starts no Isaac. Runtimes and a renderer in different containers all need the host's network: `arena settings net local` for the dev container, `arena fork new --net host` for a fork, `--lanes N` makes its forks so by itself. Empty: the runtime starts its own. |
| `sim.render.slot` | `0` | Index of this runtime on the shared renderer, distinct per runtime (0, 1, 2, ...): its env ids start at 100 x slot (`env_100`, `env_101`, ... for slot 1) and its world slots are packed from (0, 1000 x slot) m, so names and places do not collide in the shared world. |

### overview:=

In a terminal `arena launch` (and `arena demo`) shows its steps, each with a check mark and its time once the part is ready: the assets are there, the simulator and the runtime answer, the env is active, its robot is in the fleet, its first episode runs, the viewer's node is up. Below them stays an overview, redrawn once a second: simulator and physics, real time factor, sim time, the count of warnings and errors, and a row per env with world, robot, planner, episode, state, time and last result. Envs that do not fit the window are summed up in one line.

| What | How it shows |
|---|---|
| Warning or error | In full above the overview with the part and node it came from. The same message again, with other numbers or from another env, only raises its count in the overview |
| A process that dies | Its exit code, its last lines and the path of the log |
| Ctrl-C | One line per part with its time and the processes that had to be ended by force. Messages while stopping are counted, crashes still show |
| `L` | Switches between the overview and the full output |

Every line of every part is in `$ARENA_DATA_DIR/launch_logs/<date>-<time>-domain<ROS_DOMAIN_ID>-<pid>.log`, whose path on the host is named at the start and at the end. The newest 20 logs stay, and those of launches that still run.

`overview:=false` writes the full output to the terminal and no such log, `arena settings overview off` does so for every launch, stored as `ARENA_OVERVIEW` in `$ARENA_WS_DIR/.env`. Without a terminal (a pipe, a script, `--bg`, the MCP server), in CI and with `TERM=dumb` the full output comes either way. Single key presses other than `L` are dropped while the overview runs. Text pasted meanwhile stays for the shell, and `L` is off from then on.

### anon:=

`anon:=true` takes Arena's name, logo and colors out of every window and out of the terminal, for example to film for a double-blind paper. `anon:=false` shows them. One key covers every place, there is none per window. Without it `arena settings anon on|off` decides (default `off`), stored as `ARENA_ANON` in `$ARENA_WS_DIR/.env` and read when something starts, in the dev container and in every fork. The setting also covers what takes no launch key.

`arena launch`, `arena runtime`, `arena viz`, `arena human` and `arena cam` take the key.

| Place | `anon:=false` | `anon:=true` |
|---|---|---|
| `source arena` | Logo with branch, commit, dev container or fork, GPU, ROS domain and network, once per terminal window and again after the container was restarted or replaced, else one line with branch, commit, fork and workspace, never in scripts or CI. A picture in terminals that draw the kitty graphics protocol, else three bars | None |
| Terminal of `arena launch` | One line with version, simulator, world and robot, only on a real terminal and never in CI | None |
| Gazebo window | Title `Arena - Gazebo`, dark or light style unless your layout under `~/.gz` has colors of its own | Title `Gazebo Sim`, stock style |
| MuJoCo window | Title `MuJoCo : Arena` | Title `MuJoCo : MuJoCo Model` |
| Rerun view | Recording `Arena env_<N>`, dark or light | Recording `env_<N>`, look of the browser |
| `arena human`, `arena cam drive` | Title, icon, dark or light style | Neutral title, icon and style of rqt |
| `arena web`, benchmark dashboard (setting only) | Title and logo | Neutral title, no logo |

The simulated world, camera topics, recordings and topic names (`/arena/...`) are the same with and without it, so planners see no difference.

### viz.theme:=

`viz.theme:=auto|dark|light` picks the look of the Gazebo window, RViz, Rerun and the panels of `arena human` and `arena cam`. At `arena viz`, `arena human` and `arena cam` the key is `theme:=`. Without it, or with `auto`, `arena settings theme auto|dark|light` decides, stored as `ARENA_THEME` in `$ARENA_WS_DIR/.env`. When that is `auto` too (the default), the windows follow the background of the terminal the command runs in, and are dark without a terminal, in CI, or when the terminal does not say. `anon:=true` leaves the plain look of each program.

### sim.flatsim.*

| Key | Default | Meaning |
|---|---|---|
| `sim.flatsim.dynamics` | `rigid` | Runtime argument. `rigid`: walls and obstacles stop or push the robot, pedestrians touch it without pushing. `kinematic`: the robot passes through and only the collision tracker reports. |
| `sim.flatsim.physics` | `auto` | Runtime argument. `box2d`: the world steps on the CPU. `warp`: physics and ray casts run on the GPU, on the CPU without one. `batch`: flatsim's batched Warp core, on the GPU, on the CPU without one. `auto`: `warp` when GPU passthrough is on (`arena feature docker gpu on`), else `box2d`, never `batch`. |

### sim.dt

Loop periods of the simulators in seconds, runtime arguments resolved by
`arena_runtime_node` best effort against what the simulator can run, with a
warning for every period it moves (see
[Loop periods](../arena_runtime/arena_runtime/arena_runtime/sim/README.md#loop-periods)).

| Key | Default | Meaning |
|---|---|---|
| `sim.dt` | simulator default | Period of every loop the keys below leave empty. `0` is an error. |
| `sim.dt.physics` | `sim.dt`, else the simulator's: MuJoCo 2 ms, Isaac 4 ms, Gazebo and dummy 33.3 ms, flatsim the server's | Step of the physics simulator. `0` is an error. |
| `sim.dt.render` | `sim.dt` | Frame of the simulator you see, the camera frame period. `0`: every physics step, or as close as the simulator can run. With another `sim.physics` it defaults to the period of the env's fastest camera or lidar, at most 33.3 ms under `sim:=mujoco` and in a Gazebo window, and 33.3 ms when the env has neither, shorter where a lidar's scans would otherwise come late, and `0` means that default. A value that makes scans come late is kept with a warning. |
| `sim.dt.ros` | `sim.dt`, else `0.02` raised to the physics step (33.3 ms under Gazebo physics and dummy) | `/clock` and the ROS exchange: joint states, sensors and commands. `0`: every physics step, or as close as the simulator can run. `/clock` also goes out at every step end and pause. |

`sim.dt.physics:=0.005 sim.dt.ros:=0.02` runs MuJoCo or Isaac at the 200 Hz
physics and 50 Hz exchange of an Isaac Lab locomotion policy.

`sim.dt.ros` sets how often joint states go out and commands come in, so it
changes how the robot behaves as well as how many messages it sends. It is
rounded to a whole number of physics steps.

### sim.viewport.resolution

Render size of the simulator viewport, `WxH` (for example `1920x1080`), a
runtime argument. Viewport captures and `arena cam` takes come out at exactly
that size. Empty keeps each simulator's default.

| Simulator | Effect | Default |
|---|---|---|
| `gazebo` | Drops the GUI's docked panels and sizes the window to `W+1` by `H+48` (split handle and title bar), so the screen must be at least that large. No effect under `headless:=true`. | stock layout |
| `isaac` | Render size of the GUI viewport. Also takes `dynamic` (fill the window). | preset |
| `mujoco` | Size of the offscreen capture buffer, independent of the viewer window. | `1920x1080` |

The rviz viewport has its own key with the same grammar, `viz.viewport.resolution`.

### sim.isaac.*

| Key | Default | Meaning |
|---|---|---|
| `sim.isaac.physics` | `physx` | Isaac physics engine, `physx` or `newton`. Acts only under `sim.physics:=isaac`, `sim:=isaac` alone runs MuJoCo physics when installed. |
| `sim.isaac.render.sync` | `false` | `true` makes Isaac finish each frame of another simulator's physics before it takes the next pose packet instead of keeping two in flight, which halves its frame rate. |
| `sim.isaac.render.write` | `fabric` | Where Isaac writes the pose packets, `fabric` or `usd`. |
| `sim.isaac.viewport.preset` | `photoreal` | Base viewport render preset, `photoreal` or `boring`. The keys below and `sim.viewport.resolution` override single fields of the chosen preset and keep the preset value when empty. |
| `sim.isaac.viewport.scale` | preset | Resolution scale factor applied on top of the render size. |
| `sim.isaac.viewport.dlss` | preset | DLSS mode, `auto`, `quality`, `balanced` or `performance`, `dlaa` for DLSS antialiasing at full resolution, or `off` to render without DLSS. |
| `sim.isaac.viewport.lighting` | preset | Lighting rig, `lights_off`, `camera_light`, `stage_lights`, `colored_lights`, `default` or `grey_studio`. |
| `sim.isaac.viewport.overlays` | preset | Overlays drawn in the viewport, comma list of `axis`, `grid`, `bbox`, or `none`. |
| `sim.isaac.viewport.ceilings` | `auto` | Room ceilings, `auto`, `on` or `off`. `auto` hides them so the GUI looks into the rooms from above, except while the world declares lights, where they close the rooms. `on` shows them to every camera and sensor. At runtime `ros2 service call /isaac/ShowCeilings std_srvs/srv/SetBool "{data: true}"` switches them. |

The viewport keys act on the GUI viewport only, so they have no effect under
`headless:=true`. Robot camera sensors render through their own products and
are unaffected.

### ideal:=

Each `ideal.*` arg removes one imperfection of the simulation, for every robot
of the env. All are off by default. `ideal:=true` turns on every part that is
not set itself. A robot takes them when it spawns, and the parts that are on
are in its `params` on `state/robots`, which a recording keeps.

| Arg | Gazebo | Isaac | MuJoCo, flatsim |
|---|---|---|---|
| `ideal.sensors.lidar` | no noise | no effect yet, the RTX preset keeps its range and azimuth error | no effect, they have no noise |
| `ideal.sensors.imu` | no noise, bias or drift | no effect, it has no noise | no effect, they have no noise |
| `ideal.sensors.camera` | no noise (color, depth, infrared) | no effect, it has no noise | no effect, they have no noise |
| `ideal.sensors.gps` | no noise or drift, in a world that loads the NavSat system (`empty.sdf` does not, so no GPS publishes there) | no effect, it has no GPS | no effect, they have no GPS |
| `ideal.odom` | `odom` from the model pose | `odom` from the base pose | `odom` from the body |

With `ideal.odom` the pose, speed and stamp on `odom` and the `odom -> base`
transform come from the same source. The wheel controller keeps publishing on
its own topic. `dummy` ignores all of them.

### debug:= and optim:=

Two open, dev-oriented flag namespaces. `debug:=a,b` is shorthand for
`debug.a:=1 debug.b:=1` (same for `optim`); the dotted form is canonical and
wins on conflict, so `optim:=obstacles optim.obstacles:=full` leaves obstacles
at full fidelity. Unknown flags are silently ignored - these are throwaway
testing knobs, not a supported experiment surface.

| Flag | Effect |
|---|---|
| `debug:=aiomonitor` | Open an aiomonitor console on the env's asyncio loop (port `20101 + env_id*10`). |
| `debug:=map_server` | Force-launch the map server even when no adapter requested it. |
| `debug.map_source:=disk` | Treat the world's on-disk `<level>/map.png` as the single occupancy truth (nav2, spawn sampling, pedestrian collision walls, and robot collision events) instead of rasterizing `world.yaml`. Single-level worlds with an on-disk map only; errors otherwise. Default `compute` rasterizes from `world.yaml`. |
| `optim.obstacles:=bbox` | Spawn static obstacles as bounding-box primitives (read from each asset's `annotation.yaml`) instead of full meshes; assets without a `bounding_box` annotation fall back to the mesh. |
| `optim.obstacles:=none` | Silently skip all static obstacle spawns (world + episode). Pedestrians, walls, and floors are kept. |

`optim.obstacles` is a graded knob: `full` (default, `0`), `bbox` (`1`), `none`
(`2`); pass the alias or the number. Bare `optim:=obstacles` is shorthand for
`bbox`. The legacy `optim:=no_obstacles` still maps to `none`.

Combine freely: `debug:=aiomonitor,map_server`, `optim.obstacles:=bbox`, or the
dotted equivalents. `optim:=no_camera` / `optim:=no_lidar` also exist (they strip
those sensors from the robot URDF on the simulator side) but are best-effort and
unsupported.

## Cap-scoped overrides

Per-robot caps (`mobile`, `arm`, `lift`) are configured at launch via four
shapes of argument:

| Shape | Example | Lands as | Purpose |
|---|---|---|---|
| `robot.<cap>:=<kind>` | `robot.mobile:=rosnav_rl`, `robot.mobile:=drl`, `robot.mobile:=meshnav` | `robot.<cap>_adapter` | Pick which `Bringup` runs for the cap. |
| `robot.<cap>.<key>:=<val>` | `robot.mobile.controller:=mppi`, `robot.mobile.agent:=jackal_pretrained` | `robot.<cap>.<key>` | Override a value from the `<cap>` section of `caps.yaml`. Nav2 keys `local_planner` and `global_planner` are deprecated spellings of `controller` and `planner`. |
| `robot.<cap>.<kind>.<key>:=<val>` | `robot.mobile.nav2.controller:=mppi`, `robot.mobile.nav2.composition:=false` | `robot.<cap>.<kind>.<key>` | The same for one adapter kind, like its nested block in `caps.yaml`. Wins over the flat key, and warns on a robot bound to another kind. Keys only nav2 reads: `controller`, `planner`, `inter_planner`, `params_overlay`, `composition`. The flat forms keep working. |
| `robot.<cap>.planner:=<name>` | `robot.mobile.planner:=drlvo`, `robot.mobile:=drl robot.mobile.planner:=drlvo` | `robot.<cap>.<driver>.<key>` | Search the drivers of the cap for the name (only the given driver when `robot.<cap>:=<driver>` is set) and write the key it fits. A name that fits none is an error listing the names that fit. `robot.planner:=<name>` is the same search over every planner, and the most specific level wins, with a warning when two contradict. |
| `<adapter-kwarg>:=<val>` | `global_planner:=nav2/navfn` | `robot.<cap>.<key>` (via the adapter's launch file) | Adapter-internal launch kwargs (nav2 planner names, or the `<family>/<kind>` form consumed by the `drl` adapter). |

One adapter-readiness timeout lives under the task namespace: `task.episode.timeout.robot_ready`
(adapter readiness, default unbounded, `-1` means unbounded).

The cap-scoped form is the recommended style because it's self-documenting and
maps unambiguously to a single cap. To discover what `<key>`s a cap accepts,
read the robot's `arena_robots/.../robots/<name>/caps.yaml`: every
top-level key there is overridable by the same name with the cap prefix.

Contestant args in benchmark YAMLs use the same shapes and the same forwarding
rules (see
[benchmark README](../arena_evaluation/arena_evaluation/configs/README.md#contestant-args)).

### robot:=auto

The `robot` argument defaults to `auto`. Instead of selecting a robot
explicitly, `auto` resolves to a robot at launch time based on the active
planner's declared `action_type` and `sensor_needs`:

| Condition | Resolved robot |
|---|---|
| `action_type: omnidirectional` | `mpo700` |
| `action_type: differential_drive` | `jackal` |
| `sensor_needs` includes `image` or `depth` | `turtlebot` (overrides kinematics match) |
| `mobile.kind` is not `drl`, or no planner set | `jackal` (fallback) |

The resolution result is printed to the boot log:

```
arena: auto -> planner=rlrvo robot=jackal [...]
```

`auto` is composable as a per-token value in multi-robot lists. Any `auto`
token is substituted independently; explicit tokens are left as-is:

```
robot:=auto              # single auto-resolved robot
robot:=auto[2]           # two auto-resolved robots
robot:=auto,jackal       # one auto-resolved + one jackal
robot:=jackal,auto,turtlebot[2]   # mixed fleet
```

When an explicit robot is named and its kinematic class or sensor set
disagrees with the chosen planner, a mismatch warning is emitted; the bridge
applies the canonical projection for that planner in that case.

## Deprecated launch args

Public launch args moved into dotted namespaces. The old names still work
(the launch layer prints a yellow warning and the new key wins if both are
given) and will be removed in a future release.

| Old | New |
|---|---|
| `isaac.physics` | `sim.isaac.physics` |
| `sim.isaac.viewport.resolution` | `sim.viewport.resolution` |
| `record_data_dir` | `record.dir` |
| `disable_auto_recorder` | `record.auto` (inverted: `disable_auto_recorder:=true` is `record.auto:=false`, default `true`) |
| `env_n` | `env.n` |
| `env_id` | `env.id` |
| `ns` | `env.ns` |
| `managed` | `env.managed` |
| `tm_robots` | `task.robots` |
| `tm_obstacles` | `task.obstacles` |
| `tm_modules` | `task.modules` |
| `task_config` | `task.config` |
| `scenario_file`, `task.scenario` | `task.scenario.file` |
| `parameter_file` | `task.params` |
| `episodes` | `task.episode.count` |
| `auto_reset` | `task.episode.auto_reset` |
| `fail_on_collision` | `task.episode.fail_on_collision` |
| `task.episodes` | `task.episode.count` |
| `task.auto_reset` | `task.episode.auto_reset` |
| `task.fail_on_collision` | `task.episode.fail_on_collision` |
| `mobile`, `mobile.<key>` | `robot.mobile`, `robot.mobile.<key>` |
| `arm`, `arm.<key>` | `robot.arm`, `robot.arm.<key>` |
| `planner` | `robot.planner` |
| `train_mode` | `robot.train` |
| `auditory.viz` | `auditory.viz.enabled` |
| `auditory.playback` | `auditory.output.device` |
| `auditory.block_size` | `auditory.output.block_size` |
| `auditory.propagation` | `auditory.propagation.backend` |
| `auditory.multi_portal` | `auditory.portal.multi_hop.enabled` |
| `auditory.ped_hearing` | `auditory.pedestrian_listeners.enabled` |
| `auditory.robot_sound` | `auditory.motor.enabled` |
| `auditory.motor` | `auditory.motor.model` |
| `auditory.motor.volume_db` | `auditory.motor.trim_db` |
| `auditory.environment_playback` | `auditory.output.ambient.enabled` |
| `auditory.listener` | `auditory.listener.id` |
| `auditory.viewport_height` | `auditory.viewport.height_m` |
| `auditory.listener_frame` | `auditory.array.mount_frame` |
| `microphone_mode` | `auditory.array.spec` |

## CLI verbs

`source arena` (from `~/arena_ws`) loads a bash function that wraps the
common entry points. Verbs relevant to bringup:

| Verb | Wraps | Purpose |
|---|---|---|
| `arena launch [--bg] [args]` | bash composite | All-in-one: `arena runtime` + N × `arena env` + optional `arena viz --all`. `--bg` detaches it. |
| `arena runtime [--bg] [args]` | `arena_runtime.launch.py` | Runtime-only launch (sim + `arena_runtime_node`, no envs). `--bg` detaches it. |
| `arena runtime down [--all]` | SIGINT to the recorded supervisors | Stop every `--bg` launch and viz of this ROS domain, with `--all` also its foreground runtimes, see [section 6](#6-runtime--client-mode-dynamic-envs). |
| `arena env [args]` | `env.launch.py` | Attach one env to a running runtime. |
| `arena env --bg [args]` | `/arena/spawn_env` | Have the runtime spawn and own one env, print its id and log path once it is ACTIVE. |
| `arena env <env_id> down` | `/arena/despawn_env` | Shut one env down through its lifecycle, attached or spawned. |
| `arena env [ENV] semantics ...` | `state/semantics`, `semantics/set` | List, inspect, set or watch the semantic entities of a running env (lights, doors, signals, sounds, zones) by authored name: `arena env 0 semantics hall level=0.3`, `arena env --all semantics --kind light lit=false`. `arena env semantics --help` lists the forms. |
| `arena viz [--bg] [target]` | `ros2 run rviz_utils rviz_config` | Attach rviz to a running env; see [arena viz](#arena-viz). `--bg` detaches it. |
| `arena human [target]` | `rqt --standalone human_steering` | Attach the pedestrian-steering panel to a running env. Target/`--ns` resolution matches [arena viz](#arena-viz). Interactive control works on any backend serving `human/*`: driving a ped possesses it, the engine reclaims it about a second after you stop, `human:=dummy` is the engine-less puppet stage. `arena launch` auto-attaches one panel per env whenever the resolved human backend is `dummy`, unless `headless:=true`. This verb re-attaches after closing it. |
| `arena robot <model>\|rm\|ls\|caps\|paths` | `runtime/spawn_robot`, `runtime/despawn_robot`, `state/robots` | Spawn, despawn, or list robots in a running fleet; see [arena robot](#arena-robot). |
| `arena cleanup <env_id>` | `/arena/cleanup_namespace` service | Force-clean an env's namespace by id (calls the service for both the `env_<id>_` and `env_<id>/` prefixes, covering gazebo and isaac layouts). |
| `arena train [args]` | `arena_training` feature launcher | RL training entry, see section 7 above. |
| `arena fork new\|ls\|exec\|down` | fork containers in `build/.forks` | Isolated containers on snapshots of the dev tree or of another fork, see [Forks](../README.md#forks). |

None of these verbs killall anything. `arena launch` checks for an existing
runtime via `/arena/register_env`: if present, it attaches additively
(spawning `env.n` more envs against the existing runtime) and errors out
only if `sim:=` on the command line mismatches the running runtime's `sim`
parameter. The search for one takes 5 s when none runs, the assets of `world:=` are
checked and fetched meanwhile. `arena runtime` will fail if another `/arena` node is already
registered (ROS doesn't allow duplicate node names); kill the prior one
manually or call `arena cleanup` on its envs first.

`arena launch`, `arena demo`, `arena runtime`, `arena env`, `arena train`,
`arena evaluation benchmark` and a benchmark the web dashboard starts refuse to start while an interface package they
depend on is stale: never built, last build failed, or built from other message
definitions than the sources hold now (comments and file times do not count).
The message names the packages and the `arena rebuild <package>` that
cleans and rebuilds them and their dependents, since a definition older than
its generated code does not regenerate under `arena build`. `arena fork new`
rebuilds them the same way. `ARENA_ALLOW_STALE=1` turns the refusal
into a warning. A check that passed is repeated once a file it read has another
size or date. Python sources follow the symlink install, generated message
code does not.

### Shell completion

`source arena` registers TAB completion for `arena` in bash and zsh (zsh
registration waits for `compinit` if it has not run yet). Verb names, subverbs,
flags, supervisor knobs, and package names complete without ROS. Launch-arg
names and values (`sim:=`, `world:=`, `robot:=`, `task.*:=`, `human:=`) come from
a manifest cached under `${XDG_CACHE_HOME:-~/.cache}/arena/`, regenerated in the
background on the first TAB after a rebuild or on demand with `arena complete --refresh`.
`robot:=` and `robot.planner:=` list only what `arena feature robots|planners ls`
marks installed. Dotted keys fold to their group at each level (`arena launch
<TAB>` shows `task`, `task<TAB>` shows `task.robots` and siblings), a leaf key
completes straight to `key:=`, and `:` after a group name picks the group's own key.

`robot:=` values complete from the entry typed so far: model names before the `[`,
then the cap override paths of that robot (`mobile.vel` to `mobile.velocity_limits.`,
`<cap>.<instance>.<path>` for the static instances of a robot without an assembly),
and inside a part's bracket (`top=arm/ur5e[st`) the paths relative to that part's cap
instance and the slots on it (`tool=`). This is the one completion that imports `arena_robots` in the shell
process, so it works where the CLI runs next to the ROS workspace and offers nothing
elsewhere. `arena robot paths <TAB>` completes the same entries.

## Benchmark mode

Benchmark runs are driven by the `arena evaluation benchmark` CLI verb.

```bash
arena evaluation benchmark sim:=gazebo headless:=true suite:=basic contest:=basic
```

`--lanes N` runs one benchmark across N lanes, each in its own fork pinned to its own CPUs (`--lane-cpus auto|off|<cpus>/<cpus>/...`), see [Shared Runs](../arena_evaluation/arena_evaluation/arena_evaluation/benchmark/README.md#shared-runs).

```bash
arena evaluation benchmark sim:=gazebo suite:=basic contest:=basic --lanes 4
```

Suite and contest config, runner semantics, and output layout are documented in
[arena_evaluation/configs/](../arena_evaluation/arena_evaluation/configs/README.md).
