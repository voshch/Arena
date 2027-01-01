# arena_bringup launch

Entry point: [`arena_runtime.launch.py`](arena_runtime.launch.py) (runtime: sim + `arena_runtime_node`). Envs are attached via `env.launch.py`; the `arena launch` bash composite orchestrates both.

## Arguments

All arguments are declared with `LaunchArgument` from `arena_rclpy_mixins.launch_argument`
(a `DeclareLaunchArgument` that also auto-appends to the description list and
exposes `.substitution` / `.dict` / `.param`). `description` is a required keyword.
An argument that only forwards a node parameter is `LaunchArgument.from_param`.

The table below covers the combined argument surface of `arena launch`. Runtime
args (`sim`, `headless`, `world`, `use_sim_time`, `log_level`) go to
`arena_runtime.launch.py`; the rest go to `env.launch.py` per env.

Old flat names (`tm_robots`, `mobile`, `env_n`, ...) still work with a warning, see [Deprecated launch args](../BRINGUP.md#deprecated-launch-args).

| Name | Type / choices | Default | Meaning |
|---|---|---|---|
| `log_level` | level / `{glob:lvl,…,default}` / yaml path | `warn` | Per-node log level via `NodeLogLevelExtension`. See [Log level](#log-level) below. |
| `robot` | string | `auto` | Robot model; must match a directory under `arena_robots/robots/`. `auto` resolves from the selected planner's `action_type` + `sensor_needs` (canonical defaults: `jackal` for differential_drive, `ridgeback_plus` for omnidirectional, `turtlebot` for image/depth signatures). Composable: `auto`, `auto[2]`, `auto,jackal`. |
| `robot.mobile` | string | derived from `sim` | Mobile adapter kind: `nav2`, `rosnav_rl`, `external`, `none`. Empty = `none` for dummy, `nav2` otherwise. |
| `robot.arm` | string | `moveit` | Arm adapter kind |
| `robot.lift` | string | `direct` | Lift adapter kind: `direct`, `none` |
| `robot.gripper` | string | `direct` | Gripper adapter kind: `direct`, `none` |
| `robot.limits` | `auto` \| `true` \| `false` \| `[joint,...]` | `auto` | Command limits the controller manager enforces on every fleet robot whose entry has no `limits` of its own, `auto` on the joints whose part asks for them ([setup files](../../arena_robots/arena_robots/config/setup/README.md#command-limits)). |
| `robot.planner` | string | `` (empty) | Planner selector, one of three levels (the more specific wins, a warning names two that contradict). `robot.planner:=<name>` searches every planner (registry drl and vla planners, rosnav_rl agents, nav2 controllers and nav2 global planners) and picks the cap's driver and key, written as `robot.mobile.<driver>.<key>`: `planner` for drl and vla, `agent` for rosnav_rl, `controller` or `planner` for nav2 (folder names under [config/nav2](../../arena_robots/arena_robots/config/nav2) `controllers` and `planners`, or the plugin class name). `robot.<cap>.planner:=<name>` searches only the drivers of that cap (with `robot.<cap>:=<driver>` also set, only that driver), and a name that fits none is an error listing the names that fit. `robot.<cap>.<driver>.<key>:=<val>` sets one key with no search, e.g. `robot.mobile.nav2.controller:=mppi`. The nav2 keys `local_planner` and `global_planner` are deprecated spellings of `controller` and `planner`. |
| `robot.train` | bool string | `false` | Training mode: robot adapters route `cmd_vel` from the RL agent |
| `robot.hearing` | `none` \| `bus` \| `srp` \| `seld` \| `call` | `none` | Robot-side hearing layer ([arena_hearing](../../arena_hearing/README.md)): belief grid and a Nav2 speed-filter mask per fleet robot, merged into each robot's nav2 params, RViz displays. `bus` consumes simulator bus events, `srp` runs the untrained energy-onset + GCC-PHAT front-end on any array, `seld` runs the SELDnet front-end on the array its weights were trained on. Needs `acoustics:=arena` and the hearing feature (`arena feature hearing install`), dispatched by [launch/hearing](../../arena_runtime/arena_runtime/launch/hearing/README.md). |
| `robot.hearing.policy` | `belief` \| `listen` \| `full` | `full` | Hearing mask layers: belief only, plus the corner listen cap, plus creep-yield at blind bends ([arena_hearing](../../arena_hearing/README.md)). |
| `robot.hearing.<param>` | node param | node default | Every other `robot.hearing.<param>:=<val>` reaches the hearing nodes as ROS param `<param>`. The launch-facing ones (`robot.hearing.seld.device`, `robot.hearing.srp.hop_s`, ...) are declared by arena_hearing's `hearing.launch.py`, empty = node default. Never forwarded to the robot adapters. |
| `robot.mobile.<key>:=<val>` | adapter-scoped | - | Override any kwarg the bound mobile adapter accepts. Lands as ROS param `robot.mobile.<key>` and overlays the cap-file YAML, `robot.mobile.<driver>.<key>` wins over it. Examples: `robot.mobile.nav2.controller:=mppi`, `robot.mobile.controller:=mppi`, `robot.mobile.global_planner:=none` (drl), `robot.mobile.agent:=jackal_pretrained`. A nav2 key the bringup does not know logs a warning naming the key and the robot. |
| `robot.mobile.mapping` | `static` \| `slam` | `static` | Map of the nav2 adapter: `static` reads the env's map server, `slam` maps from the robot's lidar while it drives with slam_toolbox, localization still from the simulator, and every episode starts from an empty map ([adapters README](../../arena_robots/arena_robots/launch/adapters/README.md)). Every other mobile adapter refuses `slam` when the robot spawns. With hearing, pair `slam` with `robot.hearing.belief.standalone.enabled:=true` so the belief grid does not read the env's map. |
| `robot.mobile.nav2.<key>:=<val>` | adapter-scoped | - | The same for the nav2 adapter alone: `robot.mobile.nav2.controller`, `robot.mobile.nav2.planner`, `robot.mobile.nav2.inter_planner`, `robot.mobile.nav2.params_overlay`. The flat `robot.mobile.<key>` forms keep working, the nested one wins when both are set. |
| `robot.mobile.nav2.composition` | `true` \| `false` | `true` | Run the nav2 servers of each robot in one process (`true`) or each in its own (`false`) ([adapters README](../../arena_robots/arena_robots/launch/adapters/README.md)). |
| `robot.arm.<key>:=<val>` | adapter-scoped | - | Same shape for the arm cap. |
| `sim` | string | `arena settings sim` | Simulator you see, and the one that runs the physics unless `sim.physics` names another or MuJoCo is installed under `gazebo` and `isaac`: `dummy`, `flatsim`, `gazebo`, `isaac`, or `mujoco`. The default is the setting, else the first installed simulator in `SIM_ORDER` ([defaults.py](../arena_bringup/defaults.py)), else `dummy`. Standalone `arena env` may omit it (adopts the runtime's sim). If given explicitly it must match the running runtime. |
| `sim.physics` | string | `` (empty) | Simulator that runs the physics under the `sim` you see, empty = `mujoco` under `gazebo` and `isaac` when installed, else `sim`. Supported pairs in [BRINGUP.md](../BRINGUP.md#simphysics). |
| `sim.render.shared` | string | `` (empty) | `sim:=gazebo` or `sim:=isaac` with `sim.physics:=mujoco` only, a runtime argument. ROS domain of a physics-off renderer that shows several runtimes, empty = the runtime starts its own. See [BRINGUP.md](../BRINGUP.md#simphysics). |
| `sim.render.slot` | string | `0` | Index of this runtime on the shared renderer, distinct per runtime. Its env ids start at 100 x slot. |
| `sim.isaac.render.sync` | bool string | `false` | `sim:=isaac` with another `sim.physics` only. `true` makes Isaac finish each frame before it takes the next pose packet, which halves its frame rate. |
| `sim.isaac.render.write` | string | `fabric` | `sim:=isaac` with another `sim.physics` only. Where Isaac writes the pose packets, `fabric` or `usd`. |
| `sim.flatsim.dynamics` | string | `rigid` | `sim:=flatsim` only, a runtime argument. `rigid` = walls and obstacles stop or push the robot, pedestrians touch it without pushing, `kinematic` = the robot passes through. |
| `sim.flatsim.physics` | string | `auto` | `sim:=flatsim` only, a runtime argument. `box2d`, `warp`, `batch`, or `auto` = `warp` when GPU passthrough is on, else `box2d`. |
| `sim.viewport.resolution` | string | `` (empty) | A runtime argument. `WxH` = render size of the simulator viewport and its captures (gazebo, isaac, mujoco), empty = the simulator default. See [BRINGUP.md](../BRINGUP.md#simviewportresolution). |
| `headless` | bool string | `False` | `true` = hide sim GUI (server-only). `arena launch` also suppresses rviz unless `rviz:=true` is explicit. |
| `anon` | `true` / `false` | `arena settings anon` | `true` = windows without Arena's name, logo and colors, see [anon](../BRINGUP.md#anon). |
| `viz.theme` | `auto` / `dark` / `light` | `auto` | Look of the Gazebo window, `auto` = `arena settings theme`, else dark, see [viz.theme](../BRINGUP.md#viztheme). |
| `viz` | bool string | `true` | `arena launch` only: run `arena viz --all` after envs are up. Forced `false` when `headless:=true` unless overridden. |
| `human` | string | `dummy` for `dummy` sim, `arena` (arena_humansim) for `flatsim`/`gazebo`/`isaac`/`mujoco` | Human-simulator backend |
| `human.robots.visible` | bool string | `true` | `false` = the `arena` human backend does not tell its pedestrians where the robots are, so they walk as if none were there. Possessed pedestrians stay visible to the crowd. Other backends ignore it. |
| `complexity` | string | `1` | `1` map+position known; `2` map known AMCL; `3` SLAM |
| `record.dir` | string | `` (empty) | Directory for data recording; empty disables. A set directory also starts each robot's ego-noise publisher (`<robot>/acoustics`), which the noise metrics read |
| `record.auto` | bool string | `true` | `false` = do not auto-start the recorder even when `record.dir` is set (the benchmark runner starts its own) |
| `record.topics` | string | `` (empty) | Rules choosing the recorded topics, `^` excludes and the last match decides: `'^[*Image],**/jackal*/**[*Image]'`, or a preset `metrics` or `all`. Quote the value. Empty records the default topics, see [choosing topics](../../arena_evaluation/arena_evaluation/arena_evaluation/ingestion/README.md#choosing-topics-recordtopics) |
| `record.mode` | `mcap` \| `parquet` \| `hybrid` | `` (empty) | How episodes are recorded, see [recording modes](../../arena_evaluation/arena_evaluation/arena_evaluation/ingestion/README.md#recording-modes); empty takes `data_recorder_config.yaml` (`mcap`) |
| `record.mcap_on_failure` | bool string | `` (empty) | `true` = `parquet` and `hybrid` keep the raw recording of episodes that did not end in SUCCESS or SKIPPED; empty takes `data_recorder_config.yaml` (`false`) |
| `task.robots` | string | task runtime's (`explore`) | Robot task mode (legacy single-kind shorthand) |
| `task.config` | string | `` (empty) | Path to a [TaskModeSpec YAML](../configs/tasks/README.md); empty -> synthesize from `task.robots` (wins if both set) |
| `task.obstacles` | string | task runtime's (`random`) | Obstacle task mode |
| `task.modules` | string | task runtime's (`clear_forbidden_zones`, `rviz_ui`, plus `sounds` with acoustics) | Comma-separated task modules to load, the always-on ones added |
| `task.scenario.file` | string | `` (empty) | Scenario for the `scenario` task modes (empty = the task layer default) |
| `task.scenario.linger_after_completion` | bool string | `false` | Keep a completed scenario robot task alive until timeout or external cancellation. |
| `task.scenario.sees.occluder_height` | float string | `-1.0` | Minimum object top height in metres that blocks sight for `sees`; negative means walls only. Objects above passage clearance are ignored. |
| `task.scenario.follow.noise` | float string | `-1.0` | Observation noise in metres set on every follow phase of the scenario, negative keeps each phase's own. |
| `task.scenario.follow.delay` | float string | `-1.0` | Observation delay in seconds set on every follow phase of the scenario, negative keeps each phase's own. |
| `task_layer` | string | `` (empty) | Task runtime: an entry point name of the `arena_runtime.task_layer` group. Empty = `$ARENA_TASK_LAYER`, else `task_generator`. |
| `view.fov_deg` | float string | `60.0` | Horizontal fov in degrees of the pedestrian views. |
| `task.params` | string | `` (empty) | Env node ROS parameter YAML over the task layer's defaults, the mode schemas own those |
| `task.episode.count` | int string | `-1` | Stop the env after N episodes (`-1` = run forever) |
| `task.episode.fail_on_collision` | bool string | `false` | Abort the episode as FAILED on robot footprint contact |
| `world` | string | `map_empty` | World name; resolved under `arena_simulation_setup/worlds/`. A comma list (`hospital_1,office_1`) stacks the worlds as the levels of one world, see [AUTHORING.md](../../arena_simulation_setup/AUTHORING.md#linked-levels) |
| `world.lighting` | string | `authored` | `authored` renders the lights the world declares. `auto` also gives every zone with a ceiling and no lights of its own a calibrated ceiling rig, see [AUTHORING.md](../../arena_simulation_setup/AUTHORING.md). |
| `world.levels` | `auto` \| `stack` \| `spread` | `auto` | How the simulator places a world's levels. `spread` lays them side by side, `stack` puts each above the one below, every stair and escalator pair joined at its seam. `auto` stacks a world with stairs or escalators on a simulator that stacks (gazebo) and spreads otherwise, see [AUTHORING.md](../../arena_simulation_setup/AUTHORING.md#stacked-levels). |
| `kg.derive` | string | `auto` | `auto` derives which zones hold each door, object, light, sound and elevator, and which zones a door connects, from geometry wherever `kg.yaml` states none. `all` derives them for everything and ignores the stated ones, keeping every other entity, prop, fact and constraint of `kg.yaml`. `off` keeps the stated facts only, see [AUTHORING.md](../../arena_simulation_setup/AUTHORING.md#kg). |
| `acoustics` | `none` \| `arena` | `none` | Acoustics simulator: `arena` runs arena_auditory (sound propagation, robot and human sound emission, rendering, playback). The `auditory.*` sub-keys below take effect only with `arena`, see [arena_auditory/README.md](../../arena_auditory/README.md) and [launch/acoustics](../../arena_runtime/arena_runtime/launch/acoustics/README.md). `arena` needs the auditory feature (`arena feature auditory install`). With `none` the robots publish their ego-noise level (`<robot>/acoustics`) only while `record.dir` is set. |
| `auditory.<param>` | node param | node default | Every `auditory.<param>:=<val>` reaches each auditory node as ROS param `<param>`, coerced to the type of its default in `arena_auditory/params.py`. The rows below are declared by `arena_auditory.launch.py`, an empty value keeps the node default shown. |
| `auditory.output.device` | string | `auto` | PortAudio output device for workstation playback. `auto` tries `pulse`, `pipewire`, `default`, then the PortAudio default. `none` starts no listener renderer. |
| `auditory.output.block_size` | int string | `512` | Workstation audio callback block size. |
| `auditory.output.buffer_s` | float string | `0.04` | Workstation jitter buffer target, raise it on repeated underflows. |
| `auditory.output.motor.enabled` / `auditory.output.ambient.enabled` | bool string | `true` | Play robot motor or environment audio on the workstation. Emission, propagation and robot hearing continue when false. |
| `auditory.viz.enabled` | bool string | `false` | Start the propagation visualizer and publish its markers. |
| `auditory.propagation.backend` | `pyroomacoustics` \| `level3` \| `legacy` | `pyroomacoustics` | Propagation backend. |
| `auditory.portal.multi_hop.enabled` | bool string | `true` | Allow pyroomacoustics RIRs across multi-hop portal routes. |
| `auditory.rir.max_order` | int string | `3` | Image-source reflection order of every RIR. |
| `auditory.pedestrian_listeners.enabled` | bool string | `false` | Pedestrians are propagation listeners and receive sound stimuli through the human simulator. |
| `auditory.motor.enabled` | bool string | `true` | Robots emit drivetrain audio. |
| `auditory.motor.model` | `procedural` \| `wav` | `procedural` | Robot motor audio source. |
| `auditory.motor.trim_db` | float string | `0.0` | Live offset on the motor asset `level_db`, which sets the motor level everywhere (the procedural drivetrain at 1 m/s). |
| `auditory.motor.structural_share` | float string | `0.2` | Live share of a robot's own drivetrain power at each of its array microphones that arrives structure-borne, incoherent across the microphones. `0` leaves the airborne field from the drive points. |
| `auditory.motor.drive_points_m` | float list string | `[0.0, 0.1878, 0.0345, 0.0, -0.1878, 0.0345]` | Points the left and right drivetrain of a robot radiate from to its own array, x y z left then right in the array mount frame. |
| `auditory.listener.id` | string | `` (empty) | Microphone listener id of the listener renderer, the RViz auditory panel switches it at run time. |
| `auditory.viewport.height_m` | float string | `1.6` | Listening height of the viewport down-projection microphone. |
| `auditory.array.spec` | `stereo` \| `four_mic` \| `mono` \| path | `stereo`, `four_mic` when `robot.hearing` is `srp` or `seld` | Robot microphone array rendered by `array_renderer`. |
| `auditory.array.mount_frame` | string | `` (empty) | TF frame the robot microphone array is mounted on, `{prefix}` and `{base_frame}` expand, a bare leaf joins the robot prefix, empty uses the robot base frame. |
| `auditory.render.bed.enabled` | bool string | `false` | Add a diffuse ambient bed to every robot array: seamless pink noise from 20 Hz, independent per microphone, in `stem_ambient`. |
| `auditory.render.bed.level_dba` | float string | `40.0` | A-weighted level of the ambient bed at each array microphone, dB SPL through the array sensitivity. |
| `auditory.microphones` | YAML string | `[]` | Robot microphone mappings (owner, robot, placement, frame, index). |
| `auditory.static_sounds` | YAML string | `[]` | World-independent `sound` entities (radios, alarms), as a flat list of the same `Sound` schema used in `world.yaml`. Non-empty adds `sounds` to `task.modules` (already on whenever `acoustics` is not `none`). With `acoustics:=none` nothing hears them and the launch warns once. |
| `use_sim_time` | bool string | `true` | Use sim clock instead of wall clock |
| `env.n` | int string | `1` | Number of environments `arena launch` will spawn this invocation. Additive: if the runtime already has envs, these add to them rather than replace. |
| `env_d` | float string | `50` | Spacing (metres) between environments on the snail grid |
| `debug` | bool string | `False` | Enable debug features |
| `task.episode.auto_reset` | bool expression | `true` | `true` = standalone: node auto-advances episodes; `false` = managed: external controller drives resets via `lifecycle/reset_episode` |
| `ideal` | bool string | `false` | `true` turns on every `ideal.*` part below that is not set itself, so `ideal:=true ideal.odom:=false` leaves odometry as it is. See [BRINGUP.md](../BRINGUP.md#ideal). |
| `ideal.sensors.lidar` | bool string | `ideal` | No noise on the lidars of every robot. |
| `ideal.sensors.imu` | bool string | `ideal` | No noise, bias or drift on the IMUs of every robot. |
| `ideal.sensors.camera` | bool string | `ideal` | No noise on the color, depth and infrared cameras of every robot. |
| `ideal.sensors.gps` | bool string | `ideal` | No noise or drift on the GPS of every robot. |
| `ideal.odom` | bool string | `ideal` | `<robot>/odom` gives the true pose and speed of the robot instead of the wheel controller's reading. |
| `optim` | comma-separated tokens | `$ARENA_OPTIM` or `` (empty) | Strip matching `<sensor>` blocks from each robot's URDF after xacro expansion (affects both Gazebo and Isaac via [`served_urdf.py`](../../arena_robots/arena_robots/arena_robots/served_urdf.py)). Tokens: `no_camera` (strips `camera`/`depth`/`rgbd_camera`), `no_lidar` (strips `ray`/`gpu_lidar`). Unknown tokens warn and are ignored. Default reads `$ARENA_OPTIM` so you can set `export ARENA_OPTIM=no_camera,no_lidar` once per shell; CLI `optim:=...` overrides. |

## Log level

The `log_level` arg drives `NodeLogLevelExtension`, which injects `--log-level`
into each `Node` action based on the node's fully-qualified name. Four input
forms are accepted:

| Form | Example | Meaning |
|---|---|---|
| bare scalar | `log_level:=info` | Same level for every node (back-compat). |
| inline rule set | `log_level:='{**/nav2*/**:fatal, /dummy/node:warn, info}'` | Comma-separated `<glob>:<level>` entries inside `{...}`. A bare last entry is the default and expands to `**/*:<level>`. **Replaces** any prior rule set. |
| inline merge | `log_level:='+[/foo:debug, /bar/**:warn]'` (prepend) or `'[<rules>]+'` (append) | Comma-separated `<glob>:<level>` entries inside `[...]`. **Merges** into the current rule set; if the rule set is empty (e.g. when the merge form is used directly from the CLI), the action seeds it with the `base` default first (`warn` unless overridden) so a catch-all is always present. |
| YAML file | `log_level:=/path/to/rules.yaml` with `default: warn` and ordered `rules: [{match, level}, ...]` | Same semantics as the inline rule set. |

Rules match against the node's FQN (`<namespace>/<name>`) with **first-match-wins**
order. Globs are gitignore-style: `**` matches zero or more `/`-separated path
segments, `*` matches within one segment, leading `/` in patterns is stripped so
ROS-style FQNs (`/dummy/node`) match the same as bare paths. Levels are the ROS
canonical set: `debug | info | warn | error | fatal` (no aliases).

`SetGlobalLogLevelAction` is also invoked further down the launch tree (e.g. by
the env node's robot launcher to silence nav2 nodes by default) - those
later calls can use the merge form to layer rules on top of the user's spec
without clobbering it. With `fallback=True` a merge lands just above the first
`**/*` catch-all instead, so it covers only nodes no earlier rule names. The
env passes its active rule set to `arena_env_node` as the `log_level`
parameter, and the robot launcher starts from it and adds its nav2 and moveit
quiet rules as a fallback: `log_level:='{**/planner_server:info, warn}'` keeps
`planner_server` at `info` while the other nav2 nodes stay at `error`. The
`collision_monitor` falls back to `info` instead, so its stop and slowdown
reasons ("Robot to stop due to StopPolygon polygon") reach the log.

The components of a container share one process, so `component_log_arguments` turns the rules into
one `--log-level <logger>:=<level>` per component for the container's `ros_arguments`.

## Simulator dispatch

- [simulator/sim/README.md](simulator/sim/README.md) - physics simulator backends (`dummy`, `flatsim`, `gazebo`, `isaac`, `mujoco`).
- Human-simulation backends: see [`arena_runtime/arena_runtime/launch/human/README.md`](../../arena_runtime/arena_runtime/launch/human/README.md)
  (alongside the env launch file).

## Top-level composition

`arena_runtime.launch.py` assembles the following in order:

1. **`SetGlobalLogLevelAction`** - stores `log_level` in the launch context so
   `NodeLogLevelExtension` can inject `--log-level` into every subsequent `Node`
   action.
2. **`IsolatedGroupAction` -> `sim.launch.py`** - the physics simulator.
3. **`world_generator`** node (`arena_simulation_setup`) - generates world
   assets.
4. **`arena_runtime_node`** (`LifecycleNode`) - the multi-env orchestrator.

Envs are not included here. Each env is started separately via
`env.launch.py` (either manually via `arena env` or orchestrated by
`arena launch`). Each env includes:

- `human.launch.py` - starts the human simulator (if any) for that environment.
- The `arena_env_node` with all forwarded args plus `namespace` and `prefix`.

Environments are positioned on a *snail grid* (`snail_grid(d)`) that spirals
outward from the origin with spacing `d`, so multiple parallel environments do
not overlap.

The simulator is paused during setup and the entire env reset -
see [Sim-paused invariant](../../arena_runtime/arena_runtime/arena_runtime/sim/README.md#sim-paused-invariant).

## utils/

| File | Purpose |
|---|---|
| [`utils/fake_localization.launch.py`](utils/fake_localization.launch.py) | Publishes a static `map -> odom` TF (zero transform). Args: `global_frame_id` (default `map`), `odom_frame_id` (default `odom`). Used for `complexity=1` (position known). |
| [`utils/map_server.launch.py`](utils/map_server.launch.py) | Starts `nav2_map_server` with `nav2_lifecycle_manager` (autostart, `bond_timeout=0`, on wall time with `use_sim_time=false`, the map server itself on sim time). No launch args - callers remap parameters directly. |
