# Simulator dispatch

Entry point: [`sim.launch.py`](sim.launch.py).

Called from `arena_runtime.launch.py` with `simulator`, `use_sim_time`, `world`, and
`headless`. Its sole job is to select and delegate to one simulator backend.

## SelectAction dispatch

`SelectAction` is a key->action registry resolved at launch time. The selector
expression is `LaunchConfiguration('simulator')`. Each registered key maps to
a `GroupAction` or `ExecuteProcess`.

```
simulator key  ->  action
──────────────────────────────────────────────────────────────────
dummy          ->  static_transform_publisher (map -> dummy TF only)
flatsim        ->  NeededProcess:  `arena feature flatsim launch`
gazebo         ->  NeededProcess:  `arena feature gazebo launch`
isaac          ->  NeededProcess:  `arena feature isaac  launch`
mujoco         ->  NeededProcess:  `arena feature mujoco launch`
```

The `simulator` `LaunchArgument` is declared *after* the `SelectAction` is
built so that `choices` can be derived from `launch_simulator.keys` - the
keys registered above. Passing an unregistered value causes a launch-time
validation error.

## Split rendering

`sim:=` is the simulator to see and `sim.physics:=` the one that runs the
physics. `launch_simulator` above is keyed on `sim.physics`. When the two
differ, `_require_split` first refuses pairs that cannot work (dummy or flatsim
as `sim`, dummy as `sim.physics`, a feature not installed), `headless` is forced
to `true` for the physics simulator, and `launch_renderer`, keyed on `sim`,
starts the visible simulator with `render_only:=true`:

```
sim     ->  action
------------------------------------------------------------------
isaac   ->  `arena feature isaac  launch render_only:=true`
mujoco  ->  `arena feature mujoco launch render_only:=true`
gazebo  ->  `arena feature gazebo launch render_only:=true`
```

isaac gets `headless`/`log_level`/`viewport.resolution`, `sim.isaac.render.sync`
as `render_sync`, `sim.isaac.render.write` as `render_write` and every
`sim.isaac.viewport.<key>` as `viewport.<key>`. mujoco gets
`headless`/`log_level` and `viewport.resolution` when set. gazebo gets
`use_sim_time`/`headless`/`world` and `viewport.resolution` when set.

With `sim.render.shared` set (only `sim:=gazebo` or `sim:=isaac` with
`sim.physics:=mujoco`), no renderer starts here and the envs show in a shared
physics-off Gazebo or Isaac. Under `sim:=gazebo` this launch starts only the gz
services bridge (create, remove, set_pose, control).

## Feature-gated delegation

The real simulators run via their feature `launch` verb: `sim.launch.py`
delegates with a `NeededProcess` (`bash -c 'arena feature <sim> launch ...'`,
`on_exit=Shutdown`). The verb refuses unless the feature is installed
(`arena feature <sim> install`), so the dispatcher is the single live entry and
the verb is never a dead path. Forwarded args: gazebo gets
`use_sim_time`/`headless`/`world`, isaac and mujoco get `headless`/`log_level`, gazebo, isaac and mujoco get `sim.viewport.resolution` as `viewport.resolution` (gazebo and mujoco only when set), flatsim
gets `sim.flatsim.dynamics` as `dynamics` and `sim.flatsim.physics` as `physics`. `sim:=flatsim` without the flatsim
package fails at launch with the install hint.

The real bringup files live wherever the feature owns them:

```
arena_bringup: launch/simulator/sim/gazebo/gazebo.launch.py   (gz-sim 10)
arena_isaac:   run_isaacsim.launch.py                         (Isaac Sim app)
flatsim:       launch/flatsim.launch.py                       (flatsim server)
arena_mujoco:  run_mujoco.launch.py                           (MuJoCo server)
```

### gazebo.launch.py (arena_bringup)

- Reached via `arena feature gazebo launch`, so it only runs when the gazebo
  feature is installed.
- Stages models via `arena_simulation_setup.staging.stage()` at Python-load time.
- Sets `GZ_SIM_RESOURCE_PATH` and `GAZEBO_MODEL_PATH` from the staging
  directory plus `arena_robots` and any declared deps.
- Resolves the world SDF: looks for
  `arena_simulation_setup/worlds/<world>/worlds/<world>.world`; falls back to
  `arena_bringup/configs/gazebo/empty.sdf` if the file is absent.
- Launches `ros_gz_sim gz_sim.launch.py` (gz-sim 10, dart physics, ogre
  renderer). When `headless=True`, passes `-s` (server-only), with
  `--headless-rendering` under ogre2. Under ogre with `DISPLAY` empty it starts an
  Xvfb for gz to render on, reachable only from its own network namespace, and
  ends it with the launch. Without Xvfb it fails with one line.
- Interrupts gz and its window together as the launch stops. gz waits for the window to close.
- Renders the GUI's `--gui-config` from `~/.gz/sim/10/gui.config` or the checked-in
  `configs/gazebo/gui.config` with the ViewportCamera plugin added. A
  `viewport.resolution:=WxH` swaps the docked panels for a hidden ViewportCamera and
  sizes the window so the 3D view is exactly `WxH` ([gazebo_gui.py](../../../arena_bringup/gazebo_gui.py)).
- Injects the arena_gz_plugins `ObjectPoses` into the world, which publishes the poses of the non-static models without joints on `/gazebo/object_poses`.
- Injects the arena_gz_plugins `RobotTeleport` into the world, which serves `/world/default/robot_teleport`: a robot placed through it stands still.
- Injects the arena_gz_plugins `ClockPublisher` into the world, which publishes `/clock` from gz itself: at the end of every step request, at every pause and reset, and every `sim.dt.ros` of sim time in between.
- With `render_only:=true` the world loses its physics systems (`gz-sim-physics-system`,
  contact, imu, `CarryWeld`, `ClockPublisher`, `ObjectPoses`,
  `RobotTeleport`) and its `<physics>`, gets an ignored
  physics at real time factor 0 and the arena_gz_plugins `RenderPoses` plugin, so it
  steps once per pose packet of the physics simulator and publishes no `/clock`. The
  gz services bridge (create, remove, set_pose, control) starts alongside.

### run_isaacsim.launch.py (arena_isaac)

- Reached via `arena feature isaac launch` (which, in docker, brings up the
  separate `isaac` compose service first).
- In docker the launch first builds `isaacsim_msgs`, `arena_people_msgs`,
  `arena_runtime_msgs` and `viewport_control_msgs` from the workspace for Isaac's
  Python 3.12 without symlinks into `install/.isaac_bridge`, which the `isaac`
  service mounts, so Isaac speaks the workspace's message definitions instead of
  the ones baked into the image. Where the workspace builds for another Python,
  uv provides a 3.12 interpreter for this build. Before Isaac Sim starts,
  `arena_isaac/bridge_check.py` loads every type of these packages from that tree
  with Isaac's Python and compares the rclpy, rcl and Fast DDS versions of the
  two containers. A type that fails to load, a missing component or another
  `major.minor` stops the launch with the list, another patch release of the same
  series only prints a warning.

## Adding a new simulator

1. Add a feature with a `launch` verb that exec's the real bringup
   (in `arena_bringup` or the feature's own package).
2. In `sim.launch.py`, call `launch_simulator.add("<name>", NeededProcess(...))`
   delegating to `arena feature <name> launch`.
3. The new key appears in `launch_simulator.keys` automatically, so the
   `simulator` argument's `choices` list updates without extra changes.
4. Add the corresponding `SimSimulator.<NAME>` entry in
   [`arena_bringup/constants.py`](../../../arena_bringup/constants.py).
