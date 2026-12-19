# arena_script

Scripted drivers that realize the `ref` block of task phases. A phase of a scenario states the task and is judged, its optional `ref:` states the reference behavior a scripted driver carries out for that phase, per cap. Only caps launched with `robot.<cap>:=scripted` read their block, every other cap ignores `ref`. The grammar lives in [shared/ref.py](../../arena_simulation_setup/src/arena_simulation_setup/shared/ref.py), the conditions in [shared/conditions.py](../../arena_simulation_setup/src/arena_simulation_setup/shared/conditions.py).

## Use

```
arena launch robot.mobile:=scripted robot.arm:=scripted robot.gripper:=scripted robot.lift:=scripted
```

Each scripted cap instance starts one `arena_script driver` node named `arena_script_<cap>` (plus `_<instance>`) in the robot namespace. It reads the phase from `<robot_ns>/task_phase`, the latched `arena_runtime_msgs/TaskPhase` the env node publishes whenever a phase becomes active, and starts the reference of its cap when a message names a new episode and phase. The driver of mount M takes `Ref.block(cap, M)`: the block whose `instance` is M, or the only block when its `instance` is empty. A block whose `instance` names no mount of the cap, or an empty one where several mounts exist, fails naming the mounts. A cap without a block acts from the message's `target`, `instance` and `yaw_tolerance` (see Defaults). The first block of a new episode starts on the first `task_pose` stamped after the reset and once the zones and walls of the message's world are loaded, so it never starts from the previous episode's pose or world. A message with phase -1 (reset, or the robot ran out of phases) ends the block. The same phase published again with a new goal retargets a running mobile reference, which is how a `follow` phase feeds it, and one with the same goal, sent when the phase's objects change, is ignored: `has_goal` is false until the robot first sees the pedestrian, then the standoff goal each time it moves past the update thresholds. `occluder_height` is the episode's `task.scenario.sees.occluder_height`, NaN for walls only, so a `sees` trigger is blocked by what blocks the judge.

An episode in which a scripted driver ran is marked compromised with integrity flag `scripted_driver`, and benchmark contests refuse such a run. Both are implemented in arena_runtime and arena_evaluation.

What a phase states for defaults is typed too: `target` is the pedestrian of a follow, the named pose of a reach or the gesture, empty for a goto and for a phase that names none, `instance` the arm mount of a reach or gesture, and `yaw_tolerance` the heading tolerance in rad of a goto or follow, NaN when the judge checks no heading.

All coordinates are in the scenario frame, the one of `scenario.yaml` poses.

## Ref blocks

```yaml
robots:
- start: [25.875, 89.516, -1.571]
  phases:
  - goto: [25.875, 73.516, -1.571]
    dispatch: false
    ref:
      mobile:
        speed: 0.75                 # cruise m/s, > 0, default 0.5
        lookahead: 0.8              # > 0, default 0.8
        path:                       # optional, exclusive with track
          frame: world              # world | start | goal, default world
          points: [[25.9, 80.0]]    # via points, the phase goal is appended, may be empty
        track: walk.csv             # optional, Track CSV t,x,y,yaw
        timing: arc                 # arc | time, only with track, default arc
        events: [...]
      gripper:
        instance: ""                # mount name, empty for the only instance
        events: [...]
```

`arm`, `gripper` and `lift` take one block or a list of blocks, one per mount, every block of a list naming its `instance`. A single block is serialized as a mapping, several as a list.

Relative track paths resolve against the scenario directory `<world dir>/scenarios/<scenario>/`. A block with an unknown key or an action its cap does not allow fails the scenario parse with its location.

### Events and actions

```yaml
events:
- when: robot within 4.0 of ped_0
  do: [{stop: 0.6}, {go: 0.8}, {stop: 0.6}]
- at: 3.0
  do: [{speed: 1.0}]
```

Exactly one of `when` and `at` per event, and a non-empty `do`. Every event fires at most once per phase. Events are checked in authored order, each fired event appends its actions to one FIFO queue. `at` is seconds since the block began. `when` and `stop: {until: ...}` take the condition grammar, text or structured, with the robot named `robot`, pedestrians as in the scenario, other robots by name, and the semantic fields, gesture clips and held objects the env publishes. A condition whose inputs the env has not published for 2 s is listed under `unresolved` in the status and warned about once per phase. An `offset` toward or away from a pedestrian never seen in the episode fails the block.

| Action | Caps | Meaning |
| --- | --- | --- |
| `{stop: <s>}` | all | mobile: brake to zero, then hold s seconds. arm: hold the reference clock s seconds. gripper, lift: wait s seconds before the next queued action |
| `{stop: {until: <condition>}}` | all | the same until the condition holds |
| `{go: <s>}` | all | keep running for s seconds before the next queued action |
| `{speed: <x>}` | mobile, arm | mobile: cruise m/s. arm: time scale of the reference clock. > 0 |
| `{offset: <m>, toward or away: <ped>, over: <m>}` | mobile | lateral path offset, positive is left of travel, `offset: 0` returns to the path, ramps linearly over `over` meters of travel (default 1.0) and fades out over the last lookahead so the robot still ends on the path |
| `{set: <value>}` | gripper, lift | gripper: `open`, `close` or a position. lift: a height |

`stop` and `go` block the queue, the other actions are immediate.

## Defaults

A phase without a block for a cap still gets a reference when its `task` asks for one. The status reports it with `"default": true`.

| Cap | Phase | Default reference |
| --- | --- | --- |
| mobile | goto with a goal | `MobileRef()` straight to the goal, then, when `task.yaw_tolerance` is a number, a turn in place to the goal yaw |
| mobile | follow | straight to each standoff goal at the robot's top speed, idle until the first one |
| arm | reach with `task.named` | one waypoint at the named pose |
| arm | gesture | the keyframes of the gesture as named-pose waypoints |

The final heading applies to any mobile reference with a goal, also an authored one, and not to a track without a goal. The controller turns in place, holonomic robots too, within the angular limits until the yaw error is under half of `task.yaw_tolerance` (at least 1 degree), then reports done.

An arm default runs only for the mount the phase targets: `task.instance` names it, or is empty and the robot has one arm. The first waypoint lasts the larger of 1 s and the largest joint distance at 0.5 rad/s, from the joint states when the reference starts. Gesture keyframes come from the `gestures` driver parameter (a JSON object of the arm's overrides, `{name: {keyframes: [{pose, t}], interp}}`) and else from the gesture library. Each keyframe is a waypoint lasting `t` minus the previous `t`, the first the larger of its `t` and the travel time. A Cartesian or random reach without `ref.arm` fails with `a Cartesian reach under robot.arm:=scripted needs ref.arm`, an unknown gesture or a keyframe pose missing from the arm's `named_poses` fails naming it. A phase that targets another arm leaves this driver idle.

## Per cap

### mobile

A pure pursuit follower on a reference path or a pedestrian track, differential or holonomic by the caps of the robot. The path starts at the robot's pose when the block begins and ends at the phase goal, appended when it is farther than 0.05 m from the last point. Without `path` the robot drives straight to the goal. A goto without `ref.mobile` drives that way too. A follow phase drives its standoff goals with the block's `speed` and `events`, or, when the block names via points or a track, that route alone. Any other phase without goal and without via points or track fails the block.

| Frame | Point `[a, b]` means |
| --- | --- |
| `world` | `x, y` in the scenario frame |
| `start` | `a` forward, `b` left, in meters in the start pose's frame |
| `goal` | `a` meters along the line from start to goal, `b` meters left of it (needs a goal) |

`track` names a Track CSV (`t,x,y,yaw`, see [shared/track.py](../../arena_simulation_setup/src/arena_simulation_setup/shared/track.py)) whose rows are the path, the phase goal is ignored.

| Timing | Behavior |
| --- | --- |
| `arc` | target speed at each arc position is the track's own speed, capped by the robot's maximum, `speed` and `speed` actions are ignored |
| `time` | steers toward the track position 0.5 s ahead of the block time and sets speed from the track velocity plus half the along-track error, `speed` actions are ignored |

Differential robots turn in place above 60 degrees of heading error, holonomic ones drive toward the carrot. Speed is slewed by `a_max`, turn rate by `alpha_max`, and braked to a stop just inside 0.15 m of the path end. The block is done once the robot is stopped there. The driver publishes `geometry_msgs/Twist` on `<robot_ns>/cmd_vel`.

### arm

A reference clock advanced by `dt * speed` each tick and held while a `stop` blocks, driving joint targets from one of two sources. The block is done when the clock passes the end.

| Source | Targets |
| --- | --- |
| `track: arm.csv` | joint CSV with header `t,<joint>,...` covering every chain joint, strictly increasing t, linear interpolation, clamped at the end |
| `poses: [...]` | start at the current `joint_states`, linear joint interpolation over each pose's `duration`, `named` poses from the arm's `named_poses`, `joints` poses keep the previous value of every joint they omit |

Each tick the driver publishes a one-point `trajectory_msgs/JointTrajectory` with `joint_names` the chain, `positions` the target and `time_from_start` of two ticks on `<robot_ns>/<controller>/joint_trajectory`. A named pose missing from `named_poses`, a joint outside the chain, a track missing chain joints or joint states that never cover the chain within 5 s fail the block. The arm task handlers of reach and gesture phases wait for the status of the phase to read `done` or `failed`. A reach then succeeds once the arm settles within the phase's `position_tolerance` of its target within 2 s: in rad per joint for a named pose, in m at the tip link for a Cartesian target, 0.05 when the phase sets none.

### gripper and lift

Events only. `set` publishes `control_msgs/GripperCommand` (position from the gripper's open and close positions or the number, with its effort limit) or `std_msgs/Float64` for the lift (a height, `open` and `close` fail the block). The block is done when every event fired and the queue drained. A block with a `when` event that has not fired stays active until the phase ends.

## Status

Each driver publishes `<robot_ns>/script/<cap>/status`, or `<robot_ns>/script/<cap>/<instance>/status` with an instance, latched, on every state change and at 2 Hz while active:

```json
{"cap": "arm", "instance": "", "episode": 3, "phase": 1, "state": "active", "default": false, "progress": 0.42, "clock": 1.7, "fired": [{"t": 12.3, "index": 0, "text": "robot within 1 of ped_0"}], "unresolved": [], "error": ""}
```

| `state` | Meaning |
| --- | --- |
| `idle` | no active phase, or the phase has neither a block nor a default for this cap |
| `active` | the block runs, or waits for the robot pose and the map offset |
| `done` | the reference finished for this phase |
| `failed` | `error` says why: unparsable ref, unloadable track, missing chain joints, unknown named pose or gesture, Cartesian reach without a block, mobile without goal and points |

`progress` is in [0, 1]. `clock` is seconds of the block (the reference clock for an arm). Fired events are also logged at info. The MCP tool `script_status(env_id, robot)` returns the status of every scripted driver of one robot, or of every robot of the env when `robot` is omitted.

## Lockstep

Every driver registers its own hard lockstep channel `script/<cap>` (with `/<instance>` for an instance) through `LockstepBeat`: acquired at the control period while its block is active, pulsed every tick it publishes, released when the block is idle, done or failed.

## Examples

Stutter: stop twice near a walker.

```yaml
- goto: [8.0, 0.0, 0.0]
  dispatch: false
  ref:
    mobile:
      speed: 0.8
      events:
      - when: robot within 4.0 of ped_0
        do: [{stop: 0.6}, {go: 0.8}, {stop: 0.6}]
```

Yield until clear: wait while the walker is close, then continue.

```yaml
ref:
  mobile:
    events:
    - when: robot within 3.0 of ped_0
      do:
      - stop: {until: {not: {subject: robot, near: ped_0, radius: 3.0}}}
```

Swerve toward a walker, then return to the path.

```yaml
ref:
  mobile:
    events:
    - when: robot within 5.0 of ped_0
      do:
      - {offset: 0.8, toward: ped_0, over: 1.5}
      - {go: 3.0}
      - {offset: 0, over: 1.5}
```

Yield to a walker ahead: within 2.5 m and in front of the robot.

```yaml
ref:
  mobile:
    events:
    - when: robot faces ped_0 and robot within 2.5 of ped_0
      do: [{stop: 2.0}]
```

Slow down near a walker and speed up after.

```yaml
ref:
  mobile:
    speed: 0.9
    events:
    - when: robot within 4.0 of ped_0
      do: [{speed: 0.3}]
    - when: ped_0 in far_zone
      do: [{speed: 0.9}]
```

A recorded trajectory replayed in time:

```yaml
ref:
  mobile:
    track: walk.csv
    timing: time
```

An arm reach through poses with a gripper close event:

```yaml
- reach: {named: handover}
  ref:
    arm:
      speed: 1.0
      poses:
      - {named: ready, duration: 2.0}
      - {joints: {fr3_joint1: 0.3}, duration: 1.5}
    gripper:
      events:
      - at: 3.5
        do: [{set: close}]
```

## Modules

| Module | Role |
| --- | --- |
| `events.py` | event machinery shared by every cap: authored-order firing with one `NodeMonitor` per `when`, FIFO queue, stop and go blocks, `Fired` records |
| `controller.py` | mobile `Controller(ref, Limits, track)` driven by `begin(start, goal, t)`, `retarget(goal)` and `step(sample, zones, dt)`, returning a `Command(vx, vy, wz)` |
| `arm.py` | `JointTrack`, `ArmReference` and the default references `ArmDefault` and `default_arm_ref` |
| `setpoint.py` | `Sequencer` of gripper and lift events |
| `realizers.py` | per cap ROS adapters that turn a block into messages |
| `driver.py` | the node: ref and status topics, map offset, world zones and walls, lockstep |
| `mcp.py` | the `script` MCP domain |

The first four are ROS-free.
