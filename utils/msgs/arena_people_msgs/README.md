# arena_people_msgs

rosidl interfaces for pedestrian state and control.

`BaseHumanSimulator` subclasses reach the physics engine through
`PedestrianITF` (`pedestrian_spawn`/`move`/`delete`/`update`). With an
out-of-process engine (Isaac Sim) that crosses the wire as the services
below, engine side hosting the server. `Move` is a teleport with phase reset,
`Update` is smooth continuous motion. The base human simulator also reuses
`MovePedestrians` as the env-level `human/move` teleport request, reading
only `name` and `pose`.

## Services (`srv/`)

| File | Purpose |
|---|---|
| `SpawnPedestrians.srv` | Create pedestrian actors from `SpawnPedestrian` descriptors. |
| `DeletePedestrians.srv` | Remove pedestrian actors by name. |
| `MovePedestrians.srv` | Explicit teleport: receivers reset animation phase and trajectory state so actors do not blink mid-stride. |
| `UpdatePedestrians.srv` | Continuous per-tick state: receivers treat it as smooth motion, no animation-phase reset, no trajectory re-seed. Isaac's handler reads `joint_state` verbatim from the request. |

## Messages (`msg/`)

| File | Purpose |
|---|---|
| `Pedestrian.msg` | Standard pedestrian representation: `name`/`id`, `pose` (the body frame: origin at the soles under the pelvis, z up the body)/`twist`, `animation_state` (`IDLE`/`WALKING`/`RUNNING`/`PANIC`/`SURPRISED`/`CURIOUS`/`THREATENING`), `gesture`, `joint_state` (empty = synthesize fallback gait, non-empty = upstream override, on `arena_peds` only the driven joints), `body` (the skeleton pose as a `BodyPose`, no joints = none), `gait_phase`, `model_uri`. |
| `BodyPose.msg` | One pose of the Arena body rig: `joints` (Arena joint names, any subset), `rotations` (parent-relative quaternions in `joints` order, flat `float32` x y z w, 4 per joint) and `root_offset` (root joint displacement from rest in the body frame, m). Joint set, frames and zero pose in [BODY.md](../../../arena_runtime/arena_runtime/arena_runtime/humans/BODY.md). |
| `SpawnPedestrian.msg` | One pedestrian to spawn: a `Pedestrian` plus `model_ref`, a backend-interpreted asset reference (Gazebo: SDF path or inline XML, Isaac: character name). |
| `Gesture.msg` | One attention channel: `slot` (`head`, `arm`, `arm_l`, `arm_r`, `body`), `at` (world-frame target for the aimed slots), `clip` (animation clip name on `body`), `hand` (dominant hand `l`/`r` on `arm`). Composes with `animation_state`, resolved to joints by the animation layer. |
| `FaceView.msg` | A person's view, published per face by hri_producer: `info` (pinhole `CameraInfo` in `gaze_<id>`) and `clip_near` (m, the near clip that hides the person's own head). |
| `Pedestrians.msg` | `Pedestrian[]` with a `Header`, the wire type for the `human_steering` GUI's `human/stream`. |
| `PedestrianFrame.msg` | Every pedestrian of one roster tick as parallel arrays (row i is one ped): the wire type for `arena_peds`, `sim_peds`, `/isaac/arena_peds` and `/mujoco/arena_peds`. Bodies share one `joints` list, `body_rotations` is N x joints x 4 with NaN for a joint that keeps its stance, and the per-ped lists (`driven_*`, gestures, device footprints) are offset-indexed. |
