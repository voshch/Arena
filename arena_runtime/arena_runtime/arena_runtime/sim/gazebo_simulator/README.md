# Gazebo

Gazebo (gz-sim 10) backend behind `sim:=gazebo`.

![Hospital ward in Gazebo](https://arena-rosnav.org/static/media/docs/sims/gazebo.webp)

## Launch

```sh
arena feature gazebo install
# Gazebo renders, MuJoCo runs the physics
arena launch sim:=gazebo
# Gazebo renders and runs the physics (DART)
arena launch sim:=gazebo sim.physics:=gazebo
# no window, no rviz
arena launch sim:=gazebo headless:=true
```

`arena feature gazebo install` installs MuJoCo too. See [sim.physics](../../../../../arena_bringup/BRINGUP.md#simphysics).

## What Works

- Cameras, depth cameras and lidar, also while MuJoCo runs the physics.
- IMU, contacts, odometry and ros2_control, from the physics simulator.
- Animated pedestrians that lidar sees limb by limb.
- Doors, elevators, stairs, escalators, articulated objects and carrying on grasp.
- Lockstep and several envs in one world (`env.n:=3`).
- One physics-off Gazebo can show the envs of several runtimes (`sim.render.shared`).

## Limits

- Without an NVIDIA GPU Gazebo renders with ogre instead of ogre2, which draws no PBR materials. `LIBGL_ALWAYS_SOFTWARE=1` also selects ogre.
- Headless ogre needs an X display. With `DISPLAY` empty the launch starts Xvfb, and fails if Xvfb is not installed.
- `sim.viewport.resolution:=WxH` needs a screen of at least `W+1` by `H+48` and has no effect under `headless:=true`.
- GPS publishes only under `sim.physics:=gazebo`, in a world that loads the NavSat system. The default `empty.sdf` does not.

With `sim.physics:=gazebo`:

- The default physics step is 0.0333 s.
- Position joints follow their targets more slowly than under MuJoCo and Isaac, at a rate set by the controller manager's `update_rate`.
- A joint pushed below its lower URDF position limit gets no servo force and stays there.
- `<dynamics damping>` of position-commanded joints is set to 0.

Details are in the [sim interface](../README.md#robot-control-and-physics-per-simulator).

## Developer Reference

| File | Contents |
| --- | --- |
| [`gazebo_simulator.py`](gazebo_simulator.py) | `GazeboHost` (pause, step, loop periods) and `GazeboSimulator` (one per env) |
| [`robot_bridge.py`](robot_bridge.py) | topic mappings between gz and ROS |
| [`gazebo.launch.py`](../../../../../arena_bringup/launch/simulator/sim/gazebo/gazebo.launch.py) | starts `gz sim`, see [simulator dispatch](../../../../../arena_bringup/launch/simulator/sim/README.md#gazebolaunchpy-arena_bringup) |
