# Simulators

The same hospital ward in the four simulators of Arena. flatsim has no renderer and is shown in RViz.

| [Isaac Sim](arena_isaac/README.md) `sim:=isaac` | [Gazebo](arena_runtime/arena_runtime/arena_runtime/sim/gazebo_simulator/README.md) `sim:=gazebo` |
| --- | --- |
| ![Hospital ward in Isaac Sim](https://arena-rosnav.org/static/media/docs/sims/isaac.webp) | ![Hospital ward in Gazebo](https://arena-rosnav.org/static/media/docs/sims/gazebo.webp) |

| [MuJoCo](arena_mujoco/README.md) `sim:=mujoco` | [flatsim](flatsim/README.md) `sim:=flatsim` |
| --- | --- |
| ![Hospital ward in MuJoCo](https://arena-rosnav.org/static/media/docs/sims/mujoco.webp) | ![Hospital ward in flatsim, shown in RViz](https://arena-rosnav.org/static/media/docs/sims/flatsim.webp) |

## What Each Supports

| | Isaac Sim | Gazebo | MuJoCo | flatsim |
| --- | --- | --- | --- | --- |
| Physics | MuJoCo, PhysX, Newton | MuJoCo, DART | MuJoCo | Box2D, Warp (2D) |
| Camera | yes | yes | yes | no |
| Lidar | yes | yes | yes | yes |
| Noise | lidar | lidar, camera, IMU | none | none |
| People | 3D | 3D | 3D | discs |
| Needs | NVIDIA GPU | GPU optional | CPU | CPU or GPU |

Gazebo has IMU noise only with its own physics, DART. Each simulator page has its install and launch commands.

Under `sim:=isaac` and `sim:=gazebo`, MuJoCo runs the physics and is installed with either of them. `sim.physics:=isaac` or `sim.physics:=gazebo` keeps physics and rendering in one simulator. The pairs that work are listed under [sim.physics](arena_bringup/BRINGUP.md#simphysics).
