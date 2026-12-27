import math
import typing

import rclpy
from arena_bringup.constants import SimSimulator
from arena_rclpy_mixins.params import Choices, Param, ParamGroup, Range


def _period(raw: object) -> float | None:
    period = typing.cast(float, raw)
    return None if math.isnan(period) else period


class RuntimeParams(ParamGroup):
    SIM = Param[SimSimulator]('sim', SimSimulator.DUMMY, 'Simulator that shows the envs and draws their visual sensors.')
    PHYSICS = Param[str]('sim.physics', '', 'Simulator that runs the physics (empty = mujoco under sim:=isaac and sim:=gazebo when installed, else sim, resolved by the launch).', constraint=Choices('', *(sim.value for sim in SimSimulator)))
    DT = Param[float | None]('sim.dt', math.nan, 'Period in seconds of every simulator loop a sim.dt.<loop> key leaves unset (nan = the simulator defaults).', parse=_period)
    DT_PHYSICS = Param[float | None]('sim.dt.physics', math.nan, 'Physics step of the physics simulator in seconds (nan = sim.dt).', parse=_period)
    DT_RENDER = Param[float | None]('sim.dt.render', math.nan, 'Render frame period of the visible simulator in seconds (nan = sim.dt, 0 = every physics step, or the render default with another sim.physics).', parse=_period)
    DT_ROS = Param[float | None]('sim.dt.ros', math.nan, 'Period in seconds of /clock and the ROS exchange of the simulator (nan = sim.dt, else 0.02, 0 = every physics step).', parse=_period)
    LOOP_PHYSICS = Param[float | None]('sim.loop.physics', math.nan, 'Physics step in seconds the simulator runs at (nan = not resolved yet).', parse=_period)
    LOOP_ROS = Param[float | None]('sim.loop.ros', math.nan, 'ROS exchange period in seconds the simulator runs at (nan = not resolved yet).', parse=_period)
    ISAAC_PHYSICS = Param[str]('sim.isaac.physics', 'physx', 'Physics engine of Isaac Sim.', constraint=Choices('physx', 'newton'))
    HEARTBEAT_PERIOD = Param[float]('heartbeat_period_sec', 1.0, 'Seconds between sweeps of the env heartbeats.')
    HEARTBEAT_TIMEOUT = Param[float]('heartbeat_timeout_sec', 30.0, 'Seconds without a heartbeat before an env is evicted.')
    RESET_HOLD_TIMEOUT = Param[float]('reset_hold_timeout_sec', 30.0, 'Seconds without a heartbeat an env may take while it holds the reset before it is evicted.')
    BOOTSTRAP_TIMEOUT = Param[float]('bootstrap_timeout_sec', 0.0, 'Seconds a reserved env slot may wait for its first heartbeat before it is evicted (0 = never).')
    RENDER_SLOT = Param[int]('sim.render.slot', 0, 'Index of this runtime on a shared renderer: env ids start at 100 x slot, world slots at 1 km x slot along y.', constraint=Range(lo=0))
    SLOT_BUFFER = Param[float]('slot_buffer', 5.0, 'Margin in metres around the bounding box of an env when packing its world slot.')
    ENV_N = Param[int]('env_n', 0, 'Number of envs the runtime spawns at startup.')
    ENV_ARGS = Param[list[str]]('env_args', [], 'Launch arguments as key:=value strings every spawned env gets.', type_=rclpy.Parameter.Type.STRING_ARRAY)
    LOCKSTEP_CHANNELS = Param[list[str]]('lockstep.channels', [], 'Lockstep channel specs name|topic|type|period_s|hard registered at startup.', type_=rclpy.Parameter.Type.STRING_ARRAY)
    LOCKSTEP_AUTOSTART = Param[bool]('lockstep.autostart', False, 'true = start the lockstep scheduler at startup.')
    LOCKSTEP_TARGET_RTF = Param[float]('lockstep.target_rtf', 0.0, 'Real-time factor the autostarted lockstep aims for (0 = as fast as the gates allow).')
    LOCKSTEP_EXACT_TICKS = Param[bool]('lockstep.exact.ticks', True, 'true = no step runs past a due tick of a channel registered as exact.')
    LOCKSTEP_PAUSED = Param[bool]('lockstep.paused', True, 'true = the autostarted lockstep begins paused.')
