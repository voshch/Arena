import rclpy
from arena_bringup.constants import SimSimulator
from arena_rclpy_mixins.params import Choices, Param, ParamGroup, Range


class RuntimeParams(ParamGroup):
    SIM = Param[SimSimulator]('sim', SimSimulator.DUMMY, 'Simulator that shows the envs and draws their visual sensors.')
    PHYSICS = Param[str]('sim.physics', '', 'Simulator that runs the physics (empty = sim).', constraint=Choices('', *(sim.value for sim in SimSimulator)))
    DT = Param[float]('sim.dt', 0.0, 'Period in seconds of every simulator loop a sim.dt.<loop> key leaves at 0 (0 = the simulator default).', constraint=Range(lo=0.0))
    DT_PHYSICS = Param[float]('sim.dt.physics', 0.0, 'Physics step of the physics simulator in seconds (0 = sim.dt).', constraint=Range(lo=0.0))
    DT_RENDER = Param[float]('sim.dt.render', 0.0, 'Render frame period of the visible simulator in seconds (0 = sim.dt).', constraint=Range(lo=0.0))
    DT_ROS = Param[float]('sim.dt.ros', 0.0, 'ROS exchange period of the simulator in seconds (0 = sim.dt).', constraint=Range(lo=0.0))
    ISAAC_PHYSICS = Param[str]('sim.isaac.physics', 'physx', 'Physics engine of Isaac Sim.', constraint=Choices('physx', 'newton'))
    HEARTBEAT_PERIOD = Param[float]('heartbeat_period_sec', 1.0, 'Seconds between sweeps of the env heartbeats.')
    HEARTBEAT_TIMEOUT = Param[float]('heartbeat_timeout_sec', 30.0, 'Seconds without a heartbeat before an env is evicted.')
    RESET_HOLD_TIMEOUT = Param[float]('reset_hold_timeout_sec', 30.0, 'Seconds without a heartbeat an env may take while it holds the reset before it is evicted.')
    BOOTSTRAP_TIMEOUT = Param[float]('bootstrap_timeout_sec', 0.0, 'Seconds a reserved env slot may wait for its first heartbeat before it is evicted (0 = never).')
    SLOT_BUFFER = Param[float]('slot_buffer', 5.0, 'Margin in metres around the bounding box of an env when packing its world slot.')
    ENV_N = Param[int]('env_n', 0, 'Number of envs the runtime spawns at startup.')
    ENV_ARGS = Param[list[str]]('env_args', [], 'Launch arguments as key:=value strings every spawned env gets.', type_=rclpy.Parameter.Type.STRING_ARRAY)
    LOCKSTEP_CHANNELS = Param[list[str]]('lockstep.channels', [], 'Lockstep channel specs name|topic|type|period_s|hard registered at startup.', type_=rclpy.Parameter.Type.STRING_ARRAY)
    LOCKSTEP_AUTOSTART = Param[bool]('lockstep.autostart', False, 'true = start the lockstep scheduler at startup.')
    LOCKSTEP_TARGET_RTF = Param[float]('lockstep.target_rtf', 0.0, 'Real-time factor the autostarted lockstep aims for (0 = as fast as the gates allow).')
    LOCKSTEP_PAUSED = Param[bool]('lockstep.paused', True, 'true = the autostarted lockstep begins paused.')
