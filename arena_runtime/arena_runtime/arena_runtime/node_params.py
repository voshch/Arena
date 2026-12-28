from arena_bringup.defaults import DEFAULT_PHYSICS_DT_S
from arena_rclpy_mixins.params import Param, ParamGroup, Range

from arena_runtime.sim.loop_rates import DEFAULT_ROS


class NodeParams(ParamGroup):
    OPTIM = Param[str]('optim', '', 'Optimization profile name handed to the robot loaders (empty = none).')
    PREFIX = Param[str]('prefix', '', 'Entity name prefix of the env (empty = none).')
    RENDER_DT = Param[float]('sim.dt.render', 0.0, 'Render frame period in seconds of a simulator that shows another one\'s physics (0 = the fastest camera of the env, at most the render period of the simulator, shorter where scans would come late).', constraint=Range(lo=0.0))
    ROBOT_TRAIN = Param[bool]('robot.train', False, 'true = a training agent drives the robot.')
    HEADLESS = Param[bool]('headless', False, 'true = the robots of the env open no windows.')
    ROBOT = Param[str]('robot', '', 'Fleet robot specs the env spawns at startup.')
    SIM_DT_PHYSICS = Param[float]('sim.dt.physics', DEFAULT_PHYSICS_DT_S, 'Physics step of the simulator in seconds, as the runtime resolved it.')
    SIM_DT_ROS = Param[float]('sim.dt.ros', DEFAULT_ROS, 'ROS exchange period of the simulator in seconds, as the runtime resolved it.')


TASK_LAYER = Param[str]('task_layer', '', 'Task layer of the env (empty = $ARENA_TASK_LAYER, else the default layer).')
