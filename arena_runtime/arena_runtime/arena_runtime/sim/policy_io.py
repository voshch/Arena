"""Step at which each simulator exchanges joint states and commands with a policy."""


def exchange_dt(simulator: str, physics_dt: float, ros_dt: float) -> float:
    """Seconds between the joint exchanges of simulator, whose physics step is physics_dt and ROS exchange ros_dt seconds."""
    return physics_dt if simulator == 'gazebo' else ros_dt
