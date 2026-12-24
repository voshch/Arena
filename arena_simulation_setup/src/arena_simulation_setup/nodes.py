"""Console entries of the simulation setup's ROS programs."""

from arena_rclpy_mixins.entry import run


def world_generator() -> object:
    return run("arena_simulation_setup.generative.world.world_generator_ros")
