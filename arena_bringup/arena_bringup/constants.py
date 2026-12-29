from enum import Enum

GAVE_UP_REASON = "gave_up"


class SimSimulator(Enum):
    DUMMY = "dummy"
    FLATSIM = "flatsim"
    FLATLAND = "flatland"
    GAZEBO = "gazebo"
    UNITY = "unity"
    ISAAC = "isaac"
    MUJOCO = "mujoco"
