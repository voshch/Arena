import typing

from arena_rclpy_mixins.params import Param, ParamGroup, Range

from task_generator.modes import Modes
from task_generator.tasks.registry import _REGISTRY_NAMESPACE, MODULE_MODES

if typing.TYPE_CHECKING:
    from task_generator.tasks.modules import TM_Module

_NS = _REGISTRY_NAMESPACE("callers")


class CallersParams(ParamGroup):
    CALLOUT_ASSET = Param[str]("callout_asset", "greeting", "Sound asset of a robot's call-out.")
    CALLOUT_DB = Param[float]("callout_db", 70.0, "Level in dB of a call-out at 1 m.")
    CALLOUT_S = Param[float]("callout_s", 2.0, "Seconds a call-out sounds once it is switched on.", constraint=Range(0.1, 60.0))
    CALLOUT_EVERY_S = Param[float]("callout_every_s", 0.0, "Seconds between two call-outs of a robot, the robots taking turns, 0 = only when something switches one on.", constraint=Range(0.0, 3600.0))


@MODULE_MODES.register(Modes.TM_Module.CALLERS, namespace=_NS, schema=CallersParams)
def _load_callers() -> type["TM_Module"]:
    from .impl import Mod_Callers

    return Mod_Callers
