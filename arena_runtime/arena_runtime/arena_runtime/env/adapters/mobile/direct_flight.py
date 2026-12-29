from arena_robots.bringup.mobile.direct_flight import DirectFlightBringup
from arena_robots.clients.goto_pose import GotoPoseClient
from arena_robots.task_kinds import TaskKind

from arena_runtime.env.adapters import AdapterMeta
from arena_runtime.env.adapters.mobile.external import ExternalAdapter


@AdapterMeta.attach(accepts={TaskKind.GOTO_POSE}, bringup=DirectFlightBringup, client=GotoPoseClient, cap="mobile")
class DirectFlightAdapter(ExternalAdapter):
    kind = "direct_flight"
