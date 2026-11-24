from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import Field

from arena_mcp.core import LATCHED, ROS, Domain, ToolError, fleet, robot_ns

domain = Domain(
    "script",
    """Scripted drivers that realize the ref blocks of task phases for caps launched with robot.<cap>:=scripted.
    script_status reads the latched status of every scripted driver of a robot (or of every robot of the env): cap, instance, episode, phase, state (idle, active, done, failed), whether the reference is the default of a phase without a block, progress, reference clock, the events fired so far and the error of a failed one.""",
    requires=("arena_script", "arena_simulation_setup"),
)

EnvId = Annotated[int | None, Field(description="env to read, omit when only one env runs")]
RobotName = Annotated[str | None, Field(description="robot name or namespace in the env, omit for every robot of the env")]


async def _status_topics(namespace: str) -> list[str]:
    """Status topics under the robot namespace that a driver publishes, subscriber-only names left out."""
    prefix = f"{namespace.rstrip('/')}/script/"
    node = await ROS.node()
    return [topic for topic in (await ROS.graph())["topics"] if topic.startswith(prefix) and topic.endswith("/status") and node.count_publishers(topic) > 0]


@domain.tool(read_only=True)
async def script_status(env_id: EnvId = None, robot: RobotName = None) -> list[dict[str, Any]]:
    """Status of every scripted driver of the robot, or of every robot of the env when robot is omitted: robot, topic, cap, instance, episode, phase, state, default, progress, clock, fired events and error."""
    from std_msgs.msg import String

    namespaces = [await robot_ns(env_id, robot)] if robot is not None else [entry["ns"] for entry in await fleet(env_id)]
    if not namespaces:
        raise ToolError("the env has no robots", hint="entities_spawn_robot adds one")
    out: list[dict[str, Any]] = []
    for namespace in namespaces:
        for topic in await _status_topics(namespace):
            message = await ROS.latest(String, topic, qos=LATCHED, timeout=1.0)
            out.append({"robot": namespace, "topic": topic, **json.loads(message.data)})
    if not out:
        raise ToolError("no scripted driver publishes a status here", hint="launch with robot.<cap>:=scripted for mobile, arm, gripper or lift")
    return out
