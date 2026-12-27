"""Channel specs of the `cli` lockstep registration, shared by `arena lockstep gate` and the MCP runtime domain."""

from __future__ import annotations

from arena_cli.common import CLIError

PRESETS = {
    "engine": {"name": "engine", "topic": "/arena/{env}/arena_env_node/agent_states", "type": "arena_humansim_msgs/msg/AgentFrame", "period_s": 0.05, "hard": True},
    "peds": {"name": "peds", "topic": "/arena/{env}/arena_peds", "type": "arena_people_msgs/msg/PedestrianFrame", "period_s": 0.15, "hard": True},
}


def parse_channel(spec: str) -> dict:
    """A preset name or `name|topic|type|period_s|role` as LockstepChannel fields."""
    if spec in PRESETS:
        return PRESETS[spec]
    fields = spec.split("|")
    if len(fields) != 5:
        raise CLIError(f"bad channel spec '{spec}', want name|topic|type|period_s|role")
    name, topic, type_, period_s, role = fields
    try:
        period = float(period_s)
    except ValueError:
        raise CLIError(f"bad channel spec '{spec}', period_s must be a number") from None
    if period <= 0:
        raise CLIError(f"bad channel spec '{spec}', period_s must be > 0")
    if role not in ("hard", "soft"):
        raise CLIError(f"bad channel spec '{spec}', role must be hard or soft")
    return {"name": name, "topic": topic, "type": type_, "period_s": period, "hard": role == "hard"}


def summary(channels: list[dict]) -> str:
    return "cli gates: " + ", ".join(c["name"] for c in channels) if channels else "cli gates cleared"
