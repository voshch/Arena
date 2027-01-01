"""Hung node detection for one env: a tally of missed pings and the round that feeds it."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

import attrs
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from rcl_interfaces.srv import GetParameters

if TYPE_CHECKING:
    from arena_rclpy_mixins.Async import AsyncNode, ClientWrapper

_PARAM_SERVICE = "/get_parameters"
_STATE_SERVICE = "/get_state"
_ACTION_STATUS = "/_action/status"
_GOAL_SERVICE = "/_action/send_goal"
_RETRY_S = 0.1
_HELPER = re.compile(r"(_rclcpp_node|/moveit(_\d+)?)$")


@attrs.define
class MissTally:
    """Pings each node has missed in a row, tracked once it has answered at least once."""

    limit: int
    _misses: dict[str, int] = attrs.field(factory=dict, init=False)

    def tracks(self, name: str) -> bool:
        """Whether the node has answered and was not forgotten since."""
        return name in self._misses

    def forget_absent(self, present: set[str]) -> None:
        self._misses = {name: count for name, count in self._misses.items() if name in present}

    def forget(self, name: str) -> None:
        """Stop tracking a node until it answers again."""
        self._misses.pop(name, None)

    def forget_under(self, namespace: str) -> None:
        """Stop tracking the nodes under namespace until they answer again."""
        prefix = f"{namespace.rstrip('/')}/"
        self._misses = {name: count for name, count in self._misses.items() if not name.startswith(prefix)}

    def record(self, answered: set[str]) -> str | None:
        """Count one round and return a node that reached the limit, a round most nodes missed counts for nobody."""
        known = self._misses.keys() | answered
        if 2 * len(answered) < len(known):
            return None
        hung = None
        for name in known:
            self._misses[name] = 0 if name in answered else self._misses[name] + 1
            if self._misses[name] >= self.limit:
                hung = name
                self._misses[name] = 0
        return hung


class NodePinger:
    """Pings every node under ``root``: lifecycle nodes must report active, any other node must answer on its parameter service."""

    def __init__(self, node: AsyncNode, root: str, limit: int) -> None:
        self._node = node
        self._root = root
        self._tally = MissTally(limit)
        self._clients: dict[str, ClientWrapper] = {}
        self._removed: set[str] = set()

    def _targets(self) -> dict[str, str]:
        """Each node under the root and outside removed robots' namespaces, and the service to ping it on, leaving out names that only clients ask for."""
        services = {name for name, _ in self._node.get_service_names_and_types() if name.startswith(f"{self._root}/") and not any(name.startswith(prefix) for prefix in self._removed)}
        nodes = {name.removesuffix(_PARAM_SERVICE) for name in services if name.endswith(_PARAM_SERVICE)} - {self._node.get_fully_qualified_name()}
        nodes = {name for name in nodes if not _HELPER.search(name) and (self._tally.tracks(name) or self._node.count_services(name + _PARAM_SERVICE))}
        return {name: name + _STATE_SERVICE if name + _STATE_SERVICE in services else name + _PARAM_SERVICE for name in nodes}

    async def _alive(self, service: str, timeout: float) -> bool:
        if service.endswith(_STATE_SERVICE):
            reply = await self._clients[service].call_timeout(GetState.Request(), timeout)
            return reply is not None and reply.current_state.id == State.PRIMARY_STATE_ACTIVE
        return await self._clients[service].call_timeout(GetParameters.Request(), timeout) is not None

    def present(self) -> set[str]:
        """Names of the nodes under the root the graph lists, a node that died stays listed for some seconds."""
        return set(self._targets())

    def action_servers(self) -> dict[str, set[bytes]]:
        """The endpoint ids of the servers the graph lists per action under the root, keyed by the action's status topic."""
        topics = [name for name, _ in self._node.get_topic_names_and_types() if name.startswith(f"{self._root}/") and name.endswith(_ACTION_STATUS)]
        return {topic: self._server_ids(topic) for topic in topics}

    def _server_ids(self, topic: str) -> set[bytes]:
        return {bytes(info.endpoint_gid) for info in self._node.get_publishers_info_by_topic(topic)}

    async def replaced(self, names: set[str], servers: dict[str, set[bytes]], timeout: float) -> None:
        """Wait until each named node answers or has left the graph, each ping bounded by timeout, and each action has a server besides the given ones or none."""
        targets = self._targets()

        async def one(name: str) -> None:
            service = targets.get(name)
            if service is None:
                return
            if service not in self._clients:
                self._clients[service] = self._node.create_client_wrapper(GetState if service.endswith(_STATE_SERVICE) else GetParameters, service, timeout=timeout)
            while self._node.count_services(service):
                if await self._alive(service, timeout):
                    return
                await asyncio.sleep(_RETRY_S)

        async def served(topic: str, old: set[bytes]) -> None:
            goals = topic.removesuffix(_ACTION_STATUS) + _GOAL_SERVICE
            while (ids := self._server_ids(topic)) and (ids <= old or self._node.count_services(goals) < len(ids)):
                await asyncio.sleep(_RETRY_S)

        await asyncio.gather(*(one(name) for name in names), *(served(topic, old) for topic, old in servers.items()))

    def close(self) -> None:
        for client in self._clients.values():
            self._node.destroy_client(client.client)
        self._clients.clear()

    def forget_under(self, namespace: str) -> None:
        """Stop pinging the nodes under the namespace of a removed robot until `track_under` names it again."""
        self._tally.forget_under(namespace)
        self._removed.add(f"{namespace.rstrip('/')}/")

    def track_under(self, namespace: str) -> None:
        """Ping the nodes under the namespace of a robot set up again."""
        self._removed.discard(f"{namespace.rstrip('/')}/")

    async def round(self, timeout: float, *, new_episode: bool) -> str | None:
        """Ping once and return a node that stopped answering or left its active state, or None."""
        targets = self._targets()
        if new_episode:
            self._tally.forget_absent(set(targets))
        for service in self._clients.keys() - targets.values():
            self._node.destroy_client(self._clients.pop(service).client)
            name = service.removesuffix(_STATE_SERVICE).removesuffix(_PARAM_SERVICE)
            if name in targets:
                self._tally.forget(name)
        for service in targets.values() - self._clients.keys():
            self._clients[service] = self._node.create_client_wrapper(GetState if service.endswith(_STATE_SERVICE) else GetParameters, service, timeout=timeout)
        names = sorted(targets)
        alive = await asyncio.gather(*(self._alive(targets[name], timeout) for name in names))
        return self._tally.record({name for name, up in zip(names, alive, strict=True) if up})
