"""How the runtime asks the physics server for whole ticks: a UNIX socket on one machine when the server answers on it, else a ROS service."""

from __future__ import annotations

import asyncio
import os
import socket
import typing
from collections.abc import Callable

from arena_rclpy_mixins.step_socket import REPLY, REQUEST, STEP_LINK_ENV, TAKEOVER_S, socket_path

from arena_runtime.sim._interface import SimUnavailable

if typing.TYPE_CHECKING:
    from arena_rclpy_mixins import ArenaMixinNode

_PROBE_S = TAKEOVER_S + 2.0
_PROBE_POLL_S = 0.05
_RECONNECT_S = 0.2
_WAIT_LOG_S = 10.0


def selected() -> str:
    """The link named in ARENA_STEP_LINK: auto (default), ros or socket."""
    name = os.environ.get(STEP_LINK_ENV, "auto") or "auto"
    if name not in ("auto", "ros", "socket"):
        raise ValueError(f"{STEP_LINK_ENV}={name!r} is none of auto, ros, socket")
    return name


class StepLink(typing.Protocol):
    """One request for n physics steps, answered with the server's sim time once they ran."""

    @property
    def feeds_clock(self) -> bool: ...

    async def ensure(self) -> None: ...

    async def step(self, n: int) -> float: ...


class SocketStepLink:
    """Step over a UNIX seqpacket socket served by the physics server. The reply carries the new time."""

    feeds_clock = True

    def __init__(self, path: str, warn: Callable[[str], object]) -> None:
        self._path = path
        self._warn = warn
        self._sock: socket.socket | None = None
        self._lock = asyncio.Lock()

    async def ensure(self) -> None:
        async with self._lock:
            await self._connect()

    async def _connect(self) -> socket.socket:
        loop = asyncio.get_running_loop()
        since = logged = loop.time()
        while self._sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            sock.setblocking(False)
            try:
                await loop.sock_connect(sock, self._path)
            except (FileNotFoundError, ConnectionRefusedError) as exc:
                sock.close()
                if loop.time() - logged >= _WAIT_LOG_S:
                    logged = loop.time()
                    self._warn(f"step link: no server on {self._path} for {logged - since:.0f} s ({exc!r})")
                await asyncio.sleep(_RECONNECT_S)
                continue
            except BaseException:
                sock.close()
                raise
            self._sock = sock
        return self._sock

    def _drop(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    async def answers(self, within: float = _PROBE_S) -> bool:
        """Whether a server answers a zero-step request on the socket within `within` seconds, connected if so."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + within
        while not os.path.exists(self._path):
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(_PROBE_POLL_S)
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            sock.setblocking(False)
            try:
                async with asyncio.timeout_at(deadline):
                    await loop.sock_connect(sock, self._path)
                    await loop.sock_sendall(sock, REQUEST.pack(0))
                    reply = await loop.sock_recv(sock, REPLY.size)
            except (FileNotFoundError, ConnectionRefusedError):
                sock.close()
                if loop.time() + _PROBE_POLL_S >= deadline:
                    return False
                await asyncio.sleep(_PROBE_POLL_S)
                continue
            except (OSError, TimeoutError):
                sock.close()
                return False
            except BaseException:
                sock.close()
                raise
            if len(reply) != REPLY.size or not REPLY.unpack(reply)[0]:
                sock.close()
                return False
            self._sock = sock
            return True

    async def _exchange(self, sock: socket.socket, n: int) -> bytes:
        loop = asyncio.get_running_loop()
        await loop.sock_sendall(sock, REQUEST.pack(n))
        reply = loop.create_task(loop.sock_recv(sock, REPLY.size))
        since = loop.time()
        try:
            while not (await asyncio.wait({reply}, timeout=_WAIT_LOG_S))[0]:
                self._warn(f"step link: Step({n}) on {self._path} unanswered for {loop.time() - since:.0f} s")
        finally:
            reply.cancel()
        return reply.result()

    async def step(self, n: int) -> float:
        async with self._lock:
            try:
                sock = await self._connect()
                reply = await self._exchange(sock, n)
            except OSError as exc:
                self._drop()
                raise SimUnavailable(f"step link {self._path}: {exc!r}") from exc
            except asyncio.CancelledError:
                self._drop()
                raise
            if len(reply) != REPLY.size:
                self._drop()
                raise SimUnavailable(f"step link {self._path} closed")
        ok, sim_time = REPLY.unpack(reply)
        if not ok:
            raise RuntimeError(f"Step({n}) failed")
        return sim_time


class AutoStepLink:
    """The socket link when the physics server answers on its socket once its ROS service is up, else the ROS link, chosen once."""

    def __init__(self, node: ArenaMixinNode, ros: StepLink, path: str) -> None:
        self._node = node
        self._ros = ros
        self._socket = SocketStepLink(path, node.get_logger().warning)
        self._path = path
        self._link: StepLink | None = None
        self._choosing = asyncio.Lock()

    @property
    def feeds_clock(self) -> bool:
        return self._link is not None and self._link.feeds_clock

    async def ensure(self) -> None:
        async with self._choosing:
            if self._link is not None:
                return
            await self._ros.ensure()
            if await self._socket.answers():
                self._link = self._socket
                self._node.get_logger().info(f"step link: socket {self._path}")
            else:
                self._link = self._ros
                self._node.get_logger().warning(f"step link: ros, no answer on {self._path} within {_PROBE_S:.0f} s")

    async def step(self, n: int) -> float:
        await self.ensure()
        assert self._link is not None
        return await self._link.step(n)


def create(node: ArenaMixinNode, ros: Callable[[], StepLink], path: str | None = None) -> StepLink:
    """The link ARENA_STEP_LINK selects, the ROS one built by `ros`, on the per-domain socket unless `path` names another."""
    name = selected()
    if name == "ros":
        return ros()
    if name == "socket":
        return SocketStepLink(path or socket_path(), node.get_logger().warning)
    return AutoStepLink(node, ros(), path or socket_path())
