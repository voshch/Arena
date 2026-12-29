"""Service calls to Isaac Sim that outlast its compiling."""

import asyncio
import time
import typing

import rclpy.client
import std_msgs.msg
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.Async import ClientWrapper

PROGRESS_TOPIC = '/isaac/progress'
COMPILE_QUIET_S = 120.0
COMPILE_LIMIT_S = 1800.0
NOTICE_PERIOD_S = 15.0
STOP_GRACE_S = 2.0
POLL_S = 0.25


class IsaacProgress:
    """Hears that Isaac Sim still compiles while its main loop answers no service."""

    def __init__(self, node: ArenaMixinNode, *, quiet_s: float = COMPILE_QUIET_S, limit_s: float = COMPILE_LIMIT_S, notice_period_s: float = NOTICE_PERIOD_S) -> None:
        self._node = node
        self._quiet_s = quiet_s
        self._limit_s = limit_s
        self._notice_period_s = notice_period_s
        self._heard = -float('inf')
        self._compiling_since = -float('inf')
        self._noticed = -float('inf')
        self._stopped: float | None = None
        node.create_subscription(std_msgs.msg.Empty, PROGRESS_TOPIC, self._on_progress, 1)

    def _on_progress(self, _: std_msgs.msg.Empty) -> None:
        now = time.monotonic()
        if now - self._heard > self._quiet_s:
            self._compiling_since = now
        self._heard = now

    def client(self, srv_type: type, srv_name: str) -> "IsaacClient":
        """A client whose timeout counts from Isaac's last progress."""
        return IsaacClient(self, self._node, self._node.create_client(srv_type, srv_name))

    def deadline(self, started: float, timeout_s: float) -> float:
        """When a call sent at started gives up, on the monotonic clock. All calls of a stopping node share one short grace, the runtime removes what they leave."""
        patient = started + timeout_s
        if self._heard > started:
            patient = max(patient, min(self._heard + self._quiet_s, started + self._limit_s))
        if not self._node.stopping:
            return patient
        if self._stopped is None:
            self._stopped = time.monotonic()
        return min(patient, self._stopped + STOP_GRACE_S)

    def notice(self, started: float) -> None:
        """Tell the terminal what a long call waits for, at most once per notice period."""
        now = time.monotonic()
        if self._heard < started or now - started < self._notice_period_s or now - self._noticed < self._notice_period_s:
            return
        self._noticed = now
        self._node.get_logger().warning(f"Isaac Sim is compiling materials, {now - self._compiling_since:.0f} s so far. This takes minutes the first time and seconds afterwards.")


class IsaacClient(ClientWrapper):
    """Service client that waits as long as Isaac Sim compiles."""

    def __init__(self, progress: IsaacProgress, node: ArenaMixinNode, client: rclpy.client.Client) -> None:
        super().__init__(node, client)
        self._progress = progress

    async def _send(self, request: object, timeout_sec: float) -> typing.Any | None:  # noqa: ANN401
        ros_future = self._client.call_async(request)
        answer = asyncio.ensure_future(self._node.await_ros(ros_future))
        started = time.monotonic()
        try:
            while (left := self._progress.deadline(started, timeout_sec) - time.monotonic()) > 0:
                done, _ = await asyncio.wait({answer}, timeout=min(left, POLL_S))
                if done:
                    return answer.result()
                self._progress.notice(started)
            return None
        finally:
            if not answer.done():
                answer.cancel()
                self._client.remove_pending_request(ros_future)

    async def call_timeout(self, request: object, timeout_sec: float | None = None) -> typing.Any | None:  # noqa: ANN401
        if timeout_sec is None:
            timeout_sec = self._timeout
        await self.prime()
        res = await self._send(request, timeout_sec)
        if res is None:
            self._node.get_logger().warning(f"Service call to {self._client.srv_name} timed out, Isaac Sim does not answer")
        return res
