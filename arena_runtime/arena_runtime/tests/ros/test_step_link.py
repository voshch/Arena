"""Socket step link: the runtime's client against StepSocket, both real, on one spinning node."""

from __future__ import annotations

import asyncio
import os
import socket
import struct
import threading
import time
import typing
import uuid

import pytest

pytest.importorskip("arena_mujoco_msgs")


class Server:
    """A step server that answers request n with `answer(n)` and can die with its connections, as a restarted process does."""

    def __init__(self, path: str, answer: typing.Callable[[int], float]) -> None:
        self.accepted = 0
        self._answer = answer
        self._conns: list[socket.socket] = []
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._listener.bind(path)
        self._listener.listen(4)
        self._path = path
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            self.accepted += 1
            self._conns.append(conn)
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn: socket.socket) -> None:
        while True:
            try:
                data = conn.recv(4)
                if len(data) != 4:
                    return
                conn.send(struct.pack("<?d", True, self._answer(struct.unpack("<I", data)[0])))
            except OSError:
                return

    def die(self) -> None:
        self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        for conn in self._conns:
            conn.shutdown(socket.SHUT_RDWR)
            conn.close()
        os.unlink(self._path)


def test_socket_link_returns_the_time_after_the_requested_steps(tmp_path):
    from arena_rclpy_mixins.step_socket import StepSocket

    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")
    ran: list[tuple[int, str]] = []

    def step(n: int) -> float:
        ran.append((n, threading.current_thread().name))
        return 0.002 * sum(k for k, _ in ran)

    server = StepSocket(path, step, print)

    async def drive() -> list[float]:
        link = SocketStepLink(path, print)
        return [await link.step(10), await link.step(5)]

    try:
        assert asyncio.run(asyncio.wait_for(drive(), 10.0)) == pytest.approx([0.02, 0.03])
    finally:
        server.close()
    assert [n for n, _ in ran] == [10, 5]
    assert all(name == "step_socket_conn" for _, name in ran)


def test_socket_link_raises_when_the_server_step_fails(tmp_path):
    from arena_rclpy_mixins.step_socket import StepSocket

    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")

    def step(n: int) -> float:
        raise ValueError(f"no model for {n}")

    server = StepSocket(path, step, print)
    try:
        with pytest.raises(RuntimeError, match=r"Step\(3\) failed"):
            asyncio.run(asyncio.wait_for(SocketStepLink(path, print).step(3), 10.0))
    finally:
        server.close()


def _auto_link(path: str, serve: typing.Callable[[str], typing.Any]) -> tuple[str, list[float], list[str], float]:
    import rclpy.executors
    from arena_mujoco_msgs.srv import Step
    from arena_rclpy_mixins import ArenaMixinNode

    from arena_runtime.sim import step_link
    from arena_runtime.sim.mujoco_simulator import RosStepLink

    ros_steps: list[str] = []

    def on_step(request: Step.Request, response: Step.Response) -> Step.Response:
        ros_steps.append(threading.current_thread().name)
        response.sim_time = 0.002 * request.n
        response.success = True
        return response

    async def main() -> tuple[str, list[float], float]:
        node = ArenaMixinNode(f"auto_link_{uuid.uuid4().hex[:8]}")
        service = f"/auto_link_{uuid.uuid4().hex[:8]}/Step"
        node.create_service(Step, service, on_step)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        server = serve(path)
        try:
            link = step_link.create(node, lambda: RosStepLink(node, service), path)
            loop = asyncio.get_running_loop()
            start = loop.time()
            await asyncio.wait_for(link.ensure(), 20.0)
            chose = loop.time() - start
            kind = "socket" if link.feeds_clock else "ros"
            return kind, [await asyncio.wait_for(link.step(10), 10.0), await asyncio.wait_for(link.step(5), 10.0)], chose
        finally:
            server.close()
            executor.shutdown()
            thread.join(timeout=2.0)
            node.destroy_node()

    kind, times, chose = asyncio.run(main())
    return kind, times, ros_steps, chose


def test_the_auto_link_takes_the_socket_when_the_server_answers_on_it(tmp_path):
    from arena_rclpy_mixins.step_socket import StepSocket

    ran: list[int] = []

    def step(n: int) -> float:
        ran.append(n)
        return 0.002 * sum(ran)

    kind, times, ros_steps, _ = _auto_link(str(tmp_path / "step.sock"), lambda path: StepSocket(path, step, print))
    assert kind == "socket"
    assert times == pytest.approx([0.02, 0.03])
    assert ran == [0, 10, 5]
    assert ros_steps == []


def test_the_auto_link_steps_over_ros_when_no_socket_exists(tmp_path):
    kind, times, ros_steps, chose = _auto_link(str(tmp_path / "step.sock"), lambda path: socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET))
    assert kind == "ros"
    assert times == pytest.approx([0.02, 0.01])
    assert len(ros_steps) == 2
    assert 6.5 < chose < 10.0


def test_the_auto_link_steps_over_ros_when_the_socket_stays_silent(tmp_path):
    def silent(path: str) -> socket.socket:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        listener.bind(path)
        listener.listen(4)
        return listener

    kind, times, ros_steps, chose = _auto_link(str(tmp_path / "step.sock"), silent)
    assert kind == "ros"
    assert times == pytest.approx([0.02, 0.01])
    assert len(ros_steps) == 2
    assert 6.5 < chose < 10.0


def test_a_socket_file_without_a_server_does_not_answer(tmp_path):
    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    stale.bind(path)
    stale.close()
    assert not asyncio.run(SocketStepLink(path, print).answers(0.5))


def test_the_socket_link_reconnects_after_the_server_restarts(tmp_path):
    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")

    async def drive() -> tuple[float, float]:
        link = SocketStepLink(path, print)
        old = Server(path, lambda n: 1.0)
        before = await link.step(1)
        old.die()
        with pytest.raises(RuntimeError):
            await link.step(1)
        new = Server(path, lambda n: 2.0)
        try:
            return before, await link.step(1)
        finally:
            new.die()

    assert asyncio.run(asyncio.wait_for(drive(), 10.0)) == (1.0, 2.0)


def test_a_step_canceled_mid_exchange_leaves_no_reply_for_the_next(tmp_path):
    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")

    def answer(n: int) -> float:
        if n == 1:
            time.sleep(0.5)
        return float(n)

    server = Server(path, answer)

    async def drive() -> float:
        link = SocketStepLink(path, print)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(link.step(1), 0.1)
        await asyncio.sleep(0.6)
        return await link.step(2)

    try:
        assert asyncio.run(asyncio.wait_for(drive(), 10.0)) == 2.0
    finally:
        server.die()


def test_a_step_queued_behind_a_dropped_one_reaches_the_restarted_server(tmp_path):
    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")
    servers: list[Server] = []
    restarted = threading.Event()

    def restart(n: int) -> float:
        servers[-1].die()
        servers.append(Server(path, float))
        restarted.set()
        return 1.0

    servers.append(Server(path, restart))

    async def drive() -> list[object]:
        link = SocketStepLink(path, print)
        return list(await asyncio.gather(link.step(1), link.step(2), return_exceptions=True))

    try:
        dropped, queued = asyncio.run(asyncio.wait_for(drive(), 10.0))
        assert restarted.wait(10.0)
    finally:
        servers[-1].die()
    assert isinstance(dropped, RuntimeError)
    assert queued == 2.0
    assert servers[-1].accepted == 1


def test_a_probe_answered_by_a_server_that_binds_after_a_refused_connect_takes_the_socket(tmp_path):
    from arena_rclpy_mixins.step_socket import StepSocket

    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    stale.bind(path)
    stale.close()
    servers: list[StepSocket] = []
    threading.Timer(0.5, lambda: servers.append(StepSocket(path, lambda n: 1.0, print))).start()
    try:
        assert asyncio.run(SocketStepLink(path, print).answers(3.0))
    finally:
        for server in servers:
            server.close()


def test_a_socket_of_another_kind_fails_the_step_as_sim_unavailable(tmp_path):
    from arena_runtime.sim import SimUnavailable
    from arena_runtime.sim.step_link import SocketStepLink

    path = str(tmp_path / "step.sock")
    stream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stream.bind(path)
    stream.listen(1)
    before = len(os.listdir("/proc/self/fd"))
    try:
        with pytest.raises(SimUnavailable):
            asyncio.run(asyncio.wait_for(SocketStepLink(path, print).step(1), 10.0))
    finally:
        stream.close()
    assert len(os.listdir("/proc/self/fd")) <= before
