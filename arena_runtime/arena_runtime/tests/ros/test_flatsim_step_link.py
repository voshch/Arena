"""Step link to flatsim: the runtime's links against a real flatsim server, over its socket or its control_world service."""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
import typing
import uuid

import pytest

pytest.importorskip("flatsim_msgs")

DT = 1.0 / 30.0


def _link(serve_socket: bool, path: str, occupy: typing.Callable[[str], socket.socket] | None = None) -> tuple[str, list[float], float, float]:
    import rclpy.parameter
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.spin import create_executor

    from arena_runtime.sim import step_link
    from arena_runtime.sim.flatsim_simulator.flatsim_simulator import FlatsimHost, _ControlWorldLink

    from flatsim.server import FlatsimServer

    async def main() -> tuple[str, list[float], float, float]:
        server = FlatsimServer(parameter_overrides=[rclpy.parameter.Parameter("physics_dt", value=DT), rclpy.parameter.Parameter("paused", value=True)], step_socket=path if serve_socket else None)
        node = ArenaMixinNode(f"flatsim_link_{uuid.uuid4().hex[:8]}")
        host = FlatsimHost(node)
        executor = create_executor()
        executor.add_node(server)
        executor.add_node(node)
        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        held = occupy(path) if occupy is not None else None
        try:
            link = step_link.create(node, lambda: _ControlWorldLink(host), path)
            loop = asyncio.get_running_loop()
            start = loop.time()
            await asyncio.wait_for(link.ensure(), 30.0)
            chose = loop.time() - start
            kind = "socket" if link.feeds_clock else "ros"
            times = [await asyncio.wait_for(link.step(10), 10.0), await asyncio.wait_for(link.step(5), 10.0)]
            return kind, times, chose, server.now
        finally:
            if held is not None:
                held.close()
            executor.shutdown()
            await spin
            node.destroy_node()
            server.destroy_node()

    return asyncio.run(main())


def test_the_auto_link_takes_the_flatsim_socket_when_the_server_answers_on_it(tmp_path):
    kind, times, chose, now = _link(True, str(tmp_path / "step.sock"))
    assert kind == "socket"
    assert times == pytest.approx([10 * DT, 15 * DT], abs=1e-9)
    assert now == pytest.approx(15 * DT, abs=1e-9)
    assert chose < 1.5


def test_the_auto_link_steps_flatsim_over_control_world_when_no_socket_exists(tmp_path):
    kind, times, chose, now = _link(False, str(tmp_path / "step.sock"))
    assert kind == "ros"
    assert times == pytest.approx([10 * DT, 15 * DT], abs=1e-6)
    assert now == pytest.approx(15 * DT, abs=1e-9)
    assert 6.5 < chose < 10.0


def test_the_auto_link_steps_flatsim_over_control_world_when_the_socket_stays_silent(tmp_path):
    def silent(path: str) -> socket.socket:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        listener.bind(path)
        listener.listen(4)
        return listener

    kind, times, chose, now = _link(False, str(tmp_path / "step.sock"), silent)
    assert kind == "ros"
    assert times == pytest.approx([10 * DT, 15 * DT], abs=1e-6)
    assert now == pytest.approx(15 * DT, abs=1e-9)
    assert 6.5 < chose < 10.0


def test_the_flatsim_simulator_imports_without_the_mujoco_messages():
    probe = "import sys\nimport arena_runtime.sim.flatsim_simulator.flatsim_simulator\nprint('arena_mujoco_msgs' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False"
