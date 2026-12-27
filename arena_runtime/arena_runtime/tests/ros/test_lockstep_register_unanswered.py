"""register_channels against a lockstep register service that answers its first calls too late."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time

import pytest

try:
    import rclpy
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_rclpy_mixins.spin import create_executor
    from arena_runtime_msgs.msg import LockstepChannel
    from arena_runtime_msgs.srv import LockstepRegister
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor

    from arena_runtime.lockstep import LOCKSTEP_REGISTER_SERVICE, register_channels, unconfirmed_channels
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")

TIMEOUT_S = 1.0


def _register(late: int) -> tuple[bool, int, tuple[str, ...]]:
    """Whether register_channels confirms while the service sleeps past its timeout on the first `late` calls, the calls it made, and the channels it left unconfirmed."""
    calls: list[float] = []

    def serve(request: LockstepRegister.Request, response: LockstepRegister.Response) -> LockstepRegister.Response:
        calls.append(time.monotonic())
        if len(calls) <= late:
            time.sleep(2 * TIMEOUT_S)
        response.success = True
        return response

    server = rclpy.create_node("lockstep_register_stub")
    server.create_service(LockstepRegister, LOCKSTEP_REGISTER_SERVICE, serve, callback_group=ReentrantCallbackGroup())
    serving = MultiThreadedExecutor(num_threads=4)
    serving.add_node(server)
    thread = threading.Thread(target=serving.spin, daemon=True)
    thread.start()

    async def main() -> tuple[bool, tuple[str, ...]]:
        executor = create_executor()
        node = ArenaMixinNode("lockstep_register_client")
        executor.add_node(node)
        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        probe = node.create_client(LockstepRegister, LOCKSTEP_REGISTER_SERVICE)
        try:
            assert await asyncio.to_thread(probe.wait_for_service, 10.0)
            channel = LockstepChannel(name="engine", topic="/arena/env_0/agent_states", type="arena_people_msgs/msg/Agents", period_s=0.05, hard=True)
            confirmed = await register_channels(node, [channel], env="/arena/env_0", timeout=TIMEOUT_S)
            return confirmed, unconfirmed_channels(node)
        finally:
            node.destroy_client(probe)
            executor.shutdown()
            with contextlib.suppress(Exception):
                await spin
            executor.remove_node(node)
            node.destroy_node()

    try:
        confirmed, unconfirmed = asyncio.run(main())
        return confirmed, len(calls), unconfirmed
    finally:
        serving.shutdown()
        thread.join(10.0)
        server.destroy_node()


@pytest.mark.parametrize(("late", "confirmed", "calls", "unconfirmed"), [(0, True, 1, ()), (1, True, 2, ()), (2, True, 3, ()), (3, False, 3, ("engine",))])
def test_an_unanswered_registration_is_asked_again_up_to_three_times(late: int, confirmed: bool, calls: int, unconfirmed: tuple[str, ...]) -> None:
    assert _register(late) == (confirmed, calls, unconfirmed)
