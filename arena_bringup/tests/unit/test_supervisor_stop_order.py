from __future__ import annotations

import os
import pty
import subprocess
import sys
from pathlib import Path

_CHILD = """
import os, signal, sys, time
log, role, linger = sys.argv[1], sys.argv[2], float(sys.argv[3])
def interrupted(*_):
    with open(log, "a") as f:
        f.write(f"{role} int\\n")
    time.sleep(linger)
    with open(log, "a") as f:
        f.write(f"{role} exit\\n")
    os._exit(0)
signal.signal(signal.SIGINT, interrupted)
open(f"{log}.{role}", "w").close()
time.sleep(120)
"""

_SUPERVISOR = """
import os, sys, time
import rclpy
from arena_bringup.supervisor import Supervisor
child, log = sys.argv[1], sys.argv[2]
rclpy.init(args=[])
sup = Supervisor(rclpy.create_node("stop_order_test_supervisor"))
sup.spawn("runtime", [sys.executable, "-c", child, log, "runtime", "0"])
sup.spawn("env_0", [sys.executable, "-c", child, log, "env_0", "1.0"])
while not all(os.path.exists(f"{log}.{role}") for role in ("runtime", "env_0")):
    time.sleep(0.05)
sup.cleanup()
sup.release()
"""


def test_cleanup_interrupts_the_runtime_once_after_the_envs_exited(tmp_path: Path) -> None:
    log = tmp_path / "signals"
    subprocess.run([sys.executable, "-c", _SUPERVISOR, _CHILD, str(log)], env=_env(), timeout=90, check=True)

    assert log.read_text().splitlines() == ["env_0 int", "env_0 exit", "runtime int", "runtime exit"]


_LAUNCH = """
import sys
from launch import LaunchDescription
from launch.actions import ExecuteProcess
def generate_launch_description():
    return LaunchDescription([ExecuteProcess(cmd=[sys.executable, "-c", {child!r}, {log!r}, "node", "0"])])
"""

_TERMINAL_SUPERVISOR = """
import os, sys, time
import rclpy
from arena_bringup import supervisor
launch_file, log = sys.argv[1], sys.argv[2]
rclpy.init(args=[])
sup = supervisor.Supervisor(rclpy.create_node("stop_order_test_supervisor"))
assert sys.stdin.isatty()
sup.spawn("runtime", [*supervisor.LAUNCH, launch_file])
while not os.path.exists(f"{log}.node"):
    time.sleep(0.05)
begin = time.monotonic()
sup.cleanup()
with open(log, "a") as f:
    f.write(f"took {time.monotonic() - begin:.1f}\\n")
sup.release()
"""

_ORPHANING = """
import os, signal, subprocess, sys, time
child, log = sys.argv[1], sys.argv[2]
subprocess.Popen([sys.executable, "-c", child, log, "orphan", "0"])
signal.signal(signal.SIGINT, lambda *_: os._exit(0))
while not os.path.exists(f"{log}.orphan"):
    time.sleep(0.05)
open(f"{log}.leader", "w").close()
time.sleep(120)
"""

_ORPHAN_SUPERVISOR = """
import os, sys, time
import rclpy
from arena_bringup.supervisor import Supervisor
leader, child, log = sys.argv[1], sys.argv[2], sys.argv[3]
rclpy.init(args=[])
sup = Supervisor(rclpy.create_node("stop_order_test_supervisor"))
sup.spawn("runtime", [sys.executable, "-c", leader, child, log])
while not os.path.exists(f"{log}.leader"):
    time.sleep(0.05)
sup.cleanup()
sup.release()
"""


def _env() -> dict[str, str]:
    return {**os.environ, "ROS_DOMAIN_ID": str(int(os.environ.get("ROS_DOMAIN_ID", "60")) % 100 + 130)}


def test_a_launch_on_a_terminal_passes_the_interrupt_on(tmp_path: Path) -> None:
    log = tmp_path / "signals"
    launch_file = tmp_path / "node.launch.py"
    launch_file.write_text(_LAUNCH.format(child=_CHILD, log=str(log)))
    master, slave = pty.openpty()
    try:
        subprocess.run([sys.executable, "-c", _TERMINAL_SUPERVISOR, str(launch_file), str(log)], env=_env(), stdin=slave, timeout=90, check=True)
    finally:
        os.close(master)
        os.close(slave)

    *signals, took = log.read_text().splitlines()
    assert signals == ["node int", "node exit"]
    assert float(took.split()[1]) < 4.0


def test_what_an_exited_launch_left_running_is_interrupted(tmp_path: Path) -> None:
    log = tmp_path / "signals"
    subprocess.run([sys.executable, "-c", _ORPHAN_SUPERVISOR, _ORPHANING, _CHILD, str(log)], env=_env(), timeout=25, check=True)

    assert log.read_text().splitlines() == ["orphan int", "orphan exit"]
