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


_RUNTIME = """
import os, signal, subprocess, sys
import rclpy, rclpy.qos
from arena_runtime_msgs.msg import EnvRecord, EnvRegistry
from arena_runtime_msgs.srv import DespawnEnv
log = sys.argv[1]
def note(line):
    with open(log, "a") as f:
        f.write(line + "\\n")
env = subprocess.Popen([sys.executable, "-c", "import rclpy\\nrclpy.init()\\nrclpy.spin(rclpy.create_node('env', namespace='arena/env_3'))"])
rclpy.init()
def interrupted(*_):
    note("runtime int, env " + ("gone" if env.poll() is not None else "up"))
    os._exit(0)
signal.signal(signal.SIGINT, interrupted)
node = rclpy.create_node("arena")
def despawn(request, response):
    note(f"despawn {request.env_id}")
    node.create_timer(0.5, env.terminate)
    response.success = True
    return response
node.create_service(DespawnEnv, "/arena/despawn_env", despawn)
latched = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
envs = node.create_publisher(EnvRegistry, "/arena/state/envs", latched)
envs.publish(EnvRegistry(envs=[EnvRecord(env_id=3, fqn="/arena/env_3/env"), EnvRecord(env_id=4, fqn="/arena/env_4/gone")]))
rclpy.spin(node)
"""

_RUNTIME_SUPERVISOR = """
import sys, time
import rclpy
from arena_bringup.supervisor import Supervisor
rclpy.init(args=[])
node = rclpy.create_node("stop_order_test_supervisor")
sup = Supervisor(node)
sup.spawn("runtime", [sys.executable, "-c", sys.argv[1], sys.argv[2]])
while not (node.count_publishers("/arena/state/envs") and ("env", "/arena/env_3") in node.get_node_names_and_namespaces()):
    time.sleep(0.05)
sup.cleanup()
sup.release()
"""


def test_the_envs_of_the_runtime_leave_before_it_is_interrupted(tmp_path: Path) -> None:
    log = tmp_path / "signals"
    subprocess.run([sys.executable, "-c", _RUNTIME_SUPERVISOR, _RUNTIME, str(log)], env=_env(), timeout=60, check=True)

    assert log.read_text().splitlines() == ["despawn 3", "runtime int, env gone"]


def test_a_killed_env_still_in_the_graph_is_not_waited_for(tmp_path: Path) -> None:
    log = tmp_path / "signals"
    supervisor = _RUNTIME_SUPERVISOR.replace(
        "sup.cleanup()",
        """import os, signal
os.kill(int(open(sys.argv[2] + ".env").read()), signal.SIGKILL)
time.sleep(0.5)
assert ("env", "/arena/env_3") in node.get_node_names_and_namespaces()
begin = time.monotonic()
sup.cleanup()
print(time.monotonic() - begin)""",
    )
    runtime = _RUNTIME.replace("rclpy.init()\ndef interrupted", "open(log + '.env', 'w').write(str(env.pid))\nrclpy.init()\ndef interrupted").replace("rclpy.spin(node)", "node.create_timer(0.1, lambda: None)\nrclpy.spin(node)")
    done = subprocess.run([sys.executable, "-c", supervisor, runtime, str(log)], env=_env(), timeout=60, check=True, stdout=subprocess.PIPE, text=True)

    assert log.read_text().splitlines() == ["runtime int, env gone"]
    assert float(done.stdout.split()[-1]) < 5.0


_SILENT_ENV = """env = subprocess.Popen([sys.executable, "-c", "import rclpy, time; rclpy.init(); node = rclpy.create_node('env', namespace='arena/env_3'); time.sleep(60)", "--ros-args", "-r", "__node:=env", "-r", "__ns:=/arena/env_3"])"""


def test_a_silent_env_is_waited_for_while_its_process_runs(tmp_path: Path) -> None:
    log = tmp_path / "signals"
    runtime = "\n".join(_SILENT_ENV if line.startswith("env = ") else line.replace("create_timer(0.5, env.terminate)", "create_timer(2.5, env.kill)") for line in _RUNTIME.splitlines())
    subprocess.run([sys.executable, "-c", _RUNTIME_SUPERVISOR, runtime, str(log)], env=_env(), timeout=60, check=True)

    assert log.read_text().splitlines() == ["despawn 3", "runtime int, env gone"]
