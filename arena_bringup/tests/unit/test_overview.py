"""The overview of `arena launch`, run in a real terminal with parts that write like a launch does."""

from __future__ import annotations

import fcntl
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest
from arena_bringup import defaults, overview

PACKAGE = Path(overview.__file__).parents[1]
LAUNCH = """
import os, signal, subprocess, sys, time
from arena_bringup import overview
from arena_bringup.reaper import Reaper

view = overview.create(True, theme="dark", sim="mujoco", physics="mujoco", world="map_empty", env_n=1)
if view is None:
    sys.exit("no overview")
view.start()
reaper = Reaper()
reaper.restore_terminal(view.terminal_modes())
signal.signal(signal.SIGINT, lambda *_: view.stopping())
sys.stderr.write("arena launch: env_0 exited with rc=3, shutting down\\n") if "FAILS" in sys.argv[1] else None
view.stopping(asked=False) if "FAILS" in sys.argv[1] else None
output = view.output("runtime")
part = subprocess.Popen(["bash", "-c", sys.argv[1]], stdout=output, stderr=output, start_new_session=True)
os.close(output)
view.spawned("runtime", part)
code = part.wait()
reaper.release()
view.close(code)
sys.exit(code)
"""
WARNING = "echo '[mujoco-1] [WARN] [1798582145.8] [mujoco]: tick took {}.5ms'"


class Terminal:
    """A terminal with the launch in its foreground."""

    def __init__(self, script: str, data: Path, columns: int = 100) -> None:
        self.master, self.slave = pty.openpty()
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, columns, 0, 0))
        self.before = termios.tcgetattr(self.slave)
        env = {**os.environ, "TERM": "xterm-256color", "ARENA_DATA_DIR": str(data), "PYTHONPATH": f"{PACKAGE}:{os.environ.get('PYTHONPATH', '')}", "PYTHONUTF8": "1"}
        for name in ("CI", "NO_COLOR", "HOST_ARENA_DATA_DIR"):
            env.pop(name, None)
        self.process = subprocess.Popen([sys.executable, "-c", LAUNCH, script], stdin=self.slave, stdout=self.slave, stderr=self.slave, env=env, start_new_session=True, preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
        self.written = b""

    def read(self, seconds: float = 0.2) -> str:
        while select.select([self.master], [], [], seconds)[0]:
            self.written += os.read(self.master, 65536)
        return overview.ANSI.sub("", self.written.decode(errors="replace")).replace("\r", "")

    def until(self, text: str, seconds: float = 20.0) -> str:
        deadline = time.monotonic() + seconds
        while text not in (said := self.read(0.05)):
            assert time.monotonic() < deadline, f"{text!r} never came:\n{said}"
        return said

    def end(self) -> tuple[int, str]:
        code = self.process.wait(timeout=20)
        return code, self.read()

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        os.close(self.master)
        os.close(self.slave)


@pytest.fixture
def launch(tmp_path: Path):
    opened: list[Terminal] = []

    def start(script: str, columns: int = 100) -> Terminal:
        opened.append(Terminal(script, tmp_path, columns))
        return opened[-1]

    yield start
    for terminal in opened:
        terminal.close()


def log_of(data: Path) -> str:
    (log,) = (data / overview.LOG_FOLDER).iterdir()
    return log.read_text()


def test_an_error_comes_in_full_and_a_repeated_warning_once_with_its_count(launch, tmp_path: Path) -> None:
    repeats = "; ".join(WARNING.format(n) for n in range(70, 75))
    error = "echo '[ERROR] [arena_runtime_node-3]: no such world'; echo '  File x.py, line 3'; echo 'ValueError: map_emty'"
    terminal = launch(f"{repeats}; {error}; echo plain; sleep 2; exit 3")
    said = terminal.until("5 times")
    code, said = terminal.end()
    assert code == 3
    assert said.count("tick took 70.5ms") >= 1
    assert "tick took 71.5ms" not in said
    assert re.search(r"no such world *\n +File x.py, line 3 *\n +ValueError: map_emty", said)
    assert "exit code 3" in said
    assert "tick took 74.5ms" in log_of(tmp_path)
    assert "plain\n" in log_of(tmp_path)
    assert termios.tcgetattr(terminal.slave) == terminal.before


def test_a_dead_simulator_is_named_with_its_last_lines(launch, tmp_path: Path) -> None:
    died = "echo '[mujoco-1] out of memory'; echo \"[ERROR] [mujoco-1]: process has died [pid 5, exit code -6, cmd 'run_mujoco'].\"; sleep 0.5; echo '[ERROR] [launch]: Caught exception in launch (see debug for traceback): mujoco-1 lost its card'; exit 1"
    code, said = launch(died).end()
    assert code == 1
    assert "mujoco died: exit code -6" in said
    assert "out of memory" in said
    assert "mujoco-1 lost its card" in said
    assert "messages while stopping" not in said
    assert str(tmp_path) in said.replace("\n", "")


def test_a_launch_that_ends_by_itself_says_why_before_it_stops(launch) -> None:
    code, said = launch(": FAILS; exit 3").end()
    assert code == 3
    assert said.index("env_0 exited with rc=3") < said.index("Stopping")
    assert "Ended by an error" in said
    assert "Stopped in" not in said


def test_a_part_without_a_last_newline_is_whole_in_the_log(launch, tmp_path: Path) -> None:
    launch("printf 'usage: wrong argument'; exit 2").end()
    assert "usage: wrong argument\n" in log_of(tmp_path)


def test_messages_while_stopping_are_counted_and_a_crash_still_shows(launch, tmp_path: Path) -> None:
    script = "trap 'S=1' INT; echo ready; while [ -z \"$S\" ]; do sleep 0.1; done; echo '[WARN] [a-1]: slow end'; echo \"[ERROR] [b-2]: process has died [pid 6, exit code -11, cmd 'b'].\""
    terminal = launch(script)
    terminal.until("Starting")
    os.killpg(terminal.process.pid, signal.SIGINT)
    terminal.until("Stopping")
    part = int(re.findall(r"\d+", subprocess.run(["pgrep", "-P", str(terminal.process.pid), "bash"], capture_output=True, text=True, check=True).stdout)[0])
    os.kill(part, signal.SIGINT)
    code, said = terminal.end()
    assert code == 0
    assert "slow end" not in said
    assert "1 messages while stopping" in said
    assert "b died: exit code -11" in said
    assert "slow end" in log_of(tmp_path)


def test_the_l_key_brings_the_full_output_and_a_paste_stays_in_the_terminal(launch) -> None:
    terminal = launch("echo first; for i in $(seq 100); do echo beat; sleep 0.1; done")
    assert "first" not in terminal.until("L full log")
    os.write(terminal.master, b"l")
    terminal.until("first\n")
    os.write(terminal.master, b"echo next\n")
    time.sleep(0.5)
    assert termios.tcgetattr(terminal.slave)[3] == terminal.before[3]
    assert os.read(terminal.slave, 100) == b"echo next\n"


def test_a_killed_launch_leaves_the_terminal_as_it_was(launch) -> None:
    terminal = launch("sleep 5")
    terminal.until("L full log")
    assert termios.tcgetattr(terminal.slave) != terminal.before
    terminal.process.kill()
    deadline = time.monotonic() + 10
    while termios.tcgetattr(terminal.slave) != terminal.before:
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_without_a_terminal_there_is_no_overview(tmp_path: Path) -> None:
    env = {**os.environ, "ARENA_DATA_DIR": str(tmp_path), "PYTHONPATH": f"{PACKAGE}:{os.environ.get('PYTHONPATH', '')}"}
    env.pop("CI", None)
    result = subprocess.run([sys.executable, "-c", LAUNCH, "true"], env=env, capture_output=True, text=True, check=False)
    assert "no overview" in result.stderr
    assert not (tmp_path / overview.LOG_FOLDER).exists()


def test_old_logs_go_and_the_log_of_a_running_launch_stays(tmp_path: Path) -> None:
    for i in range(overview.KEEP_LOGS + 3):
        (tmp_path / f"20250101-0000{i:02d}-domain1-1.log").write_text("")
    with open(tmp_path / "20250101-000000-domain1-1.log") as held:
        fcntl.flock(held, fcntl.LOCK_SH)
        log, fd = overview.open_log(tmp_path)
        os.close(fd)
        names = sorted(path.name for path in tmp_path.iterdir())
    assert len(names) == overview.KEEP_LOGS + 1
    assert names[0].startswith("20250101-000000")
    assert log.name in names


def test_the_log_is_named_by_its_path_on_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_DATA_DIR", "/opt/arena_ws/data")
    monkeypatch.setenv("HOST_ARENA_DATA_DIR", "/home/me/data")
    assert overview.host_path(overview.log_folder() / "a.log") == "/home/me/data/launch_logs/a.log"


def test_the_key_beats_the_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("")
    monkeypatch.setenv("ARENA_ENV_FILE", str(env_file))
    assert defaults.resolve_overview()
    env_file.write_text("ARENA_OVERVIEW=off\n")
    assert not defaults.resolve_overview()
    assert defaults.resolve_overview("true")
    with pytest.raises(ValueError, match="overview:=maybe"):
        defaults.resolve_overview("maybe")
