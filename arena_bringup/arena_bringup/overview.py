"""The tidy terminal output of `arena launch`: steps with check marks, a live overview, and every line of its parts in one log file."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import fcntl
import json
import os
import pathlib
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import textwrap
import threading
import time
import traceback
import types
import typing
from collections.abc import Iterable

if typing.TYPE_CHECKING:
    import rclpy.node

    from arena_bringup.launch_state import LaunchState

LOG_FOLDER = "launch_logs"
KEEP_LOGS = 20
TICK_S = 1.0
JOIN_S = 0.15
DRAIN_S = 1.0
REASON_S = 1.0
TAIL_LINES = 8
FULL_TAIL_LINES = 40
MAX_MESSAGE_LINES = 80
MAX_KINDS = 1000
REPEATS_SHOWN = 3
RULE_COLUMNS = 96
NOTE_COLUMNS = 60
MIN_COLUMNS = 40
MIN_ROWS = 8

TITLES = {"mujoco": "MuJoCo", "gazebo": "Gazebo", "isaac": "Isaac Sim", "flatsim": "Flatsim", "dummy": "Dummy"}
VIEWERS = {"rviz": ("RViz", "rviz2"), "rerun": ("Rerun", "rerun"), "cam": ("Camera", "arena_cam"), "human": ("Steering", "rqt_gui")}
INKS = {
    "dark": {"ok": "38;5;71", "bad": "38;5;203", "warn": "38;5;214", "quiet": "38;5;245", "head": "1;38;5;138", "key": "1", "": ""},
    "light": {"ok": "38;5;28", "bad": "38;5;160", "warn": "38;5;130", "quiet": "38;5;242", "head": "1;38;5;95", "key": "1", "": ""},
}
MARKS = {"ok": "\u2714", "bad": "\u2718", "warn": "\u26a0", "bar": "\u2502", "rule": "\u2500"}
PLAIN_MARKS = {"ok": "+", "bad": "x", "warn": "!", "bar": "|", "rule": "-"}
SPINNER = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"
PLAIN_SPINNER = "|/-\\"

ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
PREFIX = re.compile(r"((?:\[[^\[\]\s]+-\d+\] )*)(.*)", re.DOTALL)
HEADER = re.compile(r"\[(DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\] (?:\[\d+\.\d+\] )?\[([^\]]*)\]:? ?(.*)", re.DOTALL)
PYTHON_HEADER = re.compile(r"(DEBUG|INFO|WARNING|ERROR|CRITICAL):([\w.]+): ?(.*)", re.DOTALL)
BROKEN = re.compile(r"Traceback \(most recent call last\)|terminate called|Segmentation fault|Fatal Python error|Aborted\b")
DIED = re.compile(r"process has died \[pid \d+, exit code (-?\d+)")
CAUGHT = re.compile(r"Caught exception in launch \(see debug for traceback\): (.*)", re.DOTALL)
FINISHED = re.compile(r"process has (?:finished cleanly|died) \[pid \d+")
SIGNALLED = re.compile(r"sending signal '\w+' to process\[(.+)\]")
FORCED = re.compile(r"process\[(.+?)-\d+\] failed to terminate .* escalating")
KILLED = re.compile(r"killed \d+ process\(es\) left after the launches stopped: (.*)")
ENV_NAME = re.compile(r"\benv_(\d+)\b")
ENV = re.compile(r"Env \d+")
ASSETS = re.compile(r"resolved (\d+)/(\d+)")
CONVERTED = re.compile(r"converted (\d+) in ")
SHOWN_BY_THE_TABLE = re.compile(r"=+\s*$|EPISODE (?:STARTED|FINISHED) #|Loading World ")
SAID_BY_THE_STEPS = re.compile(r"arena launch: (?:spawned |waiting for |stopping \d+ |attaching to )")
FAILURE = re.compile(r"exited|gave up|evicted|no env is left|mismatch|still run|already up")
VARIABLE = re.compile(r"\[[^\[\]]*=[^\[\]]*\]|0x[0-9a-f]+|\d+(?:\.\d+)?")
CRASH_SIGNALS = frozenset({signal.SIGILL, signal.SIGTRAP, signal.SIGABRT, signal.SIGBUS, signal.SIGFPE, signal.SIGSEGV})


def fits() -> bool:
    """Whether output and errors go to a terminal of this process's own that can redraw lines."""
    if os.environ.get("CI") or os.environ.get("TERM", "dumb") == "dumb":
        return False
    return sys.stdout.isatty() and sys.stderr.isatty() and foreground(1)


def foreground(fd: int) -> bool:
    try:
        return os.tcgetpgrp(fd) == os.getpgrp()
    except OSError:
        return False


def log_folder() -> pathlib.Path:
    data = os.environ.get("ARENA_DATA_DIR") or os.path.join(os.environ.get("ARENA_WS_DIR") or os.path.expanduser("~/.ros"), "data")
    return pathlib.Path(data) / LOG_FOLDER


def host_path(path: pathlib.Path) -> str:
    """The path as it is valid outside the container."""
    data, host = os.environ.get("ARENA_DATA_DIR", ""), os.environ.get("HOST_ARENA_DATA_DIR", "")
    return os.path.join(host, path.relative_to(data)) if data and host and path.is_relative_to(data) else str(path)


def open_log(folder: pathlib.Path) -> tuple[pathlib.Path, int]:
    """A new log file held by a lock, after deleting the oldest unheld ones beyond KEEP_LOGS."""
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-domain{os.environ.get('ROS_DOMAIN_ID', '0')}-{os.getpid()}.log"
    fd = os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    fcntl.flock(fd, fcntl.LOCK_SH)
    for old in sorted(folder.glob("*-domain*-*.log"))[:-KEEP_LOGS]:
        with contextlib.suppress(OSError), open(old) as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            old.unlink()
    return folder / name, fd


def clock(seconds: float) -> str:
    minutes, rest = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"


def took(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s" if seconds < 100 else clock(seconds)


def ended_with(code: int) -> str:
    """An exit code in words."""
    if code < 0:
        with contextlib.suppress(ValueError):
            return f"exit code {code} ({signal.strsignal(-code) or signal.Signals(-code).name})"
    return f"exit code {code}"


@dataclasses.dataclass
class Line:
    """A line of a launch without its colors: the processes it passed, level, logger and text."""

    processes: tuple[str, ...]
    level: str
    logger: str
    text: str


def parse(raw: str) -> Line:
    match = PREFIX.match(ANSI.sub("", raw).rstrip("\r\n"))
    assert match is not None
    processes = tuple(re.findall(r"\[([^\[\]\s]+)\]", match[1]))
    header = HEADER.match(match[2]) or PYTHON_HEADER.match(match[2])
    if header is None:
        return Line(processes, "ERROR" if BROKEN.match(match[2]) else "", "", match[2])
    level = {"WARN": "WARNING", "FATAL": "ERROR", "CRITICAL": "ERROR"}.get(header[1], header[1])
    return Line(processes, level, header[2], header[3])


@dataclasses.dataclass
class Message:
    part: str
    level: str
    lines: list[str]
    due: float


@dataclasses.dataclass
class Death:
    child: Child
    line: Line
    code: int
    simulator: bool
    at: float
    reason: str = ""


@dataclasses.dataclass
class Repeat:
    part: str
    level: str
    text: str
    times: int = 1
    last: float = 0.0
    parts: set[str] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class Child:
    """A process group the launch started, or its own error output."""

    role: str
    master: int
    began: float
    rest: bytes = b""
    interrupted: float | None = None
    forced: list[str] = dataclasses.field(default_factory=list)
    signalled: set[tuple[tuple[str, ...], str]] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class Step:
    name: str
    began: float
    note: str = ""


class Screen:
    """Lines that stay, above a panel that is redrawn in place."""

    def __init__(self, fd: int, theme: str) -> None:
        self._fd = fd
        self._inks = INKS[theme] if not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "linux" else {}
        fancy = "utf" in (sys.stdout.encoding or "").lower() and os.environ.get("TERM") != "linux"
        self.marks = MARKS if fancy else PLAIN_MARKS
        self.spinner = SPINNER if fancy else PLAIN_SPINNER
        self._drawn: list[int] = []

    def size(self) -> tuple[int, int]:
        try:
            columns, rows = os.get_terminal_size(self._fd)
        except OSError:
            return 80, 24
        return max(columns, MIN_COLUMNS) if columns else 80, max(rows, MIN_ROWS) if rows else 24

    def ink(self, style: str, text: str) -> str:
        code = self._inks.get(style, "")
        return f"\033[{code}m{text}\033[0m" if code else text

    def write(self, data: bytes) -> None:
        while data:
            try:
                data = data[os.write(self._fd, data) :]
            except BlockingIOError:
                select.select([], [self._fd], [], TICK_S)
            except OSError:
                return

    def _erase(self) -> str:
        if not self._drawn:
            return "\r"
        columns = self.size()[0]
        rows = sum(max(1, -(-width // columns)) for width in self._drawn)
        return "\r" + (f"\033[{rows - 1}A" if rows > 1 else "") + "\033[J"

    def draw(self, above: Iterable[str], panel: list[str]) -> None:
        """Write the lines above, then the panel under them, each of its lines cut to the window."""
        columns, rows = self.size()
        cut = [self.cut(line, columns - 1) for line in panel[: rows - 1]]
        out = "\033[?2026h\033[?25l" + self._erase() + "".join(f"{line}\033[K\n" for line in above)
        out += "\033[?7l" + "\n".join(cut) + "\033[?7h\033[?2026l"
        self._drawn = [len(ANSI.sub("", line)) for line in cut]
        self.write(out.encode(errors="replace"))

    def clear(self) -> None:
        """Take the panel away and give the cursor back."""
        self.write((self._erase() + "\033[?25h").encode())
        self._drawn = []

    def forget(self) -> None:
        """Leave the panel where it is, the next one starts below the cursor."""
        self._drawn = []

    @staticmethod
    def cut(line: str, columns: int) -> str:
        if len(ANSI.sub("", line)) <= columns:
            return line
        out, left = [], columns
        for part in re.split(f"({ANSI.pattern})", line):
            if ANSI.fullmatch(part):
                out.append(part)
            else:
                out.append(part[:left])
                left -= len(out[-1])
        return "".join(out)


class Keyboard:
    """Single key presses of the terminal while it is ours, a paste is left for whoever reads next."""

    def __init__(self) -> None:
        self.fd = 0
        self.saved: list[typing.Any] | None = None
        self.taken: list[typing.Any] | None = None
        self.given_up = not os.isatty(0) or bool(select.select([0], [], [], 0)[0])

    def take(self) -> None:
        if self.given_up or self.taken is not None or not foreground(self.fd):
            return
        with contextlib.suppress(termios.error):
            self.saved = termios.tcgetattr(self.fd)
            mode = [*self.saved[:6], list(self.saved[6])]
            mode[3] &= ~(termios.ICANON | termios.ECHO)
            mode[6][termios.VMIN], mode[6][termios.VTIME] = 1, 0
            termios.tcsetattr(self.fd, termios.TCSADRAIN, mode)
            self.taken = termios.tcgetattr(self.fd)

    def give_back(self) -> None:
        taken, self.taken = self.taken, None
        if taken is not None and self.saved is not None and foreground(self.fd):
            with contextlib.suppress(termios.error):
                termios.tcsetattr(self.fd, termios.TCSANOW, self.saved)

    def pressed(self) -> str:
        """The key pressed, empty after giving the keyboard back because more than one came at once."""
        time.sleep(0.01)
        waiting = struct.unpack("i", fcntl.ioctl(self.fd, termios.FIONREAD, b"\0" * 4))[0]
        if waiting != 1:
            self.given_up = True
            self.give_back()
            return ""
        return os.read(self.fd, 1).decode(errors="replace")


class Overview:
    """Reads what every part of a launch writes, keeps it in the log file and shows the state of the launch."""

    def __init__(self, *, log: pathlib.Path, log_fd: int, theme: str, sim: str, physics: str, world: str, env_n: int) -> None:
        self.log = log
        self._log_fd = log_fd
        self._sim, self._physics, self._world, self._env_n = sim, physics, world, env_n
        self._terminal = os.dup(1)
        self._own_stderr = os.dup(2)
        self._screen = Screen(self._terminal, theme)
        self._keyboard = Keyboard()
        self._lock = threading.RLock()
        self._children: dict[int, Child] = {}
        self._processes: dict[str, subprocess.Popen] = {}
        self._tails: dict[tuple[str, tuple[str, ...]], collections.deque[str]] = {}
        self._recent: collections.deque[bytes] = collections.deque(maxlen=FULL_TAIL_LINES)
        self._open: dict[tuple[str, tuple[str, ...]], Message] = {}
        self._deaths: list[Death] = []
        self._kinds: dict[tuple[str, str, str], Repeat] = {}
        self._counts = {"WARNING": 0, "ERROR": 0}
        self._while_stopping = 0
        self._steps: dict[str, Step] = {}
        self._done: set[str] = set()
        self._above: list[str] = []
        self._began = time.monotonic()
        self._ready = False
        self._stopped_at: float | None = None
        self._stop_wanted: tuple[bool, float] | None = None
        self._asked = False
        self._attached = False
        self._sim_down = False
        self._full = False
        self._closing: int | None = None
        self._woken, self._wake = os.pipe()
        os.set_blocking(self._wake, False)
        self._state: LaunchState | None = None
        self._finished = 0
        self._thread = threading.Thread(target=self._run, name="launch-overview", daemon=True)

    # Called by the supervisor

    def start(self) -> None:
        """Show the log's path, route this process's error output through the overview and start drawing."""
        self._above += [f"      {self._screen.ink('quiet', 'Log  ' + host_path(self.log))}", ""]
        self._log(f"arena launch: {' '.join(sys.argv[1:])}\n".encode())
        slave = self.output("launch")
        sys.stderr.flush()
        os.dup2(slave, 2)
        os.close(slave)
        self._keyboard.take()
        for signum in (signal.SIGTSTP, signal.SIGCONT, signal.SIGWINCH):
            signal.signal(signum, self._on_signal)
        self._thread.start()

    def watch(self, node: rclpy.node.Node) -> None:
        """Read the state of the runtime through the node's context."""
        from arena_bringup.launch_state import LaunchState

        self._state = LaunchState(node.context)

    def unwatch(self) -> None:
        """Stop reading the state, before the node's context goes."""
        with self._lock:
            state = self._state
            self._state = None
        if state is not None:
            self._finished = state.finished
            state.close()

    def terminal_modes(self) -> str:
        """The modes of the terminal before and while the overview has it, for whoever outlives a killed launch."""
        if self._keyboard.saved is None or self._keyboard.taken is None:
            return ""
        return json.dumps([[*mode[:6], [value if isinstance(value, int) else value.hex() for value in mode[6]]] for mode in (self._keyboard.saved, self._keyboard.taken)])

    def output(self, role: str) -> int:
        """The terminal a part writes to, to be closed once the part has it."""
        master, slave = pty.openpty()
        mode = termios.tcgetattr(slave)
        mode[1] &= ~termios.OPOST
        termios.tcsetattr(slave, termios.TCSANOW, mode)
        columns, rows = self._screen.size()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        os.set_blocking(master, False)
        now = time.monotonic()
        with self._lock:
            self._children[master] = Child(role, master, now)
            if role == "preload":
                self._begin("Assets", now)
            elif role == "runtime":
                self._begin("Simulator", now, self._title())
                self._begin("Runtime", now, f"ROS domain {os.environ.get('ROS_DOMAIN_ID', '0')}")
            elif role.startswith("env_"):
                self._begin(self._plural("Env"), now)
            elif self._viewer(role):
                self._begin(self._named(role), now)
        self._poke()
        return slave

    def spawned(self, role: str, proc: subprocess.Popen) -> None:
        self._processes[role] = proc

    def attached(self, physics: str | None) -> None:
        with self._lock:
            self._attached = True
            self._sim, self._physics = "", physics or ""
            self._above.append(self._row("ok", "Runtime", "attached to the one that is up", time.monotonic() - self._began))
        if self._state is not None:
            self._state.attached = True

    def stopping(self, asked: bool = True) -> None:
        """The parts are about to be stopped, asked for by a signal or because the launch ended by itself."""
        if self._stop_wanted is None:
            self._stop_wanted = (asked, time.monotonic())
        self._poke()

    def interrupted(self, role: str) -> None:
        now = time.monotonic()
        with self._lock:
            for child in self._children.values():
                if child.role == role:
                    child.interrupted = child.interrupted or now

    def restore(self) -> None:
        """Give the terminal back at once."""
        self._keyboard.give_back()
        with contextlib.suppress(OSError):
            os.write(self._terminal, b"\033[?7h\033[?25h\n")

    def close(self, code: int) -> None:
        """Show how the launch ended, after what its parts still had to say, and give the terminal back."""
        if self._closing is not None:
            return
        sys.stderr.flush()
        self._closing = code
        self._poke()
        self._thread.join(timeout=DRAIN_S + 5.0)
        os.dup2(self._own_stderr, 2)
        self._keyboard.give_back()
        for signum in (signal.SIGTSTP, signal.SIGCONT, signal.SIGWINCH):
            signal.signal(signum, signal.SIG_DFL)
        with contextlib.suppress(OSError):
            os.close(self._log_fd)

    def note_exception(self) -> None:
        self._log(traceback.format_exc().encode())

    def _on_signal(self, signum: int, _frame: types.FrameType | None) -> None:
        if signum == signal.SIGTSTP:
            self.restore()
            self._screen.forget()
            os.kill(os.getpid(), signal.SIGSTOP)
        elif signum == signal.SIGCONT and self._stopped_at is None:
            self._keyboard.take()
        self._poke()

    def _poke(self) -> None:
        with contextlib.suppress(OSError):
            os.write(self._wake, b"\0")

    # The thread

    def _run(self) -> None:
        try:
            self._loop()
        except Exception:
            self._log(f"arena launch: the overview failed\n{traceback.format_exc()}".encode())
            self._screen.clear()
            self._screen.write(b"arena launch: the overview failed, the full output follows\n")
            self._keyboard.given_up = True
            self._keyboard.give_back()
            self._copy()

    def _copy(self) -> None:
        """Pass everything on as it comes."""
        until = None
        while until is None or time.monotonic() < until:
            if self._closing is not None and until is None:
                until = time.monotonic() + DRAIN_S
            ready = select.select([*self._children, self._woken], [], [], 0.1)[0]
            if self._closing is not None and not ready:
                return
            for fd in ready:
                if fd == self._woken:
                    os.read(fd, 4096)
                    continue
                for line in self._read(fd):
                    self._screen.write(line)

    def _loop(self) -> None:
        tick = 0.0
        while self._closing is None:
            now = time.monotonic()
            due = min([tick, *(message.due for message in self._open.values()), *(death.at + REASON_S for death in self._deaths)])
            keys = [self._keyboard.fd] if self._keyboard.taken is not None else []
            ready = select.select([*self._children, self._woken, *keys], [], [], max(0.0, due - now))[0]
            redraw = self._woken in ready
            if redraw:
                os.read(self._woken, 4096)
            with self._lock:
                if keys and keys[0] in ready:
                    redraw |= self._key()
                for fd in ready:
                    if fd in self._children:
                        self._take(fd)
                if self._stop_wanted is not None and self._stopped_at is None:
                    self._catch_up()
                    self._begin_stop("", *self._stop_wanted)
                now = time.monotonic()
                self._settle(now)
                if now >= tick:
                    tick = now + TICK_S
                    redraw = True
                    self._follow(now)
                if redraw or self._above:
                    self._show(now)
        self._finish()

    def _catch_up(self) -> None:
        """Take what the launch said before it began to stop."""
        for _ in range(20):
            ready = select.select(list(self._children), [], [], 0.02)[0]
            for fd in ready:
                self._take(fd)
            if not ready:
                break
        self._settle(time.monotonic() + REASON_S)

    def _read(self, fd: int) -> list[bytes]:
        """The whole lines a part wrote, all of them in the log, the part forgotten once nobody writes there."""
        child = self._children[fd]
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            return []
        except OSError:
            data = b""
        if not data:
            os.close(fd)
            del self._children[fd]
            lines = [child.rest + b"\n"] if child.rest else []
        else:
            *whole, child.rest = (child.rest + data).split(b"\n")
            lines = [line + b"\n" for line in whole]
        if lines:
            self._log(b"".join(lines))
        return lines

    def _log(self, data: bytes) -> None:
        with contextlib.suppress(OSError):
            while data:
                data = data[os.write(self._log_fd, data) :]

    def _take(self, fd: int) -> None:
        child = self._children[fd]
        now = time.monotonic()
        for raw in self._read(fd):
            self._recent.append(raw)
            if self._full:
                self._screen.write(raw)
            self._note(child, raw.decode(errors="replace"), now)
        if fd not in self._children:
            self._gone(child, now)

    def _key(self) -> bool:
        if self._keyboard.pressed().lower() != "l":
            return True
        self._full = not self._full
        if self._full:
            self._screen.draw(self._above, [])
            self._above.clear()
            self._screen.clear()
            self._screen.write(b"\n" + b"".join(self._recent))
        else:
            self._screen.write(b"\n")
        return True

    # What the lines say

    def _note(self, child: Child, raw: str, now: float) -> None:
        line = parse(raw)
        if child.role == "launch":
            self._own(line, now)
            return
        key = (child.role, line.processes)
        if line.text.strip():
            text = ANSI.sub("", raw).rstrip("\r\n")
            for depth, name in enumerate(line.processes, start=1):
                text = text.removeprefix(f"[{name}] ")
                self._tails.setdefault((child.role, line.processes[:depth]), collections.deque(maxlen=TAIL_LINES)).append(text)
        if child.role == "preload":
            self._assets(line.text)
        if not line.level:
            message = self._open.get(key)
            if message is not None and (message.level == "ERROR" or line.text[:1].isspace()):
                message.due = now + JOIN_S
                if len(message.lines) < MAX_MESSAGE_LINES:
                    message.lines.append(line.text)
            return
        previous = self._open.pop(key, None)
        if previous is not None:
            self._say(previous, now)
        caught = CAUGHT.match(line.text)
        death = next((death for death in self._deaths if death.child is child and death.line.processes == line.processes), None)
        if caught and death is not None:
            death.reason = caught[1]
            self._deaths.remove(death)
            self._bury(death)
            return
        self._watch_processes(child, line, now)
        if line.level not in self._counts or SHOWN_BY_THE_TABLE.match(line.text):
            return
        self._open[key] = Message(self._part(child.role, line), line.level, [line.text], now + JOIN_S)

    def _own(self, line: Line, now: float) -> None:
        text = line.text
        if not text.strip() or line.level in ("DEBUG", "INFO") or SAID_BY_THE_STEPS.match(text):
            return
        level = "ERROR" if line.level == "ERROR" or FAILURE.search(text) else "WARNING"
        self._above += self._message(Message("Launch", level, [text.removeprefix("arena launch: ")], now))
        self._counts[level] += 1

    def _assets(self, text: str) -> None:
        step = self._steps.get("Assets")
        found = ASSETS.match(text)
        converted = CONVERTED.match(text)
        if step is not None and found:
            step.note = f"{found[1]} of {found[2]}"
        elif step is not None and converted:
            step.note = ", ".join(part for part in (step.note, f"{converted[1]} meshes prepared") if part)

    def _watch_processes(self, child: Child, line: Line, now: float) -> None:
        """What a launch says about its own processes: one had to be forced, ended or died."""
        forced = FORCED.match(line.text)
        killed = KILLED.match(line.text)
        names = [forced[1]] if forced else re.findall(r"([^\s,]+)\[\d+\]", killed[1]) if killed else []
        child.forced += [name for name in names if name not in child.forced]
        signalled = SIGNALLED.match(line.text)
        if signalled:
            child.signalled.add((line.processes, signalled[1]))
        name = line.logger.rpartition("-")[0]
        simulator = child.role == "runtime" and not line.processes and name in {self._sim, self._physics}
        died = DIED.match(line.text)
        if died and int(died[1]) != 0:
            code = int(died[1])
            crashed = -code in CRASH_SIGNALS or code - 128 in CRASH_SIGNALS
            if crashed or (self._stopped_at is None and (line.processes, line.logger) not in child.signalled):
                self._deaths.append(Death(child, line, code, simulator, now))
        if simulator and FINISHED.match(line.text) and self._stopped_at is not None and not self._sim_down:
            self._sim_down = True
            self._above.append(self._row("ok", "Simulator", TITLES.get(name, name), now - (child.interrupted or self._stopped_at)))

    def _bury(self, death: Death) -> None:
        """Say what died, why, and what it wrote last."""
        child, line, simulator = death.child, death.line, death.simulator
        name = line.logger.rpartition("-")[0]
        part = "Simulator" if simulator else self._part(child.role, dataclasses.replace(line, logger=""))
        self._above += self._message(Message(part, "ERROR", [f"{name} died: {ended_with(death.code)}, after {clock(death.at - self._began)}", *([death.reason] if death.reason else [])], death.at))
        tail = self._tails.get((child.role, (*line.processes, line.logger)), [])
        self._sim_down |= simulator
        if tail:
            self._above.append(f"     {self._screen.ink('quiet', 'Its last lines')}")
            bar = self._screen.ink("bad", self._screen.marks["bar"])
            self._above += [f"     {bar} {piece}" for text in tail for piece in self._wrap(text, 7)]
        self._above.append(f"     {self._screen.ink('key', 'Log  ' + host_path(self.log))}")
        self._counts["ERROR"] += 1
        if child.role == "runtime" and not line.processes and (simulator or name == "arena_runtime_node"):
            self._begin_stop(f"the {'simulator' if simulator else 'runtime'} is gone", at=death.at)

    def _part(self, role: str, line: Line) -> str:
        """The part a line is about, with the node inside it that wrote it."""
        env = ENV_NAME.search(line.logger) or ENV_NAME.search(role)
        process = line.processes[-1].rpartition("-")[0] if line.processes else ""
        first = line.processes[0].rpartition("-")[0] if line.processes else ""
        if self._viewer(role):
            part = self._named(role)
        elif role == "runtime" and first in {self._sim, self._physics}:
            part = "Simulator"
        elif env:
            part = f"Env {env[1]}"
        else:
            part = {"runtime": "Runtime", "preload": "Assets"}.get(role, role)
        source = line.logger.rpartition(".")[2] or process
        return part if source in ("", "arena", "launch", "arena_env_node", "arena_runtime_node", self._sim, self._physics, role) else f"{part}, {source}"

    @staticmethod
    def _viewer(role: str) -> tuple[str, str] | None:
        """The name of a viewer's role and a part of its node's name, None for any other role."""
        kind, _, rest = role.partition("_")
        return VIEWERS.get(kind) if rest else None

    def _named(self, role: str) -> str:
        viewer = self._viewer(role)
        return viewer[0] if viewer else role.replace("_", " ").capitalize()

    def _settle(self, now: float) -> None:
        for death in [death for death in self._deaths if now >= death.at + REASON_S]:
            self._deaths.remove(death)
            self._bury(death)
        for key, message in list(self._open.items()):
            if now >= message.due:
                del self._open[key]
                self._say(message, now)

    def _say(self, message: Message, now: float) -> None:
        """Show a message in full the first time, count it after that, and only count it while stopping."""
        if DIED.match(message.lines[0]):
            return
        if self._stopped_at is not None:
            self._while_stopping += 1
            return
        self._counts[message.level] += 1
        text = "\n".join(message.lines)
        key = (VARIABLE.sub("#", message.part), message.level, VARIABLE.sub("#", text))
        known = self._kinds.get(key)
        if known is not None:
            known.times += 1
            known.last = now
            known.parts.add(message.part)
            return
        if len(self._kinds) >= MAX_KINDS:
            del self._kinds[next(iter(self._kinds))]
        self._kinds[key] = Repeat(message.part, message.level, message.lines[0], last=now, parts={message.part})
        self._above += self._message(message)

    # What the runtime says

    def _follow(self, now: float) -> None:
        state = self._state
        if state is None or self._stopped_at is not None:
            return
        viewers = dict(viewer for child in self._children.values() if (viewer := self._viewer(child.role)))
        state.poll(nodes=any(name not in self._done for name in viewers))
        if state.sim_alive and "Simulator" in self._steps:
            self._end("Simulator", now)
        if state.sim_alive and "Runtime" in self._steps:
            self._end("Runtime", now)
        envs = state.own_envs()
        env, robot = self._plural("Env"), self._plural("Robot")
        if envs and robot not in self._done:
            self._begin(robot, now)
        self._progress(env, [e.ready or e.episode > 0 for e in envs], now, self._world or next((e.world for e in envs), ""))
        self._progress(robot, [bool(e.robots) or e.episode > 0 for e in envs], now, _counted(name for e in envs for name in e.robots) or "none")
        if robot in self._done and any(e.robots for e in envs):
            if "Navigation" not in self._done:
                self._begin("Navigation", now, "waiting for the first episode")
            self._progress("Navigation", [e.episode > 0 for e in envs], now, _counted(e.planner for e in envs if e.planner))
        for name, node in viewers.items():
            if any(node in full for full in state.nodes):
                self._end(name, now)
        episodes = all(e.episode > 0 for e in envs) and len(envs) >= self._env_n
        if not self._ready and not self._steps and episodes and (self._attached or "Runtime" in self._done):
            self._ready = True
            self._above += [f"  {self._screen.ink('ok', 'Ready after ' + clock(now - self._began))}", ""]

    def _progress(self, name: str, reached: list[bool], now: float, note: str) -> None:
        step = self._steps.get(name)
        if step is None:
            return
        if len(reached) >= self._env_n and all(reached):
            self._end(name, now, note)
        elif self._env_n > 1:
            step.note = f"{sum(reached)} of {self._env_n}"

    def _plural(self, name: str) -> str:
        if self._env_n > 1:
            return f"{self._env_n} Envs" if name == "Env" else f"{name}s"
        return name

    def _title(self) -> str:
        names = [TITLES.get(name, name) for name in (self._sim, self._physics) if name]
        return names[0] if len(set(names)) == 1 else f"{names[0]}, physics by {names[1]}" if names else ""

    def _begin(self, name: str, now: float, note: str = "") -> None:
        if name not in self._steps and name not in self._done and self._stopped_at is None:
            self._steps[name] = Step(name, now, note)

    def _end(self, name: str, now: float, note: str = "") -> None:
        step = self._steps.pop(name, None)
        if step is not None:
            self._done.add(name)
            self._above.append(self._row("ok", name, note or step.note, now - step.began))

    def _gone(self, child: Child, now: float) -> None:
        """A part and everything below it ended."""
        for key, message in list(self._open.items()):
            if key[0] == child.role:
                del self._open[key]
                self._say(message, now)
        if child.role == "preload":
            failed = self._processes["preload"].wait() != 0 if "preload" in self._processes else False
            step = self._steps.get("Assets")
            if failed and step is not None:
                del self._steps["Assets"]
                self._above.append(self._row("warn", "Assets", f"incomplete, {step.note}".removesuffix(", "), now - step.began))
            else:
                self._end("Assets", now)
        elif self._stopped_at is not None and child.role != "launch":
            forced = f"{len(child.forced)} process{'es' if len(child.forced) > 1 else ''} ended by force: {', '.join(child.forced)}" if child.forced else ""
            self._above.append(self._row("warn" if forced else "ok", self._named(child.role), forced, now - (child.interrupted or self._stopped_at)))
        elif self._viewer(child.role):
            self._steps.pop(self._named(child.role), None)
            self._above.append(self._row("warn", self._named(child.role), "closed", now - child.began))

    def _begin_stop(self, reason: str, asked: bool = False, at: float | None = None) -> None:
        if self._stopped_at is not None:
            return
        self._stopped_at = at or time.monotonic()
        self._asked = asked
        self._steps.clear()
        self._keyboard.give_back()
        hint = f", {reason}" if reason else f"    {self._screen.ink('quiet', 'Ctrl-C again to force')}"
        self._above += ["", f"  Stopping{hint}"]

    # What the screen shows

    def _wrap(self, text: str, indent: int) -> list[str]:
        width = max(20, self._screen.size()[0] - 1 - indent)
        return textwrap.wrap(text, width, break_on_hyphens=False, replace_whitespace=False) or [""]

    def _message(self, message: Message) -> list[str]:
        kind = "bad" if message.level == "ERROR" else "warn"
        lead = f"{message.part}  "
        pieces = self._wrap(lead + message.lines[0], 5)
        pieces += [piece for line in message.lines[1:] for piece in self._wrap(line, 5)]
        head = self._screen.ink("key", message.part) + pieces[0][len(message.part) :] if pieces[0].startswith(message.part) else pieces[0]
        return [f"  {self._screen.ink(kind, self._screen.marks[kind])}  {head}", *(f"     {piece.rstrip()}" for piece in pieces[1:])]

    def _row(self, kind: str, name: str, note: str, seconds: float) -> str:
        running = kind == "run"
        mark = self._screen.spinner[int(time.monotonic()) % len(self._screen.spinner)] if running else self._screen.marks[kind]
        note_columns = max(8, min(NOTE_COLUMNS, self._screen.size()[0] - 28))
        note = note if len(note) <= note_columns else note[: note_columns - 3] + "..."
        ink = self._screen.ink
        return f"  {ink('warn' if running else kind, mark)}  {ink('key', f'{name:<11}')} {note:<{note_columns}} {ink('warn' if running else 'quiet', f'{took(seconds):>8}')}"

    def _show(self, now: float) -> None:
        above, self._above = self._above, []
        if self._full:
            return
        if not foreground(self._terminal):
            self._screen.write("".join(f"{line}\n" for line in above).encode(errors="replace"))
            return
        self._screen.draw(above, self._panel(now))

    def _panel(self, now: float) -> list[str]:
        if self._stopped_at is not None:
            waiting = [child for child in self._children.values() if child.role not in ("launch", "preload")]
            room = self._screen.size()[1] - 3
            rows = [self._row("run", self._named(c.role), "", now - (c.interrupted or self._stopped_at)) for c in waiting[:room]]
            return [*rows, *([f"  {self._screen.ink('quiet', f'and {len(waiting) - room} more')}"] if len(waiting) > room else [])]
        steps = [self._row("run", step.name, step.note, now - step.began) for step in self._steps.values()]
        keys = "    ".join([*(["L full log"] if self._keyboard.taken is not None else []), "Ctrl-C stop"])
        ink = self._screen.ink
        repeats = self._repeats()
        envs = list(self._state.envs.values()) if self._state is not None else []
        if not self._ready and not (len(envs) > 1 or any(env.episode for env in envs)):
            return [*steps, "", f"  {ink('quiet', 'Starting')} {clock(now - self._began)}    {self._tally()}    {ink('quiet', keys)}", *repeats]
        columns, rows = self._screen.size()
        head = [f"  {ink('quiet', self._screen.marks['rule'] * min(RULE_COLUMNS, columns - 4))}", *self._facts(now)]
        foot = [*repeats, f"  {ink('quiet', keys)}"]
        room = rows - 1 - len(steps) - len(head) - len(foot) - 3
        return [*steps, *head, *([""] if room > 3 else []), *self._table(max(1, room)), *([""] if room > 3 else []), *foot]

    def _tally(self) -> str:
        ink = self._screen.ink
        warnings, errors = self._counts["WARNING"], self._counts["ERROR"]
        return f"{ink('quiet', 'Warnings')} {ink('warn' if warnings else 'quiet', str(warnings))}    {ink('quiet', 'Errors')} {ink('bad' if errors else 'quiet', str(errors))}"

    def _facts(self, now: float) -> list[str]:
        ink = self._screen.ink
        state = self._state
        pairs = [("Simulator", TITLES.get(self._sim, self._sim), "key"), ("Physics", TITLES.get(self._physics, self._physics) if self._physics != self._sim else "", "key")]
        if state is not None and state.rtf is not None:
            pairs.append(("Real Time", "paused" if state.paused else f"{state.rtf:.2f}x", "ok" if state.rtf >= 0.9 else "warn"))
        if state is not None and state.now is not None:
            pairs.append(("Sim", clock(state.now), "key"))
        pairs.append(("Up", clock(now - self._began), "key"))
        rows = [""]
        for fact in [*(f"{ink('quiet', name)} {ink(style, value)}" for name, value, style in pairs if value), self._tally()]:
            wider = f"{rows[-1]}    {fact}" if rows[-1] else f"  {fact}"
            if rows[-1] and len(ANSI.sub("", wider)) >= self._screen.size()[0]:
                rows.append(f"  {fact}")
            else:
                rows[-1] = wider
        return rows

    def _repeats(self) -> list[str]:
        often = sorted((kind for kind in self._kinds.values() if kind.times > 1), key=lambda kind: -kind.last)[:REPEATS_SHOWN]
        ink = self._screen.ink
        rows = []
        for kind in often:
            style = "bad" if kind.level == "ERROR" else "warn"
            part = kind.part if len(kind.parts) == 1 else ENV.sub(f"{len(kind.parts)} Envs", kind.part)
            rows.append(f"  {ink(style, self._screen.marks[style])}  {ink(style, f'{kind.times} times')}  {part}  {ink('quiet', kind.text)}")
        return rows

    def _table(self, room: int) -> list[str]:
        """One row per env, those that do not fit in one line."""
        envs = [env for _, env in sorted(self._state.envs.items())] if self._state is not None else []
        now = self._state.now if self._state is not None else None
        shown = envs if len(envs) < room else envs[: max(0, room - 2)]
        rows = [("Env", "World", "Robot", "Planner", "Episode", "State", "Time", "Last Result")]
        styles = [("head",) * 8]
        for env in shown:
            rows.append((str(env.env_id), env.world or self._world, _counted(env.robots), env.planner, str(env.episode or ""), env.state, clock(now - env.since) if now is not None and env.since is not None else "", env.result))
            state = "ok" if env.state == "Running" else "warn"
            styles.append(("", "", "", "", "", state, "", "ok" if env.result.startswith("Success") else "bad" if env.result else ""))
        widths = [max(len(row[i]) for row in rows) for i in range(8)]
        out = []
        for row, style in zip(rows, styles, strict=True):
            cells = [f"{text:>{width}}" if i in (4, 6) else f"{text:<{width}}" for i, (text, width) in enumerate(zip(row, widths, strict=True))]
            out.append("  " + "   ".join(self._screen.ink(ink, cell) for ink, cell in zip(style, cells, strict=True)))
        rest = envs[len(shown) :]
        if rest:
            states = collections.Counter(env.state.lower() for env in rest)
            results = collections.Counter(env.result.partition(",")[0].lower() for env in rest if env.result)
            said = ", ".join(f"{n} {name}" for name, n in states.most_common())
            last = f", last results {', '.join(f'{n} {name}' for name, n in results.most_common())}" if results else ""
            out.append(f"  {self._screen.ink('quiet', f'and {len(rest)} more: {said}{last}')}")
        return out

    def _finish(self) -> None:
        """Take what is still coming, then write the last lines."""
        until = time.monotonic() + DRAIN_S
        while self._children and time.monotonic() < until:
            ready = select.select(list(self._children), [], [], 0.05)[0]
            others = [child for child in self._children.values() if child.role != "launch"]
            if not ready and not others:
                break
            with self._lock:
                for fd in ready:
                    if fd in self._children:
                        self._take(fd)
        for child in self._children.values():
            if child.rest:
                self._log(child.rest + b"\n")
        with self._lock:
            now = time.monotonic()
            self._settle(now + REASON_S)
            self._last_lines(now)
            above, self._above = self._above, []
            if not self._full:
                self._screen.clear()
            self._screen.write("".join(f"{line}\n" for line in above).encode(errors="replace"))

    def _last_lines(self, now: float) -> None:
        code = self._closing or 0
        ink, marks = self._screen.ink, self._screen.marks
        self._above.append("")
        if self._while_stopping:
            self._above += [f"  {ink('quiet', f'{self._while_stopping} messages while stopping are in the log')}", ""]
        ran = (self._stopped_at or now) - self._began
        episodes = self._finished
        said = f", {episodes} episode{'s' if episodes != 1 else ''}" if episodes else ""
        if self._stopped_at is not None and self._asked:
            self._above.append(f"  {ink('ok', marks['ok'])}  Stopped in {took(now - self._stopped_at)}, ran {clock(ran)}{said}")
        elif code:
            self._above.append(f"  {ink('bad', marks['bad'])}  {ink('bad', 'Ended by an error')} after {clock(now - self._began)}, exit code {code}")
        else:
            self._above.append(f"  {ink('ok', marks['ok'])}  Ended after {clock(now - self._began)}{said}")
        self._above.append(f"     {ink('quiet', 'Log  ' + host_path(self.log))}")


def _counted(names: Iterable[str]) -> str:
    """Names with how often each comes, in the order they come."""
    counts = collections.Counter(names)
    return ", ".join(name if n == 1 else f"{n} {name}" for name, n in counts.items())


def create(wanted: bool, **facts: typing.Any) -> Overview | None:
    """The overview of a launch in a terminal, None when it is not wanted, there is no terminal or no log can be written."""
    if not wanted or not fits():
        return None
    try:
        log, fd = open_log(log_folder())
    except OSError as exc:
        sys.stderr.write(f"arena launch: no log file ({exc}), so the full output comes here\n")
        return None
    return Overview(log=log, log_fd=fd, **facts)


def restore_terminal(modes: str) -> None:
    """Undo what a killed launch left of `Overview.terminal_modes`, unless somebody else has set the terminal since."""
    saved, taken = ([*mode[:6], [bytes.fromhex(value) if isinstance(value, str) else value for value in mode[6]]] for mode in json.loads(modes))
    with contextlib.suppress(OSError, termios.error):
        if termios.tcgetattr(1) == taken:
            termios.tcsetattr(1, termios.TCSANOW, saved)
        os.write(1, b"\033[?7h\033[?25h")
