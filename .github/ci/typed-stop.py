#!/usr/bin/env python3
"""Types `arena launch` into an interactive bash on a terminal, sends one Ctrl-C once an episode runs, and checks that everything is gone in time."""

import argparse
import os
import pathlib
import pty
import re
import select
import signal
import sys
import time
from collections.abc import Callable

READY = re.compile(rb"EPISODE STARTED")
PROMPT = "typed-stop> "


class Shell:
    """An interactive bash on a pty of its own, its output echoed to ours."""

    def __init__(self, marker: str) -> None:
        self.marker = marker.encode()
        self.pid, self.master = pty.fork()
        if self.pid == 0:
            os.execvpe("bash", ["bash", "--norc", "--noprofile", "-i"], {**os.environ, "PS1": PROMPT, "ARENA_TYPED_STOP": marker})
        self.output = b""

    def type(self, text: str) -> None:
        os.write(self.master, text.encode())

    def read(self, seconds: float) -> None:
        if select.select([self.master], [], [], seconds)[0]:
            chunk = os.read(self.master, 65536)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            self.output += chunk

    def prompted(self) -> bool:
        return self.output.endswith(PROMPT.encode())

    def processes(self) -> dict[int, str]:
        """Every process started from this shell, detached ones included, without the shell."""
        found = {}
        for entry in pathlib.Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) == self.pid:
                continue
            try:
                if b"ARENA_TYPED_STOP=" + self.marker in (entry / "environ").read_bytes().split(b"\0"):
                    found[int(entry.name)] = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:120]
            except OSError:
                continue
        return found


def wait(shell: Shell, done: Callable[[], bool], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not done():
        if time.monotonic() > deadline:
            return False
        shell.read(0.05)
    return True


def check(shell: Shell, args: argparse.Namespace) -> str | None:
    """Launch, stop and measure, the reason of a failure or None."""
    wait(shell, shell.prompted, 10.0)
    for line in args.setup:
        shell.output = b""
        shell.type(line + "\n")
        if not wait(shell, shell.prompted, 60.0):
            return f"the shell did not come back from {line!r}"
    before = set(shell.processes())
    segments = set(os.listdir("/dev/shm"))
    shell.output = b""
    shell.type(f"arena launch {' '.join(args.launch)}\n")
    if not wait(shell, lambda: READY.search(shell.output) or shell.prompted(), args.start):
        return f"no episode started within {args.start:.0f} s"
    if not READY.search(shell.output):
        return "the launch ended before an episode started"
    wait(shell, lambda: False, args.settle)
    begin = time.monotonic()
    shell.type("\x03")
    if not wait(shell, lambda: shell.prompted() and not set(shell.processes()) - before, args.limit):
        left = [name for pid, name in shell.processes().items() if pid not in before]
        return f"still running {args.limit:.0f} s after Ctrl-C:\n  " + "\n  ".join(left)
    took = time.monotonic() - begin
    if left := sorted(set(os.listdir("/dev/shm")) - segments):
        return f"shared memory left behind: {' '.join(left)}"
    print(f"\ntyped-stop: everything gone {took:.1f} s after Ctrl-C")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="exit 0 when it stops in time and leaves nothing, 1 otherwise")
    parser.add_argument("--limit", type=float, default=15.0, help="seconds from Ctrl-C until every process is gone (default 15)")
    parser.add_argument("--start", type=float, default=180.0, help="seconds until the first episode runs (default 180)")
    parser.add_argument("--settle", type=float, default=4.0, help="seconds the episode runs before Ctrl-C (default 4)")
    parser.add_argument("--setup", action="append", default=[], help="line typed before the launch, repeatable, such as 'source /opt/arena_ws/source'")
    parser.add_argument("launch", nargs="+", help="arguments of arena launch, such as sim:=flatsim headless:=true")
    args = parser.parse_args()
    shell = Shell(f"{os.getpid()}")
    try:
        failure = check(shell, args)
    finally:
        for sig, grace in ((signal.SIGINT, 20.0), (signal.SIGKILL, 5.0)):
            for pid in shell.processes():
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    continue
            wait(shell, lambda: not shell.processes(), grace if shell.processes() else 0.0)
        os.kill(shell.pid, signal.SIGKILL)
        os.waitpid(shell.pid, 0)
    if failure:
        print(f"\ntyped-stop: {failure}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
