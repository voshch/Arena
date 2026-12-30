"""Stops the `arena launch` children's process groups when the supervisor dies without cleaning up."""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Container, Iterable
from typing import IO

GRACE_INT_S = float(os.environ.get('ARENA_SHUTDOWN_TIMEOUT', '30'))
GRACE_TERM_S = 3.0
GRACE_KILL_S = 5.0


_PR_SET_CHILD_SUBREAPER = 36

TERMINAL = 'terminal '


class Reaper:
    """Reaper process fed one process group id per line, the modes of the terminal to restore, and `done` on a clean exit."""

    def __init__(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, '-m', 'arena_bringup.reaper'],
            stdin=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        assert self._proc.stdin is not None
        self._stdin: IO[str] = self._proc.stdin

    @property
    def pid(self) -> int:
        return self._proc.pid

    def watch(self, pgid: int) -> None:
        self._send(f'{pgid}\n')

    def restore_terminal(self, modes: str) -> None:
        if modes:
            self._send(f'{TERMINAL}{modes}\n')

    def release(self) -> None:
        self._send('done\n')
        with contextlib.suppress(BrokenPipeError, OSError):
            self._stdin.close()
        self._proc.wait()

    def _send(self, line: str) -> None:
        with contextlib.suppress(BrokenPipeError, OSError):
            self._stdin.write(line)
            self._stdin.flush()


def group_alive(pgid: int) -> bool:
    """Whether a process group has a member that is no zombie."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    for entry in os.scandir('/proc'):
        if not entry.name.isdigit():
            continue
        with contextlib.suppress(OSError), open(f'{entry.path}/stat', 'rb') as stat:
            state, _, group = stat.read().rpartition(b')')[2].split()[:3]
            if int(group) == pgid and state not in (b'Z', b'X'):
                return True
    return False


def process_alive(pid: int) -> bool:
    """Whether a process runs and is no zombie."""
    try:
        with open(f'/proc/{pid}/stat', 'rb') as stat:
            return stat.read().rpartition(b')')[2].split()[0] not in (b'Z', b'X')
    except OSError:
        return False


def adopt_orphans() -> None:
    """Keep every process below this one its descendant when its own parent dies."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl(PR_SET_CHILD_SUBREAPER)')


def descendants(root: int, skip: Container[int] = ()) -> dict[int, str]:
    """Command line of each live process below `root` by its pid, those in `skip` and below them left out."""
    children: dict[int, list[int]] = {}
    commands: dict[int, str] = {}
    for entry in os.scandir('/proc'):
        if not entry.name.isdigit() or int(entry.name) in skip:
            continue
        with contextlib.suppress(OSError):
            with open(f'{entry.path}/stat', 'rb') as stat:
                state, parent = stat.read().rpartition(b')')[2].split()[:2]
            children.setdefault(int(parent), []).append(int(entry.name))
            if state not in (b'Z', b'X'):
                with open(f'{entry.path}/cmdline', 'rb') as cmdline:
                    commands[int(entry.name)] = cmdline.read().replace(b'\0', b' ').decode(errors='replace').strip()
    found: dict[int, str] = {}
    todo = [root]
    while todo:
        for child in children.get(todo.pop(), ()):
            todo.append(child)
            if child in commands:
                found[child] = commands[child]
    return found


def _signal(pgids: Iterable[int], sig: int) -> None:
    for pgid in pgids:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)


def _wait(pgids: list[int], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while any(group_alive(pgid) for pgid in pgids):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def stop(pgids: list[int]) -> None:
    for sig, grace in ((signal.SIGINT, GRACE_INT_S), (signal.SIGTERM, GRACE_TERM_S), (signal.SIGKILL, GRACE_KILL_S)):
        live = [pgid for pgid in pgids if group_alive(pgid)]
        if not live:
            return
        _signal(live, sig)
        if _wait(live, grace):
            return


def main() -> int:
    pgids: list[int] = []
    modes = ''
    for line in sys.stdin:
        if line.strip() == 'done':
            return 0
        if line.startswith(TERMINAL):
            modes = line.removeprefix(TERMINAL)
            continue
        pgids.append(int(line))
    if modes:
        from arena_bringup.overview import restore_terminal

        restore_terminal(modes)
    stop(pgids)
    return 0


if __name__ == '__main__':
    sys.exit(main())
