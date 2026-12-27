from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("arena_runtime.arena_runtime_node")

from rcl_interfaces.msg import Log  # noqa: E402

from arena_runtime.testing.env_host import NodeLog, arena_on_dummy  # noqa: E402


def _shut_down(popen: subprocess.Popen, grace_seconds: float) -> list[str]:
    """Reap `popen` as env 1 of a running ArenaRuntimeNode and return the warnings about it."""

    async def main() -> list[str]:
        async with arena_on_dummy(on_taken=pytest.skip) as rig:
            log = NodeLog(rig.probe, rig.arena)
            await rig.arena._shutdown_pg(1, popen, grace_seconds=grace_seconds)
            await log.settle()
            return [line for line in log.lines(Log.WARN) if "env_1 " in line]

    return asyncio.run(main())


def _running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def _wrapper(tmp_path: Path, member: str, *, exit_wrapper: bool) -> tuple[subprocess.Popen, int]:
    pid_file = tmp_path / "member.pid"
    script = f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', {member!r}]); open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(0 if {exit_wrapper} else 60)"
    popen = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    deadline = time.monotonic() + 20.0
    while not pid_file.is_file() or not pid_file.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    ready = tmp_path / "member.ready"
    while not ready.is_file():
        assert time.monotonic() < deadline, "the member never signalled ready"
        time.sleep(0.05)
    return popen, int(pid_file.read_text())


def test_a_member_outliving_its_exited_wrapper_is_reaped(tmp_path):
    popen, member = _wrapper(tmp_path, f"import time; open({str(tmp_path / 'member.ready')!r}, 'w').write('1'); time.sleep(60)", exit_wrapper=True)
    popen.wait(timeout=20.0)
    assert _running(member)
    _shut_down(popen, 0.0)
    assert not _running(member)


def test_a_member_outliving_its_exited_wrapper_is_interrupted_within_the_grace(tmp_path):
    popen, member = _wrapper(tmp_path, f"import time; open({str(tmp_path / 'member.ready')!r}, 'w').write('1'); time.sleep(60)", exit_wrapper=True)
    popen.wait(timeout=20.0)
    warnings = _shut_down(popen, 15.0)
    assert not _running(member)
    assert warnings == []


def test_a_member_ignoring_sigterm_is_killed(tmp_path):
    popen, member = _wrapper(tmp_path, f"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); open({str(tmp_path / 'member.ready')!r}, 'w').write('1'); time.sleep(60)", exit_wrapper=False)
    warnings = _shut_down(popen, 0.5)
    deadline = time.monotonic() + 20.0
    while _running(member) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _running(member)
    assert warnings == ["env_1 did not exit within 0.5s, sending SIGTERM", "env_1 did not exit after SIGTERM, sending SIGKILL"]
    popen.wait(timeout=20.0)
