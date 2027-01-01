import os
import pty
import shutil
import signal
import time
from pathlib import Path

RCFILE = Path(__file__).resolve().parents[2] / "docker" / "features" / "docker" / "rcfile"
BASH = shutil.which("bash") or "/bin/bash"


def _shell(home: Path, data: Path, path: str = os.environ["PATH"]) -> tuple[int, int]:
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(BASH, ["bash", "--rcfile", str(RCFILE), "-i"], {**os.environ, "HOME": str(home), "ARENA_DATA_DIR": str(data), "PATH": path})
    return pid, fd


def _type(shell: tuple[int, int], command: str, made: Path) -> None:
    os.write(shell[1], f"{command}\n".encode())
    deadline = time.monotonic() + 30
    while not made.exists():
        assert time.monotonic() < deadline, os.read(shell[1], 65536).decode(errors="replace")
        time.sleep(0.05)


def test_killed_shells_keep_every_line_in_one_private_file(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / ".bash_history").write_text("echo before\n")
    (tmp_path / ".bash_history").chmod(0o600)
    shells = [_shell(tmp_path, data), _shell(tmp_path, data)]
    typed = []
    try:
        for step in ("one", "two", "last"):
            for i, shell in enumerate(shells):
                made = tmp_path / f"{step}{i}"
                typed.append(f"touch {made}{'; read' if step == 'last' else ''}")
                _type(shell, typed[-1], made)
    finally:
        for pid, fd in shells:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            os.close(fd)
    history = data / ".bash_history"
    assert history.read_text().splitlines() == ["echo before", *typed]
    assert history.stat().st_mode & 0o777 == 0o600


def test_a_shell_that_starts_slowly_keeps_the_lines_of_another(tmp_path: Path) -> None:
    data, slow = tmp_path / "data", tmp_path / "slow"
    data.mkdir()
    slow.mkdir()
    (tmp_path / ".bash_history").write_text("echo before\n")
    (slow / "cp").write_text(f'#!/bin/bash\ntouch {slow}/started\nuntil [ -e {slow}/go ]; do sleep 0.05; done\nexec {shutil.which("cp")} "$@"\n')
    (slow / "cp").chmod(0o755)
    shells = [_shell(tmp_path, data, f"{slow}{os.pathsep}{os.environ['PATH']}")]
    try:
        deadline = time.monotonic() + 30
        while not (slow / "started").exists():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        shells.append(_shell(tmp_path, data))
        _type(shells[1], f"touch {tmp_path / 'one'}", tmp_path / "one")
        (slow / "go").touch()
        _type(shells[0], f"touch {tmp_path / 'two'}", tmp_path / "two")
    finally:
        for pid, fd in shells:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            os.close(fd)
    assert (data / ".bash_history").read_text().splitlines() == ["echo before", f"touch {tmp_path / 'one'}", f"touch {tmp_path / 'two'}"]
