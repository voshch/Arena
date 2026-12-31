import os
import pty
import shutil
import signal
import time
from pathlib import Path

RCFILE = Path(__file__).resolve().parents[2] / "docker" / "features" / "docker" / "rcfile"
BASH = shutil.which("bash") or "/bin/bash"


def _shell(home: Path, data: Path) -> tuple[int, int]:
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(BASH, ["bash", "--rcfile", str(RCFILE), "-i"], {**os.environ, "HOME": str(home), "ARENA_DATA_DIR": str(data)})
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
