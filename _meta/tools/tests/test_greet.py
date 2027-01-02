"""When `source arena` shows the logo, in real shells on a pseudo terminal that answers like Konsole or not at all."""

import os
import pty
import re
import select
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[3]
SOURCE = "source src/Arena/_meta/tools/source"
KONSOLE = b"\033P>|Konsole 26.08.1\033\\\033]11;rgb:1010/1010/1010\033\\\033[6;18;8t"
SOURCED = b"sourced Arena environment\r"
PICTURE, BARS, FACTS = b"a=T,f=100", b";7m   ", b"ROS domain"
OUTSIDE = re.compile("AI_AGENT|ARENA|CI$|NO_COLOR|VSCODE|INSTALLED")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "Arena").symlink_to(ARENA)
    (tmp_path / ".env").write_text("")
    return tmp_path


def _shell(workspace: Path, argv: list[str], typed: str, answers: bool = True, **extra: str) -> bytes:
    """What the terminal gets from a shell that is typed one line, until the environment is sourced."""
    env = {key: value for key, value in os.environ.items() if not OUTSIDE.match(key)}
    env |= {"TERM": "xterm-256color", "LANG": "C.UTF-8", "ARENA_FORK": "none", "ARENA_FORK_DOMAIN_ID": "23", "ARENA_VENV_DIR": str(workspace / "venv"), "XDG_CACHE_HOME": str(workspace), **extra}
    master, slave = pty.openpty()
    subprocess.run(["stty", "cols", "120", "rows", "30"], stdin=slave, check=True)
    shell = subprocess.Popen(["setsid", "--ctty", *argv], cwd=workspace, env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True)
    os.close(slave)
    if typed:
        os.write(master, f"{typed}; exit\n".encode())
    out, seen, end = b"", 0, time.monotonic() + 30
    while time.monotonic() < end:
        if select.select([master], [], [], 0.1)[0]:
            try:
                out += os.read(master, 65536)
            except OSError:
                break
        while asked := re.search(rb"\033\[c", out[seen:]):
            query, seen = out[seen : seen + asked.end()], seen + asked.end()
            if answers:
                os.write(master, (KONSOLE if b"[>0q" in query else b"\033_Gi=31;OK\033\\") + b"\033[?62;1;4c")
    if shell.poll() is None:
        os.killpg(shell.pid, signal.SIGKILL)
    shell.wait()
    os.close(master)
    return out


BASH = ["bash", "--norc", "-i"]
SHELLS = [BASH, pytest.param(["zsh", "-f", "-i"], marks=pytest.mark.skipif(not shutil.which("zsh"), reason="no zsh"))]


@pytest.mark.parametrize("argv", SHELLS)
def test_a_window_gets_the_picture_once(workspace: Path, argv: list[str]) -> None:
    out = _shell(workspace, argv, f"{SOURCE}; {SOURCE}; echo look=$ARENA_TERMINAL_THEME")
    assert out.count(PICTURE) == 1
    assert b"look=dark" in out
    assert out.count(FACTS) == 1
    assert out.index(FACTS) < out.index(SOURCED)


@pytest.mark.parametrize("argv", SHELLS)
def test_lines_typed_ahead_still_run(workspace: Path, argv: list[str]) -> None:
    out = _shell(workspace, argv, f"{SOURCE}\necho ke''pt $((40 + 2))")
    assert b"kept 42" in out
    assert FACTS in out


def test_a_silent_terminal_gets_the_bars_and_a_colorless_one_the_facts(workspace: Path) -> None:
    out = _shell(workspace, BASH, SOURCE, answers=False)
    assert PICTURE not in out
    assert BARS in out
    out = _shell(workspace, BASH, SOURCE, NO_COLOR="1")
    assert FACTS in out
    assert BARS not in out


@pytest.mark.parametrize(("extra", "network"), [({"ARENA_ISOLATED": "1"}, b"network isolated"), ({}, b"network lan")])
def test_the_network_of_the_container_wins_over_the_setting(workspace: Path, extra: dict[str, str], network: bytes) -> None:
    (workspace / ".env").write_text("ARENA_NET=lan\n")
    assert network in _shell(workspace, BASH, SOURCE, **extra)


@pytest.mark.parametrize("extra", [{"CI": "true"}, {"VSCODE_RESOLVING_ENVIRONMENT": "1"}, {"AI_AGENT": "x"}, {"ARENA_GREETED": "1", "ARENA_CONTAINER": "1"}])
def test_nothing_where_nobody_looks(workspace: Path, extra: dict[str, str]) -> None:
    out = _shell(workspace, BASH, SOURCE, **extra)
    assert SOURCED in out
    assert FACTS not in out


@pytest.mark.parametrize("argv", [["bash", "-i", "-c", SOURCE], ["bash", "src/Arena/_meta/tools/source"]])
def test_nothing_with_a_command_or_a_script(workspace: Path, argv: list[str]) -> None:
    assert FACTS not in _shell(workspace, argv, "")


def test_nothing_with_a_redirected_output_or_the_anon_setting(workspace: Path) -> None:
    assert FACTS not in _shell(workspace, BASH, f"{SOURCE} > out")
    assert (workspace / "out").read_bytes() == SOURCED[:-1] + b"\n"
    (workspace / ".env").write_text("ARENA_ANON=on\n")
    out = _shell(workspace, BASH, SOURCE)
    assert SOURCED in out
    assert FACTS not in out
