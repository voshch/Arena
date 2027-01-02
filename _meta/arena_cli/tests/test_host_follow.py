"""Tests for the terminal that typed a host verb: what `source arena` shows once the container under its shell is gone."""

import os
import pty
import select
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from arena_cli import host

ARENA = Path(__file__).resolve().parents[3]

ENGINE = """#!/usr/bin/env bash
case "$*" in
    compose*" exec "*)
        echo entered >> "$ENGINE_DIR/entered"
        printf '%s\\n' "$@" | sed -n 's/^ARENA_HOST_HALF=//p' > "$ENGINE_DIR/half"
        echo "in the container"
        [ "$(wc -l < "$ENGINE_DIR/entered")" -eq 1 ] || { rm -f "$ENGINE_DIR/gone"; exit 0; }
        [ "$VERB" = none ] && exit 3
        date +%s > "$ARENA_WS_DIR/.arena-host/started"
        [ "$VERB" = quick ] || touch "$ENGINE_DIR/running"
        touch "$ENGINE_DIR/gone"
        exit 137 ;;
    logs*-host) echo "step of the verb"; [ "$VERB" = long ] && { touch "$ENGINE_DIR/following"; trap 'kill $!; exit 0' INT TERM; sleep 30 & wait; }; rm -f "$ENGINE_DIR/running" ;;
    wait*) [ "$VERB" = failing ] && echo 1 || echo 0 ;;
    ps*com.docker.compose.service=arena*) echo "abc arena-ws-arena-1" ;;
    ps*arena-ws-host*) [ -e "$ENGINE_DIR/running" ] && echo helper ;;
    inspect*State.Running*) [ -e "$ENGINE_DIR/gone" ] && exit 1; echo true ;;
    inspect*State.Health*) echo "healthy running now" ;;
esac
exit 0
"""


@pytest.fixture
def terminal(tmp_path: Path):
    """Runs `source arena` in a terminal, pressing Ctrl-C once `interrupt` exists, and returns what it showed, its exit code and how often it entered a container."""

    def run(verb: str, interrupt: bool = False) -> tuple[str, int, int]:
        workspace, engine = tmp_path / "ws", tmp_path / "engine"
        arena = workspace / "src" / "Arena"
        shutil.copytree(ARENA / "_meta", arena / "_meta", ignore=shutil.ignore_patterns("tests", "__pycache__"))
        shutil.copy(ARENA / ".ros-distro", arena)
        (workspace / ".arena-host").mkdir()
        engine.mkdir()
        (engine / "docker").write_text(ENGINE)
        (engine / "docker").chmod(0o755)
        env = {"PATH": f"{engine}:{os.environ['PATH']}", "HOME": str(tmp_path), "ENGINE_DIR": str(engine), "ARENA_WS_DIR": str(workspace), "VERB": verb, "TERM": "xterm"}
        ours, theirs = pty.openpty()
        shell = subprocess.Popen(["bash", "--norc", "-i", "-c", f"set -m; . {arena}/_meta/docker/source; echo rc=$?"], env=env, stdin=theirs, stdout=theirs, stderr=theirs, start_new_session=True, preexec_fn=lambda: __import__("fcntl").ioctl(0, __import__("termios").TIOCSCTTY, 0))
        os.close(theirs)
        out, deadline = b"", time.monotonic() + 60
        while time.monotonic() < deadline:
            if interrupt and (engine / "following").exists():
                time.sleep(0.3)
                os.write(ours, b"\x03")
                interrupt = False
            if select.select([ours], [], [], 0.1)[0]:
                try:
                    chunk = os.read(ours, 65536)
                except OSError:
                    break
                out += chunk
        shell.kill()
        text = out.decode().replace("\r\n", "\n")
        code = int(text.rpartition("rc=")[2].split()[0]) if "rc=" in text else -1
        return text, code, len((engine / "entered").read_text().splitlines())

    return run


@pytest.mark.parametrize("verb", ["running", "quick"])
def test_the_terminal_follows_the_verb_that_ended_its_shell_and_enters_the_new_container(terminal, verb: str) -> None:
    text, code, entered = terminal(verb)
    assert "following it (Ctrl-C stops only the following)" in text and "step of the verb" in text
    assert (code, entered) == (0, 2)


def test_a_failed_verb_ends_at_the_prompt_with_its_log_shown(terminal) -> None:
    text, code, entered = terminal("failing")
    assert "step of the verb" in text
    assert (code, entered) == (2, 1)


def test_ctrl_c_stops_only_the_following_and_names_what_shows_it_again(terminal) -> None:
    text, code, entered = terminal("long", interrupt=True)
    assert "arena: stopped following, arena-ws-host goes on. 'source arena' shows it again, the whole log is" in text
    assert (code, entered) == (130, 1)


def test_a_shell_left_by_its_user_follows_nothing(terminal) -> None:
    text, code, entered = terminal("none")
    assert "following" not in text
    assert (code, entered) == (3, 1)


@pytest.mark.parametrize("verb", ["none", "running"])
def test_a_script_that_stops_on_errors_gets_into_the_container(tmp_path: Path, verb: str) -> None:
    workspace, engine = tmp_path / "ws", tmp_path / "engine"
    arena = workspace / "src" / "Arena"
    shutil.copytree(ARENA / "_meta", arena / "_meta", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (arena / ".ros-distro").write_text("lyrical\n")
    (workspace / ".arena-host").mkdir()
    engine.mkdir()
    (engine / "docker").write_text(ENGINE.replace("exit 3", "exit 0"))
    (engine / "docker").chmod(0o755)
    if verb == "running":
        (engine / "running").touch()
    env = {"PATH": f"{engine}:{os.environ['PATH']}", "HOME": str(tmp_path), "ENGINE_DIR": str(engine), "ARENA_WS_DIR": str(workspace), "VERB": "none"}
    script = f"set -eo pipefail; echo 'echo hi' | source {arena}/_meta/docker/source; echo installed"
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60, check=False)
    assert (done.returncode, done.stdout.splitlines()[-2:]) == (0, ["in the container", "installed"]), done.stderr


def test_the_shell_knows_whether_its_host_side_is_the_checkouts(terminal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal("none")
    arena = tmp_path / "ws" / "src" / "Arena"
    monkeypatch.setenv("ARENA_DIR", str(arena))
    monkeypatch.setenv("ARENA_CONTAINER", "1")
    monkeypatch.delenv("ARENA_FORK", raising=False)
    monkeypatch.setenv(host.HALF_ENV, (tmp_path / "engine" / "half").read_text().strip())
    assert not host.outdated_half()
    with (arena / "_meta" / "docker" / "lib").open("a") as lib:
        lib.write("# pulled\n")
    assert host.outdated_half()
    monkeypatch.setenv("ARENA_FORK", "p1")
    assert not host.outdated_half()


@pytest.mark.parametrize("skipped", ["arena.repos, rosdep", ""])
def test_what_the_update_skipped_is_the_last_line_of_a_host_verb(tmp_path: Path, skipped: str) -> None:
    workspace = tmp_path / "ws"
    arena = workspace / "src" / "Arena"
    shutil.copytree(ARENA / "_meta", arena / "_meta", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (arena / ".ros-distro").write_text("lyrical\n")
    (workspace / "build").mkdir()
    if skipped:
        note = workspace / "build" / ".update-skipped"
        note.write_text(f"{skipped}\n")
        os.utime(note, (time.time() + 60, time.time() + 60))
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ARENA_WS_DIR": str(workspace), "ARENA_HOST_HELPER": "1"}
    done = subprocess.run(["bash", str(arena / "_meta" / "docker" / "source"), "upgrade", "--clean", "--nonsense"], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    last = f"update incomplete, skipped: {skipped}" if skipped else f"arena: 'source arena upgrade --clean --nonsense' in {workspace} runs it again, the whole log is {workspace}/.arena-host/last.log"
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1] == last
    assert (workspace / ".arena-host" / "last.log").read_text().splitlines()[-1] == last
