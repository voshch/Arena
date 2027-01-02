"""Tests for the clean log of a host verb, on output recorded from a real upgrade."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from arena_cli import hostlog

META = Path(__file__).resolve().parents[2]

UV = (
    "Resolved 357 packages in 5.07s\n"
    "\x1b[37m\u280b\x1b[0m \x1b[2mPreparing packages...\x1b[0m (0/291)\r"
    "\x1b[2K\x1b[1B\n\x1b[2K\x1b[22A\x1b[37m\u2819\x1b[0m \x1b[2mPreparing packages...\x1b[0m (272/291)   \x1b[2mcontourpy  \x1b[0m 15.78 KiB/375.83 KiB\n"
    "\x1b[2K\x1b[23A\x1b[1mPrepared \x1b[1m291 packages\x1b[0m in 3m 31s\n"
)
BUILD = "#9 [base 2/6] RUN apt-get update\n#9 42.50 Unpacking python3-joblib (1.5.2-1) ...\r\n#9 DONE 53.7s\n\n#9 [base 2/6] RUN apt-get update\n#9 ERROR: process did not complete\n"


def _run(tmp_path: Path, text: str) -> tuple[list[str], list[str]]:
    log = tmp_path / "last.log"
    shown = subprocess.run([sys.executable, "-m", "arena_cli.hostlog", str(log)], input=text.encode(), env={**os.environ, "PYTHONPATH": str(META)}, capture_output=True, check=True).stdout
    return shown.decode().splitlines(), log.read_text().splitlines()


def test_progress_bars_leave_only_their_results(tmp_path: Path) -> None:
    shown, kept = _run(tmp_path, UV)
    assert shown == kept == ["Resolved 357 packages in 5.07s", "Prepared 291 packages in 3m 31s"]


def test_package_lines_of_a_build_step_are_in_the_file_and_not_shown(tmp_path: Path) -> None:
    shown, kept = _run(tmp_path, BUILD)
    assert shown == ["#9 [base 2/6] RUN apt-get update", "#9 DONE 53.7s", "#9 ERROR: process did not complete"]
    assert "#9 42.50 Unpacking python3-joblib (1.5.2-1) ..." in kept


@pytest.mark.parametrize("line", ["E: Unable to locate package foo", "error: Failed to build `torch`", "Failed   <<< nav2 [1.2s, exited with code 2]", "  kept of jazzy: the image arena:x-jazzy", "fatal: could not read from remote"])
def test_results_and_errors_are_shown(tmp_path: Path, line: str) -> None:
    assert _run(tmp_path, f"{line}\n")[0] == [line]


@pytest.mark.parametrize(("result", "seen"), [("Finished <<< hunav [45.3s]", False), ("Failed   <<< hunav [3.1s, exited with code 2]", True)])
def test_what_a_package_wrote_to_stderr_is_shown_only_when_it_did_not_finish(tmp_path: Path, result: str, seen: bool) -> None:
    block = ["--- stderr: hunav", "bt_node.cpp:552:49: warning: unused parameter", "", "---"]
    shown, kept = _run(tmp_path, "\n".join(["Starting >>> hunav", *block, result, ""]))
    assert kept == ["Starting >>> hunav", *block, result]
    assert shown == (kept if seen else ["Starting >>> hunav", result])


def test_a_last_line_without_a_newline_is_kept(tmp_path: Path) -> None:
    assert _run(tmp_path, "one\ntwo") == (["one", "two"], ["one", "two"])


def test_a_silent_step_says_that_it_runs_and_what_it_is_at(capsys: pytest.CaptureFixture[str]) -> None:
    log = hostlog.Log(None, 0.0)
    log.line("Resolved 357 packages in 5.07s", 10.0)
    log.line("\x1b[1A\x1b[2K\u2819 Preparing packages... (272/291)", 10.0)
    log.beat(10.5)
    log.beat(95.0)
    log.beat(96.0)
    assert capsys.readouterr().out == "Resolved 357 packages in 5.07s\n[1 min 35 s] Preparing packages... (272/291) (1 min 25 s)\n"


def test_a_silent_step_without_progress_names_the_last_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = hostlog.Log((tmp_path / "last.log").open("a"), 0.0)
    log.line("committing container abc to image arena:x...", 0.0)
    log.line("a" * 64, 1.0)
    log.beat(6.0)
    assert capsys.readouterr().out.splitlines()[-1] == "[6 s] still running, last: committing container abc to image arena:x... (6 s)"


def test_a_build_shows_one_status_line_that_its_result_replaces(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = hostlog.Log((tmp_path / "last.log").open("a"), 0.0)
    log.line("Starting >>> gz-sim", 0.0)
    for tenth in range(10, 700):
        log.line(f"\r    \r[{tenth / 10}s] [0/1 complete] [gz-sim:build {tenth // 10}% - {tenth / 10}s]", tenth / 10)
        log.beat(tenth / 10)
    log.line("\r     \rFinished <<< gz-sim [1min 10s]", 70.0)
    shown = capsys.readouterr().out.split("\n")
    assert shown[1] == "[1 s] building gz-sim 1% (1s), 0 of 1 packages done"
    assert shown[2] == f"{hostlog.REPLACE}[2 s] building gz-sim 2% (2s), 0 of 1 packages done"
    assert shown[-2] == f"{hostlog.REPLACE}Finished <<< gz-sim [1min 10s]"
    kept = (tmp_path / "last.log").read_text().splitlines()
    assert [line.partition("(")[0] for line in kept] == ["Starting >>> gz-sim", "[30 s] building gz-sim 30% ", "[1 min 0 s] building gz-sim 60% ", "Finished <<< gz-sim [1min 10s]"]


def test_a_command_gets_a_terminal_and_its_bars_pass_through_a_second_log_unchanged(tmp_path: Path) -> None:
    script = "import sys, time; print('tty', sys.stdout.isatty(), flush=True)\nfor n in range(25): print(f'\\r[{n}.0s] [0/1 complete] [a:build {n}% - {n}.0s]', end='', flush=True); time.sleep(0.1)\nprint('\\r   \\rdone'); sys.exit(3)"
    command = [sys.executable, "-m", "arena_cli.hostlog"]
    env = {**os.environ, "PYTHONPATH": str(META)}
    inner = subprocess.run([*command, "--run", sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert inner.returncode == 3
    lines = inner.stdout.split("\n")
    assert lines[0] == "tty True" and "building a " in lines[1] and lines[-2] == f"{hostlog.REPLACE}done"
    _, kept = _run(tmp_path, inner.stdout)
    assert kept == ["tty True", "done"]


def test_the_progress_is_in_the_file_every_half_minute_also_while_packages_finish(tmp_path: Path) -> None:
    log = hostlog.Log((tmp_path / "last.log").open("a"), 0.0)
    for second in range(95):
        log.line(f"\r[{second}.0s] [{second}/99 complete] [a{second}:build - 1.0s]", second)
        log.beat(second)
        log.line(f"\r   \rFinished <<< a{second} [1.0s]", second)
    kept = (tmp_path / "last.log").read_text().splitlines()
    assert [line.partition("]")[0] for line in kept if "packages done" in line] == ["[30 s", "[1 min 0 s", "[1 min 30 s"]
    assert len(kept) == 95 + 3


def test_rows_with_a_spinner_are_the_status_until_their_result_takes_their_place(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = hostlog.Log((tmp_path / "last.log").open("a"), 0.0)
    log.line("flatsim          [OK]", 0.0)
    log.line("launch flatsim   [\u280b] starting (0s)", 0.0)
    log.beat(1.0)
    log.line("\x1b[1A\x1b[2Klaunch flatsim   [\u2819] downloading assets (5s)", 5.0)
    log.beat(5.0)
    log.line("\x1b[1A\x1b[2Klaunch flatsim   [OK]", 6.0)
    assert capsys.readouterr().out.splitlines() == [
        "flatsim          [OK]",
        "[1 s] launch flatsim starting (0s)",
        f"{hostlog.REPLACE}[5 s] launch flatsim downloading assets (5s)",
        f"{hostlog.REPLACE}launch flatsim   [OK]",
    ]
    assert (tmp_path / "last.log").read_text().splitlines() == ["flatsim          [OK]", "launch flatsim   [OK]"]
