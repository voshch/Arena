"""Tests for the shared install/update/uninstall verbs of the features."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_UPDATE = """
import sys
from pathlib import Path
from arena_cli.features import lifecycle_verbs
marks, rc = Path(sys.argv[1]), int(sys.argv[2])
verbs = {v.name: v for v in lifecycle_verbs("demo", lambda: marks.joinpath("update").touch() or rc, also=lambda: marks.joinpath("also").touch() or 0)}
verbs["update"].run([])
"""


@pytest.mark.parametrize(("update_rc", "also_runs"), [(0, True), (3, True), (1, False)])
def test_update_installs_the_companion_after_a_good_update(tmp_path: Path, update_rc: int, also_runs: bool) -> None:
    registry = tmp_path / "installed"
    registry.write_text("demo\n")
    run = subprocess.run([sys.executable, "-c", _UPDATE, str(tmp_path), str(update_rc)], env={**os.environ, "INSTALLED": str(registry)}, check=False)
    assert run.returncode == update_rc
    assert (tmp_path / "update").exists()
    assert (tmp_path / "also").exists() is also_runs


_UNINSTALL = """
from arena_cli.common import CLIError
from arena_cli.features import lifecycle_verbs
verbs = {v.name: v for v in lifecycle_verbs("demo", lambda: 0, required_by=("sim_a", "sim_b"))}
try:
    verbs["uninstall"].run([])
except CLIError as e:
    raise SystemExit(str(e))
"""


@pytest.mark.parametrize(
    ("registered", "kept", "message"),
    [
        ("demo\nsim_b\n", True, "demo is needed by sim_b and stays installed, first run 'arena feature sim_b uninstall'"),
        ("sim_a\ndemo\nsim_b\n", True, "'arena feature sim_a uninstall' and 'arena feature sim_b uninstall'"),
        ("other\ndemo\n", False, ""),
    ],
)
def test_uninstall_refuses_while_a_dependent_feature_is_installed(tmp_path: Path, registered: str, kept: bool, message: str) -> None:
    registry = tmp_path / "installed"
    registry.write_text(registered)
    run = subprocess.run([sys.executable, "-c", _UNINSTALL], env={**os.environ, "INSTALLED": str(registry)}, capture_output=True, text=True, check=False)
    assert (run.returncode != 0) is kept
    assert message in run.stderr
    assert ("demo" in registry.read_text().split()) is kept


_SLOW = """
import sys, time
from pathlib import Path
from arena_cli.features import lifecycle_verbs
marks, verb = Path(sys.argv[1]), sys.argv[2]
def update():
    with marks.joinpath("updates").open("a") as f:
        f.write("x")
    if sys.argv[3] == "raise":
        raise OSError("no space left")
    if sys.argv[3] == "wait":
        time.sleep(60)
    return 0
verbs = {v.name: v for v in lifecycle_verbs("demo", update)}
verbs[verb].run([])
"""


def _slow(tmp_path: Path, verb: str, how: str) -> subprocess.Popen[str]:
    env = {**os.environ, "INSTALLED": str(tmp_path / "installed"), "ARENA_DIR": str(tmp_path)}
    return subprocess.Popen([sys.executable, "-c", _SLOW, str(tmp_path), verb, how], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.parametrize(("stop", "registered"), [(signal.SIGINT, False), (signal.SIGHUP, True), (signal.SIGKILL, True), (None, False)])
def test_an_install_that_stopped_half_way_goes_on_when_called_again(tmp_path: Path, stop: signal.Signals | None, registered: bool) -> None:
    first = _slow(tmp_path, "install", "raise" if stop is None else "wait")
    if stop is not None:
        deadline = time.monotonic() + 20
        while not (tmp_path / "updates").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (tmp_path / "installed").read_text() == "demo\n"
        first.send_signal(stop)
    first.communicate(timeout=20)
    assert first.returncode != 0
    assert ((tmp_path / "installed").read_text() == "demo\n") is registered

    out, _ = _slow(tmp_path, "install", "finish").communicate(timeout=20)
    assert "Installed demo successfully." in out
    assert (tmp_path / "updates").read_text() == "xx"
    out, _ = _slow(tmp_path, "install", "finish").communicate(timeout=20)
    assert "demo is already installed." in out
    assert (tmp_path / "updates").read_text() == "xx"


@pytest.mark.parametrize("verb", ["install", "update", "uninstall"])
def test_a_feature_another_process_is_installing_is_left_alone(tmp_path: Path, verb: str) -> None:
    first = _slow(tmp_path, "install", "wait")
    deadline = time.monotonic() + 20
    while not (tmp_path / "updates").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    second = _slow(tmp_path, verb, "finish")
    _, err = second.communicate(timeout=20)
    held = (tmp_path / "installed").read_text(), (tmp_path / "updates").read_text()
    first.kill()
    first.communicate(timeout=20)
    assert second.returncode != 0
    assert "another terminal is installing, updating or uninstalling demo" in err
    assert held == ("demo\n", "x")


@pytest.mark.parametrize(("verb", "left"), [("install", "demo\n"), ("update", "demo\n"), ("uninstall", "")])
def test_an_uninstall_that_stopped_half_way_can_be_finished_or_taken_back(tmp_path: Path, verb: str, left: str) -> None:
    (tmp_path / "installed").write_text("demo\n")
    (tmp_path / "installed.unfinished").write_text("demo\n")
    run = _slow(tmp_path, verb, "finish")
    run.communicate(timeout=20)
    assert run.returncode == 0
    assert (tmp_path / "installed").read_text() == left
    assert (tmp_path / "installed.unfinished").read_text() == ""
