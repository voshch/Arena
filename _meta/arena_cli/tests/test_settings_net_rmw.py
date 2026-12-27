"""arena settings net and rmw against a temporary .env, outside any container engine."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).parents[3]


def _settings(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "ARENA_DIR": str(ARENA),
        "ARENA_WS_DIR": str(tmp_path),
        "ARENA_ENV_FILE": str(tmp_path / ".env"),
        "ARENA_CONTAINER": "1",
        "PYTHONPATH": os.pathsep.join([str(ARENA / "_meta"), os.environ.get("PYTHONPATH", "")]),
    }
    env.pop("ARENA_NET", None)
    env.pop("ARENA_RMW", None)
    return subprocess.run([sys.executable, "-m", "arena_cli", "settings", *args], env=env, capture_output=True, text=True, check=False)


def _rows(out: str) -> dict[str, str]:
    return {key: value.strip() for key, _, value in (line.partition(":") for line in out.splitlines() if ":" in line and not line.startswith("set it"))}


@pytest.mark.parametrize(("verb", "default", "other"), [("net", "isolated", "local|lan"), ("rmw", "fastrtps", "cyclonedds")])
def test_bare_verb_shows_the_default_and_the_values(tmp_path: Path, verb: str, default: str, other: str) -> None:
    done = _settings(tmp_path, verb)
    assert done.returncode == 0, done.stderr
    assert _rows(done.stdout) == {verb: default, "source": "default"}
    assert done.stdout.splitlines()[-1] == f"set it with 'arena settings {verb} {default}|{other}'"


@pytest.mark.parametrize(("verb", "key", "value"), [("net", "ARENA_NET", "lan"), ("rmw", "ARENA_RMW", "cyclonedds")])
def test_setting_persists_in_the_env_file(tmp_path: Path, verb: str, key: str, value: str) -> None:
    done = _settings(tmp_path, verb, value)
    assert done.returncode == 0, done.stderr
    assert f"{key}={value}" in (tmp_path / ".env").read_text().splitlines()
    assert _rows(done.stdout)[verb] == value
    assert _rows(_settings(tmp_path, verb).stdout)[verb] == value


def test_unknown_rmw_argument_names_the_values(tmp_path: Path) -> None:
    done = _settings(tmp_path, "rmw", "zenoh")
    assert done.returncode != 0
    assert "expected one of: fastrtps, cyclonedds" in done.stderr
    assert not (tmp_path / ".env").exists()


def test_unrecognized_env_value_counts_as_the_default(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("ARENA_RMW=zenoh\n")
    rows = _rows(_settings(tmp_path, "rmw").stdout)
    assert rows["rmw"] == "fastrtps"
    assert rows["warning"] == "'zenoh' is not a recognized value, so it counts as fastrtps"
