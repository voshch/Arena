"""arena settings anon and the anon:= key against a temporary .env."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from arena_cli.common import CLIError
from arena_cli.settings import take_anon

ARENA = Path(__file__).parents[3]


def _anon(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "ARENA_DIR": str(ARENA), "ARENA_WS_DIR": str(tmp_path), "ARENA_ENV_FILE": str(tmp_path / ".env"), "PYTHONPATH": str(ARENA / "_meta")}
    return subprocess.run([sys.executable, "-m", "arena_cli", "settings", "anon", *args], env=env, capture_output=True, text=True, check=False)


def test_the_setting_is_saved_and_a_typo_is_refused(tmp_path: Path) -> None:
    assert _anon(tmp_path, "on").returncode == 0
    assert "ARENA_ANON=on" in (tmp_path / ".env").read_text()
    assert _anon(tmp_path, "of").returncode != 0
    assert "ARENA_ANON=on" in (tmp_path / ".env").read_text()


def test_the_key_beats_the_setting_both_ways(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setenv("ARENA_DIR", str(ARENA))
    monkeypatch.delenv("ARENA_ANON", raising=False)
    assert take_anon(["0"]) == (False, ["0"])
    (tmp_path / ".env").write_text("ARENA_ANON=on\n")
    assert take_anon(["0"]) == (True, ["0"])
    assert take_anon(["0", "anon:=false"]) == (False, ["0"])
    (tmp_path / ".env").write_text("ARENA_ANON=off\n")
    assert take_anon(["anon:=true", "0"]) == (True, ["0"])
    with pytest.raises(CLIError):
        take_anon(["anon:=perhaps"])
