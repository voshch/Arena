"""arena settings overview against a temporary .env."""

import os
import subprocess
import sys
from pathlib import Path

ARENA = Path(__file__).parents[3]


def _overview(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "ARENA_DIR": str(ARENA), "ARENA_WS_DIR": str(tmp_path), "ARENA_ENV_FILE": str(tmp_path / ".env"), "PYTHONPATH": str(ARENA / "_meta")}
    return subprocess.run([sys.executable, "-m", "arena_cli", "settings", "overview", *args], env=env, capture_output=True, text=True, check=False)


def test_the_setting_is_saved_and_a_typo_is_refused(tmp_path: Path) -> None:
    assert "on" in _overview(tmp_path).stdout
    assert _overview(tmp_path, "off").returncode == 0
    assert "ARENA_OVERVIEW=off" in (tmp_path / ".env").read_text()
    assert _overview(tmp_path, "of").returncode != 0
    assert "ARENA_OVERVIEW=off" in (tmp_path / ".env").read_text()
