"""Tests for the shared install/update/uninstall verbs of the features."""

import os
import subprocess
import sys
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


@pytest.mark.parametrize(("update_rc", "also_runs"), [(0, True), (3, False)])
def test_update_installs_the_companion_after_a_good_update(tmp_path: Path, update_rc: int, also_runs: bool) -> None:
    registry = tmp_path / "installed"
    registry.write_text("demo\n")
    run = subprocess.run([sys.executable, "-c", _UPDATE, str(tmp_path), str(update_rc)], env={**os.environ, "INSTALLED": str(registry)}, check=False)
    assert run.returncode == update_rc
    assert (tmp_path / "update").exists()
    assert (tmp_path / "also").exists() is also_runs
