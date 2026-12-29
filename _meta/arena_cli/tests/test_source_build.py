"""Tests for the environment `arena build` and `arena rebuild` run in."""

import shutil
import subprocess
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[3]
SOURCE = ARENA / "_meta" / "tools" / "source"
CLI = '#!/bin/sh\n[ "$3" = "$VERB" ] && echo "$CMAKE_PREFIX_PATH" > "$SEEN"\nexit 0\n'


@pytest.mark.parametrize("verb", ["build", "rebuild"])
def test_a_build_sees_the_packages_installed_since_the_shell_was_set_up(tmp_path: Path, verb: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("realpath", "cat", "sh"):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    cli = bin_dir / "python3"
    cli.write_text(CLI)
    cli.chmod(0o755)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "Arena").symlink_to(ARENA)
    install = tmp_path / "install"
    install.mkdir()
    setup = install / "local_setup.bash"
    setup.write_text("export CMAKE_PREFIX_PATH=/before\n")
    seen = tmp_path / "seen"
    env = {"PATH": str(bin_dir), "HOME": str(tmp_path), "ARENA_WS_DIR": str(tmp_path), "ARENA_ROS_DISTRO": "none", "ARENA_VENV_DIR": str(tmp_path / "venv"), "VERB": verb, "SEEN": str(seen)}
    script = f'source "$0" > /dev/null 2>&1; echo "export CMAKE_PREFIX_PATH=/before:/installed" > "{setup}"; arena {verb} some_package'
    subprocess.run([shutil.which("bash") or "bash", "-c", script, str(SOURCE)], env=env, capture_output=True, text=True, check=True, cwd=tmp_path)
    assert seen.read_text() == "/before:/installed\n"
