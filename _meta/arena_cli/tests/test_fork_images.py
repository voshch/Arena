"""Tests that a fork's image commands leave the shared images alone, against a stand-in engine."""

import os
import subprocess
import sys
from pathlib import Path

META = Path(__file__).resolve().parents[2]
LIB = META / "docker" / "lib"

ENGINE = """#!/bin/sh
printf '%s\\n' "$*" >> "$ENGINE_LOG"
case "$1 $2" in
    "image inspect") for name in "$@"; do :; done; grep -qx "$name" "$ENGINE_IMAGES" && echo sha256:0f ;;
    "run --rm") case "$*" in *"-rf /forks/$ENGINE_STUCK") exit 1 ;; esac ;;
    "rmi "*) [ -z "$ENGINE_RMI_FAILS" ] || { echo "Error response from daemon: image is in use by a container" >&2; exit 1; } ;;
    *) exit 0 ;;
esac
"""


def run(tmp_path: Path, code: str, images: list[str], **env: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "docker").write_text(ENGINE)
    (bin_dir / "docker").chmod(0o755)
    log = tmp_path / "engine.log"
    log.write_text("")
    (tmp_path / "images").write_text("".join(f"{image}\n" for image in images))
    full = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "ARENA_WS_DIR": str(tmp_path / "arena_ws"),
        "HOST_ARENA_WS_DIR": str(tmp_path / "arena_ws"),
        "PYTHONPATH": str(META),
        "ENGINE_LOG": str(log),
        "ENGINE_IMAGES": str(tmp_path / "images"),
        **env,
    }
    script = 'source "$0" && "$1" -c "$2"'
    result = subprocess.run(["bash", "-c", script, str(LIB), sys.executable, code], env=full, capture_output=True, text=True, check=False)
    return result, log.read_text().splitlines()


TAG = "import os; print(os.environ['ARENA_ISAAC_TAG'])"


def test_a_fork_runs_on_its_own_isaac_tag_once_it_has_one(tmp_path: Path) -> None:
    images = ["arena_isaac:arena-arena_ws", "arena_isaac:arena-arena_ws-a"]
    assert run(tmp_path, TAG, images, ARENA_FORK="a")[0].stdout.strip() == "arena-arena_ws-a"
    assert run(tmp_path, TAG, images, ARENA_FORK="b")[0].stdout.strip() == "arena-arena_ws"
    assert run(tmp_path, TAG, images)[0].stdout.strip() == "arena-arena_ws"


def test_docker_build_and_commit_in_a_fork_write_no_image(tmp_path: Path) -> None:
    for verb, said in (("build", "not built, fork a runs on the shared image arena:arena-arena_ws"), ("commit", "not committed, fork a keeps them until 'arena fork down a'")):
        result, calls = run(tmp_path, f"from arena_cli.features import docker; docker.{verb}([])", [], ARENA_FORK="a")
        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith(said)
        assert not [call for call in calls if call.split()[0] in ("build", "commit", "compose", "tag")]


DELETE = "from arena_cli import fork; fork._delete('a', {'a': {'state': 'no container', 'kind': 'kept', 'release': 'r'}})"


def test_fork_down_drops_the_forks_own_isaac_tag(tmp_path: Path) -> None:
    result, calls = run(tmp_path, DELETE, ["arena_isaac:arena-arena_ws", "arena_isaac:arena-arena_ws-a"])
    assert result.returncode == 0, result.stderr
    assert "rmi arena_isaac:arena-arena_ws-a" in calls
    assert not [call for call in calls if call.startswith("rmi") and call != "rmi arena_isaac:arena-arena_ws-a"]
    assert "a: kept deleted" in result.stdout


def test_fork_down_goes_through_while_a_container_still_uses_the_tag(tmp_path: Path) -> None:
    result, _ = run(tmp_path, DELETE, ["arena_isaac:arena-arena_ws-a"], ENGINE_RMI_FAILS="1")
    assert result.returncode == 0, result.stderr
    assert "a: image tag arena_isaac:arena-arena_ws-a stays, a container still uses it" in result.stdout
    assert "Error response from daemon" not in result.stdout + result.stderr
    assert "a: kept deleted" in result.stdout


def test_fork_down_of_a_fork_on_the_shared_image_removes_no_tag(tmp_path: Path) -> None:
    result, calls = run(tmp_path, DELETE, ["arena_isaac:arena-arena_ws"])
    assert result.returncode == 0, result.stderr
    assert not [call for call in calls if call.startswith("rmi")]


def test_down_all_goes_on_past_a_fork_it_can_not_delete_and_names_it(tmp_path: Path) -> None:
    for name in ("a", "b", "c"):
        root = tmp_path / "arena_ws" / "build" / ".forks" / name
        root.mkdir(parents=True)
        (root / "release").write_text("r\n")
        (root / "domain").write_text("20\n")
    result, _ = run(tmp_path, "from arena_cli import fork; fork.down(['--all', '-f'])", [], ENGINE_STUCK="b")
    assert result.returncode != 0
    assert "a: pool deleted" in result.stdout
    assert "c: pool deleted" in result.stdout
    assert "b: pool deleted" not in result.stdout
    assert "b: could not delete build/.forks/b" in result.stderr
    assert result.stderr.strip().endswith("not deleted: b")


def test_a_fork_made_from_a_fork_with_its_own_isaac_image_says_it_starts_on_the_shared_one(tmp_path: Path) -> None:
    code = "from arena_cli import fork; fork._isaac_note('c', 'a'); fork._isaac_note('d', 'b'); fork._isaac_note('e', None)"
    result, _ = run(tmp_path, code, ["arena_isaac:arena-arena_ws", "arena_isaac:arena-arena_ws-a"])
    assert result.stdout.splitlines() == ["c: starts on the shared arena_isaac:arena-arena_ws, not on a's own arena_isaac:arena-arena_ws-a, 'arena feature isaac install' in c builds one of its own"]
