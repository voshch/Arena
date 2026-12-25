import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from arena_cli import build, pull

ARENA = Path(__file__).resolve().parents[3]
DISTRO = (ARENA / ".ros-distro").read_text().strip()
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", "-c", "advice.detachedHead=false"]


def git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def package(root: Path, rel: str, name: str) -> None:
    Path(root, rel).mkdir(parents=True, exist_ok=True)
    Path(root, rel, "package.xml").write_text(f"<package format='3'>\n  <name>{name}</name>\n</package>\n")


@pytest.fixture()
def overlay(tmp_path: Path) -> dict[str, Path]:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "-q")
    package(upstream, "pkg_a", "pkg_a")
    package(upstream, "pkg_b", "pkg_b")
    package(upstream, "nested/pkg_c", "pkg_c")
    package(upstream, "pkg_d", "pkg_d")
    (upstream / "pkg_d" / "COLCON_IGNORE").touch()
    (upstream / "pkg_a" / "loop.cpp").write_text("".join(f"line {i}\n" for i in range(1, 21)))
    git(upstream, "add", "-A")
    git(upstream, "commit", "-qm", "base")
    git(upstream, "tag", "-a", "1.0.0", "-m", "1.0.0")

    git(upstream, "switch", "-qc", "patched")
    (upstream / "pkg_a" / "loop.cpp").write_text((upstream / "pkg_a" / "loop.cpp").read_text().replace("line 2\n", "line 2 on the sim clock\n"))
    (upstream / "pkg_a" / "rate.hpp").write_text("rate\n")
    git(upstream, "add", "-A")
    git(upstream, "commit", "-qm", "patch")
    patch_text = git(upstream, "diff", "--binary", "1.0.0", "patched")

    git(upstream, "switch", "-q", "main")
    (upstream / "pkg_a" / "loop.cpp").write_text((upstream / "pkg_a" / "loop.cpp").read_text().replace("line 19\n", "line 19 upstream\n"))
    git(upstream, "commit", "-qam", "upstream change")
    git(upstream, "tag", "-a", "1.1.0", "-m", "1.1.0")
    (upstream / "pkg_a" / "loop.cpp").write_text((upstream / "pkg_a" / "loop.cpp").read_text().replace("line 2\n", "line 2 rewritten upstream\n"))
    git(upstream, "commit", "-qam", "conflicting change")
    git(upstream, "tag", "-a", "1.2.0", "-m", "1.2.0")

    arena = tmp_path / "arena"
    patch = arena / "_meta" / "repos" / "overlays" / "deps" / "up.patch"
    patch.parent.mkdir(parents=True)
    patch.write_text(patch_text)
    ws = tmp_path / "ws"
    clone = ws / "src" / "deps" / "up"
    clone.parent.mkdir(parents=True)
    subprocess.run([*GIT, "clone", "-q", str(upstream), str(clone)], check=True)
    return {"arena": arena, "ws": ws, "clone": clone, "patch": patch}


def ignored(clone: Path) -> set[str]:
    return {marker.parent.relative_to(clone).as_posix() for marker in clone.rglob("COLCON_IGNORE")}


def apply(overlay: dict[str, Path], release: str | None) -> dict[str, tuple[bool, str]]:
    return pull.apply_overlays(str(overlay["arena"]), str(overlay["ws"]), {"deps/up": release}, dict(os.environ))


def test_overlay_patches_maps_each_clone_to_its_patch(overlay):
    assert pull.overlay_patches(str(overlay["arena"])) == {"deps/up": overlay["patch"]}


def test_patch_lands_on_its_release_and_every_other_package_is_ignored(overlay):
    clone = overlay["clone"]
    assert apply(overlay, "1.0.0") == {"deps/up": (True, "patched onto 1.0.0")}
    assert git(clone, "rev-parse", "HEAD") == git(clone, "rev-parse", "1.0.0^{commit}")
    assert "line 2 on the sim clock\n" in (clone / "pkg_a" / "loop.cpp").read_text()
    assert (clone / "pkg_a" / "rate.hpp").read_text() == "rate\n"
    assert ignored(clone) == {"pkg_b", "nested/pkg_c", "pkg_d"}


def test_patch_is_merged_onto_a_newer_release(overlay):
    clone = overlay["clone"]
    assert apply(overlay, "1.1.0") == {"deps/up": (True, "patched onto 1.1.0")}
    loop = (clone / "pkg_a" / "loop.cpp").read_text()
    assert "line 2 on the sim clock\n" in loop
    assert "line 19 upstream\n" in loop
    assert git(clone, "rev-parse", "HEAD") == git(clone, "rev-parse", "1.1.0^{commit}")


def test_a_relative_arena_dir_finds_the_patch(overlay):
    arena = os.path.relpath(overlay["arena"])
    assert pull.apply_overlays(arena, str(overlay["ws"]), {"deps/up": "1.0.0"}, dict(os.environ)) == {"deps/up": (True, "patched onto 1.0.0")}
    assert "line 2 on the sim clock\n" in (overlay["clone"] / "pkg_a" / "loop.cpp").read_text()


def test_a_conflicting_release_leaves_a_clean_clone_to_apt(overlay):
    clone, ws = overlay["clone"], overlay["ws"]
    for base in ("build", "install"):
        (ws / base / "pkg_a").mkdir(parents=True)
    assert apply(overlay, "1.2.0") == {"deps/up": (True, "apt, the patch does not apply to 1.2.0")}
    assert git(clone, "status", "--porcelain", "--untracked-files=no") == ""
    assert not (clone / "pkg_a" / "rate.hpp").exists()
    assert ignored(clone) == {"pkg_a", "pkg_b", "nested/pkg_c", "pkg_d"}
    assert not (ws / "build" / "pkg_a").exists()
    assert not (ws / "install" / "pkg_a").exists()


def test_only_a_clone_that_carries_its_patch_counts_as_patched(overlay):
    assert pull.unpatched_overlays(apply(overlay, "1.1.0")) == []
    assert pull.unpatched_overlays(apply(overlay, "1.2.0")) == ["deps/up: apt, the patch does not apply to 1.2.0"]
    assert pull.unpatched_overlays(apply(overlay, None)) == ["deps/up: apt, no apt release"]
    shutil.rmtree(overlay["clone"])
    assert pull.unpatched_overlays(apply(overlay, "1.0.0")) == ["deps/up: no clone"]


def test_a_missing_tag_or_apt_release_leaves_the_clone_to_apt(overlay):
    clone = overlay["clone"]
    assert apply(overlay, "9.9.9") == {"deps/up": (True, "apt, no tag 9.9.9")}
    assert ignored(clone) == {"pkg_a", "pkg_b", "nested/pkg_c", "pkg_d"}
    assert apply(overlay, None) == {"deps/up": (True, "apt, no apt release")}
    assert ignored(clone) == {"pkg_a", "pkg_b", "nested/pkg_c", "pkg_d"}


def test_an_unchanged_overlay_is_left_alone(overlay):
    clone, ws = overlay["clone"], overlay["ws"]
    assert apply(overlay, "1.1.0") == {"deps/up": (True, "patched onto 1.1.0")}
    loop = clone / "pkg_a" / "loop.cpp"
    stamp = loop.stat().st_mtime_ns
    (ws / "build" / "pkg_a").mkdir(parents=True)
    assert apply(overlay, "1.1.0") == {"deps/up": (True, "patched onto 1.1.0")}
    assert loop.stat().st_mtime_ns == stamp
    assert (ws / "build" / "pkg_a").is_dir()


def test_a_new_release_takes_the_old_patch_off_first(overlay):
    clone = overlay["clone"]
    assert apply(overlay, "1.0.0") == {"deps/up": (True, "patched onto 1.0.0")}
    assert apply(overlay, "1.1.0") == {"deps/up": (True, "patched onto 1.1.0")}
    loop = (clone / "pkg_a" / "loop.cpp").read_text()
    assert loop.count("on the sim clock") == 1
    assert "line 19 upstream\n" in loop
    assert git(clone, "rev-parse", "HEAD") == git(clone, "rev-parse", "1.1.0^{commit}")


def test_a_changed_patch_is_reapplied(overlay):
    clone, patch = overlay["clone"], overlay["patch"]
    assert apply(overlay, "1.0.0") == {"deps/up": (True, "patched onto 1.0.0")}
    patch.write_text(patch.read_text().replace("line 2 on the sim clock", "line 2 on the node clock"))
    assert apply(overlay, "1.0.0") == {"deps/up": (True, "patched onto 1.0.0")}
    loop = (clone / "pkg_a" / "loop.cpp").read_text()
    assert "line 2 on the node clock\n" in loop
    assert "sim clock" not in loop


def test_a_release_after_a_fallback_builds_the_patched_package_again(overlay):
    clone = overlay["clone"]
    assert apply(overlay, "1.2.0") == {"deps/up": (True, "apt, the patch does not apply to 1.2.0")}
    assert apply(overlay, "1.1.0") == {"deps/up": (True, "patched onto 1.1.0")}
    assert ignored(clone) == {"pkg_b", "nested/pkg_c", "pkg_d"}


def test_an_upstream_colcon_ignore_survives_every_transition(overlay):
    clone = overlay["clone"]
    for release in ("1.0.0", "1.2.0", "1.1.0", None, "1.0.0"):
        apply(overlay, release)
        assert (clone / "pkg_d" / "COLCON_IGNORE").exists()
    assert git(clone, "status", "--porcelain", "--", "pkg_d") == ""


def test_a_missing_clone_is_left_to_apt(overlay):
    shutil.rmtree(overlay["clone"])
    assert apply(overlay, "1.0.0") == {"deps/up": (False, "no clone")}


def test_a_patch_edited_in_the_clone_fails_and_leaves_the_clone_to_apt(overlay):
    clone = overlay["clone"]
    apply(overlay, "1.0.0")
    loop = clone / "pkg_a" / "loop.cpp"
    loop.write_text(loop.read_text().replace("line 2 on the sim clock\n", "line 2 edited by hand\n"))
    assert apply(overlay, "1.0.0") == {"deps/up": (False, "apt, the previous patch did not come off")}
    assert ignored(clone) == {"pkg_a", "pkg_b", "nested/pkg_c", "pkg_d"}


def test_overlay_releases_follow_the_apt_release_of_a_patched_package(overlay):
    installed = subprocess.run(["dpkg-query", "-W", "-f", "${Version}", f"ros-{DISTRO}-nav2-controller"], capture_output=True, text=True, check=False)
    if installed.returncode:
        pytest.skip(f"ros-{DISTRO}-nav2-controller is not installed")
    package(overlay["clone"], "pkg_a", "nav2_controller")
    upstream_version = installed.stdout.split(":", 1)[-1].rsplit("-", 1)[0]
    releases = pull.overlay_releases(str(overlay["arena"]), str(overlay["ws"] / "src"), DISTRO, dict(os.environ))
    assert releases == {"deps/up": upstream_version}


def test_overlay_releases_are_none_when_apt_knows_no_patched_package(overlay):
    assert pull.overlay_releases(str(overlay["arena"]), str(overlay["ws"] / "src"), DISTRO, dict(os.environ)) == {"deps/up": None}


def test_overlay_releases_fall_back_to_the_version_overlays_repos_pins(overlay):
    clone = overlay["clone"]
    (overlay["arena"] / "_meta" / "repos" / "overlays.repos").write_text("repositories:\n  deps/up:\n    type: git\n    url: unused\n    version: 1.1.0\n")
    releases = pull.overlay_releases(str(overlay["arena"]), str(overlay["ws"] / "src"), DISTRO, dict(os.environ))
    assert releases == {"deps/up": "1.1.0"}
    assert pull.apply_overlays(str(overlay["arena"]), str(overlay["ws"]), releases, dict(os.environ)) == {"deps/up": (True, "patched onto 1.1.0")}
    assert git(clone, "rev-parse", "HEAD") == git(clone, "rev-parse", "1.1.0^{commit}")
    assert ignored(clone) == {"pkg_b", "nested/pkg_c", "pkg_d"}


def test_every_overlay_patch_has_its_clone_pinned_in_overlays_repos():
    assert set(pull.overlay_patches(str(ARENA))) <= set(pull.overlay_pins(str(ARENA)))


def test_apt_release_is_none_for_an_unknown_package():
    assert pull._apt_release("arena-no-such-package-anywhere", dict(os.environ)) is None


def test_a_failed_tag_fetch_is_a_failed_step(overlay):
    clone = overlay["clone"]
    git(clone, "remote", "set-url", "origin", str(overlay["ws"] / "gone"))
    assert apply(overlay, "9.9.9") == {"deps/up": (False, "apt, the fetch of 9.9.9 failed")}
    assert ignored(clone) == {"pkg_a", "pkg_b", "nested/pkg_c", "pkg_d"}


def test_a_clone_that_is_no_checkout_fails_and_is_left_untouched(overlay):
    clone = overlay["clone"]
    shutil.rmtree(clone / ".git")
    before = sorted(path.relative_to(clone).as_posix() for path in clone.rglob("*"))
    assert apply(overlay, "1.0.0") == {"deps/up": (False, "no git checkout")}
    assert sorted(path.relative_to(clone).as_posix() for path in clone.rglob("*")) == before


def test_a_clone_reset_by_hand_is_patched_again(overlay):
    clone = overlay["clone"]
    apply(overlay, "1.0.0")
    loop = clone / "pkg_a" / "loop.cpp"
    loop.write_text(loop.read_text().replace("line 2 on the sim clock\n", "line 2 edited by hand\n"))
    assert apply(overlay, "1.0.0") == {"deps/up": (False, "apt, the previous patch did not come off")}
    git(clone, "reset", "-q", "--hard")
    assert apply(overlay, "1.0.0") == {"deps/up": (True, "patched onto 1.0.0")}
    assert "line 2 on the sim clock\n" in loop.read_text()
    assert ignored(clone) == {"pkg_b", "nested/pkg_c", "pkg_d"}


def test_an_apply_interrupted_after_its_state_was_written_is_patched_again(overlay):
    clone = overlay["clone"]
    git(clone, "checkout", "-q", "--detach", "1.0.0")
    (clone / ".git" / "arena-overlay.patch").write_text(overlay["patch"].read_text())
    assert apply(overlay, "1.0.0") == {"deps/up": (True, "patched onto 1.0.0")}
    assert (clone / "pkg_a" / "loop.cpp").read_text().count("on the sim clock") == 1


def test_overlay_builds_skip_the_tests_of_the_patched_packages(overlay, tmp_path):
    metas = build.overlay_metas(str(overlay["arena"]), str(overlay["ws"] / "src"), str(tmp_path / "build"))
    assert metas[0] == "--metas" and metas[-1] == str(tmp_path / "build" / "arena-overlays.meta")
    assert json.loads(Path(metas[-1]).read_text()) == {"names": {"pkg_a": {"cmake-args": ["-DBUILD_TESTING=OFF"]}}}
    assert build.overlay_metas(str(tmp_path / "no-arena"), str(overlay["ws"] / "src"), str(tmp_path / "build")) == []
