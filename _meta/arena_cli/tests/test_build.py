"""Tests for the staleness test and the package selection of arena build and rebuild."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from arena_cli.build import SOURCE_STATE, Workspace, _changed_build_type, _list_packages, _remember_sources, _selects_packages, _source_state, _stale, build_main, prune_dangling_links, require_built_interfaces, stale_interfaces, stale_launch_interfaces, tree_workspace
from arena_cli.cli import _select_args
from arena_cli.common import UNBUILT, CLIError


def _touch_tree(root: Path, mtime: float) -> None:
    for path in [root, *root.rglob("*")]:
        os.utime(path, (mtime, mtime))


def _package(tmp_path: Path, name: str, rc: str = "0") -> tuple[Workspace, Path]:
    src = tmp_path / "src" / name
    src.mkdir(parents=True)
    (src / "package.xml").write_text("")
    build = tmp_path / "build" / name
    build.mkdir(parents=True)
    (build / "colcon_build.rc").write_text(rc)
    share = tmp_path / "install" / name / "share" / name
    share.mkdir(parents=True)
    (share / "package.xml").write_text("")
    return Workspace([], [], str(tmp_path / "build"), str(tmp_path / "install")), src


def _build(ws: Workspace, name: str, src: Path, at: float) -> None:
    """A successful arena build of the package at that time, on its source as it stands."""
    since = int(at * 1e9)
    state = _source_state(str(src))
    rc = Path(ws.build_base, name, "colcon_build.rc")
    rc.write_text("0")
    os.utime(rc, (at, at))
    _remember_sources(ws, {name: state}, since)


def test_stale_skips_a_package_built_after_its_source(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "fresh")
    _touch_tree(src, 1_000)
    _build(ws, "fresh", src, 2_000)
    assert _stale(f"fresh\t{src}\t(ros.ament_python)\n", ws) == []


def test_stale_flags_a_source_edited_after_its_build(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "edited")
    _touch_tree(src, 1_000)
    _build(ws, "edited", src, 2_000)
    os.utime(src / "package.xml", (3_000, 3_000))
    assert _stale(f"edited\t{src}\t(ros.ament_cmake)\n", ws) == [("edited", "ros.ament_cmake")]


def test_stale_flags_a_source_file_added_before_a_launch_wrote_into_the_install_tree(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "launched")
    _touch_tree(src, 1_000)
    _build(ws, "launched", src, 2_000)
    (src / "render_engine.sdf").write_text("<sdf/>")
    os.utime(src / "render_engine.sdf", (3_000, 3_000))
    staging = tmp_path / "install" / "launched" / "share" / "staging"
    staging.mkdir()
    (staging / "deps").write_text("launched\n")
    assert _stale(f"launched\t{src}\t(ros.ament_cmake)\n", ws) == [("launched", "ros.ament_cmake")]


def test_stale_flags_a_source_edited_while_its_build_ran(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "raced")
    _touch_tree(src, 1_000)
    before = _source_state(str(src))
    os.utime(src / "package.xml", (2_500, 2_500))
    rc = tmp_path / "build" / "raced" / "colcon_build.rc"
    os.utime(rc, (3_000, 3_000))
    _remember_sources(ws, {"raced": before}, int(2_000 * 1e9))
    assert _stale(f"raced\t{src}\t(ros.ament_cmake)\n", ws) == [("raced", "ros.ament_cmake")]


def test_stale_flags_a_failed_last_build(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "failed", rc="1")
    _touch_tree(src, 1_000)
    os.utime(tmp_path / "build" / "failed" / "colcon_build.rc", (2_000, 2_000))
    assert _stale(f"failed\t{src}\t(ros.ament_python)\n", ws) == [("failed", "ros.ament_python")]


def test_a_failed_build_records_no_source_state(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "broken", rc="1")
    _remember_sources(ws, {"broken": _source_state(str(src))}, 0)
    assert not (tmp_path / "build" / "broken" / SOURCE_STATE).exists()


def test_a_package_the_build_left_alone_keeps_its_source_state(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "untouched")
    _touch_tree(src, 1_000)
    _build(ws, "untouched", src, 2_000)
    recorded = (tmp_path / "build" / "untouched" / SOURCE_STATE).read_text()
    os.utime(src / "package.xml", (3_000, 3_000))
    _remember_sources(ws, {"untouched": _source_state(str(src))}, int(4_000 * 1e9))
    assert (tmp_path / "build" / "untouched" / SOURCE_STATE).read_text() == recorded


def test_stale_ignores_a_pycache_written_into_the_source_after_its_build(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "imported")
    _touch_tree(src, 1_000)
    _build(ws, "imported", src, 2_000)
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "mod.cpython-312.pyc").write_text("")
    assert _stale(f"imported\t{src}\t(ros.ament_python)\n", ws) == []


def test_stale_flags_a_source_file_deleted_after_its_build(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "pruned")
    (src / "gone.py").write_text("")
    _touch_tree(src, 1_000)
    _build(ws, "pruned", src, 2_000)
    (src / "gone.py").unlink()
    assert _stale(f"pruned\t{src}\t(ros.ament_python)\n", ws) == [("pruned", "ros.ament_python")]


def test_stale_skips_a_snapshot_whose_folders_and_links_carry_new_times_and_a_file_an_older_one(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "frozen")
    (src / "launch").mkdir()
    (src / "launch" / "run.launch.py").write_text("")
    (src / "link").symlink_to("launch/run.launch.py")
    _touch_tree(src, 1_000)
    _build(ws, "frozen", src, 2_000)
    copy = tmp_path / "fork" / "src" / "frozen"
    shutil.copytree(src, copy, symlinks=True)
    for folder in [copy, *(path for path in copy.rglob("*") if path.is_dir())]:
        os.utime(folder, (5_000, 5_000))
    os.utime(copy / "launch" / "run.launch.py", (500, 500))
    assert _stale(f"frozen\t{copy}\t(ros.ament_python)\n", ws) == []


def test_stale_flags_a_source_state_it_cannot_read(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "garbled")
    _touch_tree(src, 1_000)
    _build(ws, "garbled", src, 2_000)
    (tmp_path / "build" / "garbled" / SOURCE_STATE).write_text("0123abcd\n")
    assert _stale(f"garbled\t{src}\t(ros.ament_python)\n", ws) == [("garbled", "ros.ament_python")]


def test_stale_goes_by_the_time_of_a_build_that_recorded_no_source_state(tmp_path: Path) -> None:
    ws, src = _package(tmp_path, "older")
    _touch_tree(src, 1_000)
    os.utime(tmp_path / "build" / "older" / "colcon_build.rc", (2_000, 2_000))
    os.utime(src, (5_000, 5_000))
    row = f"older\t{src}\t(ros.ament_python)\n"
    assert _stale(row, ws) == []
    os.utime(src / "package.xml", (3_000, 3_000))
    assert _stale(row, ws) == [("older", "ros.ament_python")]


def test_stale_flags_a_never_built_package(tmp_path: Path) -> None:
    ws = Workspace([], [], str(tmp_path / "build"), str(tmp_path / "install"))
    assert _stale(f"new\t{tmp_path}\t(ros.ament_python)\n\n", ws) == [("new", "ros.ament_python")]


def test_select_args_cleans_named_packages_and_builds_dependents() -> None:
    assert _select_args(["foo", "bar"]) == ["--packages-select", "foo", "bar"]
    assert _select_args(["foo", "bar"], above=True) == ["--packages-above", "foo", "bar"]


def test_select_args_keeps_explicit_flags() -> None:
    assert _select_args(["--packages-select-regex", "arena_.*"], above=True) == ["--packages-select-regex", "arena_.*"]


def test_skip_and_ignore_filters_keep_the_stale_package_selection() -> None:
    assert not _selects_packages(["--packages-skip-regex", "arena_planners_.*", "--packages-ignore", "foo", "--cmake-force-configure"])
    assert _selects_packages(["--packages-skip", "foo", "--packages-select", "bar"])
    assert _selects_packages(["--packages-up-to", "bar"])


def test_changed_build_type_flags_cmake_leftovers_of_a_python_package(tmp_path: Path) -> None:
    (tmp_path / "CMakeCache.txt").write_text("")
    assert _changed_build_type(str(tmp_path), "ros.ament_python")
    assert not _changed_build_type(str(tmp_path), "ros.ament_cmake")


def test_changed_build_type_flags_python_leftovers_of_a_cmake_package(tmp_path: Path) -> None:
    (tmp_path / "colcon_command_prefix_setup_py.sh").write_text("")
    assert _changed_build_type(str(tmp_path), "ros.ament_cmake")
    assert not _changed_build_type(str(tmp_path), "ros.ament_python")


def test_prune_dangling_links_removes_links_to_deleted_sources_and_the_dirs_they_leave_empty(tmp_path: Path) -> None:
    src = tmp_path / "src" / "robots"
    (src / "plus").mkdir(parents=True)
    (src / "plus" / "preset.yaml").write_text("")
    (tmp_path / "elsewhere").mkdir()
    share = tmp_path / "install" / "robots" / "share" / "robots" / "plus"
    (share / "caps").mkdir(parents=True)
    (share / "preset.yaml").symlink_to(src / "plus" / "preset.yaml")
    (share / "control.yaml").symlink_to(src / "plus" / "control.yaml")
    (share / "caps" / "mobile.yaml").symlink_to(src / "plus" / "caps" / "mobile.yaml")
    (share / "outside.yaml").symlink_to(tmp_path / "elsewhere" / "gone.yaml")
    (share / "kept").mkdir()
    ws = Workspace([str(tmp_path / "src")], [], str(tmp_path / "build"), str(tmp_path / "install"))

    assert prune_dangling_links(ws) == {"robots": 2}
    assert sorted(path.name for path in share.iterdir()) == ["kept", "outside.yaml", "preset.yaml"]
    assert prune_dangling_links(ws) == {}


def test_prune_dangling_links_removes_links_whose_chain_through_the_build_folder_ends_at_nothing(tmp_path: Path) -> None:
    src = tmp_path / "src" / "bringup" / "configs"
    src.mkdir(parents=True)
    (src / "kept.sdf").write_text("")
    build = tmp_path / "build" / "bringup" / "configs"
    build.mkdir(parents=True)
    (build / "kept.sdf").symlink_to(src / "kept.sdf")
    (build / "gone.sdf").symlink_to(src / "gone.sdf")
    share = tmp_path / "install" / "bringup" / "share" / "bringup" / "configs"
    share.mkdir(parents=True)
    (share / "kept.sdf").symlink_to(build / "kept.sdf")
    (share / "gone.sdf").symlink_to(build / "gone.sdf")
    (share / "never.sdf").symlink_to(build / "never.sdf")
    ws = Workspace([str(tmp_path / "src")], [], str(tmp_path / "build"), str(tmp_path / "install"))

    assert prune_dangling_links(ws) == {"bringup": 2}
    assert [path.name for path in share.iterdir()] == ["kept.sdf"]
    assert (share / "kept.sdf").exists()
    assert (build / "gone.sdf").is_symlink()


def _manifest(src: Path, name: str, depends: list[str], interfaces: bool) -> None:
    group = "<member_of_group>rosidl_interface_packages</member_of_group>" if interfaces else ""
    (src / "package.xml").write_text(
        f'<package format="3"><name>{name}</name><version>0.0.0</version><description>{name}</description><maintainer email="a@example.org">a</maintainer><license>MIT</license>{"".join(f"<exec_depend>{d}</exec_depend>" for d in depends)}{group}<export><build_type>ament_cmake</build_type></export></package>'
    )


def _generate(tmp_path: Path, src: Path) -> None:
    build = tmp_path / "build" / src.name
    files = sorted(str(path.relative_to(src)) for kind in ("msg", "srv") for path in src.glob(f"{kind}/*.{kind}"))
    (src / "CMakeLists.txt").write_text(f"rosidl_generate_interfaces(${{PROJECT_NAME}} {' '.join(files)})\n")
    arguments = build / f"rosidl_adapter__arguments__{src.name}.json"
    arguments.write_text(json.dumps({"package_name": src.name, "non_idl_tuples": [f"{src}:{file}" for file in files]}))
    out = build / "rosidl_adapter"
    subprocess.run([sys.executable, "-m", "rosidl_adapter", "--package-name", src.name, "--arguments-file", str(arguments), "--output-dir", str(out / src.name), "--output-file", str(out / f"{src.name}.idls")], stdout=subprocess.DEVNULL, check=True)


def _runtime(tmp_path: Path) -> tuple[Workspace, str, Path]:
    pytest.importorskip("rosidl_adapter")
    ws, runtime = _package(tmp_path, "runtime")
    _, msgs = _package(tmp_path, "demo_msgs")
    _, other = _package(tmp_path, "other_msgs")
    _manifest(runtime, "runtime", ["demo_msgs", "rclpy"], interfaces=False)
    _manifest(msgs, "demo_msgs", [], interfaces=True)
    _manifest(other, "other_msgs", [], interfaces=True)
    (msgs / "msg").mkdir()
    (msgs / "msg" / "Lane.msg").write_text("uint8 LEFT=0\nfloat64 width  # wall to wall [m]\n")
    (msgs / "srv").mkdir()
    (msgs / "srv" / "Widen.srv").write_text("float64 by\n---\nbool success\n")
    (other / "msg").mkdir()
    (other / "msg" / "Door.msg").write_text("bool open\n")
    _generate(tmp_path, msgs)
    _generate(tmp_path, other)
    return ws, "".join(f"{d.name}\t{d}\t(ros.ament_cmake)\n" for d in (runtime, msgs, other)), msgs


def test_stale_interfaces_passes_built_packages_whose_sources_carry_newer_times(tmp_path: Path) -> None:
    ws, listing, _ = _runtime(tmp_path)
    _touch_tree(tmp_path / "install", 1_000)
    _touch_tree(tmp_path / "build", 1_000)
    _touch_tree(tmp_path / "src", 2_000)
    assert stale_interfaces(ws, listing, ["runtime"]) == []


@pytest.mark.parametrize(
    ("file", "text"),
    [
        ("msg/Lane.msg", "uint8 LEFT=0\nfloat64 width\nfloat64 length\n"),
        ("msg/Lane.msg", "uint8 LEFT=1\nfloat64 width\n"),
        ("msg/Lane.msg", "uint8 LEFT=0\nfloat64 width 2.0\n"),
        ("msg/Lane.msg", "uint8 LEFT=0\nnot a field\n"),
        ("srv/Widen.srv", "float64 by\n---\nbool success\nstring error_msg\n"),
    ],
)
def test_stale_interfaces_flags_a_changed_definition_whatever_its_time(tmp_path: Path, file: str, text: str) -> None:
    ws, listing, msgs = _runtime(tmp_path)
    (msgs / file).write_text(text)
    _touch_tree(tmp_path / "src", 1_000)
    assert stale_interfaces(ws, listing, ["runtime"]) == ["demo_msgs"]


def test_stale_interfaces_passes_a_changed_comment(tmp_path: Path) -> None:
    ws, listing, msgs = _runtime(tmp_path)
    (msgs / "msg" / "Lane.msg").write_text('# one lane\nuint8 LEFT=0  # the "left" side\nfloat64 width\n')
    assert stale_interfaces(ws, listing, ["runtime"]) == []


def test_stale_interfaces_flags_a_removed_message(tmp_path: Path) -> None:
    ws, listing, msgs = _runtime(tmp_path)
    (msgs / "msg" / "Lane.msg").unlink()
    assert stale_interfaces(ws, listing, ["runtime"]) == ["demo_msgs"]


@pytest.mark.parametrize(("cmake", "stale"), [("# msg/Turn.msg\n", []), ("msg/Turn.msg\n", ["demo_msgs"]), ("file(GLOB files msg/*.msg)\n", ["demo_msgs"])])
def test_stale_interfaces_flags_a_new_message_the_package_declares(tmp_path: Path, cmake: str, stale: list[str]) -> None:
    ws, listing, msgs = _runtime(tmp_path)
    (msgs / "msg" / "Turn.msg").write_text("float64 angle\n")
    with (msgs / "CMakeLists.txt").open("a") as f:
        f.write(cmake)
    assert stale_interfaces(ws, listing, ["runtime"]) == stale


def test_stale_interfaces_flags_a_never_installed_package(tmp_path: Path) -> None:
    ws, listing, _ = _runtime(tmp_path)
    shutil.rmtree(tmp_path / "install" / "demo_msgs")
    assert stale_interfaces(ws, listing, ["runtime"]) == ["demo_msgs"]


def test_stale_interfaces_passes_a_package_of_the_interface_group_without_interfaces(tmp_path: Path) -> None:
    ws, listing, _ = _runtime(tmp_path)
    _, library = _package(tmp_path, "library")
    _manifest(library, "library", [], interfaces=True)
    (library / "CMakeLists.txt").write_text("project(library)\n")
    listing += f"library\t{library}\t(ros.ament_cmake)\n"
    assert stale_interfaces(ws, listing, ["library"]) == []
    (library / "srv").mkdir()
    (library / "srv" / "Load.srv").write_text("---\n")
    (library / "CMakeLists.txt").write_text("rosidl_generate_interfaces(library srv/Load.srv)\n")
    assert stale_interfaces(ws, listing, ["library"]) == ["library"]


def test_stale_interfaces_flags_a_failed_build(tmp_path: Path) -> None:
    ws, listing, _ = _runtime(tmp_path)
    (tmp_path / "build" / "demo_msgs" / "colcon_build.rc").write_text("2")
    assert stale_interfaces(ws, listing, ["runtime"]) == ["demo_msgs"]


def test_stale_interfaces_ignores_packages_outside_the_roots(tmp_path: Path) -> None:
    ws, listing, _ = _runtime(tmp_path)
    (tmp_path / "src" / "other_msgs" / "msg" / "Door.msg").write_text("float64 angle\n")
    assert stale_interfaces(ws, listing, ["runtime", "not_checked_out"]) == []


def test_stale_interfaces_counts_an_optional_root_once_it_is_installed(tmp_path: Path) -> None:
    ws, listing, _ = _runtime(tmp_path)
    (tmp_path / "src" / "other_msgs" / "msg" / "Door.msg").write_text("float64 angle\n")
    _, flatsim = _package(tmp_path, "flatsim")
    _manifest(flatsim, "flatsim", ["other_msgs"], interfaces=False)
    assert stale_interfaces(ws, listing + f"flatsim\t{flatsim}\t(ros.ament_python)\n", ["runtime"]) == ["other_msgs"]


def test_benchmark_refuses_a_stale_interface_package_and_starts_once_it_is_built(tmp_path: Path) -> None:
    if shutil.which("colcon") is None:
        pytest.skip("colcon is not installed")
    _, _, msgs = _runtime(tmp_path)
    _, runner = _package(tmp_path, "arena_evaluation")
    _manifest(runner, "arena_evaluation", ["demo_msgs"], interfaces=False)
    ros2 = tmp_path / "bin" / "ros2"
    ros2.parent.mkdir()
    ros2.write_text('#!/bin/sh\necho "started $*"\n')
    ros2.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key not in ("BUILD_BASE", "INSTALL_BASE", "PATHS", "BUILD_ALL", "ARENA_ALLOW_STALE")}
    env |= {
        "ARENA_WS_DIR": str(tmp_path),
        "BASE_PATHS": str(tmp_path / "src"),
        "PATH": f"{ros2.parent}:{env['PATH']}",
        "PYTHONPATH": f"{Path(__file__).resolve().parents[2]}:{env.get('PYTHONPATH', '')}",
    }

    def benchmark() -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "arena_cli", "evaluation", "benchmark", "--suite", "s"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)

    (msgs / "msg" / "Lane.msg").write_text("float64 width\n")
    refused = benchmark()
    assert refused.returncode != 0
    assert "stale interface packages: demo_msgs." in refused.stderr
    assert "started" not in refused.stdout

    _generate(tmp_path, msgs)
    built = benchmark()
    assert (built.returncode, built.stdout) == (0, "started run arena_evaluation benchmark --suite s\n")


def test_check_interfaces_refuses_with_the_package_then_passes_once_it_is_built(tmp_path: Path) -> None:
    if shutil.which("colcon") is None:
        pytest.skip("colcon is not installed")
    _, _, msgs = _runtime(tmp_path)
    _, runner = _package(tmp_path, "arena_evaluation")
    _manifest(runner, "arena_evaluation", ["demo_msgs"], interfaces=False)
    env = {key: value for key, value in os.environ.items() if key not in ("BUILD_BASE", "INSTALL_BASE", "PATHS", "BUILD_ALL", "ARENA_ALLOW_STALE")}
    env |= {"ARENA_WS_DIR": str(tmp_path), "BASE_PATHS": str(tmp_path / "src"), "PYTHONPATH": f"{Path(__file__).resolve().parents[2]}:{env.get('PYTHONPATH', '')}"}

    def check(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "arena_cli.check_interfaces", *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)

    (msgs / "msg" / "Lane.msg").write_text("float64 width\n")
    refused = check("arena_evaluation")
    message, hint = refused.stderr.strip().split("\n")
    assert refused.returncode == 1
    assert message.startswith("stale interface packages: demo_msgs. ")
    assert hint.startswith("Stop any running launch and run 'arena rebuild demo_msgs'")
    _generate(tmp_path, msgs)
    assert (check("arena_evaluation").returncode, check("--help").returncode, check("--all").returncode) == (0, 0, 2)


def test_stale_launch_interfaces_reads_a_tree_at_its_own_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("colcon") is None:
        pytest.skip("colcon is not installed")
    pytest.importorskip("rosidl_adapter")
    tree = tmp_path / "release"
    runtime, msgs = tree / "src" / "Arena" / "arena_runtime", tree / "src" / "Arena" / "demo_msgs"
    for src in (runtime, msgs):
        src.mkdir(parents=True)
        (tree / "build" / src.name).mkdir(parents=True)
        (tree / "build" / src.name / "colcon_build.rc").write_text("0")
        (tree / "install" / src.name / "share" / src.name).mkdir(parents=True)
        (tree / "install" / src.name / "share" / src.name / "package.xml").write_text("")
    _manifest(runtime, "arena_runtime", ["demo_msgs"], interfaces=False)
    _manifest(msgs, "demo_msgs", [], interfaces=True)
    (msgs / "srv").mkdir()
    (msgs / "srv" / "Spawn.srv").write_text("string name\n---\nbool success\n")
    _generate(tree, msgs)
    monkeypatch.setenv("BUILD_BASE", str(tmp_path / "elsewhere" / "build"))
    monkeypatch.setenv("INSTALL_BASE", str(tmp_path / "elsewhere" / "install"))
    ws = tree_workspace(str(tree))
    assert stale_launch_interfaces(ws) == []
    (msgs / "srv" / "Spawn.srv").write_text("string name\nbool true_odom\n---\nbool success\n")
    assert stale_launch_interfaces(ws) == ["demo_msgs"]


def test_listing_packages_shares_no_log_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("colcon") is None:
        pytest.skip("colcon is not installed")
    ws, src = _package(tmp_path, "demo")
    _manifest(src, "demo", [], interfaces=False)
    monkeypatch.chdir(tmp_path)
    assert "demo" in _list_packages(Workspace([str(tmp_path / "src")], [str(tmp_path / "src")], ws.build_base, ws.install_base))
    assert not (tmp_path / "log").exists()


def test_a_passed_check_is_repeated_once_a_file_it_read_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    if shutil.which("colcon") is None:
        pytest.skip("colcon is not installed")
    pytest.importorskip("rosidl_adapter")
    ws, runtime = _package(tmp_path, "arena_runtime")
    _, msgs = _package(tmp_path, "demo_msgs")
    _manifest(runtime, "arena_runtime", ["demo_msgs"], interfaces=False)
    _manifest(msgs, "demo_msgs", [], interfaces=True)
    lane, extra = msgs / "msg" / "Lane.msg", msgs / "msg" / "Extra.msg"
    lane.parent.mkdir()
    lane.write_text("float64 width\n")
    _generate(tmp_path, msgs)
    for name, value in {"ARENA_WS_DIR": str(tmp_path), "BASE_PATHS": str(tmp_path / "src"), "BUILD_BASE": ws.build_base, "INSTALL_BASE": ws.install_base}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("PATHS", raising=False)
    monkeypatch.delenv("ARENA_ALLOW_STALE", raising=False)

    def passes() -> bool:
        try:
            require_built_interfaces()
        except CLIError:
            return False
        return True

    assert passes()
    with monkeypatch.context() as without_colcon:
        without_colcon.setenv("PATH", "/nonexistent")
        assert passes()
        assert capfd.readouterr().err == ""
    date = lane.stat().st_mtime_ns
    lane.write_text("float32 width\n")
    os.utime(lane, ns=(date, date))
    assert not passes()
    lane.write_text("float64 width\n")
    assert passes()
    extra.write_text("bool open\n")
    (msgs / "CMakeLists.txt").write_text("rosidl_generate_interfaces(${PROJECT_NAME} msg/Lane.msg msg/Extra.msg)\n")
    assert not passes()
    _generate(tmp_path, msgs)
    assert passes()
    extra.unlink()
    assert not passes()
    _generate(tmp_path, msgs)
    assert passes()
    _, other = _package(tmp_path, "new_msgs")
    _manifest(other, "new_msgs", [], interfaces=True)
    _manifest(runtime, "arena_runtime", ["demo_msgs", "new_msgs"], interfaces=False)
    (other / "msg").mkdir()
    (other / "msg" / "Door.msg").write_text("bool open\n")
    assert not passes()


def test_a_build_tells_a_package_that_failed_from_one_that_never_ran(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("colcon") is None:
        pytest.skip("colcon is not installed")
    for name, code in (("good", ""), ("broken", "import sys\nif '--dry-run' not in sys.argv:\n    sys.exit('no compiler')\n")):
        src = tmp_path / "src" / "deps" / name
        (src / name).mkdir(parents=True)
        (src / name / "__init__.py").touch()
        (src / "package.xml").write_text(f"<package format='3'><name>{name}</name><version>0.0.1</version><description>d</description><maintainer email='a@b.c'>m</maintainer><license>l</license><export><build_type>ament_python</build_type></export></package>")
        (src / "setup.py").write_text(f"{code}from setuptools import setup\nsetup(name='{name}', version='0.0.1', packages=['{name}'])\n")
        (src / "setup.cfg").write_text(f"[develop]\nscript_dir=$base/lib/{name}\n[install]\ninstall_scripts=$base/lib/{name}\n")
    for key in ("BASE_PATHS", "PATHS", "BUILD_BASE", "INSTALL_BASE", "SKIP_OLD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ARENA_WS_DIR", str(tmp_path))
    monkeypatch.setenv("ARENA_DIR", str(tmp_path / "src" / "Arena"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src" / "Arena").mkdir()
    assert build_main([]) == UNBUILT
    assert (tmp_path / "build" / "good" / "colcon_build.rc").read_text().strip() == "0"
    assert build_main(["--no-such-flag"]) not in (0, UNBUILT)
