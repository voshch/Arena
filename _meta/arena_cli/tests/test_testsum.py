"""Tests for the colcon test-result summary against real JUnit files."""

from pathlib import Path

import pytest

from arena_cli import cli
from arena_cli.testsum import check_collection, suite_files, suite_roots, summarize

SUITE = '<testsuite name="s" tests="{tests}" failures="{failures}" errors="0" skipped="0" time="1.0"/>'


def _results(build: Path, pkg: str, tests: int, failures: int) -> None:
    out = build / pkg / "test_results" / pkg
    out.mkdir(parents=True)
    (out / "results.xml").write_text(SUITE.format(tests=tests, failures=failures))


def test_summary_skips_dot_dirs_in_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _results(tmp_path, "pkg", tests=3, failures=0)
    _results(tmp_path, ".uv-cache", tests=5, failures=5)
    _results(tmp_path, ".forks", tests=5, failures=5)
    rc = summarize(["testsum", str(tmp_path)])
    out = capsys.readouterr().out
    assert "pkg" in out
    assert ".uv-cache" not in out
    assert ".forks" not in out
    assert rc == 0


def _package(root: Path, rel: str, kind: str = "ament_python") -> Path:
    path = root / rel
    path.mkdir(parents=True)
    (path / "package.xml").write_text(f"<package><export><build_type>{kind}</build_type></export></package>")
    return path


def _test_file(folder: Path, name: str = "test_thing.py") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("def test_thing():\n    pass\n")


def test_a_python_package_without_testpaths_runs_from_its_own_folder(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    pkg = _package(tmp_path, "pkg")
    assert suite_roots(pkg, "ament_python") == [pkg.resolve()]


def test_the_package_testpaths_name_the_test_folders(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    pkg = _package(tmp_path, "pkg")
    (pkg / "setup.cfg").write_text("[tool:pytest]\ntestpaths = ../tests\n")
    assert suite_roots(pkg, "ament_python") == [(tmp_path / "tests").resolve()]


def test_the_repo_root_testpaths_above_a_nested_package_count(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    pkg = _package(tmp_path, "pkg")
    assert suite_roots(pkg, "ament_python") == [pkg.resolve(), (tmp_path / "tests").resolve()]


def test_a_config_above_the_repo_root_does_not_count(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    pkg = _package(tmp_path, "repo/pkg")
    assert suite_roots(pkg, "ament_python") == [pkg.resolve()]


def test_a_cmake_package_runs_the_folders_of_its_pytest_calls(tmp_path: Path) -> None:
    pkg = _package(tmp_path, "pkg", "ament_cmake")
    (pkg / "CMakeLists.txt").write_text("if(BUILD_TESTING)\n  ament_add_pytest_test(${PROJECT_NAME}_pytest tests\n    TIMEOUT 60)\nendif()\n")
    assert suite_roots(pkg, "ament_cmake") == [(pkg / "tests").resolve()]


def test_a_one_line_pytest_call_names_its_folder(tmp_path: Path) -> None:
    pkg = _package(tmp_path, "pkg_msgs", "ament_cmake")
    (pkg / "CMakeLists.txt").write_text("ament_add_pytest_test(${PROJECT_NAME}_schemas test)\n")
    assert suite_roots(pkg, "ros.ament_cmake") == [(pkg / "test").resolve()]


def test_test_files_skip_nested_packages_and_caches(tmp_path: Path) -> None:
    _test_file(tmp_path / "tests")
    _test_file(tmp_path / "tests" / "__pycache__")
    _package(tmp_path, "tests/inner")
    _test_file(tmp_path / "tests" / "inner")
    assert suite_files([tmp_path]) == [tmp_path / "tests" / "test_thing.py"]


def test_a_package_with_test_files_but_no_results_fails_naming_the_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "src" / ".git").mkdir(parents=True)
    (tmp_path / "src" / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    pkg = _package(tmp_path, "src/pkg")
    _test_file(tmp_path / "src" / "tests")
    (tmp_path / "build" / "pkg").mkdir(parents=True)
    rc = check_collection(tmp_path / "build", {"pkg": (str(pkg), "ament_python")})
    err = capsys.readouterr().err
    assert rc == 1
    assert f"pkg: 1 test file(s) under {(tmp_path / 'src' / 'tests').resolve()}, but no test ran" in err


def test_a_cmake_package_without_pytest_calls_owns_its_loose_test_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pkg = _package(tmp_path, "pkg_msgs", "ament_cmake")
    (pkg / "CMakeLists.txt").write_text("ament_auto_package()\n")
    _test_file(pkg / "test")
    (tmp_path / "build" / "pkg_msgs").mkdir(parents=True)
    assert check_collection(tmp_path / "build", {"pkg_msgs": (str(pkg), "ros.ament_cmake")}) == 1
    assert f"under {pkg.resolve()}, but no test ran" in capsys.readouterr().err


def test_a_package_without_test_files_passes_and_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / ".git").mkdir()
    pkg = _package(tmp_path, "pkg", "ament_cmake")
    (tmp_path / "build" / "pkg").mkdir(parents=True)
    rc = check_collection(tmp_path / "build", {"pkg": (str(pkg), "ament_cmake")})
    assert rc == 0
    assert "pkg: no tests" in capsys.readouterr().out


def test_a_package_whose_tests_ran_passes_quietly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / ".git").mkdir()
    pkg = _package(tmp_path, "pkg")
    _test_file(pkg / "tests")
    _results(tmp_path / "build", "pkg", tests=1, failures=0)
    rc = check_collection(tmp_path / "build", {"pkg": (str(pkg), "ament_python")})
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == captured.err == ""


@pytest.mark.parametrize("given", [[], ["--pytest-args", "-k", "reset"]])
def test_launch_testing_is_off_beside_the_pytest_arguments_given(given: list[str]) -> None:
    flags = [f" {flag}" for flag in cli.NO_LAUNCH_TESTING]
    assert cli._without_launch_testing(["--packages-select", "pkg", *given]) == ["--packages-select", "pkg", "--pytest-args", *flags, *given[1:]]
