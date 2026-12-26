"""Tests for the ROS 2 discovery scope and domain set by _meta/tools/source and the DDS profiles."""

import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[3]
NS = "{http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles}"
SOURCE = ARENA / "_meta" / "tools" / "source"
PRINT = 'printf "%s\\n" "$ROS_AUTOMATIC_DISCOVERY_RANGE" "$FASTDDS_DEFAULT_PROFILES_FILE" "$CYCLONEDDS_URI"'
DOMAIN = 'printf "%s\\n" "$ROS_DOMAIN_ID" "$GZ_PARTITION" "$GZ_DISCOVERY_MSG_PORT"'


def _sourced(tmp_path: Path, env: dict[str, str], show: str = PRINT) -> list[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("python3", "realpath"):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "Arena").symlink_to(ARENA)
    base = {"PATH": str(bin_dir), "HOME": str(tmp_path), "ARENA_WS_DIR": str(tmp_path), "ARENA_ROS_DISTRO": "none", "ARENA_VENV_DIR": str(tmp_path / "venv")}
    result = subprocess.run([shutil.which("bash") or "bash", "-c", f'source "$0" >/dev/null 2>&1; {show}', str(SOURCE)], env={**base, **env}, capture_output=True, text=True, check=True, cwd=tmp_path)
    return result.stdout.splitlines()


@pytest.mark.parametrize("inherited", ["LOCALHOST", "SYSTEM_DEFAULT", ""])
def test_inherited_discovery_range_is_reset_to_subnet(tmp_path: Path, inherited: str) -> None:
    out = _sourced(tmp_path, {"ROS_AUTOMATIC_DISCOVERY_RANGE": inherited} if inherited else {})
    assert out == ["SUBNET", f"{tmp_path}/src/Arena/_meta/docker/fastdds.local.xml", f"file://{tmp_path}/src/Arena/_meta/docker/cyclonedds.local.xml"]


def test_lan_net_keeps_subnet_with_the_lan_profiles(tmp_path: Path) -> None:
    out = _sourced(tmp_path, {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ARENA_NET": "lan"})
    assert out == ["SUBNET", f"{tmp_path}/src/Arena/_meta/docker/fastdds.lan.xml", f"file://{tmp_path}/src/Arena/_meta/docker/cyclonedds.lan.xml"]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"ARENA_FORK_DOMAIN_ID": "76", "ROS_DOMAIN_ID": "76"}, ["76", "arena-76", "5652"]),
        ({"ARENA_FORK_DOMAIN_ID": "76", "ROS_DOMAIN_ID": "86"}, ["86", "arena-86", "5672"]),
        ({"ARENA_FORK_DOMAIN_ID": "76"}, ["76", "arena-76", "5652"]),
        ({"ROS_DOMAIN_ID": "86"}, ["86", "", "5672"]),
    ],
)
def test_fork_shell_keeps_an_explicit_domain_and_falls_back_to_the_fork_domain(tmp_path: Path, env: dict[str, str], expected: list[str]) -> None:
    assert _sourced(tmp_path, env, DOMAIN) == expected


def test_profiles_pin_loopback_for_local_net() -> None:
    fastdds = (ARENA / "_meta" / "docker" / "fastdds.local.xml").read_text()
    cyclone = (ARENA / "_meta" / "docker" / "cyclonedds.local.xml").read_text()
    assert "<address>127.0.0.1</address>" in fastdds
    assert "<useBuiltinTransports>false</useBuiltinTransports>" in fastdds
    assert '<NetworkInterface name="lo" />' in cyclone


@pytest.mark.parametrize("net", ["local", "lan"])
def test_fastdds_profiles_probe_more_than_32_participant_ids(net: str) -> None:
    transport = ET.parse(ARENA / "_meta" / "docker" / f"fastdds.{net}.xml").getroot().find(f"{NS}transport_descriptors/{NS}transport_descriptor")
    assert transport is not None
    assert int(transport.findtext(f"{NS}maxInitialPeersRange", "0")) == 120


@pytest.mark.parametrize("net", ["local", "lan"])
def test_fastdds_profiles_disable_type_propagation(net: str) -> None:
    properties = ET.parse(ARENA / "_meta" / "docker" / f"fastdds.{net}.xml").getroot().findall(f"{NS}participant/{NS}rtps/{NS}propertiesPolicy/{NS}properties/{NS}property")
    assert {(entry.findtext(f"{NS}name"), entry.findtext(f"{NS}value")) for entry in properties} == {("fastdds.type_propagation", "disabled")}


def test_fastdds_profiles_keep_a_stalled_node_known_for_longer_than_the_heartbeat_timeout() -> None:
    runtime_params = pytest.importorskip("arena_runtime.runtime_params")
    path = f"{NS}participant/{NS}rtps/{NS}builtin/{NS}discovery_config/{NS}leaseDuration/{NS}sec"
    local, lan = (int(ET.parse(ARENA / "_meta" / "docker" / f"fastdds.{net}.xml").getroot().findtext(path, "0")) for net in ("local", "lan"))
    assert local == lan
    assert local > runtime_params.RuntimeParams.HEARTBEAT_TIMEOUT.default


def test_local_fastdds_profile_sizes_socket_buffers_to_4_mb() -> None:
    transport = ET.parse(ARENA / "_meta" / "docker" / "fastdds.local.xml").getroot().find(f"{NS}transport_descriptors/{NS}transport_descriptor")
    assert transport is not None
    assert int(transport.findtext(f"{NS}sendBufferSize", "0")) == 4194304
    assert int(transport.findtext(f"{NS}receiveBufferSize", "0")) == 4194304


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, "rmw_fastrtps_cpp"),
        ({"ARENA_RMW": "cyclonedds"}, "rmw_cyclonedds_cpp"),
        ({"ARENA_RMW": "zenoh"}, "rmw_fastrtps_cpp"),
        ({"ARENA_RMW": "cyclonedds", "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}, "rmw_cyclonedds_cpp"),
    ],
)
def test_arena_rmw_sets_the_middleware(tmp_path: Path, env: dict[str, str], expected: str) -> None:
    assert _sourced(tmp_path, env, 'printf "%s\\n" "$RMW_IMPLEMENTATION"') == [expected]


ENTRIES = {"tools": ARENA / "_meta" / "tools" / "source", "docker": ARENA / "_meta" / "docker" / "source"}


def _source_outside(tmp_path: Path, cwd: Path, entry: Path) -> subprocess.CompletedProcess[str]:
    shims = tmp_path / "shims"
    shims.mkdir(exist_ok=True)
    for tool in ("docker", "podman", "xhost", "sudo"):
        (shims / tool).write_text("#!/bin/sh\nexit 1\n")
        (shims / tool).chmod(0o755)
    env = {"PATH": f"{shims}:/usr/bin:/bin", "HOME": str(tmp_path), "ARENA_ROS_DISTRO": "none", "ARENA_VENV_DIR": str(tmp_path / "venv")}
    script = 'source "$0" >/dev/null 2>"$1"; printf "%s\\n" "$ARENA_WS_DIR"'
    return subprocess.run([shutil.which("bash") or "bash", "-c", script, str(entry), str(tmp_path / "err")], env=env, capture_output=True, text=True, check=False, cwd=cwd)


@pytest.mark.parametrize("kind", sorted(ENTRIES))
def test_sourcing_from_another_folder_takes_the_workspace_of_the_entry(tmp_path: Path, kind: str) -> None:
    workspace, elsewhere = tmp_path / "ws", tmp_path / "elsewhere"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "Arena").symlink_to(ARENA)
    (workspace / "arena").symlink_to(Path("src") / "Arena" / ENTRIES[kind].relative_to(ARENA))
    elsewhere.mkdir()
    result = _source_outside(tmp_path, elsewhere, workspace / "arena")
    assert result.stdout.splitlines() == [str(workspace)]
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("kind", sorted(ENTRIES))
def test_sourcing_outside_any_workspace_refuses_and_creates_nothing(tmp_path: Path, kind: str) -> None:
    loose, elsewhere = tmp_path / "loose", tmp_path / "elsewhere"
    loose.mkdir()
    elsewhere.mkdir()
    shutil.copy(ENTRIES[kind], loose / "source")
    result = _source_outside(tmp_path, elsewhere, loose / "source")
    assert result.stdout.splitlines() == [""]
    assert "no Arena workspace" in (tmp_path / "err").read_text()
    assert list(elsewhere.iterdir()) == []


def test_update_sources_the_environment_again(tmp_path: Path) -> None:
    (tmp_path / "install").mkdir()
    show = '_arena_cli(){ printf "export SET_BY_THE_UPDATE=1\\n" > "$ARENA_WS_DIR/install/local_setup.bash"; }; arena update >/dev/null 2>&1; printf "%s\\n" "$SET_BY_THE_UPDATE"'
    assert _sourced(tmp_path, {}, show) == ["1"]
