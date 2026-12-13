"""Per-domain gz-transport discovery ports."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from arena_bringup.defaults import gz_discovery_env

DOMAINS = range(233)
DDS_FIRST_PORT = 7400


def test_every_domain_gets_its_own_port_pair():
    ports = [int(p) for d in DOMAINS for p in gz_discovery_env(d).values()]
    assert len(ports) == len(set(ports)) == 2 * len(DOMAINS)


def test_service_port_follows_the_message_port():
    for d in DOMAINS:
        env = gz_discovery_env(d)
        assert int(env["GZ_DISCOVERY_SRV_PORT"]) == int(env["GZ_DISCOVERY_MSG_PORT"]) + 1


def test_ports_stay_below_the_dds_blocks_and_the_gz_defaults():
    ports = [int(p) for d in DOMAINS for p in gz_discovery_env(d).values()]
    assert 1024 <= min(ports)
    assert max(ports) < DDS_FIRST_PORT
    assert not {10317, 10318} & set(ports)


def test_a_shared_renderer_gives_its_ports_and_partition():
    assert gz_discovery_env(7, "99") == {**gz_discovery_env(99), "GZ_PARTITION": "arena-99"}
    assert "GZ_PARTITION" not in gz_discovery_env(7)


def _gazebo_env(render_only: str, environment: dict[str, str]) -> dict[str, str]:
    package = Path(__file__).parents[2]
    script = (
        "import importlib.util, json, sys, launch\n"
        "from launch.actions import GroupAction, SetEnvironmentVariable\n"
        f"spec = importlib.util.spec_from_file_location('gazebo_launch', {str(package / 'launch/simulator/sim/gazebo/gazebo.launch.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "context = launch.LaunchContext()\n"
        "context.launch_configurations['render_only'] = sys.argv[1]\n"
        "def visit(entities):\n"
        "    for entity in entities:\n"
        "        if isinstance(entity, (SetEnvironmentVariable, GroupAction)):\n"
        "            visit(entity.visit(context) or [])\n"
        "visit(module.generate_launch_description().entities)\n"
        "print(json.dumps({name: context.environment.get(name) for name in ('GZ_DISCOVERY_MSG_PORT', 'GZ_DISCOVERY_SRV_PORT', 'GZ_PARTITION')}))\n"
    )
    base = {name: value for name, value in os.environ.items() if not name.startswith(("GZ_DISCOVERY_", "GZ_PARTITION", "ARENA_RENDER_DOMAINS", "ROS_DOMAIN_ID"))}
    full = {**base, **environment, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join([str(package), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", script, render_only], env=full, capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


SOURCED_ELSEWHERE = {"GZ_DISCOVERY_MSG_PORT": "5706", "GZ_DISCOVERY_SRV_PORT": "5707", "GZ_PARTITION": "arena-103"}


def test_the_shared_gazebo_takes_the_ports_and_partition_of_its_domain():
    assert _gazebo_env("true", {**SOURCED_ELSEWHERE, "ROS_DOMAIN_ID": "99", "ARENA_RENDER_DOMAINS": "7,8,9"}) == {**gz_discovery_env(99), "GZ_PARTITION": "arena-99"}


def test_an_own_renderer_keeps_the_sourced_ports_and_partition():
    assert _gazebo_env("true", {**SOURCED_ELSEWHERE, "ROS_DOMAIN_ID": "99"}) == SOURCED_ELSEWHERE
    assert _gazebo_env("false", {**SOURCED_ELSEWHERE, "ROS_DOMAIN_ID": "99", "ARENA_RENDER_DOMAINS": "7,8,9"}) == SOURCED_ELSEWHERE
