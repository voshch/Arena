from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None and config.getoption("numprocesses", None) and "ARENA_TEST_DOMAIN_BASE" not in os.environ:
        raise pytest.UsageError("pytest -n needs ARENA_TEST_DOMAIN_BASE, the first of n free ROS domains: worker n runs on base + n")
    if worker is not None:
        os.environ["ROS_DOMAIN_ID"] = str(int(os.environ["ARENA_TEST_DOMAIN_BASE"]) + int(worker.removeprefix("gw")))
