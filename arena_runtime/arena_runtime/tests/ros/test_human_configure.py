from __future__ import annotations

import asyncio


def _param(name: str):
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue

    return Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=0.1))


def _configure(namespace: str | None, accepts: set[str], names: list[str]) -> tuple[list[str], list[str]]:
    from arena_runtime.acoustics.noop import NoopAcousticsSimulator
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.testing.env_host import env_host, release_node

    seen: list[str] = []

    class Backend(NoopHumanSimulator):
        PARAM_NAMESPACE = namespace

        async def _configure_impl(self, params):
            seen.extend(p.name for p in params)
            return {p.name for p in params if p.name in accepts}

    async def main() -> list[str]:
        node = env_host()
        try:
            shared = {"node": node, "namespace": node.service_namespace()}
            realizer = Realizer()
            backend = Backend(**shared, simulator=DummySimulator(**shared, realizer=realizer), realizer=realizer, acoustics=NoopAcousticsSimulator(**shared))
            return [p.name for p in await backend.configure([_param(n) for n in names])]
        finally:
            release_node(node)

    return seen, asyncio.run(main())


def test_own_namespace_is_stripped_and_accepted_names_keep_it():
    seen, accepted = _configure("humansim", {"a.b"}, ["humansim.a.b", "humansim.c"])
    assert seen == ["a.b", "c"]
    assert accepted == ["humansim.a.b"]


def test_own_params_arrive_sorted_by_name():
    seen, _ = _configure("humansim", set(), ["humansim.local_planner.x", "humansim.global_planner", "humansim.local_planner"])
    assert seen == ["global_planner", "local_planner", "local_planner.x"]


def test_other_namespace_is_skipped():
    seen, accepted = _configure("hunav", {"a.b"}, ["humansim.a.b"])
    assert seen == [] and accepted == []


def test_backend_without_namespace_takes_nothing():
    seen, accepted = _configure(None, {"a.b"}, ["humansim.a.b"])
    assert seen == [] and accepted == []
