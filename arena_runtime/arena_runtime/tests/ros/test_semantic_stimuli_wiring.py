"""SemanticChange -> human simulator wiring in the task generator node."""

from __future__ import annotations

import asyncio

from semantics_rig import on_running_env


def _change(entity: str, kind: str, field_kind: str, field: str, current: str) -> object:
    from arena_runtime.sim._semantics import SemanticChange

    return SemanticChange(entity, kind, field_kind, field, "", current)


def _names(env: object) -> tuple[str, str]:
    """Realized names of the world's elevator and door."""
    return env._semantic_names["elevator_ground"], env._semantic_names["north_door"]


def _watch_snapshots(env: object, rig: object) -> list:
    import arena_runtime_msgs.msg
    import rclpy.qos

    received: list = []
    qos = rclpy.qos.QoSProfile(depth=50, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
    rig.probe.create_subscription(arena_runtime_msgs.msg.SemanticSnapshot, f"{env.get_fully_qualified_name()}/state/semantics", received.append, qos)
    return received


async def _published_after(received: list, change: object) -> None:
    await asyncio.sleep(0.5)
    before = len(received)
    change()
    for _ in range(600):
        if len(received) > before:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the semantics snapshot was not republished")


def _expected_pairs(env: object, realized: str, field: str, value: str) -> list[tuple[str, str, str]]:
    authored = env._human_simulator.authored_name(realized)
    stripped = realized.removeprefix(f"{env._realizer.prefix()}/")
    return [(authored, field, value)] + ([(stripped, field, value)] if stripped != authored else [])


def test_discrete_and_predicate_changes_reach_the_human_sim_under_authored_names(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: object, rig: object) -> None:
        elevator, door = _names(env)
        human = env._human_simulator
        received = _watch_snapshots(env, rig)

        def deliver() -> None:
            env._on_semantics_changed(
                [
                    _change(elevator, "elevator", "state", "cabin_door", "open"),
                    _change(elevator, "elevator", "state", "cabin_door_progress", "0.4"),
                    _change(elevator, "elevator", "predicate", "departing", "true"),
                    _change(door, "door", "state", "state", "closed"),
                    _change(door, "door", "state", "progress", "1.0"),
                    _change(env._realizer.prefix("gate_x/1"), "gate", "predicate", "locked", "false"),
                    _change(env._realizer.prefix("zone_q"), "unknown_kind", "state", "level", "3.5"),
                    _change(env._realizer.prefix("zone_q"), "unknown_kind", "state", "mode", "busy"),
                ]
            )

        await _published_after(received, deliver)
        assert human.changes == [
            *_expected_pairs(env, elevator, "cabin_door", "open"),
            *_expected_pairs(env, elevator, "departing", "true"),
            *_expected_pairs(env, door, "state", "closed"),
            *_expected_pairs(env, env._realizer.prefix("gate_x/1"), "locked", "false"),
            *_expected_pairs(env, env._realizer.prefix("zone_q"), "mode", "busy"),
        ]

    asyncio.run(on_running_env(body, recording=True))


def test_realized_values_are_env_stripped(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: object, rig: object) -> None:
        elevator, door = _names(env)
        env._on_semantics_changed([_change(elevator, "elevator", "state", "target", door)])
        assert env._human_simulator.changes == _expected_pairs(env, elevator, "target", door.removeprefix(f"{env._realizer.prefix()}/"))

    asyncio.run(on_running_env(body, recording=True))


def test_semantics_change_marks_the_snapshot_dirty(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: object, rig: object) -> None:
        _, door = _names(env)
        received = _watch_snapshots(env, rig)
        await _published_after(received, lambda: env._on_semantics_changed([_change(door, "door", "state", "state", "open")]))
        assert env._human_simulator.changes == _expected_pairs(env, door, "state", "open")

    asyncio.run(on_running_env(body, recording=True))


def test_articulated_joint_values_stay_out_of_the_human_sim(rclpy_context: object, fake_task_layer: object) -> None:
    async def body(env: object, rig: object) -> None:
        env._on_semantics_changed(
            [
                _change(env._realizer.prefix("fridge"), "articulated", "state", "q.hinge", "0.4"),
                _change(env._realizer.prefix("fridge"), "articulated", "state", "openness.hinge", "0.2"),
                _change(env._realizer.prefix("fridge"), "articulated", "state", "state", "open"),
                _change(env._realizer.prefix("fridge"), "articulated", "predicate", "moving", "false"),
            ]
        )
        assert env._human_simulator.changes == [
            *_expected_pairs(env, env._realizer.prefix("fridge"), "state", "open"),
            *_expected_pairs(env, env._realizer.prefix("fridge"), "moving", "false"),
        ]

    asyncio.run(on_running_env(body, recording=True))
