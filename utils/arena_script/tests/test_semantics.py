from __future__ import annotations

from arena_runtime_msgs.msg import SemanticEntityState, SemanticSnapshot

from arena_script.semantics import Semantics, authored_name

LEVELS = frozenset({"1"})


def state(entity: str, **fields: object) -> SemanticEntityState:
    msg = SemanticEntityState(entity=entity)
    for name, value in fields.items():
        if isinstance(value, bool):
            msg.predicate_names = [*msg.predicate_names, name]
            msg.predicate_values = [*msg.predicate_values, value]
        elif isinstance(value, float):
            msg.continuous_names = [*msg.continuous_names, name]
            msg.continuous_values = [*msg.continuous_values, value]
        else:
            msg.discrete_names = [*msg.discrete_names, name]
            msg.discrete_values = [*msg.discrete_values, str(value)]
    return msg


def test_authored_name_drops_the_env_and_the_level() -> None:
    assert authored_name("env_0/ped_0", LEVELS) == "ped_0"
    assert authored_name("env_0/ped_0/1", LEVELS) == "ped_0"
    assert authored_name("ped_0", LEVELS) == "ped_0"


def test_fields_are_read_by_authored_name_as_strings() -> None:
    semantics = Semantics()
    semantics.update(SemanticSnapshot(entities=[state("env_0/lobby/1", occupied=True, count=2.0, mode="busy"), state("env_0/world_shelf", door=0.5)]))
    assert semantics.field("lobby", "occupied", LEVELS) == "true"
    assert semantics.field("lobby", "count", LEVELS) == "2.0"
    assert semantics.field("lobby", "mode", LEVELS) == "busy"
    assert semantics.field("lobby", "missing", LEVELS) is None
    assert semantics.field("shelf", "door", LEVELS) == "0.5"
    assert semantics.field("ghost", "door", LEVELS) is None


def test_a_new_snapshot_replaces_the_old_one() -> None:
    semantics = Semantics()
    semantics.update(SemanticSnapshot(entities=[state("env_0/lobby", mode="busy")]))
    assert semantics.field("lobby", "mode", LEVELS) == "busy"
    semantics.update(SemanticSnapshot(entities=[state("env_0/lobby", mode="idle")]))
    assert semantics.field("lobby", "mode", LEVELS) == "idle"


def test_family_lists_the_members_of_one_family() -> None:
    semantics = Semantics()
    semantics.update(SemanticSnapshot(entities=[state("env_0/cabinet", **{"openness.left": 0.2, "openness.right": 0.8, "pos.left": 0.1})]))
    assert semantics.family("cabinet", "openness", LEVELS) == {"left": "0.2", "right": "0.8"}
    assert semantics.family("ghost", "openness", LEVELS) is None


def test_holding_lists_the_objects_each_robot_holds() -> None:
    semantics = Semantics()
    semantics.update(SemanticSnapshot(entities=[state("env_0/tiago", holding="cup,plate"), state("env_0/jackal", holding="")]))
    assert semantics.holding({"robot": "tiago", "jackal": "jackal", "ghost": "ghost"}, LEVELS) == {"robot": frozenset({"cup", "plate"}), "jackal": frozenset()}


def test_holding_is_unmeasured_without_the_field() -> None:
    semantics = Semantics()
    semantics.update(SemanticSnapshot(entities=[state("env_0/tiago", phase="1")]))
    assert semantics.holding({"tiago": "tiago"}, LEVELS) is None
