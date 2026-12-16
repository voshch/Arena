"""Pose profiles of the agent types the arena_humansim engine reports, resolved before the publish tick reads them."""

from __future__ import annotations

import typing
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("arena_humansim_msgs")

from arena_humansim.core.interaction_kinds import InteractionType
from arena_humansim_msgs.msg import AgentMeta
from arena_people_msgs.msg import Pedestrian

from humansim_bridge_rig import BridgeRig
from arena_runtime.humans import hands
from arena_runtime.humans.hands import Grip, grasp, held_pose
from arena_runtime.humans.profile import load_library
from arena_runtime.humans.steady import steady_head


@pytest.fixture
def rig() -> typing.Iterator[BridgeRig]:
    with BridgeRig() as rig:
        yield rig


def _warnings(rig: BridgeRig, since: int) -> list[str]:
    return [line for line in rig.node.log_lines[since:] if line.startswith("warning:")]


def test_agent_meta_resolves_the_reported_types_with_their_grips(rig: BridgeRig, tmp_path: Path) -> None:
    caner = tmp_path / "caner.yaml"
    caner.write_text("name: caner\nextends: adult\npose:\n  hold: {r: 0.0125}\n")
    adapter = rig.bridge
    logged = len(rig.node.log_lines)
    adapter._remember_agent_type_path(str(caner))

    adapter._agent_meta_callback(AgentMeta(agent_id=[3, 4], agent_type=["caner", "adult"]))

    assert set(adapter._pose_profiles) == {str(caner), "adult"}
    assert adapter._pose_profiles[str(caner)].hold == {"r": Grip(0.0125)}
    assert adapter._pose_profiles["adult"].hold == {}
    assert adapter._pose_profile_for(str(caner)) is adapter._pose_profiles[str(caner)]
    assert set(held_pose(adapter._pose_profiles[str(caner)].hold)) >= {"r_curl_index", "r_curl_thumb"}
    assert _warnings(rig, logged) == []


PUSHER = "name: pusher\nextends: adult\npose:\n  hold: {r: 0.0125}\n  while:\n    PUSH_WHEELCHAIR:\n      walk: {base: walk_pushwheelchair}\n      hold: {l: 0.014, r: 0.014}\n"


def test_an_interaction_grip_is_solved_when_its_type_arrives(rig: BridgeRig, tmp_path: Path) -> None:
    pusher = tmp_path / "pusher.yaml"
    pusher.write_text(PUSHER)
    adapter = rig.bridge
    logged = len(rig.node.log_lines)
    adapter._remember_agent_type_path(str(pusher))
    grasp.cache_clear()

    adapter._agent_meta_callback(AgentMeta(agent_id=[3], agent_type=["pusher"]))

    profile = adapter._pose_profiles[str(pusher)]
    assert profile.hold == {"r": Grip(0.0125)}
    assert profile.while_in("PUSH_WHEELCHAIR").hold == {"l": Grip(0.014), "r": Grip(0.014)}
    assert grasp.cache_info().misses == 3
    assert _warnings(rig, logged) == []


def test_unsolvable_grips_leave_the_hands_unheld_and_the_push_keeps_its_walk(rig: BridgeRig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise OSError("no template hand")

    pusher = tmp_path / "pusher.yaml"
    pusher.write_text(PUSHER)
    monkeypatch.setattr(hands, "load_template", missing)
    grasp.cache_clear()
    adapter = rig.bridge
    logged = len(rig.node.log_lines)
    adapter._remember_agent_type_path(str(pusher))

    adapter._agent_meta_callback(AgentMeta(agent_id=[3], agent_type=["pusher"]))

    profile = adapter._pose_profiles[str(pusher)]
    pushing = profile.while_in("PUSH_WHEELCHAIR")
    assert profile.hold == {} and pushing.hold == {}
    assert pushing.walk.joints == steady_head(load_library()["walk_pushwheelchair"]).joints
    assert sorted("while in PUSH_WHEELCHAIR" in warning for warning in _warnings(rig, logged)) == [False, True]


def test_a_ped_in_a_humansim_interaction_names_it_for_its_pose_profile(rig: BridgeRig) -> None:
    adapter = rig.bridge
    pushing = Pedestrian(interaction_id=4, interaction_type=int(InteractionType.PUSH_WHEELCHAIR))
    free = Pedestrian(interaction_id=-1, interaction_type=int(InteractionType.PUSH_WHEELCHAIR))

    assert adapter._interaction(pushing) == "PUSH_WHEELCHAIR"
    assert adapter._interaction(free) is None
