from __future__ import annotations

from human_steering.driver import (
    RUN_THRESHOLD_MPS,
    Intent,
    IntentStore,
    _empty_manifest_due,
    _roster_state_label,
    _roster_waypoint_progress,
    _viz_matches,
    auto_state,
)


def test_driver_module_imports_without_ros() -> None:
    # the module-level guards (GaitGenerator/LIMITS, arena_people_msgs, ...) must
    # keep driver.py importable even when no ROS install is sourced.
    import human_steering.driver as driver_module

    assert driver_module is not None


def test_auto_state_idle_below_threshold() -> None:
    assert auto_state(0.0) == 0


def test_auto_state_walking_between_thresholds() -> None:
    assert auto_state(0.5) == 1


def test_auto_state_running_at_and_above_threshold() -> None:
    assert auto_state(RUN_THRESHOLD_MPS) == 2
    assert auto_state(RUN_THRESHOLD_MPS + 1.0) == 2


def test_intent_default_is_not_held() -> None:
    assert Intent().held is False


def test_intent_store_resync_seeds_idle_ped() -> None:
    store = IntentStore()
    store.resync("alice", 1.0, 2.0, 0.3)
    assert store.pose("alice") == (1.0, 2.0, 0.3)


def test_intent_store_resync_skips_held_ped() -> None:
    store = IntentStore()
    store.get("alice").held = True
    store.set_pose("alice", 5.0, 5.0, 0.0)
    store.resync("alice", 1.0, 2.0, 0.3)
    # the bus position must not clobber the ped's own integrated pose while held.
    assert store.pose("alice") == (5.0, 5.0, 0.0)


def test_intent_store_teleport_overrides_regardless_of_mode() -> None:
    store = IntentStore()
    store.get("alice").mode = "waypoints"
    store.set_pose("alice", 5.0, 5.0, 0.0)
    store.teleport("alice", 9.0, 9.0, 1.0)
    # GUI-initiated teleport reseeds the integrator immediately, unlike resync.
    assert store.pose("alice") == (9.0, 9.0, 1.0)


def test_intent_store_teleport_keeps_old_yaw_if_not_given() -> None:
    store = IntentStore()
    store.set_pose("alice", 0.0, 0.0, 0.75)
    store.teleport("alice", 1.0, 1.0)
    assert store.pose("alice") == (1.0, 1.0, 0.75)


def test_intent_store_episode_change_clears_intents() -> None:
    store = IntentStore()
    store.get("alice").mode = "waypoints"
    store.set_pose("alice", 1.0, 1.0, 0.0)

    # first observation only seeds the episode id, nothing to clear yet.
    assert store.on_episode(1) is False
    assert store.get("alice").mode == "waypoints"

    # same episode id again: still no clear.
    assert store.on_episode(1) is False
    assert store.get("alice").mode == "waypoints"

    # a genuine episode change clears every intent and pose seed.
    assert store.on_episode(2) is True
    assert store.get("alice").mode == "idle"
    assert store.pose("alice") is None


def test_intent_store_forget_drops_intent_and_pose() -> None:
    store = IntentStore()
    store.get("alice").mode = "teleop"
    store.set_pose("alice", 1.0, 1.0, 0.0)
    store.forget("alice")
    assert "alice" not in store
    assert store.pose("alice") is None


def test_intent_store_held_lists_only_claimed_peds() -> None:
    store = IntentStore()
    store.get("untouched_ped")
    store.get("held_ped").held = True
    names = {name for name, _intent in store.held()}
    assert names == {"held_ped"}


def test_intent_store_expire_teleop_stops_motion_but_keeps_claim() -> None:
    store = IntentStore()
    intent = store.get("alice")
    intent.held = True
    intent.mode = "teleop"
    intent.teleop_twist = (1.0, 0.0, 0.0)
    intent.teleop_last_cmd_wall = 0.0
    dropped = store.expire_teleop("alice", now_wall=1.0, deadman_s=0.5)
    assert dropped is True
    assert intent.mode == "idle"
    assert intent.teleop_twist == (0.0, 0.0, 0.0)
    assert intent.held is True


def test_intent_store_expire_teleop_keeps_fresh_command() -> None:
    store = IntentStore()
    intent = store.get("alice")
    intent.mode = "teleop"
    intent.teleop_last_cmd_wall = 0.0
    dropped = store.expire_teleop("alice", now_wall=0.1, deadman_s=0.5)
    assert dropped is False
    assert intent.mode == "teleop"


def test_roster_state_label_from_animation_state() -> None:
    assert _roster_state_label(None, 0) == "IDLE"
    assert _roster_state_label(None, 1) == "WALKING"
    assert _roster_state_label(None, 2) == "RUNNING"


def test_roster_state_label_teleop_overrides_animation_state() -> None:
    assert _roster_state_label(Intent(mode="teleop"), 1) == "TELEOP"


def test_roster_state_label_non_teleop_intent_uses_animation_state() -> None:
    assert _roster_state_label(Intent(mode="waypoints"), 2) == "RUNNING"


def test_roster_waypoint_progress_none_when_not_driving_waypoints() -> None:
    assert _roster_waypoint_progress(None) is None
    assert _roster_waypoint_progress(Intent(mode="teleop")) is None


def test_roster_waypoint_progress_none_when_total_unset() -> None:
    assert _roster_waypoint_progress(Intent(mode="waypoints")) is None


def test_roster_waypoint_progress_non_looping_climbs_and_clamps() -> None:
    intent = Intent(mode="waypoints", loop=False)
    intent.waypoint_total = 3
    intent.waypoints = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    assert _roster_waypoint_progress(intent) == "wp 1/3"
    intent.waypoint_cursor = 1
    assert _roster_waypoint_progress(intent) == "wp 2/3"
    intent.waypoint_cursor = 3
    assert _roster_waypoint_progress(intent) == "wp 3/3"


def test_roster_waypoint_progress_looping_reports_total() -> None:
    intent = Intent(mode="waypoints", loop=True)
    intent.waypoint_total = 2
    intent.waypoints = [(0.0, 0.0), (1.0, 0.0)]
    assert _roster_waypoint_progress(intent) == "loop (2 wp)"


def test_empty_manifest_due_only_on_nonempty_to_empty_transition() -> None:
    assert _empty_manifest_due(0, 0) is False
    assert _empty_manifest_due(0, 3) is False
    assert _empty_manifest_due(2, 1) is False
    assert _empty_manifest_due(1, 0) is True


def test_viz_matches_node_ns_or_env_ns_or_basename() -> None:
    node_ns = "/arena/env_0/arena_env_node"
    assert _viz_matches(node_ns, node_ns)
    assert _viz_matches(node_ns, "/arena/env_0")
    assert _viz_matches(node_ns, "arena/env_0")
    assert _viz_matches(node_ns, "env_0")
    assert not _viz_matches(node_ns, "env_1")
