from __future__ import annotations

import math

import numpy as np
import pytest

from arena_runtime.humans.animation_manager import JOINT_NAMES, UPRIGHT, Animation, AnimationManager, nlerp
from arena_runtime.humans.clips import AssetClips, NoClips

ARMS = {"l_y_collar", "l_p_collar", "l_y_shoulder", "l_p_shoulder", "l_r_shoulder", "l_elbow", "r_y_collar", "r_p_collar", "r_y_shoulder", "r_p_shoulder", "r_r_shoulder", "r_elbow"}
FPS = 20.0
DT = 0.1


class StubLogger:
    def __init__(self):
        self.lines: list[str] = []

    def info(self, msg: str) -> None:
        self.lines.append(msg)

    def warning(self, msg: str) -> None:
        self.lines.append(msg)


def const_frames(value: float, n: int) -> list[dict]:
    return [{"angles": dict.fromkeys(JOINT_NAMES, value)} for _ in range(n)]


@pytest.fixture()
def mgr() -> AnimationManager:
    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=NoClips())
    m.register_transient("zero_base", const_frames(0.0, 40), loop=True)
    m.map_state_to_animation(0, "zero_base")
    return m


def step(mgr: AnimationManager, agent: int, n: int = 1, dt: float = DT) -> dict[str, float]:
    out = {}
    for _ in range(n):
        out = mgr.compute(agent, 0, 0.0, dt)
    return out


def test_state_map_defaults():
    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=NoClips())
    assert m.state_to_animation_map == {0: "idle", 1: "walk", 2: "run", 3: "idle", 4: "idle", 5: "idle", 6: "idle"}
    for state in range(7):
        angles = m.compute(1, state, 1.0, DT)
        assert set(angles) == set(JOINT_NAMES)


@pytest.mark.clips("talk_with_arm_gesture_v1")
def test_stored_clips_zero_fill_missing_contract_joints():
    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=AssetClips())
    m.cache_animations(["talk_with_arm_gesture_v1"])  # recorded without the wrist channels
    frames = m.animations["talk_with_arm_gesture_v1"].frames
    assert all(set(JOINT_NAMES) <= set(frame["angles"]) for frame in frames)
    assert all(frame["angles"][joint] == 0.0 for frame in frames for joint in ("l_r_wrist", "l_wrist", "r_r_wrist", "r_wrist"))


def test_transient_register_drop_forget(mgr):
    anim = mgr.register_transient("t1", const_frames(0.5, 10), owner=7)
    assert isinstance(anim, Animation)
    assert anim.n_frames == 10 and anim.duration == pytest.approx(0.5) and anim.fps == FPS and not anim.loop
    assert mgr.animations["t1"] is anim
    slow = mgr.register_transient("t2", const_frames(0.5, 10), fps=10.0, loop=True, owner=7)
    assert slow.duration == pytest.approx(1.0) and slow.loop
    mgr.register_transient("t3", const_frames(0.5, 10), owner=8)
    mgr.drop_animation("t1")
    assert "t1" not in mgr.animations
    mgr.forget(7)
    assert "t2" not in mgr.animations
    assert "t3" in mgr.animations
    mgr.forget(8)
    assert "t3" not in mgr.animations


def test_envelope_fade_in_and_out(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 40))  # 2.0 s, non-loop
    ended = []
    mgr.set_ped_blend(1, ov, blend_joints=ARMS, blend_weight=1.0, fade_in_s=0.5, fade_out_s=0.5, on_end=ended.append)
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.2)  # elapsed 0.1 / 0.5
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.4)
    assert step(mgr, 1, 3)["l_elbow"] == pytest.approx(1.0)  # elapsed 0.5
    assert step(mgr, 1, 5)["l_elbow"] == pytest.approx(1.0)  # mid clip, t = 1.0
    assert step(mgr, 1, 6)["l_elbow"] == pytest.approx(0.8)  # t = 1.6, remaining 0.4 / 0.5
    assert step(mgr, 1, 2)["l_elbow"] == pytest.approx(0.4)  # t = 1.8
    assert ended == []
    assert step(mgr, 1, 2)["l_elbow"] == pytest.approx(0.0)  # t = 2.0, faded out and dropped
    assert ended == [1]
    assert 1 not in mgr._ped_blend
    assert step(mgr, 1, 3)["l_elbow"] == pytest.approx(0.0)
    assert ended == [1]


def test_envelope_weight_scales(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 40), loop=True)
    mgr.set_ped_blend(1, ov, blend_joints=ARMS, blend_weight=0.5, fade_in_s=1.0)
    assert step(mgr, 1)["r_elbow"] == pytest.approx(0.05)
    assert step(mgr, 1, 9)["r_elbow"] == pytest.approx(0.5)
    assert step(mgr, 1, 30)["r_elbow"] == pytest.approx(0.5)  # looping: no fade-out, no end


def test_on_end_fires_once_without_fade(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 10))  # 0.5 s
    ended = []
    mgr.set_ped_blend(1, ov, blend_joints=ARMS, on_end=ended.append)
    step(mgr, 1, 4)
    assert ended == []
    step(mgr, 1)
    assert ended == [1]
    assert step(mgr, 1, 5)["l_elbow"] == pytest.approx(1.0)  # holds the last frame
    assert ended == [1]
    assert mgr._ped_blend[1]["arm"].anim is ov


def test_clear_ped_blend_with_fade(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 40), loop=True)
    ended = []
    mgr.set_ped_blend(1, ov, blend_joints=ARMS, on_end=ended.append)
    assert step(mgr, 1, 3)["l_elbow"] == pytest.approx(1.0)
    mgr.clear_ped_blend(1, fade_out_s=0.5)
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.8)
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.6)
    mgr.clear_ped_blend(1, fade_out_s=5.0)  # already releasing: no restart
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.4)
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.2)
    assert ended == []
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.0)
    assert ended == [1]
    assert 1 not in mgr._ped_blend
    step(mgr, 1, 3)
    assert ended == [1]


def test_clear_ped_blend_immediate(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 40), loop=True)
    ended = []
    mgr.set_ped_blend(1, ov, blend_joints=ARMS, on_end=ended.append)
    step(mgr, 1, 2)
    mgr.clear_ped_blend(1)
    assert 1 not in mgr._ped_blend
    assert step(mgr, 1)["l_elbow"] == pytest.approx(0.0)
    assert ended == []
    mgr.set_ped_blend(1, ov, blend_joints=ARMS)
    step(mgr, 1)
    mgr.set_ped_blend(1, None)
    assert 1 not in mgr._ped_blend


def test_overlay_identity(mgr):
    a = mgr.register_transient("same", const_frames(1.0, 40))
    mgr.set_ped_blend(1, a, blend_joints=ARMS)
    step(mgr, 1, 5)
    assert mgr._overlay_playhead[(1, "arm")] == pytest.approx(0.5)
    mgr.set_ped_blend(1, a, blend_joints=ARMS)
    assert mgr._overlay_playhead[(1, "arm")] == pytest.approx(0.5)  # same object: untouched
    b = mgr.register_transient("same", const_frames(1.0, 40))
    mgr.set_ped_blend(1, b, blend_joints=ARMS)
    assert mgr._ped_blend[1]["arm"].anim is b
    assert mgr._overlay_playhead[(1, "arm")] == pytest.approx(0.0)  # different object, same name: reset
    mgr.set_ped_blend(1, "same", blend_joints=ARMS)  # name resolves to the current object
    assert mgr._ped_blend[1]["arm"].anim is b


def test_compute_gesture_calls_hook(mgr):
    calls = []
    mgr.gesture_hook = lambda agent_id, gesture, dt: calls.append((agent_id, gesture, dt))
    req = {"kind": "point", "target": (1.0, 2.0, 1.5)}
    mgr.compute(3, 0, 0.0, DT, gesture=req)
    assert calls == [(3, req, DT)]
    mgr.compute(3, 0, 0.0, DT)
    assert calls[-1] == (3, None, DT)
    mgr.gesture_hook = None
    mgr.compute(3, 0, 0.0, DT, gesture=req)
    assert len(calls) == 2


def test_slots_are_independent(mgr):
    arm = mgr.register_transient("arm", const_frames(1.0, 40), loop=True)
    head = mgr.register_transient("head", const_frames(0.5, 10))  # 0.5 s, non-loop
    ended = []
    mgr.set_ped_blend(1, arm, blend_joints=ARMS, slot="arm")
    mgr.set_ped_blend(1, head, blend_joints={"y_head"}, fade_in_s=0.5, on_end=ended.append, slot="head")
    assert set(mgr._ped_blend[1]) == {"arm", "head"}
    a = step(mgr, 1)
    assert a["l_elbow"] == pytest.approx(1.0)
    assert a["y_head"] == pytest.approx(0.1)  # own envelope: 0.1 / 0.5
    assert mgr._overlay_playhead[(1, "arm")] != mgr._overlay_playhead[(1, "head")]
    a = step(mgr, 1, 4)
    assert a["y_head"] == pytest.approx(0.5) and a["l_elbow"] == pytest.approx(1.0)
    assert ended == [1]  # head clip ended, arm keeps looping
    mgr.clear_ped_blend(1, slot="head")
    assert set(mgr._ped_blend[1]) == {"arm"}
    assert (1, "head") not in mgr._overlay_playhead
    a = step(mgr, 1)
    assert a["y_head"] == pytest.approx(0.0) and a["l_elbow"] == pytest.approx(1.0)
    mgr.clear_ped_blend(1)
    assert 1 not in mgr._ped_blend
    assert not any(k[0] == 1 for k in mgr._overlay_playhead)


def test_clear_one_slot_with_fade_keeps_the_other(mgr):
    arm = mgr.register_transient("arm", const_frames(1.0, 40), loop=True)
    head = mgr.register_transient("head", const_frames(1.0, 40), loop=True)
    mgr.set_ped_blend(1, arm, blend_joints=ARMS, slot="arm")
    mgr.set_ped_blend(1, head, blend_joints={"y_head"}, slot="head")
    step(mgr, 1)
    mgr.clear_ped_blend(1, fade_out_s=0.5, slot="arm")
    a = step(mgr, 1)
    assert a["l_elbow"] == pytest.approx(0.8) and a["y_head"] == pytest.approx(1.0)
    a = step(mgr, 1, 4)
    assert a["l_elbow"] == pytest.approx(0.0) and a["y_head"] == pytest.approx(1.0)
    assert set(mgr._ped_blend[1]) == {"head"}


def test_forget_drops_all_slots(mgr):
    arm = mgr.register_transient("arm", const_frames(1.0, 40), loop=True, owner=1)
    head = mgr.register_transient("head", const_frames(1.0, 40), loop=True, owner=1)
    mgr.set_ped_blend(1, arm, blend_joints=ARMS, slot="arm")
    mgr.set_ped_blend(1, head, blend_joints={"y_head"}, slot="head")
    step(mgr, 1)
    mgr.forget(1)
    assert 1 not in mgr._ped_blend
    assert not any(k[0] == 1 for k in mgr._overlay_playhead)
    assert "arm" not in mgr.animations and "head" not in mgr.animations


def test_loop_from_plays_intro_once(mgr):
    frames = const_frames(0.0, 2) + const_frames(1.0, 2) + const_frames(2.0, 2)  # intro 0.2 s, loop tail 0.4 s
    ov = mgr.register_transient("intro", frames, loop=True, loop_from=2)
    mgr.set_ped_blend(7, ov, blend_joints=ARMS)
    assert mgr._overlay_playhead[(7, "arm")] == 0.0  # intro clips start at the head
    seq = [step(mgr, 7, dt=0.05)["l_elbow"] for _ in range(9)]
    assert seq == pytest.approx([0.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0])  # wraps to loop_from, never back into the intro


def test_overlay_joints_flip_back_mid_fade_reramps_from_current_weight(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 40), loop=True)
    mgr.set_ped_blend(1, ov, blend_joints=ARMS | {"waist"})
    assert step(mgr, 1)["waist"] == pytest.approx(1.0)
    mgr.set_overlay_joints(1, "arm", ARMS, fade_s=0.5)
    assert step(mgr, 1)["waist"] == pytest.approx(0.8)
    assert step(mgr, 1)["waist"] == pytest.approx(0.6)
    overlay = mgr._ped_blend[1]["arm"]
    assert overlay.joint_weight("waist") == pytest.approx(0.6)
    mgr.set_overlay_joints(1, "arm", ARMS | {"waist"}, fade_s=0.5)
    assert overlay.ramps["waist"][:2] == pytest.approx([0.6, 1.0])
    assert step(mgr, 1)["waist"] == pytest.approx(0.68)
    assert step(mgr, 1, 4)["waist"] == pytest.approx(1.0)
    assert "waist" not in overlay.ramps and "waist" in overlay.joints
    mgr.set_overlay_joints(1, "arm", ARMS, fade_s=0.5)
    step(mgr, 1, 5)
    assert "waist" not in overlay.joints and step(mgr, 1)["waist"] == pytest.approx(0.0)


def test_clear_slot_with_ramps_drops_it(mgr):
    ov = mgr.register_transient("ov", const_frames(1.0, 40), loop=True)
    mgr.set_ped_blend(1, ov, blend_joints=ARMS | {"waist"})
    step(mgr, 1)
    mgr.set_overlay_joints(1, "arm", ARMS, fade_s=0.5)
    step(mgr, 1)
    assert mgr._ped_blend[1]["arm"].ramps
    mgr.clear_ped_blend(1, slot="arm")
    assert 1 not in mgr._ped_blend
    a = step(mgr, 1)
    assert a["waist"] == pytest.approx(0.0) and a["l_elbow"] == pytest.approx(0.0)


def test_set_ped_blend_carry_ramps_preserves_ramps(mgr):
    first = mgr.register_transient("first", const_frames(1.0, 40), loop=True)
    second = mgr.register_transient("second", const_frames(1.0, 40), loop=True)
    mgr.set_ped_blend(1, first, blend_joints=ARMS | {"waist"})
    step(mgr, 1)
    mgr.set_overlay_joints(1, "arm", ARMS, fade_s=0.5)
    assert step(mgr, 1)["waist"] == pytest.approx(0.8)
    old = mgr._ped_blend[1]["arm"]
    mgr.set_ped_blend(1, second, blend_joints=ARMS, carry_ramps=True)
    new = mgr._ped_blend[1]["arm"]
    assert new is not old and new.anim is second
    assert new.joints == ARMS | {"waist"} and new.joints is not old.joints
    assert new.ramps == old.ramps and new.ramps["waist"] is not old.ramps["waist"]
    assert step(mgr, 1)["waist"] == pytest.approx(0.6)
    assert old.ramps["waist"][2] == pytest.approx(0.1)
    step(mgr, 1, 3)
    assert "waist" not in new.joints
    mgr.set_ped_blend(1, first, blend_joints=ARMS | {"waist"})
    assert mgr._ped_blend[1]["arm"].joints == ARMS | {"waist"} and not mgr._ped_blend[1]["arm"].ramps


def test_start_s_overrides_the_loop_stagger(mgr):
    anim = mgr.register_transient("loop", const_frames(1.0, 40), loop=True)
    mgr.set_ped_blend(5, anim, slot="body")
    mgr.set_ped_blend(77, anim, slot="body", start_s=0.0)
    staggered = {slot: playhead for slot, _, playhead, _ in mgr.overlays(5)}
    locked = {slot: playhead for slot, _, playhead, _ in mgr.overlays(77)}
    assert staggered["body"] == pytest.approx((5 % 360) / 360.0 * anim.duration)
    assert locked["body"] == 0.0


def test_overlays_report_weight_after_envelope(mgr):
    anim = mgr.register_transient("wave_t", const_frames(1.0, 40), loop=False)
    mgr.set_ped_blend(1, anim, blend_weight=0.5, fade_in_s=1.0)
    step(mgr, 1, n=5)
    [(slot, overlay, playhead, weight)] = mgr.overlays(1)
    assert slot == "arm" and overlay.anim is anim
    assert playhead == pytest.approx(0.5)
    assert weight == pytest.approx(0.25)
    assert mgr.overlays(2) == []


def test_reverse_clip_plays_out_and_back(mgr):
    frames = const_frames(0.0, 1) + const_frames(1.0, 1) + const_frames(2.0, 1)
    ov = mgr.register_transient("pingpong", frames, loop=True, reverse=True)
    assert ov.cycle_frames == 4 and ov.duration == pytest.approx(4 / FPS)
    assert [ov.frame_index(i) for i in range(6)] == [0, 1, 2, 1, 0, 1]
    mgr.set_ped_blend(360, ov, blend_joints=ARMS)
    seq = [step(mgr, 360, dt=1 / FPS)["l_elbow"] for _ in range(8)]
    assert seq == pytest.approx([1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0])


def test_a_reverse_clip_must_loop(mgr):
    with pytest.raises(AssertionError):
        mgr.register_transient("bad", const_frames(0.0, 3), loop=False, reverse=True)


class _OneClip:
    """A clip source holding one in-memory clip."""

    def __init__(self, name: str, n: int, meta: dict, legacy: bool = False) -> None:
        import numpy as np

        from arena_simulation_setup.tree.assets.Animation import AnimationClip

        angles = np.zeros((n, 1))
        angles[:, 0] = np.arange(n) * 0.1  # l_elbow ramps 0.1 rad per frame
        self.clip = AnimationClip(name=name, joint_names=("l_elbow",), angles=angles, t=np.arange(n) / FPS, root_xy_yaw=np.zeros((n, 3)), animation_state=np.zeros(n, dtype=int), meta={"fps": FPS, **meta}, legacy=legacy)

    def names(self) -> list[str]:
        return [self.clip.name]

    def load(self, names):
        return {name: self.clip for name in names}


def test_annotation_loop_window_and_release():
    """loop_from (s) makes the frames before it an intro, release_from (s) cuts the tail off as the release."""
    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=_OneClip("windowed", 40, {"loop": True, "loop_from": 0.5, "release_from": 1.5}))
    anim = m.clip("windowed")
    assert anim is not None
    assert anim.n_frames == 30 and anim.loop_from == 10 and len(anim.release) == 10
    assert anim.release[0]["angles"]["l_elbow"] == pytest.approx(3.0)
    # the loop wraps from frame 29 back to frame 10, never into the release
    assert m._sample_single_animation(29.5 / FPS, anim)["l_elbow"] == pytest.approx(0.5 * (2.9 + 1.0))
    assert AnimationManager._loop_time(anim, 2.0) == pytest.approx(0.5 + (2.0 - 0.5) % 1.0)


def test_annotation_without_window_keeps_the_whole_clip():
    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=_OneClip("plain", 12, {"loop": True}))
    anim = m.clip("plain")
    assert anim is not None and anim.n_frames == 12 and anim.loop_from == 0 and anim.release == ()


@pytest.mark.parametrize("meta", [{"release_from": 5.0}, {"loop_from": 5.0}, {"reverse": True, "loop_from": 0.1}])
def test_annotation_window_outside_the_clip_is_rejected(meta):
    logger = StubLogger()
    m = AnimationManager(logger=logger, fps=FPS, clips=_OneClip("bad", 12, {"loop": True, **meta}))
    assert m.clip("bad") is None
    assert any("rejected" in line for line in logger.lines)


def test_clips_from_old_data_warn_once_with_their_names():
    logger = StubLogger()
    m = AnimationManager(logger=logger, fps=FPS, clips=_OneClip("stale", 12, {"loop": True}, legacy=True))
    assert m.clip("stale") is not None
    warned = [line for line in logger.lines if "old .npz data" in line]
    assert len(warned) == 1 and "stale" in warned[0]


def test_anim_clips_load_without_the_old_data_warning():
    logger = StubLogger()
    m = AnimationManager(logger=logger, fps=FPS, clips=_OneClip("fresh", 12, {"loop": True}))
    assert m.clip("fresh") is not None
    assert not [line for line in logger.lines if "old .npz data" in line]


def tilted_frames(quat: tuple[float, float, float, float], n: int) -> list[dict]:
    return [{"angles": dict.fromkeys(JOINT_NAMES, 0.0), "root_quat": list(quat)} for _ in range(n)]


SUPINE = (0.0, -math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))


def test_a_tilted_clip_reports_its_pelvis_tilt_by_its_blend_weight(mgr: AnimationManager) -> None:
    fall = mgr.register_transient("fall", tilted_frames(SUPINE, 40))
    assert fall.tilted and not mgr.animations["zero_base"].tilted
    step(mgr, 1)
    assert mgr.root_tilt(1) is None
    mgr.set_ped_blend(1, fall, blend_joints=set(JOINT_NAMES), slot="body")
    step(mgr, 1)
    assert mgr.root_tilt(1) == pytest.approx(SUPINE)
    mgr.set_ped_blend(2, fall, blend_joints=set(JOINT_NAMES), blend_weight=0.5, slot="body")
    step(mgr, 2)
    assert mgr.root_tilt(2) == pytest.approx(nlerp(UPRIGHT, SUPINE, 0.5))
    assert mgr.root_tilt(2)[1] == pytest.approx(-math.sin(math.pi / 8))  # half the pitch
    mgr.clear_ped_blend(1, slot="body")
    step(mgr, 1)
    assert mgr.root_tilt(1) is None
    mgr.forget(2)
    assert mgr.root_tilt(2) is None


def test_the_pelvis_tilt_follows_the_playhead_between_frames(mgr: AnimationManager) -> None:
    frames = tilted_frames(UPRIGHT, 1) + tilted_frames(SUPINE, 1) + tilted_frames(SUPINE, 2)
    fall = mgr.register_transient("fall", frames)
    mgr.set_ped_blend(1, fall, blend_joints=set(JOINT_NAMES), slot="body")
    step(mgr, 1, dt=0.025)  # half way from frame 0 to frame 1 at 20 fps
    assert mgr.root_tilt(1) == pytest.approx(nlerp(UPRIGHT, SUPINE, 0.5))


def _body_clip(n: int = 4) -> list[dict]:
    quarter = np.array([0.0, 0.0, 0.3826834, 0.9238795])
    return [{"angles": dict.fromkeys(JOINT_NAMES, 0.0), "body": np.array([quarter, quarter]), "body_pelvis": np.array([0.0, 0.0, -0.2])} for _ in range(n)]


def test_a_playing_clip_queues_its_body_group_with_the_slot_weight(mgr: AnimationManager) -> None:
    mgr.animations["body_clip"] = Animation(name="body_clip", frames=_body_clip(), n_frames=4, duration=0.2, body_joints=("pelvis", "left_knee"))
    mgr.set_ped_blend(1, "body_clip", blend_joints={"l_knee"}, slot="legs")
    mgr.compute(1, 0, 0.0, 0.05)
    (layer,) = mgr.body_layers(1)
    assert set(layer.rotations) == {"left_knee"}
    assert layer.pelvis is None


def test_a_whole_body_clip_owns_the_joints_without_dofs_and_the_pelvis_offset(mgr: AnimationManager) -> None:
    mgr.animations["body_clip"] = Animation(name="body_clip", frames=_body_clip(), n_frames=4, duration=0.2, body_joints=("pelvis", "left_knee"))
    mgr.set_ped_blend(1, "body_clip", blend_joints=set(JOINT_NAMES), slot="body")
    mgr.compute(1, 0, 0.0, 0.05)
    (layer,) = mgr.body_layers(1)
    assert set(layer.rotations) == {"pelvis", "left_knee"}
    assert layer.pelvis == pytest.approx([0.0, 0.0, -0.2])


def test_a_forgotten_agent_loses_its_body_layers(mgr: AnimationManager) -> None:
    mgr.animations["body_clip"] = Animation(name="body_clip", frames=_body_clip(), n_frames=4, duration=0.2, body_joints=("pelvis",))
    mgr.set_ped_blend(1, "body_clip", blend_joints=set(JOINT_NAMES), slot="body")
    mgr.compute(1, 0, 0.0, 0.05)
    mgr.forget(1)
    assert mgr.body_layers(1) == []


def test_a_changed_profile_crossfades_the_gait() -> None:
    from arena_runtime.humans.profile import resolve_pose_profile

    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=NoClips())
    walk = resolve_pose_profile({})
    push = resolve_pose_profile({"walk": {"base": "walk_pushwheelchair"}})
    for _ in range(5):
        m.compute(1, 1, 1.0, DT, profile=walk)
    first = m.compute(1, 1, 1.0, DT, profile=push)
    phi = m.gait_generator.phase(1)
    gen = m.gait_generator.__class__()
    old = gen.compute(9, 1, 1.0, 0.0, phase=phi, profile=walk)
    new = gen.compute(9, 1, 1.0, 0.0, phase=phi, profile=push)
    assert m.profile_fade(1) is not None and 0.0 < m.profile_fade(1)[1] < 0.1
    assert first["l_elbow"] == pytest.approx(old["l_elbow"], abs=0.1 * abs(new["l_elbow"] - old["l_elbow"]) + 1e-6)
    out = first
    for _ in range(round(AnimationManager.PROFILE_CROSSFADE_S / DT) + 1):
        out = m.compute(1, 1, 1.0, DT, profile=push)
    phi = m.gait_generator.phase(1)
    assert m.profile_fade(1) is None
    assert out == pytest.approx(gen.compute(9, 1, 1.0, 0.0, phase=phi, profile=push))


def test_stopping_blends_the_stride_into_the_stance() -> None:
    from arena_runtime.humans.profile import resolve_pose_profile

    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=NoClips())
    walk = resolve_pose_profile({"walk": {"base": "walk_whitecane"}})
    for _ in range(7):
        m.compute(1, 1, 0.8, DT, profile=walk)
    first = m.compute(1, 0, 0.0, DT, profile=walk)
    gen = m.gait_generator.__class__()
    phi = m.gait_generator.phase(1)
    stride, stance = gen.compute(9, 1, 0.0, 0.0, phase=phi, profile=walk), gen.compute(9, 0, 0.0, 0.0, phase=phi, profile=walk)
    w = DT / AnimationManager.BASE_CROSSFADE_S
    assert first == pytest.approx({name: stride[name] * (1.0 - w) + stance[name] * w for name in JOINT_NAMES})
    out = first
    for _ in range(round(AnimationManager.BASE_CROSSFADE_S / DT)):
        out = m.compute(1, 0, 0.0, DT, profile=walk)
    assert out == pytest.approx(gen.compute(9, 0, 0.0, 0.0, phase=m.gait_generator.phase(1), profile=walk))


def test_changing_back_mid_fade_reverses_it_without_a_jump() -> None:
    from arena_runtime.humans.profile import resolve_pose_profile

    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=NoClips())
    walk = resolve_pose_profile({})
    push = resolve_pose_profile({"walk": {"base": "walk_pushwheelchair"}})
    m.compute(1, 1, 1.0, DT, profile=walk)
    for _ in range(3):
        m.compute(1, 1, 1.0, DT, profile=push)
    w = m.profile_fade(1)[1]
    m.compute(1, 1, 1.0, DT, profile=walk)
    fade = m.profile_fade(1)
    assert fade is not None and fade[0] is push
    assert 1.0 - w <= fade[1] < 1.0, "the walk comes back from where the fade had got to, not from nothing"


def test_flipping_walk_and_idle_mid_fade_moves_no_joint_faster_than_a_fade() -> None:
    m = AnimationManager(logger=StubLogger(), fps=FPS, clips=NoClips())
    dt = 0.05
    for _ in range(10):
        m.compute(1, 1, 1.0, dt, phase=1.0)
    gen = m.gait_generator.__class__()
    walk, idle = gen.compute(9, 1, 1.0, 0.0, phase=1.0), gen.compute(9, 0, 1.0, 0.0, phase=1.0)
    step = max(abs(walk[name] - idle[name]) for name in JOINT_NAMES) * dt / AnimationManager.BASE_CROSSFADE_S
    prev = m.compute(1, 1, 1.0, dt, phase=1.0)
    jumps = []
    for k in range(40):
        out = m.compute(1, 0 if (k // 4) % 2 == 0 else 1, 1.0, dt, phase=1.0)
        jumps.append(max(abs(out[name] - prev[name]) for name in JOINT_NAMES))
        prev = out
    assert max(jumps) <= 2.0 * step + 1e-9
