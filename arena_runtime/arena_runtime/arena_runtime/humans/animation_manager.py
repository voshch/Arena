from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

import attrs
import numpy as np
from arena_simulation_setup.shared.body import JOINT_DOFS

from .clips import AssetClips, ClipSource, joint_mask
from .gait import GaitGenerator, GaitStep
from .hands import COUNT_CLIP, COUNT_JOINTS, count_frames
from .profile import PoseProfile

JOINT_NAMES = GaitGenerator.JOINT_NAMES

if TYPE_CHECKING:
    from arena_simulation_setup.tree.assets.Animation import AnimationClip
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import JointState
else:
    try:
        from sensor_msgs.msg import JointState
    except ImportError:
        JointState = None


Quat = tuple[float, float, float, float]  # xyzw
UPRIGHT: Quat = (0.0, 0.0, 0.0, 1.0)


def nlerp(a: Sequence[float], b: Sequence[float], w: float) -> Quat:
    """Normalized blend of xyzw quaternions a -> b by w, along the shorter arc."""
    sign = -1.0 if sum(x * y for x, y in zip(a, b, strict=True)) < 0.0 else 1.0
    q = [x * (1.0 - w) + sign * y * w for x, y in zip(a, b, strict=True)]
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


class AnimationLogger(Protocol):
    def info(self, message: str, /) -> object: ...

    def warning(self, message: str, /) -> object: ...


@attrs.frozen(eq=False)
class BodyLayer:
    """One playing clip's body group this tick: rotations by joint with their weight, its pelvis displacement when it owns the whole body."""

    rotations: dict[str, tuple[Quat, float]]
    pelvis: np.ndarray | None
    weight: float


@attrs.define
class Animation:
    name: str
    frames: list[dict]
    n_frames: int
    duration: float
    loop: bool = True
    fps: float = 20.0
    loop_from: int = 0  # looping clips wrap back to this frame, so an intro plays once
    joints: tuple[str, ...] = ()  # joints the clip moves, empty = all (canned clips carry this from annotations)
    reverse: bool = False  # loop forward then backward
    release: tuple[dict, ...] = ()  # frames played when the clip's gesture slot ends, empty = fade out
    body_joints: tuple[str, ...] = ()  # joints of the clip's body group, empty without one

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def tilted(self) -> bool:
        """Frames carry a pelvis tilt (``root_quat``): the body is pelvis-relative and the ped's pose takes the tilt."""
        return bool(self.frames) and "root_quat" in self.frames[0]

    @property
    def cycle_frames(self) -> int:
        """Frames in one loop cycle: a reverse clip plays out and back without repeating its end frames."""
        return 2 * self.n_frames - 2 if self.reverse and self.n_frames > 1 else self.n_frames

    def frame_index(self, position: int) -> int:
        """Clip frame at a cycle position, folding the return leg of a reverse clip."""
        cycle = self.cycle_frames
        position %= cycle
        return position if position < self.n_frames else cycle - position

    def __getitem__(self, index: int) -> dict:
        return self.frames[index]

    def __eq__(self, value: object, /) -> bool:
        # NOTE: Ensure animation name is unique
        if value is None:
            return False
        if not isinstance(value, Animation):
            raise NotImplementedError
        return self.name == value.name


@attrs.define
class Overlay:
    """One agent's overlay: the clip object plus its blend and envelope state."""

    anim: Animation
    joints: set[str]
    weight: float
    loop: bool
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0
    on_end: Callable[[int], None] | None = None
    elapsed: float = 0.0  # seconds since the overlay was set
    release_s: float = 0.0  # >0 once clear_ped_blend(fade_out_s) was called
    release_from: float = 1.0  # envelope value when the release started
    release_elapsed: float = 0.0
    ended: bool = False  # on_end already fired
    ramps: dict[str, list[float]] = attrs.field(factory=dict)  # joint -> [from, to, elapsed, duration], per-joint weight ramp

    def joint_weight(self, joint: str) -> float:
        ramp = self.ramps.get(joint)
        if ramp is None:
            return 1.0
        w0, w1, elapsed, dur = ramp
        return w1 if elapsed >= dur else w0 + (w1 - w0) * elapsed / dur

    def advance_ramps(self, dt: float) -> None:
        """Tick the per-joint ramps, joints that faded out leave the blend set."""
        for joint, ramp in list(self.ramps.items()):
            ramp[2] += dt
            if ramp[2] >= ramp[3]:
                del self.ramps[joint]
                if ramp[1] <= 0.0:
                    self.joints.discard(joint)

    @property
    def releasing(self) -> bool:
        return self.release_s > 0.0


_SYNTHESIS_STATES = {"walk": 1, "run": 2, "idle": 0}  # Pedestrian.msg state the gait generator synthesizes each from


@attrs.define
class _Transition:
    anim: Animation
    playhead: float
    t: float = 0.0
    gait_state: int | None = None  # set when crossfading between two synthesized gaits: the state faded out
    prior: _Transition | None = None


class AnimationManager:
    """
    Manages heterogeneous pedestrian animations with support for looping,
    clamped one-shot, and overlay/fusing animations on top of base walk cycles.
    """

    # Use GaitGenerator to systhesis poses instead of replaying animation
    USE_SYNTHESIS = list(_SYNTHESIS_STATES)

    BASE_CROSSFADE_S = 0.5
    PROFILE_CROSSFADE_S = 0.6  # an agent's gait profile changing (another agent type, an interaction's own) blends over this

    def __init__(
        self,
        logger: AnimationLogger,
        fps: float = 20.0,
        clips: ClipSource | None = None,
    ) -> None:
        """
        Args:
            fps: playback rate of synthesized and transient clips (MoMask/HumanML3D clips
                are commonly 20 fps), canned clips carry their own.
            clips: where canned clips come from, default the Animation assets.
        """
        self.logger = logger
        self._fps = fps
        self._clips = AssetClips() if clips is None else clips
        self._unavailable: set[str] = set()  # clip() already failed to load these

        self.animations: dict[str, Animation] = {}
        # Default one-shot animation list
        self.one_shot_animations = {"t-pose", "jump", "seated", "sit", "lie", "collapse_to_ground"}

        self.cache_animations([])
        count = count_frames(fps)
        self.animations[COUNT_CLIP] = Animation(name=COUNT_CLIP, frames=count, n_frames=len(count), duration=len(count) / fps, loop=True, fps=fps, joints=COUNT_JOINTS)

        # Core playhead tracking (per agent)
        self._playhead: dict[int, float] = {}
        self._overlay_playhead: dict[tuple[int, str], float] = {}

        # State tracking (per agent)
        self._ped_anim: dict[int, str] = {}  # Which pedestrian is playing which base animation
        self._ped_blend: dict[int, dict[str, Overlay]] = {}  # per pedestrian: overlays by slot, applied in insertion order
        self._transients: dict[int, set[str]] = {}  # transient clip names per owning agent

        # Called by compute() after the base pose, before the overlay: (agent_id, gesture, dt)
        self.gesture_hook: Callable[[int, object, float], None] | None = None

        # Procedural gait generator used as high-fidelity base walking/running fallback
        self.gait_generator = GaitGenerator()

        # Pedestrian.msg IDLE/WALKING/RUNNING/PANIC/SURPRISED/CURIOUS/THREATENING
        self.state_to_animation_map: dict[int, str] = {0: "idle", 1: "walk", 2: "run", 3: "idle", 4: "idle", 5: "idle", 6: "idle"}
        self._transitions: dict[int, _Transition] = {}  # base crossfade in flight per agent
        self._profiles: dict[int, PoseProfile] = {}  # profile of each agent's last compute()
        self._profile_fades: dict[int, list] = {}  # [profile faded out, seconds since], per agent changing profile
        self._body_layers: dict[int, list[BodyLayer]] = {}
        self._tilt: dict[int, Quat] = {}  # pelvis tilt the last compute() blended in, per agent with a tilted clip playing

    def map_state_to_animation(self, state: int, anim_name: str) -> None:
        """
        Map a Pedestrian.msg animation state index to a registered animation.
        """
        self.state_to_animation_map[state] = anim_name

    def cache_animations(self, animation_name: Sequence[str] | None = None, loop_mapping: dict[str, bool] | None = None) -> None:
        """
        Load canned clips from the clip source and cache them.

        Args:
            animation_name: Clips to load, default every clip the source has.
            loop_mapping: Loop override per clip, else the clip's annotation, else loop unless listed in one_shot_animations.
        """
        if loop_mapping is None:
            loop_mapping = {}

        for name in self.USE_SYNTHESIS:
            self.animations[name] = Animation(name=name, frames=[], n_frames=0, duration=0.0, loop=True, fps=self._fps)

        names = self._clips.names() if animation_name is None else list(animation_name)
        legacy: list[str] = []
        for name, clip in self._clips.load(names).items():
            if isinstance(clip, Exception):
                self.logger.warning(f"Animation `{name}` could not be loaded: {clip}")
                continue
            if name in self.animations:
                self.logger.warning(f"Animation `{name}` is already cached, overiding...")
            try:
                anim = self._from_clip(name, clip, loop_mapping.get(name))
            except ValueError as e:
                self.logger.warning(f"Animation `{name}` rejected: {e}")
                continue
            self.animations[name] = anim
            if clip.legacy:
                legacy.append(name)
            self.logger.info(f"Animation loaded: [{name}]: [{anim.n_frames} frames - {anim.duration}s at {anim.fps}, loop={anim.loop}{', reverse' if anim.reverse else ''}]")
        if legacy:
            self.logger.warning(f"{len(legacy)} clip(s) play old .npz data, run `arena asset expire` to refresh them: {', '.join(sorted(legacy))}")

    def _from_clip(self, name: str, clip: AnimationClip, loop: bool | None) -> Animation:
        """A canned clip; ``loop_from`` (s) makes the frames before it an intro played once, ``release_from`` (s) cuts the frames from it off as the release, played when the gesture ends."""
        meta = clip.meta
        frames = clip.frames(JOINT_NAMES)
        is_loop = loop if loop is not None else bool(meta.get("loop", name not in self.one_shot_animations))
        is_reverse = bool(meta.get("reverse", False))
        release: list[dict] = []
        if meta.get("release_from") is not None:
            cut = round(float(meta["release_from"]) * clip.fps)
            if not 0 < cut < len(frames):
                raise ValueError(f"release_from {meta['release_from']} outside the clip")
            frames, release = frames[:cut], frames[cut:]
        n_frames = len(frames)
        loop_from = round(float(meta.get("loop_from", 0.0)) * clip.fps)

        assert n_frames > 0, "Animation does not contain any frames"
        assert not (is_reverse and not is_loop), f"Animation {name} is reverse but does not loop"
        if not 0 <= loop_from < n_frames:
            raise ValueError(f"loop_from {meta.get('loop_from')} outside the clip")
        if is_reverse and loop_from:
            raise ValueError("reverse with an intro")

        cycle = 2 * n_frames - 2 if is_reverse and n_frames > 1 else n_frames
        return Animation(name=name, frames=frames, n_frames=n_frames, duration=cycle / clip.fps, loop=is_loop, fps=clip.fps, loop_from=loop_from, joints=joint_mask(meta.get("joints")), reverse=is_reverse, release=tuple(release), body_joints=clip.body_joints)

    def clip(self, name: str) -> Animation | None:
        """A cached clip, loaded from the clip source on first request (a clip published after launch). Failures are not retried."""
        if name not in self.animations and name not in self._unavailable:
            self.cache_animations([name])
            if name not in self.animations:
                self._unavailable.add(name)
        return self.animations.get(name)

    def register_transient(self, name: str, frames: Sequence[dict], fps: float | None = None, loop: bool = False, owner: int | None = None, loop_from: int = 0, reverse: bool = False, release: Sequence[dict] = ()) -> Animation:
        """Register a generated clip (list of {"angles": ...} frames) under ``name``, optionally owned by an agent."""
        fps = self._fps if fps is None else fps
        n_frames = len(frames)
        assert n_frames > 0, "Animation does not contain any frames"
        assert 0 <= loop_from < n_frames, f"loop_from {loop_from} outside the clip"
        assert not (reverse and not loop), f"Animation {name} is reverse but does not loop"
        cycle = 2 * n_frames - 2 if reverse and n_frames > 1 else n_frames
        anim = Animation(name=name, frames=list(frames), n_frames=n_frames, duration=cycle / fps, loop=loop, fps=fps, loop_from=loop_from, reverse=reverse, release=tuple(release))
        self.animations[name] = anim
        if owner is not None:
            self._transients.setdefault(owner, set()).add(name)
        return anim

    def drop_animation(self, name: str) -> None:
        """Forget a cached or transient clip. Overlays already holding it keep playing."""
        self.animations.pop(name, None)
        for owned in self._transients.values():
            owned.discard(name)

    def get_current_ped_animation(self, agent_id: int) -> Animation | None:
        """
        Get the current playing base animation of given pedestrian.
        """
        anim_name = self._ped_anim.get(agent_id)
        if not anim_name:
            return None
        assert anim_name in self.animations.keys(), f"Animation `{anim_name}` was not cached"
        return self.animations.get(anim_name)

    def _start_offset(self, agent_id: int, anim: Animation) -> float:
        """
        Stagger starts for looping animations so agents do not walk in lockstep.
        """
        return (agent_id % 360) / 360.0 * anim.duration

    def _get_playhead(self, agent_id: int) -> float:
        if agent_id not in self._playhead:
            anim = self.get_current_ped_animation(agent_id)
            if anim:
                self._playhead[agent_id] = self._start_offset(agent_id, anim) if anim.loop else 0.0
            else:
                self._playhead[agent_id] = 0.0
        return self._playhead[agent_id]

    def _overlay_start(self, agent_id: int, overlay: Overlay) -> float:
        return self._start_offset(agent_id, overlay.anim) if overlay.loop and overlay.anim.loop_from == 0 else 0.0

    def _get_overlay_playhead(self, agent_id: int, slot: str, overlay: Overlay) -> float:
        key = (agent_id, slot)
        if key not in self._overlay_playhead:
            self._overlay_playhead[key] = self._overlay_start(agent_id, overlay)
        return self._overlay_playhead[key]

    def forget(self, agent_id: int) -> None:
        """Drop a despawned agent's state completely, transients it owns included."""
        self._playhead.pop(agent_id, None)
        for key in [k for k in self._overlay_playhead if k[0] == agent_id]:
            del self._overlay_playhead[key]
        self._ped_anim.pop(agent_id, None)
        self._ped_blend.pop(agent_id, None)
        for name in self._transients.pop(agent_id, set()):
            self.animations.pop(name, None)
        self._transitions.pop(agent_id, None)
        self._profiles.pop(agent_id, None)
        self._profile_fades.pop(agent_id, None)
        self._tilt.pop(agent_id, None)
        self._body_layers.pop(agent_id, None)
        self.gait_generator.forget(agent_id)

    def _change_profile(self, agent_id: int, profile: PoseProfile, dt: float) -> None:
        """Start, advance or finish the agent's profile crossfade. The clock runs whether or not the gait is synthesized
        this frame (a clip may be playing), and changing back to the profile being faded out reverses the fade."""
        prev = self._profiles.get(agent_id)
        self._profiles[agent_id] = profile
        fade = self._profile_fades.get(agent_id)
        if prev is not None and prev is not profile:
            if fade is not None and fade[0] is profile:
                self._profile_fades[agent_id] = [prev, max(self.PROFILE_CROSSFADE_S - fade[1], 0.0) + dt]
            else:
                self._profile_fades[agent_id] = [prev, dt]
        elif fade is not None:
            fade[1] += dt
            if fade[1] >= self.PROFILE_CROSSFADE_S:
                del self._profile_fades[agent_id]

    def profile_fade(self, agent_id: int) -> tuple[PoseProfile, float] | None:
        """The profile an agent is blending out of and the weight of its new one, None when it is not changing profile."""
        fade = self._profile_fades.get(agent_id)
        if fade is None:
            return None
        w = min(fade[1] / self.PROFILE_CROSSFADE_S, 1.0)
        return fade[0], w * w * (3.0 - 2.0 * w)

    def root_tilt(self, agent_id: int) -> Quat | None:
        """Pelvis tilt (xyzw, from the ped's heading) of the pose the last compute() returned, None while no tilted clip shows."""
        return self._tilt.get(agent_id)

    def phase(self, agent_id: int) -> float:
        """Fractional clip position as a 0..2pi angle, for ped.gait_phase."""
        anim = self.get_current_ped_animation(agent_id)
        if anim:
            t = self._get_playhead(agent_id)
            return ((t / anim.duration) % 1.0) * 2.0 * math.pi
        return self.gait_generator.phase(agent_id)

    def check_animations_cached(self) -> None:
        if not self.animations:
            raise ValueError(f"Animations are not loaded. Hint: Try {self.__class__.__name__}.cache_animations(<animation names>) first.")

    def set_ped_anim(self, agent_id: int, anim_name: str | None) -> None:
        """
        Set or clear the active base animation for a pedestrian.
        If transition occurs, the playhead is safely reset.
        """
        # Clear active base
        if anim_name is None:
            self._ped_anim.pop(agent_id, None)
            self._playhead.pop(agent_id, None)
            return

        # Check
        self.check_animations_cached()
        if self.clip(anim_name) is None:
            raise ValueError(f"Animation '{anim_name}' is not loaded.")

        # Set active base
        old_anim = self._ped_anim.get(agent_id)

        # Update active base if animation transition happens, else do nothing
        if old_anim != anim_name:
            self._ped_anim[agent_id] = anim_name
            # Reset playhead for the new animation
            anim = self.animations[anim_name]
            self._playhead[agent_id] = self._start_offset(agent_id, anim) if anim.loop else 0.0

    def set_ped_blend(
        self,
        agent_id: int,
        overlay: Animation | str | None,
        blend_joints: list[str] | set[str] | None = None,
        blend_weight: float = 1.0,
        loop: bool | None = None,
        fade_in_s: float = 0.0,
        fade_out_s: float = 0.0,
        on_end: Callable[[int], None] | None = None,
        slot: str = "arm",
        carry_ramps: bool = False,
        start_s: float | None = None,
    ) -> None:
        """
        Register an overlay animation that blends over specific joints (e.g. waving arms).

        Args:
            agent_id: Target agent's ID.
            overlay: Animation (or loaded animation name) to overlay, or None to clear it.
                     The same object is a no-op, a different object (even same name) resets
                     the playhead.
            blend_joints: Set/List of JOINT_NAMES to blend. Defaults to both arms.
            blend_weight: Interpolation factor (0.0 = base gait only, 1.0 = overlay only).
            loop: Explicit loop override for overlay. Defaults to overlay's loop flag.
            fade_in_s: Envelope ramps 0->1 over this long from the overlay start.
            fade_out_s: Non-looping overlays ramp 1->0 over their last fade_out_s.
            on_end: Called once with agent_id when a non-looping overlay reaches its end or a fade-out completes.
            slot: Overlay slot. Slots are independent (own playhead, envelope, on_end) and applied in insertion order.
            carry_ramps: When replacing a live overlay in this slot, keep its blend set and per-joint ramps instead of blend_joints.
            start_s: Playhead to start from, None = the per-agent stagger for looping clips. Partners of a
                     contact clip pass the same value so they play in phase.
        """
        if overlay is None:
            self.clear_ped_blend(agent_id, slot=slot)
            return

        if isinstance(overlay, str):
            self.check_animations_cached()
            anim = self.clip(overlay)
            if anim is None:
                raise ValueError(f"Animation '{overlay}' is not loaded.")
            overlay = anim

        if blend_joints is None:
            # Default to left and right arms (collar, shoulder, elbow joints)
            blend_joints = {"l_y_collar", "l_p_collar", "l_y_shoulder", "l_p_shoulder", "l_r_shoulder", "l_elbow", "r_y_collar", "r_p_collar", "r_y_shoulder", "r_p_shoulder", "r_r_shoulder", "r_elbow"}
        else:
            blend_joints = set(blend_joints)

        assert 0.0 <= blend_weight <= 1.0

        # Ignore if overlay animation does not change
        slots = self._ped_blend.setdefault(agent_id, {})
        current = slots.get(slot)
        if current is not None and current.anim is overlay:
            return

        is_loop = loop if loop is not None else overlay.loop
        new = Overlay(anim=overlay, joints=blend_joints, weight=blend_weight, loop=is_loop, fade_in_s=fade_in_s, fade_out_s=fade_out_s, on_end=on_end)
        if carry_ramps and current is not None:
            new.joints = set(current.joints)
            new.ramps = {joint: list(ramp) for joint, ramp in current.ramps.items()}
        slots[slot] = new
        # Safe reset/initialization for the overlay playhead
        self._overlay_playhead[(agent_id, slot)] = self._overlay_start(agent_id, new) if start_s is None else start_s

    def overlays(self, agent_id: int) -> list[tuple[str, Overlay, float, float]]:
        """Live overlays in blend order: (slot, overlay, playhead s, blend weight after the envelope)."""
        out = []
        for slot, overlay in self._ped_blend.get(agent_id, {}).items():
            playhead = self._overlay_playhead.get((agent_id, slot), 0.0)
            out.append((slot, overlay, playhead, overlay.weight * self._envelope(overlay, playhead)))
        return out

    def overlay_pose(self, agent_id: int, slot: str) -> dict[str, float] | None:
        """Angles a live overlay shows at its playhead, None without one."""
        overlay = self._ped_blend.get(agent_id, {}).get(slot)
        if overlay is None:
            return None
        return self._sample_single_animation(self._overlay_playhead.get((agent_id, slot), 0.0), overlay.anim)

    def set_overlay_joints(self, agent_id: int, slot: str, joints: set[str], fade_s: float = 0.0) -> None:
        """Change a live overlay's blend set in place: leaving joints ramp to 0 and entering joints ramp to 1 over fade_s, playhead and envelope untouched."""
        overlay = self._ped_blend.get(agent_id, {}).get(slot)
        if overlay is None:
            return
        joints = set(joints)
        if fade_s <= 0.0:
            overlay.joints = joints
            overlay.ramps.clear()
            return
        for joint in overlay.joints - joints:
            overlay.ramps[joint] = [overlay.joint_weight(joint), 0.0, 0.0, fade_s]
        for joint in joints - overlay.joints:
            overlay.ramps[joint] = [0.0, 1.0, 0.0, fade_s]
        for joint in joints & overlay.joints:
            ramp = overlay.ramps.get(joint)
            if ramp is not None and ramp[1] <= 0.0:
                overlay.ramps[joint] = [overlay.joint_weight(joint), 1.0, 0.0, fade_s]
        overlay.joints |= joints

    def _drop_overlay(self, agent_id: int, slot: str) -> None:
        slots = self._ped_blend.get(agent_id)
        if slots is None:
            return
        slots.pop(slot, None)
        self._overlay_playhead.pop((agent_id, slot), None)
        if not slots:
            del self._ped_blend[agent_id]

    def clear_ped_blend(self, agent_id: int, fade_out_s: float = 0.0, slot: str | None = None) -> None:
        """Drop the overlay(s) now, or ramp their envelope to 0 over fade_out_s and then drop. ``slot=None`` clears every slot."""
        slots = self._ped_blend.get(agent_id)
        if slots is None:
            return
        for name in [slot] if slot is not None else list(slots):
            overlay = slots.get(name)
            if overlay is None:
                continue
            if fade_out_s <= 0.0:
                self._drop_overlay(agent_id, name)
                continue
            if overlay.releasing:
                continue
            overlay.release_from = self._envelope(overlay, self._get_overlay_playhead(agent_id, name, overlay))
            overlay.release_s = fade_out_s
            overlay.release_elapsed = 0.0

    def _envelope(self, overlay: Overlay, playhead: float) -> float:
        """Overlay weight multiplier in [0, 1] at the given (unclamped) playhead."""
        if overlay.releasing:
            return overlay.release_from * max(0.0, 1.0 - overlay.release_elapsed / overlay.release_s)
        env = 1.0
        if overlay.fade_in_s > 0.0:
            env = min(env, overlay.elapsed / overlay.fade_in_s)
        if not overlay.loop and overlay.fade_out_s > 0.0:
            env = min(env, (overlay.anim.duration - playhead) / overlay.fade_out_s)
        return max(0.0, min(1.0, env))

    def _end_overlay(self, agent_id: int, slot: str, overlay: Overlay, drop: bool) -> None:
        if not overlay.ended:
            overlay.ended = True
            if overlay.on_end is not None:
                overlay.on_end(agent_id)
        if drop and self._ped_blend.get(agent_id, {}).get(slot) is overlay:
            self._drop_overlay(agent_id, slot)

    @staticmethod
    def _loop_time(anim: Animation, t: float) -> float:
        """Playhead of a looping clip: the intro before ``loop_from`` plays once, the rest wraps."""
        head = anim.loop_from / anim.fps
        if t < head:
            return t
        return head + (t - head) % (anim.duration - head)

    def compute(
        self,
        agent_id: int,
        animation_state: int,
        speed: float,
        dt: float,
        gesture: object = None,
        *,
        phase: float | None = None,
        profile: PoseProfile | None = None,
    ) -> dict[str, float]:
        """
        Resolves joint angles by advancing playheads and performing dynamic blending.
        ``gesture`` is handed per agent to ``gesture_hook``, ``phase`` and ``profile`` to the gait generator.
        """
        next_anim = self._advance_base(agent_id, animation_state, dt, profile)
        return self._compose(agent_id, next_anim, animation_state, speed, dt, gesture, phase, profile, None)

    def compute_many(self, steps: Sequence[GaitStep], gestures: Sequence[object]) -> np.ndarray:
        """`compute` of every agent as one (N, JOINT_NAMES) array."""
        bases = [self._advance_base(step.agent_id, step.animation_state, step.dt, step.profile) for step in steps]
        synthesized = [i for i, base in enumerate(bases) if base.name in _SYNTHESIS_STATES]
        out = np.empty((len(steps), len(JOINT_NAMES)))
        out[synthesized] = self.gait_generator.compute_many([steps[i] for i in synthesized])
        for i, (step, base, gesture) in enumerate(zip(steps, bases, gestures, strict=True)):
            agent_id = step.agent_id
            if base.name in _SYNTHESIS_STATES and agent_id not in self._transitions and agent_id not in self._profile_fades:
                if self.gesture_hook is not None:
                    self.gesture_hook(agent_id, gesture, step.dt)
                self._tilt.pop(agent_id, None)
                self._body_layers[agent_id] = []
                if agent_id in self._ped_blend:
                    angles = self._sample_animation_overlay(agent_id, dict(zip(JOINT_NAMES, out[i].tolist(), strict=True)), step.dt)
                    out[i] = [angles[name] for name in JOINT_NAMES]
            else:
                gait = dict(zip(JOINT_NAMES, out[i].tolist(), strict=True)) if base.name in _SYNTHESIS_STATES else None
                angles = self._compose(agent_id, base, step.animation_state, step.speed, step.dt, gesture, step.phase, step.profile, gait)
                out[i] = [angles.get(name, 0.0) for name in JOINT_NAMES]
        return out

    def plays_bare_gait(self, agent_id: int, animation_state: int, profile: PoseProfile) -> bool:
        """Whether the next `compute` shows nothing but synthesized gaits of this one profile."""
        transition = self._transitions.get(agent_id)
        while transition is not None:
            if transition.anim.name not in _SYNTHESIS_STATES:
                return False
            transition = transition.prior
        return agent_id not in self._ped_blend and agent_id not in self._profile_fades and self._profiles.get(agent_id, profile) is profile and self.state_to_animation_map.get(animation_state) in _SYNTHESIS_STATES and self._ped_anim.get(agent_id, "idle") in _SYNTHESIS_STATES

    def _advance_base(self, agent_id: int, animation_state: int, dt: float, profile: PoseProfile | None) -> Animation:
        """The agent's base animation for its state, its profile fade advanced and a crossfade started when the base changed."""
        self.check_animations_cached()
        assert animation_state in self.state_to_animation_map, f"Can not map `animation_state` {animation_state} to any animation"

        next_anim = self.animations[self.state_to_animation_map[animation_state]]
        if profile is not None:
            self._change_profile(agent_id, profile, dt)
        cur_name = self._ped_anim.get(agent_id)
        if cur_name is not None and cur_name != next_anim.name:
            # walk, run and idle share the gait phase: the old gait is read there, so a stopping walker settles into the stance
            gait_state = _SYNTHESIS_STATES.get(cur_name) if next_anim.name in self.USE_SYNTHESIS else None
            self._transitions[agent_id] = _Transition(anim=self.animations[cur_name], playhead=self._get_playhead(agent_id), gait_state=gait_state, prior=self._transitions.get(agent_id))
        self.set_ped_anim(agent_id, next_anim.name)
        return next_anim

    def _compose(
        self,
        agent_id: int,
        next_anim: Animation,
        animation_state: int,
        speed: float,
        dt: float,
        gesture: object,
        phase: float | None,
        profile: PoseProfile | None,
        synthesized: dict[str, float] | None,
    ) -> dict[str, float]:
        """Angles of the base animation with its crossfades and overlays, `synthesized` the gait of this step when it is already evaluated."""
        gait_angles: dict[str, float] | None = None

        def gait() -> dict[str, float]:
            nonlocal gait_angles
            if gait_angles is None:
                gait_angles = synthesized if synthesized is not None else self.gait_generator.compute(agent_id, animation_state, speed, dt, phase=phase, profile=profile)
                fade = self.profile_fade(agent_id)
                if fade is not None:
                    old = self.gait_generator.compute(agent_id, animation_state, speed, 0.0, phase=self.gait_generator.phase(agent_id), profile=fade[0])
                    gait_angles = {name: old[name] * (1.0 - fade[1]) + value * fade[1] for name, value in gait_angles.items()}
            return gait_angles

        tilt: Quat | None = None
        if next_anim.name in self.USE_SYNTHESIS:
            base_angles = gait()
        else:
            playhead = self._get_playhead(agent_id) + dt
            self._playhead[agent_id] = playhead
            base_angles = self._sample_single_animation(playhead, next_anim)
            tilt = self._sample_tilt(playhead, next_anim)

        transition = self._transitions.get(agent_id)
        if transition is not None:
            transition.t += dt
            w = min(transition.t / self.BASE_CROSSFADE_S, 1.0)
            from_angles, from_tilt = self._fade_source(agent_id, transition, speed, dt, profile, gait)
            base_angles = {name: from_angles[name] * (1.0 - w) + base_angles[name] * w for name in JOINT_NAMES}
            if tilt is not None or from_tilt is not None:
                tilt = nlerp(from_tilt or UPRIGHT, tilt or UPRIGHT, w)
            if w >= 1.0:
                del self._transitions[agent_id]

        if self.gesture_hook is not None:
            self.gesture_hook(agent_id, gesture, dt)

        if tilt is None:
            self._tilt.pop(agent_id, None)
        else:
            self._tilt[agent_id] = tilt
        self._body_layers[agent_id] = []
        if next_anim.body_joints:
            self._add_body_layer(agent_id, self._get_playhead(agent_id), next_anim, 1.0, set(JOINT_NAMES))
        return self._sample_animation_overlay(agent_id, base_angles, dt)

    def _fade_source(
        self,
        agent_id: int,
        transition: _Transition,
        speed: float,
        dt: float,
        profile: PoseProfile | None,
        gait: Callable[[], dict[str, float]],
    ) -> tuple[dict[str, float], Quat | None]:
        """Pose and tilt a crossfade fades out of, with the crossfade it replaced still blending in."""
        transition.playhead += dt
        if transition.gait_state is not None:
            angles = self.gait_generator.compute(agent_id, transition.gait_state, speed, 0.0, phase=self.gait_generator.phase(agent_id), profile=profile)
        elif transition.anim.name in self.USE_SYNTHESIS:
            angles = gait()
        else:
            angles = self._sample_single_animation(transition.playhead, transition.anim)
        tilt = None if transition.anim.name in self.USE_SYNTHESIS else self._sample_tilt(transition.playhead, transition.anim)
        prior = transition.prior
        if prior is not None:
            prior.t += dt
            w = min(prior.t / self.BASE_CROSSFADE_S, 1.0)
            prior_angles, prior_tilt = self._fade_source(agent_id, prior, speed, dt, profile, gait)
            angles = {name: prior_angles[name] * (1.0 - w) + angles[name] * w for name in JOINT_NAMES}
            if tilt is not None or prior_tilt is not None:
                tilt = nlerp(prior_tilt or UPRIGHT, tilt or UPRIGHT, w)
            if w >= 1.0:
                transition.prior = None
        return angles, tilt

    def _add_body_layer(self, agent_id: int, playhead: float, anim: Animation, weight: float, dofs: set[str]) -> None:
        """Queue a clip's body group at a playhead, each joint weighted by whether the slot owns its DOFs, joints without DOFs only when it owns them all."""
        current, following, frac = self._bracket(playhead, anim)
        whole = dofs >= set(JOINT_NAMES)
        rotations = {joint: (nlerp(current["body"][k], following["body"][k], frac), weight) for k, joint in enumerate(anim.body_joints) if (whole if joint not in JOINT_DOFS else dofs.issuperset(JOINT_DOFS[joint]))}
        pelvis = (1.0 - frac) * current["body_pelvis"] + frac * following["body_pelvis"] if whole else None
        self._body_layers.setdefault(agent_id, []).append(BodyLayer(rotations, pelvis, weight))

    def body_layers(self, agent_id: int) -> list[BodyLayer]:
        """The body groups of the clips playing on an agent this tick, lowest first."""
        return self._body_layers.get(agent_id, [])

    def _sample_animation_overlay(
        self,
        agent_id: int,
        base_angles: dict[str, float],
        dt: float,
    ) -> dict[str, float]:
        """
        Sample and apply the active overlay animation on top of the base pose if animation blending is required.

        Only joints registered in `blend_joints` are modified.

        Args:
            agent_id: Pedestrian ID.
            base_angles: Absolute joint angles produced by the base animation.
            dt: Simulation timestep.

        Returns:
            Blended absolute joint angles.
        """
        slots = self._ped_blend.get(agent_id)
        if not slots:
            return base_angles
        for slot, overlay in list(slots.items()):
            self._sample_overlay_slot(agent_id, slot, overlay, base_angles, dt)
        return base_angles

    def _sample_overlay_slot(self, agent_id: int, slot: str, overlay: Overlay, base_angles: dict[str, float], dt: float) -> None:
        overlay_anim = overlay.anim
        if overlay_anim.name in self.USE_SYNTHESIS:
            raise ValueError(f"Animation overlay only support {self.USE_SYNTHESIS} animations as base animation, and the rest as overlay. Got as {overlay_anim.name} as base animation.")

        # Advance overlay playhead and envelope clocks
        raw_t = self._get_overlay_playhead(agent_id, slot, overlay) + dt
        overlay.elapsed += dt
        overlay.advance_ramps(dt)
        if overlay.releasing:
            overlay.release_elapsed += dt

        at_end = False
        if overlay.loop:
            overlay_t = self._loop_time(overlay_anim, raw_t)
        else:
            at_end = raw_t >= overlay_anim.duration
            overlay_t = min(
                raw_t,
                overlay_anim.duration - 1.0 / overlay_anim.fps,
            )

        self._overlay_playhead[(agent_id, slot)] = overlay_t

        weight = overlay.weight * self._envelope(overlay, raw_t)

        if weight > 0.0:
            # Sample overlay pose
            overlay_angles = self._sample_single_animation(
                overlay_t,
                overlay_anim,
            )
            # Apply additive overlay
            for joint in overlay.joints:
                w = weight * overlay.joint_weight(joint)
                base_angles[joint] = base_angles[joint] * (1 - w) + overlay_angles[joint] * w
            tilt = self._sample_tilt(overlay_t, overlay_anim)
            if tilt is not None:
                self._tilt[agent_id] = nlerp(self._tilt.get(agent_id, UPRIGHT), tilt, weight)
            if overlay_anim.body_joints:
                self._add_body_layer(agent_id, overlay_t, overlay_anim, weight, overlay.joints)

        if overlay.releasing and overlay.release_elapsed >= overlay.release_s:
            self._end_overlay(agent_id, slot, overlay, drop=True)
        elif at_end:
            self._end_overlay(agent_id, slot, overlay, drop=overlay.fade_out_s > 0.0)

    @staticmethod
    def _bracket(playhead: float, anim: Animation) -> tuple[dict, dict, float]:
        """The two frames around a playhead and the fraction of the way from the first to the second."""
        pos = playhead * anim.fps
        frame = int(math.floor(pos))
        frac = pos - frame

        if not anim.loop and frame >= anim.n_frames - 1:
            return anim[-1], anim[-1], 0.0

        cycle = anim.cycle_frames
        frame %= cycle
        next_frame = frame + 1
        if next_frame >= cycle:
            next_frame = anim.loop_from
        return anim[anim.frame_index(frame)], anim[anim.frame_index(next_frame)], frac

    def _sample_single_animation(
        self,
        playhead: float,
        anim: Animation,
    ) -> dict[str, float]:
        """Linearly interpolate a pose inside a single animation."""
        current, following, frac = self._bracket(playhead, anim)
        current_angles, next_angles = current["angles"], following["angles"]
        return {name: current_angles[name] * (1.0 - frac) + next_angles[name] * frac for name in JOINT_NAMES if name in current_angles and name in next_angles}

    def _sample_tilt(self, playhead: float, anim: Animation) -> Quat | None:
        """The clip's pelvis tilt at a playhead, None for a clip without one."""
        if not anim.tilted:
            return None
        current, following, frac = self._bracket(playhead, anim)
        return nlerp(current["root_quat"], following["root_quat"], frac)

    def joint_state(self, angles: dict[str, float], stamp: Time | None = None) -> JointState | None:
        """Same shape as GaitGenerator.joint_state: bare unsuffixed names."""
        if JointState is None:
            return None
        msg = JointState()
        if stamp is not None:
            msg.header.stamp = stamp
        msg.name = list(JOINT_NAMES)
        msg.position = [angles.get(name, 0.0) for name in JOINT_NAMES]
        return msg
