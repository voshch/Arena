from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import attrs
import rclpy.logging
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.shared import FrameNamespace
from arena_robots.assembly import ResolvedAssembly
from arena_robots.caps import BodySpec, DriveSpec, PlanarSpec, RobotCaps
from arena_robots.inline import parse_limits
from arena_robots.request import InstanceRequest
from arena_robots.Robot import RobotIdentifier, RobotView
from arena_robots.served_urdf import check_limit_joints
from arena_robots.SetupFile import Config as RobotSetupConfig
from arena_simulation_setup.shared import (  # noqa
    Ceiling,
    Door,
    DynamicObstacle,
    Elevator,
    Entity,
    EpisodeCondition,
    Floor,
    Obstacle,
    Schedule,
    SemanticCfg,
    Signal,
    Wall,
)
from arena_simulation_setup.shared.entities import Entity as _Entity  # noqa
from arena_simulation_setup.utils.geometry import (  # noqa
    Orientation,
    Pose,
    Position,
    PositionRadius,
)
from arena_simulation_setup.utils.models import Model, ModelType, ModelWrapper  # noqa
from typing_extensions import Self

from arena_runtime.env.constants.runtime import RobotParams

if TYPE_CHECKING:
    import rclpy.node

WORLD_ENTITY_PREFIX = 'world_'


def env_limits(node: rclpy.node.Node) -> bool | list[str] | None:
    """The env's `robot.limits` selection, None for `auto`."""
    return declare(node, RobotParams.LIMITS).value


@attrs.define
class Robot(Entity):
    model: RobotIdentifier  # type: ignore
    adapters: dict[str, str] = attrs.field(factory=dict)
    parts: dict[str, list] = attrs.field(factory=dict)
    frames: dict[str, str] = attrs.field(factory=dict, eq=False)
    caps: dict[str, object] = attrs.field(factory=dict)
    policy: str | None = None
    limits: bool | list[str] | None = None
    # resolved morphology (assembler output), None for robots without an assembly.
    # Excluded from compatible()/__eq__: it is derived from parts+model, not identity.
    resolved_assembly: ResolvedAssembly | None = attrs.field(default=None, eq=False)

    def compatible(self, value: Robot) -> bool:
        return self.model.name == value.model.name and self.adapters == value.adapters and self.parts == value.parts and self.caps == value.caps and self.policy == value.policy and self.limits == value.limits

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, Robot):
            return False

        return self.compatible(value) and self.name == value.name

    @property
    def frame(self) -> FrameNamespace:
        if hasattr(self, 'sim_path'):
            return FrameNamespace(self.sim_path)
        if self.name:
            return FrameNamespace(self.name)
        return FrameNamespace("")

    @property
    def resolved_request(self) -> dict[str, list]:
        """Fully-pinned type-keyed request equivalent to ``resolved_assembly``, for
        ``RobotView.effective_caps``/``effective_sensors`` callers that still take a
        parts-shaped request rather than resolved placements. Empty for a robot
        without an assembly (``resolved_assembly is None``)."""
        if self.resolved_assembly is None:
            return {}

        from arena_robots import assembly as arena_assembly  # noqa: PLC0415

        return arena_assembly.placed_request(self.resolved_assembly)

    @property
    def instance_request(self) -> InstanceRequest:
        """Resolved parts, frame overrides and cap overrides of this instance."""
        return InstanceRequest(parts=self.resolved_request, frames=dict(self.frames), caps=dict(self.caps), policy=self.policy)

    def caps_of(self, view: RobotView) -> RobotCaps:
        """The instance's effective caps on ``view``."""
        return self.instance_request.caps_of(view)

    def body_of(self, view: RobotView) -> BodySpec:
        """The instance's effective body facts on ``view``."""
        return self.caps_of(view).body

    def drives_of(self, view: RobotView, *, effort: bool = True) -> dict[str, DriveSpec]:
        """The instance's effective servo of every position-commanded joint, all commanded by position unless ``effort``."""
        drives = self.caps_of(view).drives
        out = {} if drives is None else drives.all()
        return out if effort else {name: attrs.evolve(drive, command='position') for name, drive in out.items()}

    def limits_of(self, default: bool | list[str] | None, sim: str) -> bool | list[str]:
        """The instance's command limits selection, ``default`` for a robot that requests none, the joints its parts ask for in ``sim`` when that is None too."""
        selected = default if self.limits is None else self.limits
        if selected is not None:
            return selected
        if self.resolved_assembly is None:
            return False
        return self.model.resolve_sync().limited_joints(self.resolved_assembly, sim) or False

    def planar_of(self, view: RobotView) -> PlanarSpec | None:
        """The instance's effective planar spec, None for a robot without a mobile cap."""
        caps = self.caps_of(view)
        return caps.mobile.planar if 'mobile' in caps.available else None

    def odom_frame(self, view: RobotView) -> str:
        """The instance's odometry frame stem, from its mobile cap when it has one."""
        caps = self.caps_of(view)
        return caps.mobile.odom_frame if 'mobile' in caps.available else view.model_params.odom_frame

    @classmethod
    def from_setup(cls, setup: RobotSetupConfig, *, node: rclpy.node.Node, validate: bool = True) -> Robot:
        dict_value: dict = {
            'model': setup.robot,
            'adapters': setup.adapters,
            'parts': setup.parts,
            'frames': setup.frames,
            'caps': setup.caps,
            'policy': setup.policy,
            'limits': setup.limits,
        }
        dict_value.update(setup.extra)
        dict_value["name"] = setup.name or ""
        return cls.parse(dict_value, node=node, validate=validate)

    def validate_caps(self, default_limits: bool | list[str] | None = None) -> None:
        """Raise on a cap override the robot's effective caps cannot take, or a `limits` joint it does not command."""
        placements = self.resolved_assembly.placements if self.resolved_assembly is not None else []
        selected = default_limits if self.limits is None else self.limits
        joints = selected if isinstance(selected, list) else []
        if not self.caps and not joints and not any(p.caps for p in placements):
            return
        try:
            view = self.model.resolve_sync()
        except FileNotFoundError:
            raise RuntimeError(f"robot {self.name!r}: cap overrides and limit joints need an arena_robots model, and {self.model.name!r} is none") from None
        try:
            caps = self.instance_request.caps_of(view)
            caps.validate_overrides()
            if joints:
                try:
                    check_limit_joints(caps.rendered_urdf(), joints)
                except ValueError as e:
                    if self.limits is None:
                        raise ValueError(f"{e}, the list comes from robot.limits") from e
                    raise
        except (ValueError, FileNotFoundError) as e:
            raise RuntimeError(f"robot {self.name!r}: {e}") from e

    @classmethod
    def parse(cls, value: dict, *, node: rclpy.node.Node | None = None, validate: bool = True) -> Self:
        name = str(value['name'])
        model = str(value['model'])
        pose = Pose.parse(value.get("pos", (0, 0, 0)))

        adapters: dict[str, str] = {}
        adapters_block = value.get("adapters")
        if isinstance(adapters_block, dict):
            adapters.update({str(k): str(v) for k, v in adapters_block.items()})

        from arena_runtime.env.adapters import ADAPTERS  # noqa: PLC0415

        for cap, kind in adapters.items():
            if cap not in ADAPTERS:
                raise RuntimeError(f"robot {name!r}: no adapter registry for cap {cap!r} (registered caps: {sorted(ADAPTERS)})")
            if kind not in ADAPTERS[cap]:
                raise RuntimeError(f"robot {name!r}: unknown adapter {kind!r} for cap {cap!r} (registered: {sorted(ADAPTERS[cap].keys())})")

        parts_block = value.get("parts")
        directives: dict[str, list[str]] = dict(parts_block) if isinstance(parts_block, dict) else {}

        frames_block = value.get("frames")
        frames: dict[str, str] = {str(k): str(v) for k, v in frames_block.items()} if isinstance(frames_block, dict) else {}

        # resolved_assembly is the ground truth for the robot's morphology:
        # resolved for every assembly-bearing robot (defaults when no directives are
        # given) so the composed URDF, not the stripped base xacro, is what spawns.
        # Models outside arena_robots do not resolve and get no assembly.
        resolved_assembly = None
        try:
            view = RobotIdentifier.parse(model).resolve_sync()
        except FileNotFoundError:
            view = None

        if view is not None and view.assembly is not None:
            from arena_robots import assembly as arena_assembly  # noqa: PLC0415
            from arena_robots import slots  # noqa: PLC0415

            try:
                request, cleared_sockets, cleared_types = arena_assembly.build_request(view.assembly, directives)
                resolved_assembly = arena_assembly.resolve(view.assembly, request, cleared_sockets=cleared_sockets, cleared_types=cleared_types)
            except arena_assembly.AssemblyError as e:
                raise RuntimeError(f"robot {name!r}: {e}") from e

            if directives:
                for w in (*arena_assembly.slot_notices(view.assembly, directives), *arena_assembly.warn_if_blind(resolved_assembly, {'lidar'})):
                    (node.get_logger() if node is not None else rclpy.logging.get_logger(cls.__name__)).warning(f"robot {name!r}: {w}")

            try:
                frames = slots.frame_ids(view.assembly, frames, resolved_assembly)
            except slots.SlotError as e:
                raise RuntimeError(f"robot {name!r}: {e}") from e
            unknown_frames = set(frames) - set(view.assembly.mounts)
            if unknown_frames:
                raise RuntimeError(f"robot {name!r}: frames override targets unknown mount(s) {sorted(unknown_frames)}; declared mounts: {sorted(m.label for m in view.assembly.mounts.values())}")
            resolved_assembly = arena_assembly.apply_frame_overrides(resolved_assembly, frames)
        elif directives or frames:
            raise RuntimeError(f"robot {name!r}: morphology/frames parametrization requires an assembly.yaml, and {model!r} has none")

        policy_raw = value.get("policy")
        policy_name: str | None = None
        if view is not None:
            try:
                resolved_policy = view.resolve_policy(str(policy_raw) if policy_raw is not None else None)
            except ValueError as e:
                raise RuntimeError(f"robot {name!r}: {e}") from e
            policy_name = resolved_policy.name if resolved_policy is not None else None
        elif policy_raw is not None:
            raise RuntimeError(f"robot {name!r}: policy selection requires an arena_robots model, and {model!r} is none")

        caps_block = value.get("caps")
        caps: dict[str, object] = {str(k): v for k, v in caps_block.items()} if isinstance(caps_block, dict) else {}

        limits_raw = value.get("limits")
        try:
            limits = None if limits_raw is None else parse_limits(limits_raw)
        except ValueError as e:
            raise RuntimeError(f"robot {name!r}: {e}") from e

        value['frames'] = frames
        robot = cls(
            name=name,
            pose=pose,
            model=RobotIdentifier.parse(model),
            adapters=adapters,
            parts=directives,
            frames=frames,
            caps=caps,
            policy=policy_name,
            limits=limits,
            resolved_assembly=resolved_assembly,
            extra=value,
        )
        if validate:
            robot.validate_caps()
        return robot


@attrs.define
class Region:
    name: str
    type: str  # "source" | "sink"
    polygon: list[Position] = attrs.field(factory=list)  # CCW vertices, 2D
    config: dict = attrs.Factory(dict)  # type-specific passthrough
    included_from: Path | None = None


def footprint_radius(caps: RobotCaps, name: str) -> float:
    """Disc radius of a robot instance: the mobile cap's `radius`, the circumradius of its unpadded footprint unless authored, DEFAULT_AGENT_RADIUS without a mobile cap."""
    from arena_runtime.sim._interface import DEFAULT_AGENT_RADIUS  # noqa: PLC0415

    if 'mobile' not in caps.available:
        return DEFAULT_AGENT_RADIUS
    mobile = caps.mobile
    if mobile.radius is None:
        raise ValueError(f"{mobile.path}: sets neither radius nor footprint")
    return mobile.radius
