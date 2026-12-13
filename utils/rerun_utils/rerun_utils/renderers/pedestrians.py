"""DisplayKind.PEDESTRIANS renderer: the env's arena_people_msgs/PedestrianFrame (`<env>/arena_peds`) to standing capsules.

The display's own topic is the ROS4HRI `humans` namespace, which rviz draws as skeletons; rerun has no skeleton
plugin, so this reads the env's pedestrian roster instead: one capsule per person in the roster's frame, labelled with
the name and agent type, its walking direction as an arrow.
"""

from __future__ import annotations

import numpy as np
import rerun as rr
from arena_people_msgs.msg import Pedestrian, PedestrianFrame
from arena_runtime_msgs.msg import AdapterDisplay, RobotDescriptor
from arena_viz import DisplayKind, StyleSpec
from rclpy.qos import QoSProfile, ReliabilityPolicy

from rerun_utils.entity_paths import display_path, in_frame
from rerun_utils.renderers._registry import RendererCtx, register

RADIUS, HEIGHT = 0.22, 1.7
WALKING, IDLE = (60, 130, 230), (150, 150, 160)


def _label(name: str, agent_type: str) -> str:
    short = name.rsplit("/", 1)[-1]
    return f"{short} ({agent_type})" if agent_type else short


def body_centers(position: np.ndarray) -> np.ndarray:
    return position + (0.0, 0.0, RADIUS)


def heading_origins(position: np.ndarray) -> np.ndarray:
    return position + (0.0, 0.0, HEIGHT * 0.6)


@register(DisplayKind.PEDESTRIANS)
def render_pedestrians(d: AdapterDisplay, robot: RobotDescriptor | None, ctx: RendererCtx) -> None:
    style = StyleSpec.from_json(d.style_json)
    if not style.enabled:
        return
    entity = display_path(ctx.env_id, robot, d.name)
    color = style.color or WALKING

    def cb(msg: PedestrianFrame) -> None:
        n = len(msg.id)
        frame = in_frame(msg.header.frame_id)
        if not n:
            ctx.stream.log(entity, rr.Clear(recursive=True), stamp=msg.header.stamp)
            return
        position = np.frombuffer(msg.position, dtype=np.float64).reshape(n, 3)
        linear = np.frombuffer(msg.linear, dtype=np.float64).reshape(n, 3)
        idle = np.frombuffer(msg.animation_state, dtype=np.uint8) == Pedestrian.IDLE
        colors = np.where(idle[:, None], IDLE, color).astype(np.uint8)
        ctx.stream.log(
            f"{entity}/bodies",
            rr.Capsules3D(
                lengths=np.full(n, HEIGHT - 2 * RADIUS),
                radii=np.full(n, RADIUS),
                translations=body_centers(position),
                colors=colors,
                labels=[_label(name, agent_type) for name, agent_type in zip(msg.name, msg.agent_type, strict=True)],
                fill_mode="solid",
            ),
            *frame,
            stamp=msg.header.stamp,
        )
        ctx.stream.log(
            f"{entity}/headings",
            rr.Arrows3D(
                origins=heading_origins(position),
                vectors=np.column_stack((linear[:, :2] * 0.6, np.zeros(n))),
                colors=[color],
            ),
            *frame,
            stamp=msg.header.stamp,
        )

    topic = peds_topic(ctx.env_namespace)
    ctx.node.create_subscription(PedestrianFrame, topic, ctx.stream.subscriber(topic, cb), QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))


def peds_topic(env_namespace: str) -> str:
    """The env's pedestrian roster: `<env namespace>/arena_peds`, published there whatever the tf mode."""
    return f"{env_namespace.rstrip('/')}/arena_peds"
