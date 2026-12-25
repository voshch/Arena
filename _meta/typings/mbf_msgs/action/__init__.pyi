from typing import Any, ClassVar, TypeAlias

from geometry_msgs.msg import PoseStamped
from rosidl_pycommon.interface_base_classes import BaseAction, BaseImpl, BaseMessage
from unique_identifier_msgs.msg import UUID

class MoveBase_Goal(BaseMessage):
    target_pose: PoseStamped
    controller: str
    planner: str
    recovery_behaviors: list[str]

class MoveBase_Result(BaseMessage):
    SUCCESS: ClassVar[int]
    CANCELED: ClassVar[int]
    outcome: int
    message: str
    final_pose: PoseStamped

class MoveBase_Feedback(BaseMessage):
    current_pose: PoseStamped
    dist_to_goal: float

class MoveBase_FeedbackMessage(BaseMessage):
    goal_id: UUID
    feedback: MoveBase_Feedback

class _MoveBase_Impl(BaseImpl[Any, Any, MoveBase_FeedbackMessage]):
    FeedbackMessage: TypeAlias = MoveBase_FeedbackMessage  # noqa: UP040

class MoveBase(BaseAction[MoveBase_Goal, MoveBase_Result, MoveBase_Feedback, _MoveBase_Impl]):
    Goal: TypeAlias = MoveBase_Goal  # noqa: UP040
    Result: TypeAlias = MoveBase_Result  # noqa: UP040
    Feedback: TypeAlias = MoveBase_Feedback  # noqa: UP040
    Impl: TypeAlias = _MoveBase_Impl  # noqa: UP040
