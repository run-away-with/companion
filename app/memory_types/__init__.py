"""规范记忆类型注册入口。

启动时显式注册 8 种规范类型；四类陪伴偏好各自独立注册。
"""

from app.memory_types.base import (
    ACTIVATION_THRESHOLD,
    MEMORY_TYPES,
    PENDING_FLOOR,
    CardinalityPolicy,
    ConfidencePolicy,
    Consumers,
    MemoryProposal,
    MemoryType,
    RuleOperation,
    get_type,
    register_type,
    registered_type_ids,
)
from app.memory_types.advice_style import AdviceStyleType
from app.memory_types.communication_style import CommunicationStyleType
from app.memory_types.emotional_support import EmotionalSupportType
from app.memory_types.interaction_boundary import InteractionBoundaryType
from app.memory_types.memory_operation_preference import MemoryOperationPreferenceType
from app.memory_types.personal_fact import PersonalFactType
from app.memory_types.strategy_preference import StrategyPreferenceType
from app.memory_types.user_profile import UserProfileType

register_type(UserProfileType())
register_type(PersonalFactType())
register_type(StrategyPreferenceType())
register_type(CommunicationStyleType())
register_type(AdviceStyleType())
register_type(EmotionalSupportType())
register_type(InteractionBoundaryType())
register_type(MemoryOperationPreferenceType())

__all__ = [
    "ACTIVATION_THRESHOLD",
    "MEMORY_TYPES",
    "PENDING_FLOOR",
    "CardinalityPolicy",
    "ConfidencePolicy",
    "Consumers",
    "MemoryProposal",
    "MemoryType",
    "RuleOperation",
    "get_type",
    "register_type",
    "registered_type_ids",
]
