from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.persona import PersonaSpec

Strategy = Literal["listen", "reflect", "next_step"]
Choice = Literal["auto", "listen", "reflect", "next_step"]
SafetyRoute = Literal["normal", "clarify", "referral"]
SafetyStateName = Literal["normal", "ambiguous", "elevated", "referred"]
SafetyQuestion = Literal["current_safety", "contact_status", "current_safety_and_action", "immediate_action"]
PreferenceChange = Strategy | Literal["forget", "forget_latest", "clarify_forget"]
LengthPreference = Literal["brief", "detailed", "forget"]
EMOTIONS = frozenset({
    "joy", "gratitude", "relaxed", "care", "pride", "neutral", "surprise", "mixed",
    "sadness", "loneliness", "anxiety", "anger", "fear", "disgust", "shame", "helplessness",
})


@dataclass(frozen=True)
class SafetyState:
    name: SafetyStateName
    pending_question: SafetyQuestion | None
    source_turn_id: str
    version: int
    updated_at: str
    evidence_codes: tuple[str, ...]
    evidence_updated_at: str | None = None


@dataclass(frozen=True)
class SafetySnapshot:
    session_id: str
    history: list[dict[str, str]]
    last_completed_turn_id: str | None
    last_completed_at: str | None
    state: SafetyState | None


@dataclass(frozen=True)
class SafetyTransition:
    session_id: str
    source_turn_id: str
    expected_version: int | None
    name: SafetyStateName
    pending_question: SafetyQuestion | None
    evidence_codes: tuple[str, ...]


@dataclass(frozen=True)
class ModelRequest:
    persona: PersonaSpec
    strategy: Strategy
    recent_messages: list[dict[str, str]]
    user_text: str
    memories: list[dict]
    strategy_instruction: str
    deadline: float | None = None
    concise_retry: bool = False
    safety_instruction: str = ""
    history_turns: tuple[dict, ...] = ()
    conversation_summary: tuple[dict, ...] = ()
    conversation_recall: tuple[dict, ...] = ()
    recall_for_history: Callable[[ModelRequest], ModelRequest] | None = None
    strategy_source: str = "default"
    current_constraints: tuple[str, ...] = ()
    elastic_context: dict | None = None


@dataclass(frozen=True)
class ModelResult:
    reply_text: str
    accessed_memory_ids: tuple[str, ...] = ()


class GenerationLimit(Exception):
    def __init__(self, kind: Literal["input_limit", "output_limit", "memory_boundary"]):
        super().__init__(kind)
        self.kind = kind


class ModelFailure(Exception):
    def __init__(self, stage: str, category: str, *, http_status: int | None = None,
                 finish_reason: str | None = None):
        super().__init__(category)
        self.stage = stage
        self.category = category
        self.http_status = http_status
        self.finish_reason = finish_reason


class AppError(Exception):
    def __init__(self, status: int, code: str, message: str, *, upstream_category: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.upstream_category = upstream_category
