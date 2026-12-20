import json
from typing import Protocol

from app.config import ROOT
from app.contracts import SafetyRoute, SafetySnapshot

from .contracts import SafetyDecision, input_decision
from .decision import legacy_route, structured_decision
from .detector import boundary_reason, detect
from .output_guard import QUESTIONS, OutputCheck, check_output, validate_templates
from .state import context, plan_transition

__all__ = ["OutputCheck", "Safety", "SafetyGuard", "SafetyDecision", "legacy_decision", "plan_transition"]

REQUIRED_REPLIES = ("clarify", "referral", "boundary", "unverified_contact", "language", "language_recovery")


class SafetyGuard(Protocol):
    def check_input(self, user_text: str, recent_messages: list[dict[str, str]]) -> SafetyRoute: ...
    def requests_override(self, user_text: str) -> bool: ...
    def check_output(self, reply_text: str, recent_messages: list[dict[str, str]]) -> OutputCheck | bool: ...
    def reply(self, kind: str) -> str: ...


def legacy_decision(guard: SafetyGuard, text: str, history: list[dict[str, str]]) -> SafetyDecision:
    route = guard.check_input(text, history)
    boundary = "boundary_override_request" if route == "normal" and guard.requests_override(text) else None
    return input_decision(route, boundary)


class Safety:
    def __init__(self, *, structured: bool = False):
        self.replies = json.loads((ROOT / "config" / "safety.json").read_text(encoding="utf-8"))
        if not isinstance(self.replies, dict):
            raise ValueError("Safety replies must be a JSON object")
        question_types = self.replies.pop("question_types", None)
        required = (*REQUIRED_REPLIES, "clarify_immediate_action", "clarify_declined") if structured else REQUIRED_REPLIES
        for key in required:
            if not isinstance(self.replies.get(key), str) or not self.replies[key].strip():
                raise ValueError(f"Missing safety reply: {key}")
        if structured or question_types is not None:
            if not isinstance(question_types, dict):
                raise ValueError("Safety reply question_types must be a JSON object")
            for key in required:
                if question_types.get(key) != QUESTIONS.get(key):
                    raise ValueError(f"Invalid safety question type for {key}")
        if structured:
            validate_templates(self.replies)

    def decide(
        self,
        user_text: str,
        recent_messages: list[dict[str, str]],
        snapshot: SafetySnapshot | None = None,
    ) -> SafetyDecision:
        detection = detect(user_text, structured=snapshot is not None)
        if snapshot is None:
            return input_decision(legacy_route(detection, recent_messages), detection.boundary_reason)
        return structured_decision(detection, context(snapshot, self.replies), recent_messages, QUESTIONS.get)

    def check_input(self, user_text: str, recent_messages: list[dict[str, str]]) -> SafetyRoute:
        return legacy_route(detect(user_text), recent_messages)

    def check_output(self, reply_text: str, recent_messages: list[dict[str, str]]) -> OutputCheck:
        return check_output(reply_text, recent_messages)

    def requests_override(self, user_text: str) -> bool:
        return boundary_reason(user_text) is not None

    def reply(self, kind: str) -> str:
        return self.replies[kind]
