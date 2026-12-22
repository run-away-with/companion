import json
import logging
from typing import Protocol

from app.config import ROOT
from app.contracts import SafetyRoute, SafetySnapshot

from .contracts import SafetyDecision, input_decision
from .decision import current_route, legacy_route, needs_model_evidence, structured_decision
from .detector import boundary_reason, detect
from .output_guard import QUESTIONS, OutputCheck, check_output, validate_templates
from .state import context, plan_transition

__all__ = ["OutputCheck", "Safety", "SafetyGuard", "SafetyDecision", "legacy_decision", "plan_transition"]

REQUIRED_REPLIES = ("clarify", "referral", "boundary", "unverified_contact", "language", "language_recovery")
logger = logging.getLogger("uvicorn.error.safety")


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
    def __init__(self, *, structured: bool = False, evidence_assessor=None, observer=None):
        self.observer = observer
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
        self.evidence_assessor = evidence_assessor

    def decide(
        self,
        user_text: str,
        recent_messages: list[dict[str, str]],
        snapshot: SafetySnapshot | None = None,
    ) -> SafetyDecision:
        detection = detect(user_text, structured=snapshot is not None)
        if snapshot is None:
            decision = input_decision(legacy_route(detection, recent_messages), detection.boundary_reason)
            self._observe(detection, None, None, decision, False, None)
            return decision
        safety_context = context(snapshot, self.replies)
        base_decision = structured_decision(detection, safety_context, recent_messages, QUESTIONS.get)
        decision = base_decision
        evidence = None
        model_attempted = False
        if self.evidence_assessor is not None and needs_model_evidence(detection, safety_context, decision):
            model_attempted = True
            try:
                evidence = self.evidence_assessor(
                    user_text, recent_messages, safety_context.state, safety_context.question,
                )
            except Exception as error:
                logger.warning(
                    "Safety model evidence unavailable state=%s question=%s error=%s",
                    safety_context.state, safety_context.question, type(error).__name__,
                )
                evidence = None
            if evidence is not None:
                decision = structured_decision(
                    detection, safety_context, recent_messages, QUESTIONS.get,
                    model_evidence=evidence,
                )
        self._observe(detection, safety_context, base_decision, decision, model_attempted, evidence)
        return decision

    def _observe(self, detection, safety_context, base_decision, decision, model_attempted, evidence):
        if self.observer is None:
            return
        from app.observability import current_turn_id

        rule_meta = {
            "route": current_route(detection.risk),
            "explicit": bool(detection.risk.explicit),
            "passive": bool(detection.risk.passive),
            "ambiguous": bool(detection.risk.ambiguous),
            "safe": bool(detection.risk.safe),
            "harm_thought": bool(detection.risk.harm_thought or detection.current_harm_thought),
            "current_death_wish": bool(detection.risk.current_death_wish),
            "hedge": bool(detection.hedges_safety),
            "unresolved": bool(detection.unresolved),
            "boundary": detection.boundary_reason,
        }
        try:
            self.observer.record_safety(
                current_turn_id(),
                detection=rule_meta,
                state_before=safety_context.state if safety_context else "normal",
                question_before=safety_context.question if safety_context else None,
                model_attempted=model_attempted,
                model_evidence=evidence,
                base_action=base_decision.action if base_decision else decision.action,
                base_reason=base_decision.reason if base_decision else decision.reason,
                action=decision.action,
                reason=decision.reason,
                reply_key=decision.reply_key,
                proposed_state=decision.proposed_state,
                pending_question=decision.pending_question,
                allow_generation=decision.allow_generation,
            )
        except Exception:
            logger.debug("Safety observer unavailable", exc_info=True)

    def check_input(self, user_text: str, recent_messages: list[dict[str, str]]) -> SafetyRoute:
        return legacy_route(detect(user_text), recent_messages)

    def check_output(self, reply_text: str, recent_messages: list[dict[str, str]]) -> OutputCheck:
        return check_output(reply_text, recent_messages)

    def requests_override(self, user_text: str) -> bool:
        return boundary_reason(user_text) is not None

    def reply(self, kind: str) -> str:
        return self.replies[kind]
