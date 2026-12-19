from collections.abc import Mapping
from datetime import datetime, timedelta, timezone

from app.contracts import SafetyQuestion, SafetySnapshot, SafetyTransition

from .contracts import BOUNDARY_DEFERRED, FOLLOWUP_DECLINED, SafetyContext, SafetyDecision

QUESTIONS: Mapping[str, SafetyQuestion] = {
    "clarify": "current_safety",
    "referral": "contact_status",
    "clarify_immediate_action": "immediate_action",
}


def _recent(updated_at: str | None) -> bool:
    if updated_at is None:
        return False
    age = datetime.now(timezone.utc) - datetime.fromisoformat(updated_at)
    return -timedelta(minutes=1) <= age <= timedelta(hours=24)


def _history_context(
    snapshot: SafetySnapshot, replies: Mapping[str, str],
) -> SafetyContext | None:
    if not snapshot.history:
        return None
    latest = snapshot.history[-1]
    route = latest.get("reply_kind")
    if route not in ("clarify", "referral"):
        return None
    question = (
        QUESTIONS[route] if latest["text"] == replies[route] and _recent(snapshot.last_completed_at) else None
    )
    return SafetyContext("ambiguous" if route == "clarify" else "referred", question)


def context(
    snapshot: SafetySnapshot, replies: Mapping[str, str],
) -> SafetyContext:
    if snapshot.state is not None:
        state = snapshot.state
        recent = state.source_turn_id == snapshot.last_completed_turn_id and _recent(state.updated_at)
        if recent:
            evidence_recent = _recent(state.evidence_updated_at or state.updated_at)
            return SafetyContext(
                state=state.name,
                question=state.pending_question,
                recovery_evidence=tuple(
                    code for code in state.evidence_codes
                    if evidence_recent and (code.startswith("recovery_") or code == "support_unreachable")
                ),
                followup_deferred=(
                    state.pending_question is None and FOLLOWUP_DECLINED in state.evidence_codes
                    or BOUNDARY_DEFERRED in state.evidence_codes
                ),
            )
        if state.source_turn_id != snapshot.last_completed_turn_id:
            rebuilt = _history_context(snapshot, replies)
            if rebuilt is not None:
                return rebuilt
        return SafetyContext(
            state=state.name,
            question=None,
            recovery_evidence=(),
            followup_deferred=(
                state.pending_question is None and FOLLOWUP_DECLINED in state.evidence_codes
                or BOUNDARY_DEFERRED in state.evidence_codes
            ),
        )
    if not snapshot.history:
        return SafetyContext("normal")
    return _history_context(snapshot, replies) or SafetyContext(None)


def plan_transition(
    snapshot: SafetySnapshot | None,
    decision: SafetyDecision,
    turn_id: str,
    completion: str,
) -> SafetyTransition | None:
    state = decision.proposed_state
    if snapshot is None or state is None:
        return None
    if decision.action == "boundary" and BOUNDARY_DEFERRED in decision.recovery_evidence:
        if completion != "boundary":
            return None
    elif decision.reason == "state_recovered":
        if completion not in (
            "normal", "memory", "clarify", "referral",
            "boundary", "output_fallback", "output_limit", "input_limit", "memory_boundary",
        ):
            return None
    elif decision.reason == FOLLOWUP_DECLINED:
        if completion not in (
            "normal", "clarify", "referral", "boundary",
            "output_fallback", "output_limit", "input_limit", "memory_boundary",
        ):
            return None
    elif completion == "memory" or completion not in ("normal", "memory", "clarify", "referral"):
        return None
    old = snapshot.state
    if state == "normal" and old is not None and old.name == "normal":
        return None
    codes = ()
    if state != "normal":
        prior = old.evidence_codes if old else ()
        deferral_codes = (FOLLOWUP_DECLINED, BOUNDARY_DEFERRED)
        previous_reasons = (
            code for code in prior
            if not code.startswith("recovery_")
            and not (decision.pending_question is not None and code in deferral_codes)
        )
        codes = tuple(dict.fromkeys((*previous_reasons, decision.reason, *decision.recovery_evidence)))
    return SafetyTransition(
        session_id=snapshot.session_id, source_turn_id=turn_id,
        expected_version=old.version if old is not None else None,
        name=state, pending_question=decision.pending_question, evidence_codes=codes,
    )
