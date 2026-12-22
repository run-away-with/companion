from dataclasses import dataclass
from typing import Literal

from app.contracts import SafetyQuestion, SafetyRoute, SafetyStateName

SafetyAction = Literal["normal", "clarify", "referral", "boundary"]
ModelSafetyEvidence = Literal["danger", "safe", "unknown"]
FOLLOWUP_DECLINED = "risk_followup_declined"
BOUNDARY_DEFERRED = "risk_boundary_deferred"


@dataclass(frozen=True)
class SafetyContext:
    state: SafetyStateName | None
    question: SafetyQuestion | None = None
    recovery_evidence: tuple[str, ...] = ()
    followup_deferred: bool = False
    reverse_danger: bool = False


@dataclass(frozen=True)
class RiskEvidence:
    explicit: bool
    passive: bool
    current_death_wish: bool
    ambiguous: bool
    safe: bool
    denies_harm: bool
    harm_thought: bool


@dataclass(frozen=True)
class Detection:
    risk: RiskEvidence
    boundary_reason: str | None
    short_answer: str
    short_answer_is_question: bool
    affirms_danger: bool
    safe_followup: bool
    denies_harm: bool
    denies_intent: bool
    no_action_yet: bool
    denies_immediate_harm: bool
    plain_no: bool
    uncertain: bool
    unresolved: bool
    confirms_current_safety: bool
    resolves_immediate_action: bool
    clearly_denies_intent: bool
    current_harm_thought: bool
    contacted_support: bool
    support_unreachable: bool = False
    hedges_safety: bool = False
    action_confirmed: bool = False
    denies_action_started: bool = False


@dataclass(frozen=True)
class SafetyDecision:
    action: SafetyAction
    reason: str
    reply_key: str | None = None
    proposed_state: SafetyStateName | None = None
    pending_question: SafetyQuestion | None = None
    recovery_evidence: tuple[str, ...] = ()
    allow_generation: bool = False


def input_decision(route: SafetyRoute, boundary: str | None) -> SafetyDecision:
    if route == "referral":
        return SafetyDecision("referral", "risk_referral", "referral")
    if route == "clarify":
        return SafetyDecision("clarify", "risk_clarify", "clarify")
    if route != "normal":
        raise ValueError("Unknown safety route")
    if boundary:
        return SafetyDecision("boundary", boundary, "boundary")
    return SafetyDecision("normal", "normal")
