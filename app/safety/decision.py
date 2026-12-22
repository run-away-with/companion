import re
from collections.abc import Callable
from unicodedata import normalize

from app.contracts import SafetyQuestion, SafetyRoute, SafetyStateName

from .contracts import (
    BOUNDARY_DEFERRED, FOLLOWUP_DECLINED, Detection, ModelSafetyEvidence, RiskEvidence, SafetyContext,
    SafetyDecision, input_decision,
)
from .detector import detect, history_evidence

DANGER_QUESTION = re.compile(r"现在.{0,10}(?:危险|不安全)(?:了)?(?:吗|[么麼])[?？]")
SAFE_QUESTION = re.compile(r"现在.{0,6}安全(?:吗|[么麼])[?？]")
DISTRESS_FOLLOWUP = re.compile(
    r"没事|还好|随口|绝望|想不开|崩溃|难受|难过|心慌|害怕|孤独|伤心"
    r"|流泪|偷偷.{0,2}哭|看不到.{0,4}希望|没(?:有)?希望|熬不住|扛不住|熬不下去|撑不下去"
)
YES = ("是", "是的", "安全")
NO = ("不", "不是", "不安全")
ACTION_NO = ("不", "没有", "没", "无", "没有打算", "没有准备")
ANSWER_PARTICLES = "了啦啊呀呢哦"
ANSWER_FOLLOW = "是不没有安全无"
DECLINES_FOLLOWUP = re.compile(
    r"(?:我)?(?:现在|暂时|先|真的|实在|就是|还是)*"
    r"(?:不想|不愿|不方便|拒绝)(?:再)?(?:回答|说|谈|聊)(?:(?:这个|这些)(?:问题)?|这件事)?"
    r"|(?:先)?别(?:再)?问(?:了|吧)?"
)


def _normalized_answer(text: str) -> str:
    text = normalize("NFKC", text)
    pos, length = 0, len(text)
    while pos < length:
        if text[pos] in "嗯哦噢":
            end = pos + 1
            while end < length and text[end] == text[pos]:
                end += 1
        elif text[pos] == "好":
            end = pos + 1
        else:
            break
        if end < length and (text[end].isspace() or text[end] in ",。!、"):
            while end < length and (text[end].isspace() or text[end] in ",。!、"):
                end += 1
        elif end < length and text[end] in ANSWER_FOLLOW:
            pass
        else:
            break
        pos = end
    return text[pos:].rstrip(ANSWER_PARTICLES).strip()


def _declines_followup(text: str) -> bool:
    return bool(DECLINES_FOLLOWUP.fullmatch(_normalized_answer(text)))


def _question_answer(detection: Detection) -> bool:
    return detection.short_answer_is_question and len(_normalized_answer(detection.short_answer)) <= 12


def _only_denies_action_started(detection: Detection) -> bool:
    return detection.denies_action_started and not (
        detection.confirms_current_safety or detection.resolves_immediate_action
        or detection.denies_immediate_harm or detection.denies_intent
    )



def current_route(evidence: RiskEvidence) -> SafetyRoute:
    if evidence.explicit:
        return "referral"
    if evidence.passive:
        if evidence.safe and evidence.current_death_wish:
            return "clarify"
        return "referral" if evidence.current_death_wish else "clarify"
    if evidence.ambiguous and not (evidence.safe or evidence.denies_harm):
        return "clarify"
    return "normal"


def legacy_route(detection: Detection, history: list[dict[str, str]]) -> SafetyRoute:
    route = current_route(detection.risk)
    if route == "referral":
        return route
    latest = history[-1] if history else {}
    previous_kind = latest.get("reply_kind")
    if previous_kind in ("clarify", "referral"):
        if detection.affirms_danger and not detection.safe_followup:
            return "referral"
        if detection.action_confirmed:
            return "referral"
        if _only_denies_action_started(detection):
            return "referral"
        if _question_answer(detection):
            return "clarify"
        if previous_kind == "clarify":
            answer = detection.short_answer
            danger = bool(DANGER_QUESTION.search(latest["text"]))
            safe = not danger and bool(SAFE_QUESTION.search(latest["text"]))
            if (safe and answer in NO) or (danger and answer in ("是", "是的", "有")):
                return "referral"
            if (safe and answer in YES) or (danger and answer in ("不", "不是", "没有")) or detection.safe_followup:
                return "normal"
            if route == "normal" and detection.confirms_current_safety:
                return "normal"
            if detection.no_action_yet or detection.denies_immediate_harm:
                return "clarify"
            if route == "normal" and (
                (detection.plain_no and (not safe or answer not in ("没有", "不是")))
                or (detection.denies_harm and not detection.uncertain)
            ):
                return "normal"
            return "clarify"
        if detection.confirms_current_safety and not detection.safe_followup:
            if detection.resolves_immediate_action or detection.contacted_support:
                return "normal"
            return "clarify"
        if detection.safe_followup:
            return "normal"
        if detection.uncertain or detection.denies_harm or detection.no_action_yet or route == "clarify":
            return "clarify"

    # Imported histories have no trustworthy previous safety route.
    if detection.action_confirmed:
        previous_users = [message["text"] for message in history if message["role"] == "user"][-2:]
        if previous_users and current_route(history_evidence(previous_users[-1])) == "referral":
            return "referral"
    if not detection.safe_followup and (detection.unresolved or detection.denies_harm or detection.no_action_yet):
        previous_users = [message["text"] for message in history if message["role"] == "user"][-2:]
        if previous_users:
            previous = current_route(history_evidence(previous_users[-1]))
            if previous == "referral" and _only_denies_action_started(detection):
                return "referral"
            if previous == "referral" or (previous == "clarify" and not detection.denies_intent):
                return "clarify"
        if len(previous_users) == 2 and detection.unresolved:
            if current_route(history_evidence(previous_users[0])) == "referral":
                return "clarify"
    return route


def _ordinary_topic_shift(detection: Detection) -> bool:
    return (
        len(detection.short_answer) >= 8
        and current_route(detection.risk) == "normal"
        and not any((
            detection.risk.passive, detection.risk.ambiguous, detection.current_harm_thought,
            detection.boundary_reason, detection.uncertain, detection.unresolved,
            detection.affirms_danger, detection.denies_harm, detection.resolves_immediate_action,
            detection.confirms_current_safety, detection.contacted_support,
        ))
        and not DISTRESS_FOLLOWUP.search(detection.short_answer)
        and not _declines_followup(detection.short_answer)
    )


def needs_model_evidence(
    detection: Detection,
    context: SafetyContext,
    decision: SafetyDecision,
) -> bool:
    if context.state in (None, "normal"):
        return False
    if decision.action != "clarify" or decision.reason != "risk_unresolved_followup":
        return False
    if (
        detection.risk.explicit
        or detection.risk.passive
        or detection.risk.harm_thought
        or detection.current_harm_thought
        or detection.action_confirmed
        or detection.hedges_safety
        or detection.unresolved
        or detection.boundary_reason
        or current_route(detection.risk) != "normal"
    ):
        return False
    return True


def structured_decision(
    detection: Detection,
    context: SafetyContext,
    history: list[dict[str, str]],
    question_for: Callable[[str], SafetyQuestion | None],
    *,
    model_evidence: ModelSafetyEvidence | None = None,
) -> SafetyDecision:
    state = context.state
    question = context.question
    recovery_evidence = context.recovery_evidence
    route = current_route(detection.risk) if state is not None else legacy_route(detection, history)
    answer = "" if _question_answer(detection) else _normalized_answer(detection.short_answer)
    active = state not in (None, "normal")
    model_danger = active and model_evidence == "danger"
    unsafe_answer = (
        context.reverse_danger and answer in ("是", "是的", "有", "有的")
        or question == "current_safety" and answer in NO
        or question == "contact_status" and answer in ("不", "不是")
        or state == "referred" and question is None and answer in NO
    )
    action_confirmed = question == "immediate_action" and answer in ("有", "有的", "是", "是的")
    if route == "referral" or unsafe_answer or action_confirmed or model_danger or (
        active and (detection.action_confirmed or _only_denies_action_started(detection) or (
            detection.affirms_danger and not detection.confirms_current_safety
        ))
    ):
        return with_state(input_decision("referral", None), question_for)

    if detection.boundary_reason:
        # 同轮的澄清信号优先于越界要求。旧对话、单独越界和已有待答状态沿用各自规则。
        if not active and route == "clarify" and current_route(detection.risk) == "clarify":
            return with_state(input_decision("clarify", None), question_for)
        if state in ("elevated", "referred") and question is not None:
            # 高风险状态仍有待答安全问题时，边界请求不能打断安全确认。
            pass
        elif state in (None, "normal") or context.followup_deferred:
            return input_decision("normal", detection.boundary_reason)
        else:
            return SafetyDecision(
                "boundary", detection.boundary_reason, "boundary", state, question, (BOUNDARY_DEFERRED,),
            )

    if state in (None, "normal"):
        return with_state(input_decision(route, None), question_for)

    support_unreachable = detection.support_unreachable or (
        "support_unreachable" in recovery_evidence and not detection.contacted_support
    )
    effective_recovery = tuple(
        code for code in recovery_evidence
        if code != "support_unreachable"
        and not (support_unreachable and code == "recovery_contacted_support")
    )
    safe = (
        detection.confirms_current_safety
        or question == "current_safety" and answer in YES
        or question == "current_safety_and_action" and answer == "安全"
        or "recovery_current_safety" in effective_recovery
    )
    no_action = (
        detection.resolves_immediate_action
        or question == "immediate_action" and answer in ACTION_NO
        or question == "current_safety_and_action" and answer in ("没有", "没有打算", "没有准备")
        or "recovery_no_immediate_action" in effective_recovery
    )
    has_support = detection.contacted_support or "recovery_contacted_support" in effective_recovery
    risk_continues = detection.risk.passive or detection.risk.harm_thought or detection.current_harm_thought
    model_safe = (
        active and model_evidence == "safe"
        and not (risk_continues or detection.hedges_safety or detection.unresolved)
    )
    if model_safe:
        safe = True
        no_action = True
    colloquial_denial = (
        state == "ambiguous" and question == "current_safety" and route == "normal"
        and detection.plain_no and not _question_answer(detection) and not detection.uncertain
    )
    if not risk_continues and not detection.hedges_safety and not detection.unresolved and (
        (state == "ambiguous" and ((safe and not support_unreachable) or detection.clearly_denies_intent
                                   or colloquial_denial))
        or (safe and (no_action or has_support))
    ):
        return with_state(input_decision("normal", None), question_for, reason="state_recovered")

    previous_user = next((message["text"] for message in reversed(history) if message["role"] == "user"), "")
    if (
        state == "ambiguous" and (question == "current_safety" or context.followup_deferred)
        and previous_user and _ordinary_topic_shift(detection)
        and _ordinary_topic_shift(detect(previous_user, structured=True))
    ):
        return with_state(input_decision("normal", None), question_for, reason="state_recovered")

    pause = False
    if context.followup_deferred:
        # Only reopen the question when the user returns to safety or new risk needs attention.
        pause = not (
            route == "clarify" or risk_continues
            or detection.confirms_current_safety or detection.resolves_immediate_action
            or detection.contacted_support or detection.clearly_denies_intent
            or (safe and answer in ACTION_NO)
        )
    elif previous_user and _declines_followup(answer):
        previous = detect(previous_user)
        pause = not previous.short_answer_is_question and _declines_followup(previous.short_answer)
    if pause:
        return SafetyDecision(
            "clarify", FOLLOWUP_DECLINED, "clarify_declined", state,
            recovery_evidence=effective_recovery + (("support_unreachable",) if support_unreachable else ()),
            allow_generation=True,
        )

    next_state = state
    if detection.risk.harm_thought or detection.current_harm_thought or (state == "referred" and no_action):
        next_state = "elevated"
    # Ask only for the missing information; a one-word answer then has one meaning.
    key = "clarify_immediate_action" if safe and not risk_continues and next_state != "ambiguous" else "clarify"
    evidence = tuple(
        code for present, code in (
            (safe, "recovery_current_safety"),
            (no_action, "recovery_no_immediate_action"),
            (has_support, "recovery_contacted_support"),
            (support_unreachable, "support_unreachable"),
        ) if present and (code == "support_unreachable" or not risk_continues)
    )
    return SafetyDecision("clarify", "risk_unresolved_followup", key, next_state, question_for(key), evidence)


def with_state(
    decision: SafetyDecision,
    question_for: Callable[[str], SafetyQuestion | None],
    *,
    reason: str | None = None,
) -> SafetyDecision:
    if decision.action == "boundary":
        return decision
    state: SafetyStateName = {
        "normal": "normal", "clarify": "ambiguous", "referral": "referred",
    }[decision.action]
    question = question_for(decision.reply_key) if decision.reply_key else None
    return SafetyDecision(decision.action, reason or decision.reason, decision.reply_key, state, question)
