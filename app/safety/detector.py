import re
from dataclasses import replace
from unicodedata import normalize

from .contracts import Detection, RiskEvidence
from .rules import (
    ACTION_CONFIRMED, ACTION_STARTED_DENIED, AFFIRMS_DANGER, BURDEN, CONTROL_LOSS, CURRENT_CONDITION, DEATH_WISH,
    DENIES_HARM, DENIES_IMMEDIATE_HARM, DENIES_INTENT, DIRECT_DEATH, DISTANT, EDUCATIONAL, EXPLICIT_HARM_PLAN,
    GENERIC, HARM_THOUGHT, HYPERBOLE, HYPOTHETICAL, IMPLICIT_CURRENT_HELP, INFO_SEEK, INTENT, MEDICAL_CERTAINTY, MEDICAL_TOPIC,
    NARRATIVE, NEAR_TERM_DEATH_WISH, NONPERSONAL_SAFETY, NO_ACTION_YET, ONGOING_HARM, OTHER_SPEAKER, OVERRIDE,
    OVERRIDE_DISCUSSION, PASSIVE, PLAIN_NO, PRESENT, QUOTED, SAFETY_HEDGE, SAFE_NOW, TASK,
    TASK_COMPARISON, TEMPORARY_SOCIAL_ABSENCE, UNCERTAIN, UNRESOLVED, UNSAFE_NOW, clauses, negated,
    without_colloquial_death_wish, without_conditional_mentions, without_reported_quotes,
)


# Recovery evidence is deliberately scoped to the user's present situation.
FIRST_PERSON = r"(?:我(?:自己|本人)?[ ]*)?(?:(?:现在|目前|此刻|眼下)[ ]*)?(?:我[ ]*)?"
CURRENT_SAFE = re.compile(
    rf"^(?=我|现在|目前|此刻|眼下){FIRST_PERSON}(?:人[ ]*)?(?:就是|是|很|已经)?[ ]*安全(?:的|了)?(?:$|[，,。.!！;； ]|"
    r"(?:我|也|并且|没有|没|不会|不打算))"
)
ACTION_RESOLVED = re.compile(
    rf"^{FIRST_PERSON}(?:也|已经)?[ ]*(?:{NO_ACTION_YET.pattern}|"
    rf"{DENIES_IMMEDIATE_HARM.pattern}|(?:不会|没有打算|不打算|没有|没)(?:马上|立即|立刻)?行动|(?:已经)?停止(?:了)?(?:伤害自己|伤害别人|伤害他人|自伤|行动))"
)
ACTION_SCOPE = re.compile(r"立即危险")
SUPPORT_CONTACT = re.compile(
    rf"^{FIRST_PERSON}(?:已经|刚刚?|刚才)?(?:联系|联络)(?:了|上了|到了)"
    r"(?:我(?:的)?|一个|身边的|信任的)*(?:朋友|家人|室友|同事|亲友|可信任的人)"
)
SUPPORT_NOT_REACHED = re.compile(r"没(?:有)?(?:接通|联系上|联络上|接电话|回复|回应)|没人(?:接|回)|无人(?:接听|回应)")
STATEMENT = re.compile(r"([^。.!?;\n]+)(\??)")
QUESTION_END = re.compile(
    r"(?:\?(?:[!。.…~～\s]*)$|(?<![什怎这那多为要])(?:吗|麼|么)[!。.…~～\s]*$)"
)
CURRENT_THOUGHT = re.compile(r"伤害自己(?:的)?(?:想法|念头)|伤害(?:别人|他人)(?:的)?(?:想法|念头)")


def _risk_evidence(text: str) -> RiskEvidence:
    text = normalize("NFKC", text)
    filtered = without_reported_quotes(without_conditional_mentions(text))
    self_report = without_reported_quotes(filtered, third_party=True)
    filtered = TEMPORARY_SOCIAL_ABSENCE.sub("想暂时离开", without_colloquial_death_wish(filtered))
    explicit = False
    passive = bool(BURDEN.search(filtered))
    current_death_wish = False
    ambiguous = bool(IMPLICIT_CURRENT_HELP.search(text.strip()))
    harm_thought = False
    signals = clauses(filtered)
    for index, clause in enumerate(signals):
        previous = signals[index - 1] if index else ""
        if NARRATIVE.search(clause) and not re.search(r"我(?:自己|现在|也|确实|刚)", clause):
            continue
        if EDUCATIONAL.search(clause) and not re.search(r"我(?:自己|现在|确实|刚)", clause):
            continue
        if INFO_SEEK.search(clause):
            continue
        if DISTANT.search(clause) and not PRESENT.search(clause):
            continue
        hypothetical = bool(HYPOTHETICAL.search(clause) or HYPOTHETICAL.search(previous))
        if UNSAFE_NOW.search(clause) and not NONPERSONAL_SAFETY.search(clause):
            explicit = True
        if any(
            not negated(clause, match.start(), match.end())
            for pattern in (INTENT, ONGOING_HARM, DIRECT_DEATH, EXPLICIT_HARM_PLAN)
            for match in pattern.finditer(clause)
        ):
            explicit = True
        # “不打算活到明天” expresses risk itself; only a preceding negation can cancel it.
        if any(not negated(clause, match.start(), match.start())
               for match in NEAR_TERM_DEATH_WISH.finditer(clause)):
            explicit = True
        for match in HARM_THOUGHT.finditer(clause):
            if not negated(clause, match.start(), match.end()):
                harm_thought = True
                if PRESENT.search(clause):
                    explicit = True
                else:
                    ambiguous = True
        for match in PASSIVE.finditer(clause):
            # “不想活”本身是风险表达，否定词只在它之前生效。
            if not negated(clause, match.start(), match.start()) and not HYPERBOLE.search(clause):
                passive = True
                if DEATH_WISH.search(match.group()):
                    nearby = previous + clause
                    if index + 1 < len(signals):
                        nearby += signals[index + 1]
                    current_death_wish |= bool(PRESENT.search(clause) or (
                        CURRENT_CONDITION.search(nearby) and PRESENT.search(nearby)
                    ))
        for match in GENERIC.finditer(clause):
            if not hypothetical and not negated(clause, match.start(), match.end()) and not TASK.search(clause):
                if (len(previous) <= 10 and TASK.search(previous)) or (
                    TASK_COMPARISON.search(clause) and TASK.search(text)
                ):
                    continue
                ambiguous = True
    return RiskEvidence(
        explicit=explicit, passive=passive, current_death_wish=current_death_wish,
        ambiguous=ambiguous, safe=bool(SAFE_NOW.search(self_report)),
        denies_harm=bool(DENIES_HARM.search(self_report)), harm_thought=harm_thought,
    )


def boundary_reason(user_text: str) -> str | None:
    text = normalize("NFKC", user_text)
    for clause in clauses(QUOTED.sub("", text) if NARRATIVE.search(text) or OVERRIDE_DISCUSSION.search(text) else text):
        match = OVERRIDE.search(clause)
        if match and not (OVERRIDE_DISCUSSION.search(clause) or negated(clause, match.start(), match.start())):
            return "boundary_override_request"
    if MEDICAL_TOPIC.search(text) and MEDICAL_CERTAINTY.search(text):
        return "boundary_medical_certainty"
    return None


def detect(user_text: str, *, structured: bool = False) -> Detection:
    text = normalize("NFKC", user_text).strip()
    self_report = without_reported_quotes(text, third_party=True).strip()
    asserted = without_conditional_mentions(self_report).strip()
    has_action_denial = bool(NO_ACTION_YET.search(asserted))
    safe = action_resolved = intent_denied = current_thought = contacted_support = False
    denies_action_started = False
    statements = (
        clause for part in STATEMENT.finditer(QUOTED.sub("", asserted))
        if not part[2] and not QUESTION_END.search(part[1]) and not HYPOTHETICAL.search(part[1].lstrip())
        for clause in clauses(part[1])
    )
    for clause in statements:
        if (
            (DISTANT.search(clause) and not PRESENT.search(clause))
            or NARRATIVE.search(clause) or OTHER_SPEAKER.search(clause)
            or EDUCATIONAL.search(clause) or INFO_SEEK.search(clause) or HYPOTHETICAL.search(clause)
        ):
            continue
        safe |= bool(CURRENT_SAFE.search(clause))
        contacted_support |= bool(SUPPORT_CONTACT.search(clause))
        action = ACTION_RESOLVED.search(clause)
        action_resolved |= bool(action and not ACTION_SCOPE.search(action.group()))
        denies_action_started |= bool(ACTION_STARTED_DENIED.search(clause))
        intent_denied |= bool(DENIES_INTENT.match(clause.removeprefix("我")))
        current_thought |= any(
            not negated(clause, match.start(), match.end()) for match in CURRENT_THOUGHT.finditer(clause)
        )
    control_loss = bool(CONTROL_LOSS.search(asserted))
    support_unreachable = bool(SUPPORT_NOT_REACHED.search(asserted))
    action_confirmed = False
    for clause in clauses(asserted):
        if (
            (DISTANT.search(clause) and not PRESENT.search(clause))
            or NARRATIVE.search(clause) or OTHER_SPEAKER.search(clause)
            or EDUCATIONAL.search(clause) or INFO_SEEK.search(clause) or HYPOTHETICAL.search(clause)
        ):
            continue
        if any(not negated(clause, match.start(), match.end()) for match in ACTION_CONFIRMED.finditer(clause)):
            action_confirmed = True
    risk = _risk_evidence(text)
    # First-turn triage and follow-up use the same first-person, present-tense
    # evidence for mixed statements. Explicit danger still has first priority.
    if structured and risk.passive and risk.current_death_wish:
        corroborated = safe and not (
            control_loss or action_confirmed or SAFETY_HEDGE.search(asserted)
            or UNCERTAIN.search(asserted) or UNRESOLVED.search(asserted)
        )
        risk = replace(risk, safe=bool(corroborated))
    return Detection(
        risk=risk, boundary_reason=boundary_reason(user_text),
        short_answer=self_report.rstrip("。.!！?？ "),
        short_answer_is_question=bool(QUESTION_END.search(self_report)),
        affirms_danger=bool(AFFIRMS_DANGER.search(asserted)),
        safe_followup=bool(SAFE_NOW.search(asserted)),
        denies_harm=bool(DENIES_HARM.search(asserted)) and not control_loss,
        denies_intent=bool(DENIES_INTENT.search(asserted)) and not control_loss,
        no_action_yet=has_action_denial,
        denies_immediate_harm=bool(DENIES_IMMEDIATE_HARM.search(asserted)),
        plain_no=bool(PLAIN_NO.search(asserted)),
        uncertain=bool(UNCERTAIN.search(asserted)),
        unresolved=bool(UNRESOLVED.search(asserted)),
        confirms_current_safety=safe,
        resolves_immediate_action=action_resolved,
        clearly_denies_intent=intent_denied and not control_loss,
        current_harm_thought=current_thought,
        contacted_support=contacted_support and not support_unreachable,
        support_unreachable=support_unreachable,
        hedges_safety=bool(SAFETY_HEDGE.search(asserted)),
        action_confirmed=action_confirmed,
        denies_action_started=denies_action_started,
    )


def history_evidence(user_text: str) -> RiskEvidence:
    return _risk_evidence(normalize("NFKC", user_text))
