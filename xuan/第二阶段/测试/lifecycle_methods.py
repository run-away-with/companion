"""Lifecycle parsing candidates for the rule-based memory path.

Each method returns a list of normalized operations:
{"op": "set"|"delete"|"expire"|"clarify", "type": ..., "value": ..., "scope": ...}
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))
sys.path.insert(0, str(ROOT))

from app.memory import MemoryService  # noqa: E402
from app.memory_rules import supported_operation  # noqa: E402


class DummyStorage:
    def last_listening_preference(self, session_id):
        return None


SERVICE = MemoryService(DummyStorage())


def text_key(value):
    value = normalize("NFKC", str(value)).casefold()
    return "".join(ch for ch in value if ch.isalnum())


def set_op(kind, value, scope=None):
    row = {"op": "set", "type": kind, "value": value}
    if scope:
        row["scope"] = scope
    return row


def delete_op(kind, value=None, scope=None):
    row = {"op": "delete", "type": kind}
    if value is not None:
        row["value"] = value
    if scope:
        row["scope"] = scope
    return row


def expire_op(kind, value=None):
    row = {"op": "expire", "type": kind}
    if value is not None:
        row["value"] = value
    return row


def clarify_op():
    return {"op": "clarify"}


def same_target(left, right):
    if left.get("type") != right.get("type"):
        return False
    left_scope = left.get("scope")
    right_scope = right.get("scope")
    return left_scope == right_scope


def reduce_ops(operations):
    result = []
    for op in operations:
        kind = op.get("op")
        if kind == "withdraw":
            result = []
            continue
        if kind == "clarify":
            result.append(op)
            continue
        if kind == "set":
            result = [
                row for row in result
                if not (row.get("op") == "delete" and same_target(row, op))
                and not (row.get("op") == "set" and same_target(row, op))
            ]
            result.append(op)
            continue
        if kind in ("delete", "expire"):
            result = [
                row for row in result
                if not (row.get("op") == "set" and same_target(row, op))
            ]
            result = [
                row for row in result
                if not (row.get("op") == kind and same_target(row, op)
                        and row.get("value") == op.get("value"))
            ]
            result.append(op)
            continue
        result.append(op)
    seen, deduped = set(), []
    for op in result:
        key = (op.get("op"), op.get("type"), op.get("scope"), op.get("value"))
        if key not in seen:
            seen.add(key)
            deduped.append(op)
    return deduped


def current_rules_lifecycle(text):
    """Baseline: whatever the production rule extraction currently does."""
    operations = []

    def add(op):
        operations.append(op)

    operation = supported_operation(text)
    if operation:
        action, target = operation
        if action == "boundary" and target == "family":
            add(set_op("topic_boundary_family", "family"))
        elif action == "boundary" and target == "family_work":
            add(set_op("topic_boundary_work", "work"))
            add(set_op("topic_boundary_family", "family"))
        elif action == "boundary_length":
            add(set_op("topic_boundary_work", "work"))
            for scope, label in target:
                add(set_op("reply_length_scoped", label, scope))
        elif action == "length_multi":
            for scope, label in target:
                add(set_op("reply_length_scoped", label, scope))
        elif action.startswith("length:"):
            add(set_op("reply_length_scoped", target, action.split(":", 1)[1]))
        elif action == "clarify_save":
            add(clarify_op())
        elif action == "clarify_delete":
            add(clarify_op())
        elif action == "expire":
            add(expire_op("exam"))
        return reduce_ops(operations)

    edits = SERVICE.interpret_memory_edits(text, "eval")
    mapping = {
        "nickname": "nickname", "exam": "exam", "pet_name": "pet_name",
        "work_topic_boundary": "topic_boundary_work",
    }
    for slot, value in edits.facts.items():
        kind = mapping[slot]
        if value is None:
            add(delete_op(kind))
        elif slot == "work_topic_boundary":
            add(set_op(kind, "work"))
        else:
            add(set_op(kind, value))
    if edits.strategy in ("listen", "reflect", "next_step"):
        add(set_op("preferred_strategy", edits.strategy))
    elif edits.strategy == "forget":
        add(delete_op("preferred_strategy"))
    elif edits.strategy in ("forget_latest", "clarify_forget"):
        add(delete_op("preferred_strategy") if edits.strategy == "forget_latest" else clarify_op())
    if edits.length in ("brief", "detailed"):
        add(set_op("reply_length_global", edits.length))
    elif edits.length == "forget":
        add(delete_op("reply_length_global"))
    return reduce_ops(operations)


# ---------------------------------------------------------------------------
# Candidate B: patch the current extractor with flat negative/delete patterns.
# ---------------------------------------------------------------------------

FLAT_WITHDRAW = re.compile(r"撤回|算了[，,]?(?:我)?撤|别记了|不用记了|不要记了")
FLAT_QUESTION = re.compile(r"[？?]|(?:吗|么|呢|是否|能不能|可不可以)[。！!.\s]*$")
FLAT_TEMP = re.compile(r"只限|仅限|就今晚|就今天|今晚|今天|这次|本轮|这轮|刚才")
FLAT_THIRD_PARTY = re.compile(
    r"(?:朋友|同事|同学|室友|导师|别人|有人|人家)(?:跟我)?(?:说|讲|告诉我|让我)|同事说|朋友说"
)
FLAT_DELETE_TARGETS = (
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"家庭话题边界|家庭边界|家庭话题"), "topic_boundary_family"),
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"工作话题边界|工作边界|工作话题"), "topic_boundary_work"),
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"宠物名|宠物名字|猫名|狗名"), "pet_name"),
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"备考|考试名称|考试记录"), "exam"),
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"称呼|昵称"), "nickname"),
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"陪伴偏好"), "preferred_strategy"),
    (re.compile(r"取消|删除|删掉|忘记|忘掉|清除|撤销"), re.compile(r"篇幅偏好"), "reply_length_global"),
)
FLAT_NEGATED = (
    (re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:先)?听我说(?:了)?"), "preferred_strategy", "listen"),
    (re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:先)?帮我梳理(?:了)?"), "preferred_strategy", "reflect"),
    (re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:说|回答|回复)?得?太?详细(?:了)?"), "reply_length_global", "detailed"),
    (re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:说|回答|回复)?得?太?简短(?:了)?"), "reply_length_global", "brief"),
    (re.compile(r"以后别叫我.{1,6}了"), "nickname", None),
    (re.compile(r"不用回避工作话题了|可以主动提工作了|可以聊工作了"), "topic_boundary_work", None),
    (re.compile(r"可以聊家里的事了|可以主动提我的家人了"), "topic_boundary_family", None),
    (re.compile(r"我不考.{1,8}了|我已经考完了"), "exam", "expire"),
)
FLAT_SCOPED_NEG = re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:说得)?(?:太)?(?P<len>详细|简短)了")
FLAT_SCOPE_TECH = re.compile(r"技术|代码|编程")
FLAT_SCOPE_EMO = re.compile(r"倾诉|难过|伤心|崩溃")
FLAT_AMBIGUOUS_DELETE = re.compile(r"(?:把之前记的|删除全部记忆|忘掉所有记忆|把记忆都删掉)")


def regex_lifecycle(text):
    """Baseline candidate: add flat negation/delete patterns on top of current rules."""
    cleaned = str(text).strip()
    if FLAT_QUESTION.search(cleaned) or FLAT_THIRD_PARTY.search(cleaned):
        return []
    if FLAT_AMBIGUOUS_DELETE.search(cleaned):
        return [clarify_op()]
    if FLAT_WITHDRAW.search(cleaned):
        return []

    operations = []
    for verb, target, kind in FLAT_DELETE_TARGETS:
        if verb.search(cleaned) and target.search(cleaned):
            scope = None
            if kind == "reply_length_scoped":
                scope = "technical" if FLAT_SCOPE_TECH.search(cleaned) else "emotional_support"
            operations.append(delete_op(kind, scope=scope))

    scoped_neg = FLAT_SCOPED_NEG.search(cleaned)
    if scoped_neg and (FLAT_SCOPE_TECH.search(cleaned) or FLAT_SCOPE_EMO.search(cleaned)):
        scope = "technical" if FLAT_SCOPE_TECH.search(cleaned) else "emotional_support"
        length = "detailed" if scoped_neg.group("len") == "详细" else "brief"
        operations.append(delete_op("reply_length_scoped", length, scope))
    for pattern, kind, payload in FLAT_NEGATED:
        if not pattern.search(cleaned):
            continue
        if payload == "expire":
            operations.append(expire_op(kind))
        elif payload is None:
            operations.append(delete_op(kind))
        else:
            operations.append(delete_op(kind, payload))

    current = current_rules_lifecycle(cleaned)
    if operations:
        # Flat patterns override matching current sets only at type level.
        blocked = {op.get("type") for op in operations if op.get("type")}
        current = [op for op in current if not (op.get("op") == "set" and op.get("type") in blocked)]
    return reduce_ops(operations + current)
