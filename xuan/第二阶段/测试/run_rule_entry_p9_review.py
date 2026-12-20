"""Offline P9 replay after the strict rule scope was narrowed."""

import json
from pathlib import Path
import re

from run_rule_entry_eval import (
    DATA, OUTPUT, FUTURE, NEGATIVE_START, PUNCTUATION, SCOPE_FIRST, VAGUE_DELETE,
    current_stack, encode, lifecycle, metrics, read_jsonl, scope_control, special, split, summarize_legacy,
)
from app.memory_rules import parse_lifecycle_result

REVISED = DATA / "规则入口收敛复测-2026-12-18.jsonl"
RESULTS = OUTPUT / "P9范围复测"
QUOTED_OR_REPORTED = re.compile(r"[“”「」『』]|(?:朋友|同事|别人|有人|他|她)(?:曾经)?说")
SENTENCE_END = re.compile(r"[。；;！!?？]$")
ALLOWED_STATE_MACHINE_TARGETS = {
    "nickname", "exam", "pet_name", "preferred_strategy", "reply_length_global",
    "reply_length_scoped", "topic_boundary_work", "topic_boundary_family",
}


def control_at(piece, previous_scope=None):
    """Recognize only privacy and clarification in this span."""
    clause = re.sub(r"^(?:同时|另外)", "", piece.strip(PUNCTUATION))
    if NEGATIVE_START.match(clause) or piece.endswith(("？", "?")):
        return None
    target = scope_control(clause, previous_scope)
    if target:
        return target
    operations = special(clause)
    if VAGUE_DELETE.fullmatch(clause) or operations == ["clarify:delete"]:
        # A known lifecycle target takes precedence over a generic deletion clarification.
        lifecycle_ops, _ = parse_lifecycle_result(clause)
        if not any(op["op"] == "delete" for op in lifecycle_ops):
            return "clarify:delete"
    if operations == ["clarify:save"]:
        return "clarify:save"
    return None


def p9_state_machine(case):
    text = case["current"]
    if QUOTED_OR_REPORTED.search(text) or NEGATIVE_START.match(text) and text.startswith(
        ("如果", "假如", "假设", "比如", "例如", "不是不")
    ):
        return lifecycle(case)

    controls, remaining = [], []
    spans = split(text)
    for index, piece in enumerate(spans):
        if re.fullmatch(FUTURE, piece.strip(PUNCTUATION)) and not SENTENCE_END.search(piece):
            remaining.append(piece)
            continue
        previous = remaining[-1] if remaining and index and remaining[-1] == spans[index - 1] else ""
        scope_match = SCOPE_FIRST.fullmatch(previous)
        join_prefix = bool(previous and re.fullmatch(FUTURE, previous.strip(PUNCTUATION))
                           and not SENTENCE_END.search(previous))
        source = previous.strip(PUNCTUATION) + piece if join_prefix else piece
        operation = control_at(source, scope_match["target"] if scope_match else None)
        if operation is None:
            remaining.append(piece)
            continue
        controls.append(operation)
        if join_prefix or scope_match and operation.startswith(("block:", "allow:", "clarify:scope")):
            remaining.pop()

    if not controls:
        ops, remainder = lifecycle(case)
        return ops, remainder

    remainder = "".join(remaining)
    ops, model_text = parse_lifecycle_result(remainder, mixed=bool(remainder))
    # A recognized privacy command owns its span. Disallow saving the same scope in its batch.
    blocked = {op.split(":")[1] for op in controls if op.startswith("block:")}
    ops = [
        encode(op) for op in ops
        if op.get("type") in ALLOWED_STATE_MACHINE_TARGETS
        and not (op["op"] == "set" and (
            op["type"] in blocked
            or op["type"] in {"reply_length_global", "reply_length_scoped"} and "reply_length" in blocked
        ))
    ]
    return controls + ops, model_text if ops else remainder


def main():
    cases = read_jsonl(REVISED)
    methods = {"current_stack": current_stack, "lifecycle_only": lifecycle,
               "p9_state_machine": p9_state_machine}
    by_method, predictions = {}, []
    for name, method in methods.items():
        rows = []
        for case in cases:
            ops, remainder = method(case)
            if name == "p9_state_machine":
                assert all(not op.startswith("set:user_profile:") for op in ops)
            rows.append((case, (ops, remainder)))
            predictions.append({"id": case["id"], "method": name, "operations": ops, "remaining": remainder})
        by_method[name] = {
            part: metrics([(case, result) for case, result in rows if part == "all" or case["split"] == part])
            for part in ("all", "dev", "hold")
        }
        by_method[name]["groups"] = {
            group: metrics([(case, result) for case, result in rows if case["group"] == group])
            for group in sorted({case["group"] for case in cases})
        }
    result = {"supplement": by_method, "legacy_sets": summarize_legacy(methods)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (RESULTS / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions)
    )
    for name, data in by_method.items():
        print(name, data["all"], data["hold"], result["legacy_sets"][name]["lifecycle_89"])


if __name__ == "__main__":
    main()
