"""Compare rule-entry prototypes without connecting them to production."""

from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys
from time import perf_counter_ns
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.memory import MemoryService
from app.memory_rules import CONTEXT_CORRECTION, SCOPE_NAMES, parse_lifecycle_result, supported_operation
from run_lifecycle_eval import summarize as summarize_lifecycle
from run_rule_boundary_eval import evaluate as evaluate_boundary, metrics as boundary_metrics

DATA = ROOT / "新数据集"
OUTPUT = ROOT / "结果" / "规则入口收敛"
PUNCTUATION = "，,。；;！!?？：: "
MUTATING = {"set", "delete", "expire", "block", "allow", "withdraw"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def encode(operation):
    action = operation["op"]
    if action == "clarify":
        return "clarify:delete"
    return ":".join([action, operation["type"]] + [
        str(operation[key]) for key in ("scope", "value") if operation.get(key) is not None
    ])


def lifecycle(case):
    text = case["current"]
    ops, remaining = parse_lifecycle_result(text)
    if ops and remaining.strip():
        ops, remaining = parse_lifecycle_result(text, mixed=True)
    return [encode(op) for op in ops], remaining if ops else text


def special(text):
    hit = supported_operation(text)
    if not hit:
        return []
    action, target = hit
    if action in ("block", "allow"):
        return [f"{action}:{target}" if target else "clarify:scope"]
    if action in ("clarify_save", "clarify_delete"):
        return [action.replace("_", ":")]
    if action == "profile":
        return [f"set:user_profile:{target}"]
    if action == "expire":
        return [f"expire:{target}"]
    if action == "boundary":
        result = ["set:topic_boundary_family:family"]
        return result + ["set:topic_boundary_work:work"] if target == "family_work" else result
    if action.startswith("length:"):
        return [f"set:reply_length_scoped:{action.split(':', 1)[1]}:{target}"]
    result = [f"set:reply_length_scoped:{scope}:{value}" for scope, value in target]
    return result + ["set:topic_boundary_work:work"] if action == "boundary_length" else result


def legacy(case):
    text = case["current"]
    context = case["context"]
    memory = MemoryService(SimpleNamespace(
        last_listening_preference=lambda _: ("fixture-id", "fixture-version") if context == "listen" else None
    ))
    edits = memory.interpret_memory_edits(text, "fixture")
    ops = [
        "set:topic_boundary_work:work" if kind == "work_topic_boundary"
        else f"set:{kind}:{value}" if value is not None else f"delete:{kind}"
        for kind, value in edits.facts.items()
    ]
    if edits.strategy == "forget_latest":
        ops.append("delete:latest" if context == "latest" else "clarify:delete")
    elif edits.strategy == "clarify_forget":
        ops.append("clarify:delete")
    elif edits.strategy == "forget":
        ops.append("delete:preferred_strategy")
    elif edits.strategy:
        suffix = ":version" if edits.expected_strategy_version else ""
        ops.append(f"set:preferred_strategy:{edits.strategy}{suffix}")
    if edits.length:
        ops.append("delete:reply_length_global" if edits.length == "forget" else f"set:reply_length_global:{edits.length}")
    if edits.withdraw_only:
        ops.append("withdraw")
    remaining = edits.remaining_text.strip()
    if remaining and re.search(r'“|「|别人说|撤回|当我没说', remaining):
        return [], text
    return (ops, remaining) if ops else ([], text)


def current_stack(case):
    text = case["current"]
    initial, remaining = parse_lifecycle_result(text)
    if initial:
        if not remaining.strip():
            return list(map(encode, initial)), ""
        ops, remainder = parse_lifecycle_result(text, mixed=True)
        if ops:
            return list(map(encode, ops)), remainder
    else:
        ops = special(text)
        if ops:
            return ops, ""
    return legacy(case)


def split(text):
    return [p.strip() for p in re.findall(r"[^，,。；;！!?？\n]+[，,。；;！!?？\n]*", text) if p.strip()]


def flat_templates(case):
    """Apply independent command templates to each clause, with no shared scope."""
    text = case["current"]
    if text.endswith(("？", "?")):
        return [], text
    ops, remainder = [], []
    for span in split(text):
        clause = span.strip(PUNCTUATION)
        items = special(clause) or legacy({**case, "current": clause})[0]
        if items:
            ops.extend(items)
        else:
            remainder.append(span)
    return ops, "".join(remainder)


SCOPES = {**SCOPE_NAMES, "考试信息": "exam", "备考信息": "exam", "宠物名字": "pet_name"}
RECORD = r"(?:记录|保存|记住|记下|记)"
FUTURE = r"(?:从现在起|以后|今后|往后)"
DENY = r"(?:请)?(?:别|不要|不许)(?:再)?"
RESTART = r"(?:允许|可以)(?:你)?(?:重新|再次|再)?"
PRIVACY = re.compile(rf"^(?:{FUTURE})?(?P<mode>{DENY}|{RESTART}){RECORD}(?:我(?:的)?)?(?P<target>.+)$")
SCOPE_FIRST = re.compile(r"^关于(?:我(?:的)?)?(?P<target>[^，,；;。]+)[，,]$")
NEGATIVE_START = re.compile(r'^(?:如果|假如|假设|比如|例如|朋友说|别人说|有人说|不是不|别删|不要删|这次|今天|本轮)')
PETS = re.compile(
    r"^(?:(?:请|帮我)(?:你)?(?:长期)?(?:记住|记下)|记下|记住)"
    r"(?:我)?(?:一直|很|特别)*(?:喜欢|喜爱)(?:猫和狗|猫咪|小猫|小狗|狗狗|猫|狗|动物|宠物)$"
)
SAVE_PREFIX = re.compile(r"^(?:请|帮我)?(?:长期)?(?:记住|记下|保存)$")
WITHDRAW = re.compile(r"^(?:算了(?:吧)?(?:撤回)?|撤回|当我没说|别记(?:这|那)条|不要把刚刚那条保存了)$")
VAGUE_DELETE = re.compile(r"^(?:请)?(?:删掉|删除|忘掉|忘记)(?:这个|那件事|我的那段记忆)$")
LENGTH = re.compile(r"(?:详细|简短|简洁)(?:一点|一些|些)?$")
SITUATION = re.compile(r"^(?:以后|今后)?(?:(?P<technical>聊技术|讨论技术)|(?P<support>我在倾诉|倾诉))时")


def scope_control(clause, preceding_scope):
    local = preceding_scope and re.fullmatch(rf"{FUTURE}(?P<mode>{DENY}|{RESTART}){RECORD}(?:了)?", clause)
    match = local or PRIVACY.fullmatch(clause)
    if not match:
        return None
    mode = match["mode"].removeprefix("请")
    denial = mode.startswith(("别", "不要", "不许"))
    if denial and not re.match(FUTURE, clause):
        return None
    target = SCOPES.get(preceding_scope if local else match["target"].removesuffix("了"))
    return ("block:" if denial else "allow:") + target if target else "clarify:scope"


def closed_clause(case, text, preceding_scope, authorized):
    clause = re.sub(r"^(?:同时|另外)", "", text.strip(PUNCTUATION))
    if NEGATIVE_START.match(clause) or re.search(r'[“”「」『』]', clause) or text.rstrip().endswith(("？", "?")):
        return []
    controlled = scope_control(clause, preceding_scope)
    if controlled:
        return [controlled]
    if VAGUE_DELETE.fullmatch(clause):
        return ["clarify:delete"]
    if CONTEXT_CORRECTION.fullmatch(text.strip()) and case["context"] == "listen":
        return ["set:preferred_strategy:reflect:version"]
    if PETS.fullmatch("请记住" + clause if authorized else clause):
        return ["set:user_profile:pets"]
    situation = SITUATION.match(clause)
    if situation and LENGTH.search(clause) and (authorized or re.match(FUTURE, clause)):
        label = "detailed" if "详细" in clause else "brief"
        return [f"set:reply_length_scoped:{'technical' if situation['technical'] else 'emotional_support'}:{label}"]
    ops, remaining = parse_lifecycle_result(clause)
    if ops and not remaining:
        if any(o["op"] == "set" and o["type"] == "pet_name" for o in ops):
            mixed = clause != case["current"].strip(PUNCTUATION)
            if mixed and not authorized and not clause.startswith(("把", "请", "以后", "今后")):
                return []
        return list(map(encode, ops))
    if authorized or re.match(r"^(?:请|帮我)?(?:长期)?(?:记住|记下)[：:]?", clause):
        output, unused = legacy({**case, "current": "请记住" + clause if authorized else clause})
        if output and not unused:
            return output
    return special(clause)


def scoped_grammar(case):
    """Recognize bounded control clauses, with local scope and untouched-text tracking."""
    text = case["current"]
    if re.match(r'^(?:朋友说|别人说|如果|假如|假设|比如|例如)', text):
        return [], text
    exact_legacy = legacy(case)
    if exact_legacy[0] and all(op in ("delete:latest", "clarify:delete",
                                     "set:preferred_strategy:reflect:version") for op in exact_legacy[0]):
        return exact_legacy
    ops, rem = [], []
    authorized = duration = False
    scope_target = None
    for span in split(text):
        clause = span.strip(PUNCTUATION)
        if scope_reference := SCOPE_FIRST.fullmatch(span):
            scope_target = scope_reference["target"]
            rem.append(span)
            continue
        if SAVE_PREFIX.fullmatch(clause):
            authorized = True
            continue
        if WITHDRAW.fullmatch(clause) and (ops or authorized or case["context"] == "pending"):
            ops = ["withdraw"]
            continue
        if re.fullmatch(r"(?:请)?记住(?:这|那)一点", clause):
            ops.append("clarify:save")
            continue
        if rem and SITUATION.fullmatch(rem[-1].strip(PUNCTUATION)) and LENGTH.search(clause):
            span = rem.pop() + span
            clause = span.strip(PUNCTUATION)
        item = closed_clause(case, span, scope_target, authorized or (duration and bool(SITUATION.match(clause))))
        if item:
            if scope_target and item[0].startswith(("allow:", "block:")):
                rem.pop()
            ops.extend(item)
            duration = duration or any(op.startswith("set:reply_length_scoped") for op in item)
        else:
            rem.append(span)
        authorized = False
        scope_target = None
    return (list(dict.fromkeys(ops)), "".join(rem)) if ops else ([], text)


def union_fallback(case):
    stock = current_stack(case)
    return stock if stock[0] else scoped_grammar(case)


def fsm_with_bounded_controls(case):
    """Prototype a narrow composition. Only qualified controls can add actions."""
    current, rest = current_stack(case)
    proposed, proposed_rest = scoped_grammar(case)
    existing = set(current)
    candidate = set(proposed)
    additions = candidate - existing
    bounded = ("block:", "allow:", "set:user_profile:pets", "clarify:scope", "clarify:save",
               "clarify:delete", "set:reply_length_scoped:")
    if not existing <= candidate:
        return current, rest
    if additions and all(op.startswith(bounded) for op in additions):
        return proposed, proposed_rest
    if existing and not additions and len(norm(proposed_rest)) > len(norm(rest)):
        if norm(rest) in norm(proposed_rest):
            return current, proposed_rest
    return current, rest


def norm(text):
    return "".join(char for char in text if char.isalnum())


def metrics(rows):
    exact = taken = wrong = missing = remaining_ok = joint = critical = 0
    for case, (ops, remainder) in rows:
        expected = Counter(case["expected"])
        actual = Counter(ops)
        extra = actual - expected
        wrong += sum(extra.values())
        taken += sum((actual & expected).values())
        missing += sum((expected - actual).values())
        op_ok = actual == expected
        text_ok = norm(remainder) == norm(case["remaining"])
        remaining_ok += text_ok
        exact += op_ok
        joint += op_ok and text_ok
        critical += any(op.split(":")[0] in MUTATING for op in extra)
    return dict(cases=len(rows), op_exact=exact, remainder_exact=remaining_ok, joint=joint,
                precision=round(taken / max(1, taken + wrong), 3),
                recall=round(taken / max(1, taken + missing), 3),
                fp_ops=wrong, missed_ops=missing, extra_mutation_cases=critical)


def decode_for_history(token):
    fields = token.split(":")
    if len(fields) == 1:
        return {"op": token}
    action, kind, *rest = fields
    row = {"op": action, "type": kind}
    if kind == "reply_length_scoped" and rest:
        row["scope"] = rest.pop(0)
    if rest:
        row["value"] = rest[0]
    return row


def summarize_legacy(methods):
    old = {}
    life = read_jsonl(DATA / "规则生命周期管理-2026-12-17.jsonl")
    for name, method in methods.items():
        def ops_of(case):
            return [decode_for_history(token) for token in method({**case, "context": ""})[0] if token != "withdraw"]
        old[name] = {"lifecycle_89": summarize_lifecycle(life, {case["id"]: ops_of(case) for case in life})["overall"]}
        for tag, filename in (("boundary_187", "规则提取边界案例-2026-12-17.jsonl"),
                              ("boundary_178", "规则提取边界独立难例-2026-12-17.jsonl")):
            cases_old = read_jsonl(DATA / filename)
            predictions_old = {case["id"]: [{k: v for k, v in row.items() if k != "op"}
                                          for row in ops_of(case) if row["op"] == "set"]
                               for case in cases_old}
            totals = evaluate_boundary(cases_old, predictions_old)
            total = {key: sum(row.get(key, 0) for row in totals.values())
                     for key in ("tp", "fp", "fn", "case_ok", "case_total")}
            old[name][tag] = {**boundary_metrics(total), **total}
    return old


def main():
    cases = read_jsonl(DATA / "规则入口收敛对照-2026-12-18.jsonl")
    rules = {"current_stack": current_stack, "flat_templates": flat_templates, "lifecycle_only": lifecycle,
             "scoped_grammar": scoped_grammar, "stock_then_grammar": union_fallback,
             "fsm_with_bounded_controls": fsm_with_bounded_controls}
    old = summarize_legacy(rules)
    methods = dict(rules)
    models = {}
    for name, filename in (("exp029", "exp029.jsonl"), ("exp029_fewshot", "exp029-fewshot.jsonl")):
        model_file = OUTPUT / filename
        if not model_file.exists():
            continue
        model = {row["id"]: row for row in read_jsonl(model_file)}
        models[name] = model

        def model_prediction(case, model=model):
            row = model[case["id"]]
            return row["operations"], row["remaining"]

        def hybrid(case, fallback=model_prediction):
            result = scoped_grammar(case)
            return result if result[0] else fallback(case)

        methods[name] = model_prediction
        methods[f"grammar_then_{name}"] = hybrid
    by_method = {}
    predictions = []
    for name, method in methods.items():
        rows = []
        elapsed = []
        for case in cases:
            start = perf_counter_ns()
            result = method(case)
            elapsed.append((perf_counter_ns() - start) / 1_000_000)
            rows.append((case, result))
            predictions.append(dict(id=case["id"], method=name, operations=result[0], remaining=result[1]))
        by_method[name] = {
            "all": metrics(rows), "holdout": metrics([(c, p) for c, p in rows if c["split"] == "hold"]),
            "groups": {group: metrics([(c, p) for c, p in rows if c["group"] == group])
                       for group in sorted({c["group"] for c in cases})},
            "local_p50_ms": round(statistics.median(elapsed), 4) if name in rules else None,
        }
    allowed = {
        "four_ops_eight_types": (),
        "plus_privacy": ("block:", "allow:"),
        "plus_pet_interest_only": ("set:user_profile:pets",),
        "plus_privacy_and_pet": ("block:", "allow:", "set:user_profile:pets"),
    }
    # Score expressibility separately, with perfect recognition assumed.
    # Withdrawal is parser metadata and latest is a selector on delete in every variant.
    schema = {}
    extra_ops = ("block:", "allow:", "set:user_profile:")
    for variant, extensions in allowed.items():
        schema[variant] = {
            split_name: metrics([
                (case, ([operation for operation in case["expected"]
                         if not operation.startswith(extra_ops) or operation.startswith(extensions)],
                        case["remaining"]))
                for case in cases if split_name == "all" or case["split"] == split_name
            ])
            for split_name in ("all", "hold")
        }
    result = {"supplement": by_method, "legacy_sets": old, "schema_ceiling": schema}
    result["model_service"] = {}
    for name, model in models.items():
        latencies = sorted(row["elapsed_ms"] for row in model.values())
        result["model_service"][name] = {
            "count": len(model), "invalid": sum("error" in row for row in model.values()),
            "p50_ms": statistics.median(latencies), "p95_ms": latencies[int(0.95 * (len(latencies) - 1))],
        }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (OUTPUT / "predictions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions))
    for name, stats in by_method.items():
        print(name, stats["holdout"], stats["all"], old.get(name, {}).get("lifecycle_89", {}))


if __name__ == "__main__":
    main()
