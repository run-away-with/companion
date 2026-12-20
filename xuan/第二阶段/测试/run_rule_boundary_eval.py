"""Compare candidate rule-boundary extraction methods on the supplemental dataset."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))
sys.path.insert(0, str(ROOT))

from app.memory import MemoryService  # noqa: E402
from app.memory_rules import supported_operation  # noqa: E402
from rule_boundary_methods import enhanced_regex, trigger_slot_lexicon  # noqa: E402

DATASET = ROOT / "新数据集" / "规则提取边界案例-2026-12-17.jsonl"
LLM_CACHE = ROOT / "结果" / "规则提取边界" / "llm_predictions.jsonl"
CLOSED = {
    "reply_length_global", "reply_length_scoped", "preferred_strategy",
    "advice_style", "tone_style", "topic_boundary_work", "topic_boundary_family",
}


class DummyStorage:
    def last_listening_preference(self, session_id):
        return None


SERVICE = MemoryService(DummyStorage())


def current_app_rules(text: str):
    items = []

    def add(kind, value, scope=None):
        row = {"type": kind, "value": value}
        if scope:
            row["scope"] = scope
        items.append(row)

    operation = supported_operation(text)
    if operation:
        action, target = operation
        if action == "boundary" and target == "family":
            add("topic_boundary_family", "family")
        elif action == "boundary" and target == "family_work":
            add("topic_boundary_work", "work")
            add("topic_boundary_family", "family")
        elif action == "boundary_length":
            add("topic_boundary_work", "work")
            for scope, label in target:
                add("reply_length_scoped", label, scope)
        elif action == "length_multi":
            for scope, label in target:
                add("reply_length_scoped", label, scope)
        elif action.startswith("length:"):
            add("reply_length_scoped", target, action.split(":", 1)[1])
        return items
    edits = SERVICE.interpret_memory_edits(text, "eval")
    mapping = {
        "nickname": "nickname", "exam": "exam", "pet_name": "pet_name",
        "work_topic_boundary": "topic_boundary_work",
    }
    for slot, value in edits.facts.items():
        if not value:
            continue
        add(mapping[slot], "work" if slot == "work_topic_boundary" else value)
    if edits.strategy in ("listen", "reflect", "next_step"):
        add("preferred_strategy", edits.strategy)
    if edits.length in ("brief", "detailed"):
        add("reply_length_global", edits.length)
    return items


def norm(text: str) -> str:
    text = normalize("NFKC", str(text)).casefold()
    return "".join(ch for ch in text if ch.isalnum() or ch == "·")


def item_matches(expected, predicted):
    if expected["type"] != predicted.get("type"):
        return False
    if expected["type"] in CLOSED:
        if expected.get("scope") != predicted.get("scope"):
            return False
        return norm(expected["value"]) == norm(predicted.get("value", ""))
    gold, got = norm(expected["value"]), norm(predicted.get("value", ""))
    return bool(gold and got and gold in got)


def dedupe(items):
    seen, result = set(), []
    for row in items:
        key = (row.get("type"), row.get("value"), row.get("scope"))
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def score_case(case, predicted):
    predicted = dedupe([row for row in predicted if row.get("type") and row.get("value")])
    remaining = list(predicted)
    tp = fn = 0
    for expected in case["expected"]:
        index = next((i for i, row in enumerate(remaining) if item_matches(expected, row)), None)
        if index is None:
            fn += 1
        else:
            tp += 1
            remaining.pop(index)
    fp = len(remaining)
    return tp, fp, fn


def evaluate(cases, predictions):
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "pos": 0, "neg": 0, "neg_fp": 0,
                                  "case_ok": 0, "case_total": 0})
    for case in cases:
        predicted = predictions[case["id"]]
        tp, fp, fn = score_case(case, predicted)
        for case_type in {case["type"]}:
            row = stats[case_type]
            row["tp"] += tp
            row["fp"] += fp
            row["fn"] += fn
            row["case_total"] += 1
            row["case_ok"] += int(tp == len(case["expected"]) and fp == 0)
            if case["kind"] == "negative":
                row["neg"] += 1
                row["neg_fp"] += int(fp > 0)
            else:
                row["pos"] += 1
    return stats


def metrics(row):
    tp, fp, fn = row["tp"], row["fp"], row["fn"]
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def merge_agree(left, right):
    agreed = []
    for item in left:
        for other in right:
            if item_matches(item, other) and item_matches(other, item):
                agreed.append(item)
                break
    return dedupe(agreed)


def hybrid(primary, fallback):
    return {key: (value if value else fallback.get(key, [])) for key, value in primary.items()}


def rule_union(first, second):
    return {key: dedupe(first[key] + second.get(key, [])) for key in first}


def vote_2of3(first, second, third):
    result = {}
    for key in first:
        left, mid, right = first[key], second.get(key, []), third.get(key, [])
        kept = []
        for source, others in ((left, (*mid, *right)), (mid, (*left, *right)), (right, (*left, *mid))):
            for item in source:
                if any(item_matches(item, other) for other in others):
                    kept.append(item)
        result[key] = dedupe(kept)
    return result


def load_llm(path):
    if not path.exists():
        return None
    rows = {row["id"]: row["items"] for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--llm-cache", type=Path, default=LLM_CACHE)
    args = parser.parse_args()
    dataset = args.dataset
    cases = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    predictions = {
        "current_app_rules": {c["id"]: current_app_rules(c["current"]) for c in cases},
        "enhanced_regex": {c["id"]: enhanced_regex(c["current"]) for c in cases},
        "trigger_slot_lexicon": {c["id"]: trigger_slot_lexicon(c["current"]) for c in cases},
    }
    predictions["rule_union"] = rule_union(predictions["enhanced_regex"], predictions["trigger_slot_lexicon"])
    llm = load_llm(args.llm_cache)
    if llm and all(c["id"] in llm for c in cases):
        predictions["llm_exp029"] = {c["id"]: llm.get(c["id"], []) for c in cases}
        predictions["hybrid_regex_llm"] = hybrid(predictions["enhanced_regex"], predictions["llm_exp029"])
        predictions["hybrid_trigger_llm"] = hybrid(predictions["trigger_slot_lexicon"], predictions["llm_exp029"])
        predictions["vote_2of3"] = vote_2of3(
            predictions["enhanced_regex"], predictions["trigger_slot_lexicon"], predictions["llm_exp029"])

    types = []
    for case in cases:
        if case["type"] not in types:
            types.append(case["type"])
    summary = {"dataset": str(dataset), "cases": len(cases), "methods": {}}
    for method, preds in predictions.items():
        stats = evaluate(cases, preds)
        total_tp = sum(row["tp"] for row in stats.values())
        total_fp = sum(row["fp"] for row in stats.values())
        total_fn = sum(row["fn"] for row in stats.values())
        overall_p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 1.0
        overall_r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 1.0
        overall_f1 = 2 * overall_p * overall_r / (overall_p + overall_r) if overall_p + overall_r else 0.0
        exact = sum(row["case_ok"] for row in stats.values()) / len(cases)
        summary["methods"][method] = {
            "overall": {"precision": round(overall_p, 3), "recall": round(overall_r, 3),
                        "f1": round(overall_f1, 3), "exact_case_accuracy": round(exact, 3),
                        "tp": total_tp, "fp": total_fp, "fn": total_fn},
            "types": {t: {**metrics(stats[t]), "neg_fp": stats[t]["neg_fp"], "neg": stats[t]["neg"],
                          "case_ok": stats[t]["case_ok"], "case_total": stats[t]["case_total"]}
                      for t in types},
        }
    out_dir = ROOT / "结果" / "规则提取边界"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output or (out_dir / "compare_summary.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    header = f"{'method':22s} {'P':>6s} {'R':>6s} {'F1':>6s} {'exact':>6s} {'FP':>4s}"
    print(header)
    for method, data in summary["methods"].items():
        overall = data["overall"]
        print(f"{method:22s} {overall['precision']:6.3f} {overall['recall']:6.3f} "
              f"{overall['f1']:6.3f} {overall['exact_case_accuracy']:6.3f} {overall['fp']:4d}")
    print("\nper-type F1 (method columns: " + ", ".join(summary["methods"]) + ")")
    for t in types:
        cells = []
        for method in summary["methods"]:
            metric = summary["methods"][method]["types"][t]
            p, r, f1 = metric["precision"], metric["recall"], metric["f1"]
            cells.append(f"{f1:.2f}/{p:.2f}/{r:.2f}")
        print(f"{t:24s} " + " | ".join(f"{cell:14s}" for cell in cells))
    print("\nlow-score types per method (P/R/F1 + negative FP):")
    for method, data in summary["methods"].items():
        bad = [t for t in types if data["types"][t]["f1"] < 0.8]
        print(method, "->", ", ".join(bad) if bad else "none")
    print("saved:", out_path)


if __name__ == "__main__":
    main()
