"""Evaluate lifecycle parsing candidates on the frozen lifecycle dataset."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from lifecycle_methods import current_rules_lifecycle, regex_lifecycle  # noqa: E402
from lifecycle_state_machine import parse_lifecycle  # noqa: E402

DATASET = ROOT / "新数据集" / "规则生命周期管理-2026-12-17.jsonl"
OUTPUT_DIR = ROOT / "结果" / "规则生命周期"


def norm(value):
    value = normalize("NFKC", str(value or "")).casefold()
    return "".join(ch for ch in value if ch.isalnum())


def op_matches(expected, predicted):
    if expected.get("op") != predicted.get("op"):
        return False
    if expected.get("op") == "clarify":
        return True
    if expected.get("type") != predicted.get("type"):
        return False
    expected_scope = expected.get("scope")
    if expected_scope and expected_scope != predicted.get("scope"):
        return False
    expected_value = expected.get("value")
    if expected_value is None:
        return True
    if expected.get("op") == "set" or expected.get("type") in ("nickname", "exam", "pet_name"):
        gold, got = norm(expected_value), norm(predicted.get("value"))
        return bool(gold and got and gold in got)
    return norm(expected_value) == norm(predicted.get("value"))


def score_case(case, predicted):
    remaining = list(predicted)
    tp = fn = 0
    for expected in case["expected"]:
        index = next((i for i, row in enumerate(remaining) if op_matches(expected, row)), None)
        if index is None:
            fn += 1
        else:
            tp += 1
            remaining.pop(index)
    return tp, len(remaining), fn


def evaluate(cases, predictions):
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "case_ok": 0, "case_total": 0})
    for case in cases:
        predicted = predictions[case["id"]]
        tp, fp, fn = score_case(case, predicted)
        row = stats[case["type"]]
        row["tp"] += tp
        row["fp"] += fp
        row["fn"] += fn
        row["case_total"] += 1
        row["case_ok"] += int(tp == len(case["expected"]) and fp == 0)
    return dict(stats)


def metrics(row):
    tp, fp, fn = row["tp"], row["fp"], row["fn"]
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def summarize(cases, predictions):
    stats = evaluate(cases, predictions)
    total = {"tp": 0, "fp": 0, "fn": 0, "case_ok": 0, "case_total": 0}
    for row in stats.values():
        for key in total:
            total[key] += row[key]
    result = {
        "overall": {
            **metrics(total),
            "exact": round(total["case_ok"] / total["case_total"], 3),
            "exact_cases": total["case_ok"],
            "total_cases": total["case_total"],
            "fp": total["fp"],
        },
        "by_type": {key: {**metrics(row), "exact": round(row["case_ok"] / row["case_total"], 3)}
                    for key, row in sorted(stats.items())},
    }
    mismatches = []
    for case in cases:
        predicted = predictions[case["id"]]
        tp, fp, fn = score_case(case, predicted)
        if fp or fn:
            mismatches.append({
                "id": case["id"], "type": case["type"], "current": case["current"],
                "expected": case["expected"], "predicted": predicted,
            })
    result["mismatches"] = mismatches
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    methods = {
        "current_rules": current_rules_lifecycle,
        "regex_patch": regex_lifecycle,
        "trigger_slot_state_machine": parse_lifecycle,
    }
    summary = {"dataset": str(args.dataset), "methods": {}}
    for name, method in methods.items():
        predictions = {case["id"]: method(case["current"]) for case in cases}
        summary["methods"][name] = summarize(cases, predictions)
        overall = summary["methods"][name]["overall"]
        print(f"{name:28} P={overall['precision']} R={overall['recall']} "
              f"F1={overall['f1']} exact={overall['exact']} ({overall['exact_cases']}/{overall['total_cases']}) "
              f"FP={overall['fp']}")

    output = args.output or (OUTPUT_DIR / "lifecycle_compare_summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", output)


if __name__ == "__main__":
    main()
