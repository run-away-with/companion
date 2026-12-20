"""Evaluate Rule A (direct-write rules) per (memory type x operation) cell.

Usage:
  python3 run_rule_a_optimization_eval.py [--dataset PATH] [--write-report PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.memory_rules import parse_memory_rules  # noqa: E402

DATASET = ROOT / "新数据集" / "规则直写-自然表达金标-2026-12-20.jsonl"
RESULT = ROOT / "结果" / "记忆重构验收" / "规则直写-逐类型算法对照.json"


def execute(text):
    """Simulate the orchestrator's rule path (pure command or guarded mixed turn)."""
    parsed = parse_memory_rules(text)
    if parsed.remaining is None and (parsed.operations or parsed.withdrawn):
        return parsed
    if parsed.operations:
        guarded = parse_memory_rules(text, mixed=True)
        if guarded.operations:
            return guarded
        parsed.operations = ()
    return parsed


def op_dict(op):
    return {
        "type_id": op.type_id, "operation": op.operation, "subtype": op.subtype,
        "scope_key": op.scope_key, "payload": op.payload, "target": op.target,
        "all_values": op.all_values, "replace_current": op.replace_current,
    }


LEGACY_CELLS = {
    "companionship_preference.set.strategy": "strategy_preference.set.strategy",
    "companionship_preference.delete.strategy": "strategy_preference.delete.strategy",
    "companionship_preference.set.length.global": "communication_style.set.length.global",
    "companionship_preference.set.length.scoped": "communication_style.set.length.scoped",
    "companionship_preference.delete.length": "communication_style.delete.length",
}


def normalize_case(case):
    ops = []
    for op in case["expected_ops"]:
        if op.get("type_id") == "companionship_preference":
            payload = dict(op.get("payload") or {})
            payload.pop("preference_type", None)
            op = {**op, "type_id": op["subtype"], "subtype": None, "payload": payload}
        ops.append(op)
    return {**case, "cell": LEGACY_CELLS.get(case["cell"], case["cell"]), "expected_ops": ops}


def cell_of(op):
    if not isinstance(op, dict):
        op = op_dict(op)
    type_id, operation, subtype = op["type_id"], op["operation"], op["subtype"]
    payload = op.get("payload") or {}
    if operation == "clarify":
        return "clarify"
    if type_id == "personal_fact":
        return f"personal_fact.{operation}.{subtype or 'general'}"
    if type_id == "strategy_preference":
        return f"strategy_preference.{operation}.strategy"
    if type_id == "communication_style":
        if operation == "set":
            scope = op.get("scope_key") or "global"
            return "communication_style.set.length.global" if scope == "global" else "communication_style.set.length.scoped"
        return "communication_style.delete.length"
    if type_id == "interaction_boundary":
        if operation == "set":
            return f"interaction_boundary.set.{'topic' if payload.get('boundary_type') == 'topic_restriction' else 'behavior'}"
        return "interaction_boundary.delete"
    if type_id == "memory_operation_preference":
        if operation == "set":
            return f"memory_operation_preference.set.{'avoid' if payload.get('operation') == 'avoid_recording' else 'allow'}"
        return "memory_operation_preference.delete"
    return f"unknown:{type_id}.{operation}"


def payload_matches(expected, actual):
    if expected is None:
        return actual is None
    actual = actual or {}
    for key, value in expected.items():
        if key == "action_cue":
            if value not in str(actual.get("boundary_value", "")):
                return False
            continue
        if key.endswith("_contains"):
            base = key[:-len("_contains")]
            if value not in str(actual.get(base, "")):
                return False
            continue
        if actual.get(key) != value:
            return False
    return True


def op_matches(expected, actual):
    if cell_of(expected) != cell_of(actual):
        return False
    if expected["operation"] != actual["operation"]:
        return False
    for field in ("type_id", "subtype", "scope_key", "target"):
        if expected.get(field) != actual.get(field):
            return False
    if bool(expected.get("all_values", False)) != bool(actual.get("all_values", False)):
        return False
    return payload_matches(expected.get("payload"), actual.get("payload"))


def normalize_text(text):
    return "".join(ch for ch in str(text or "") if ch.isalnum())


def evaluate(cases, runner=execute, drop_cells=()):
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "pos": 0, "neg": 0, "neg_fp": 0})
    total = {"tp": 0, "fp": 0, "fn": 0, "cases": len(cases), "exact": 0,
             "neg_cases": 0, "neg_fp_cases": 0, "withdraw_ok": 0, "withdraw_total": 0,
             "mixed_ok": 0, "mixed_total": 0, "errors": []}
    for raw_case in cases:
        case = normalize_case(raw_case)
        parsed = runner(case["text"])
        actual_ops = [op_dict(op) for op in parsed.operations if cell_of(op) not in drop_cells]
        expected = [{k: v for k, v in op.items()} for op in case["expected_ops"]
                    if cell_of(op) not in drop_cells]
        used = [False] * len(actual_ops)
        matched_expected = 0
        for exp in expected:
            match_idx = next((i for i, act in enumerate(actual_ops)
                              if not used[i] and op_matches(exp, act)), None)
            if match_idx is not None:
                used[match_idx] = True
                matched_expected += 1
                stats[cell_of(exp)]["tp"] += 1
                total["tp"] += 1
            else:
                stats[cell_of(exp)]["fn"] += 1
                total["fn"] += 1
        for idx, act in enumerate(actual_ops):
            if not used[idx]:
                stats[cell_of(act)]["fp"] += 1
                total["fp"] += 1
        actual_cells = {cell_of(op) for op in actual_ops}
        expected_cells = {cell_of(op) for op in case["expected_ops"]}
        if case["expected_ops"]:
            for cell in expected_cells:
                if cell != "mixed":
                    stats[cell]["pos"] += 1
        tested_cell = case["cell"]
        if tested_cell not in ("mixed", "withdrawal") and tested_cell not in expected_cells:
            stats[tested_cell]["neg"] += 1
            if tested_cell in actual_cells:
                stats[tested_cell]["neg_fp"] += 1
        withdrawn_ok = bool(parsed.withdrawn) == bool(case.get("expected_withdrawn"))
        remaining_needle = case.get("expected_remaining_contains")
        remaining_ok = (remaining_needle is None
                        or normalize_text(remaining_needle) in normalize_text(parsed.remaining))
        if case.get("expected_withdrawn"):
            total["withdraw_total"] += 1
            total["withdraw_ok"] += int(withdrawn_ok)
        if case["cell"] == "mixed":
            total["mixed_total"] += 1
            total["mixed_ok"] += int(remaining_ok and matched_expected == len(expected)
                                      and all(used))
        negative = not case["expected_ops"] and not case.get("expected_withdrawn")
        if negative:
            total["neg_cases"] += 1
            if actual_ops:
                total["neg_fp_cases"] += 1
        exact = (matched_expected == len(expected) and not any(not flag for flag in used)
                 and withdrawn_ok and remaining_ok)
        if exact:
            total["exact"] += 1
        else:
            total["errors"].append({
                "id": case["id"], "cell": case["cell"], "text": case["text"],
                "expected": case["expected_ops"], "actual": actual_ops,
                "withdrawn": parsed.withdrawn, "remaining": parsed.remaining,
                "expected_withdrawn": case.get("expected_withdrawn"),
                "expected_remaining_contains": remaining_needle,
            })
    rows = []
    for cell, row in sorted(stats.items()):
        precision = row["tp"] / (row["tp"] + row["fp"]) if row["tp"] + row["fp"] else None
        recall = row["tp"] / (row["tp"] + row["fn"]) if row["tp"] + row["fn"] else None
        rows.append({**row, "cell": cell, "precision": precision, "recall": recall})
    precision = total["tp"] / (total["tp"] + total["fp"]) if total["tp"] + total["fp"] else None
    recall = total["tp"] / (total["tp"] + total["fn"]) if total["tp"] + total["fn"] else None
    total["precision"] = precision
    total["recall"] = recall
    total["exact_rate"] = total["exact"] / total["cases"] if total["cases"] else 0
    total["negative_false_write_cases"] = total["neg_fp_cases"]
    return {"total": total, "cells": rows}


def pct(value):
    return "-" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--write-report", type=Path, default=None)
    parser.add_argument("--dump-errors", action="store_true")
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = evaluate(cases)
    total = result["total"]
    print(f"cases={total['cases']} precision={pct(total['precision'])} recall={pct(total['recall'])} "
          f"exact={pct(total['exact_rate'])} negative_false_write_cases={total['negative_false_write_cases']}")
    print(f"withdraw={total['withdraw_ok']}/{total['withdraw_total']} mixed={total['mixed_ok']}/{total['mixed_total']}")
    print("\n| cell | pos | neg | TP | FP | FN | precision | recall | neg_fp |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in result["cells"]:
        print(f"| {row['cell']} | {row['pos']} | {row['neg']} | {row['tp']} | {row['fp']} | "
              f"{row['fn']} | {pct(row['precision'])} | {pct(row['recall'])} | {row['neg_fp']} |")
    if args.dump_errors:
        print("\nErrors:")
        for error in total["errors"]:
            print(json.dumps(error, ensure_ascii=False))
    out = args.write_report or RESULT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
