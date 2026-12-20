"""Evaluate real-model extraction for advice_style / emotional_support."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean
import sys
import time

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.memory_extraction import (
    load_extraction_json,
    parse_candidates,
    triggered_extraction_types,
    type_instruction,
)

ENDPOINT = "http://127.0.0.1:18791/v1/chat/completions"
VALUE_GOLD = ROOT / "新数据集" / "偏好子类价值-独立金标-2026-12-20.json"
RULE_GOLD = ROOT / "新数据集" / "偏好子类规则提取-独立金标-2026-12-20.json"
OPEN_GOLD = ROOT / "新数据集" / "偏好子类模型提取-独立金标-2026-12-20.json"
OUT = ROOT / "结果" / "记忆重构验收" / "偏好子类模型提取-对照.json"
TARGET_TYPES = ("advice_style", "emotional_support")
PREFERENCE_TYPES = ("strategy_preference", "communication_style", "advice_style", "emotional_support")


def load_case_sets():
    value = json.loads(VALUE_GOLD.read_text(encoding="utf-8"))
    rule = json.loads(RULE_GOLD.read_text(encoding="utf-8"))
    cases = []
    for case in value["positives"]:
        cases.append({
            "set": "value", "id": case["id"], "kind": "positive",
            "text": case["utterance"], "expected_type": case["type"], "expected_value": case["value"],
        })
    for case in value["negatives"]:
        cases.append({
            "set": "value", "id": case["id"], "kind": "negative",
            "text": case["utterance"], "expected_type": None, "expected_value": None,
            "note": case.get("note", ""),
        })
    for case in rule["positives"]:
        cases.append({
            "set": "rule", "id": case["id"], "kind": "positive",
            "text": case["utterance"], "expected_type": case["type"], "expected_value": case["value"],
        })
    for case in rule["negatives"]:
        cases.append({
            "set": "rule", "id": case["id"], "kind": "negative",
            "text": case["utterance"], "expected_type": case.get("expected_type"),
            "expected_subtype": case.get("expected_subtype"),
            "expected_value": None, "note": case.get("note", ""),
        })
    if OPEN_GOLD.exists():
        opened = json.loads(OPEN_GOLD.read_text(encoding="utf-8"))
        for case in opened["positives"]:
            cases.append({
                "set": "open", "id": case["id"], "kind": "positive",
                "text": case["utterance"], "expected_type": case["type"], "expected_value": case["value"],
            })
        for case in opened["negatives"]:
            cases.append({
                "set": "open", "id": case["id"], "kind": "negative",
                "text": case["utterance"], "expected_type": case.get("expected_type"),
                "expected_value": None, "note": case.get("note", ""),
            })
    return cases


def candidate_payload(candidate):
    payload = candidate.get("payload") if isinstance(candidate, dict) else getattr(candidate, "payload", None)
    return payload if isinstance(payload, dict) else {}


def _call_type(text, type_id):
    body = {
        "current": {"turn_id": "t1", "text": text},
        "previous_user_turns": [],
    }
    messages = [
        {"role": "system", "content": type_instruction(type_id)},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
    ]
    payload = {
        "model": "exp029",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    status = 0
    error = None
    raw = ""
    finish = None
    try:
        with httpx.Client(timeout=60, trust_env=False) as request_client:
            response = request_client.post(ENDPOINT, json=payload)
        latency = (time.perf_counter() - started) * 1000
        status = response.status_code
        if status == 200:
            choice = response.json()["choices"][0]
            raw = choice["message"].get("content") or ""
            finish = choice.get("finish_reason")
        else:
            error = response.text[:300]
    except Exception as exc:
        latency = (time.perf_counter() - started) * 1000
        error = f"{type(exc).__name__}: {exc}"
    data = load_extraction_json(raw) if raw else None
    candidates = None
    if raw and finish == "stop":
        candidates = parse_candidates(raw, "t1", text, [], [], kind=type_id)
    return {
        "type_id": type_id,
        "status": status,
        "finish_reason": finish,
        "raw_json_valid": data is not None,
        "parse_ok": candidates is not None,
        "candidates": [
            {
                "kind": item.kind, "payload": item.payload, "relation": item.relation,
                "strength": item.strength, "target_id": item.target_id,
                "scope_key": item.scope_key,
            }
            for item in (candidates or [])
        ],
        "raw_head": raw[:300],
        "error": error,
        "latency_ms": round(latency, 1),
    }


def predict(case):
    text = case["text"]
    triggered = triggered_extraction_types(text, has_history=False)
    runs = [_call_type(text, type_id) for type_id in PREFERENCE_TYPES if type_id in triggered]
    status = 200 if all(run["status"] == 200 for run in runs) else next(
        run["status"] for run in runs if run["status"] != 200
    )
    return {
        **case,
        "triggered": bool(runs),
        "triggered_types": [run["type_id"] for run in runs],
        "status": status,
        "http_error": any(run["status"] != 200 for run in runs),
        "finish_reason": runs[-1]["finish_reason"] if runs else None,
        "raw_json_valid": all(run["raw_json_valid"] for run in runs),
        "parse_ok": all(run["parse_ok"] for run in runs),
        "candidates": [item for run in runs for item in run["candidates"]],
        "raw_head": " | ".join(run["raw_head"] for run in runs)[:600],
        "error": next((run["error"] for run in runs if run["error"]), None),
        "latency_ms": round(sum(run["latency_ms"] for run in runs), 1),
    }


def summarize(rows):
    summary = {}
    for split in ("value", "rule", "open"):
        subset = [row for row in rows if row["set"] == split]
        positives = [row for row in subset if row["kind"] == "positive"]
        negatives = [row for row in subset if row["kind"] == "negative"]

        def target_candidates(row):
            return [
                item for item in row["candidates"]
                if item.get("kind") in TARGET_TYPES
            ]

        subtype_correct = value_exact = candidates_any = parse_ok = 0
        failed = []
        for row in positives:
            target = target_candidates(row)
            candidates_any += bool(row["candidates"])
            parse_ok += row["parse_ok"]
            subtype_ok = any(
                item.get("kind") == row["expected_type"]
                for item in target
            )
            value_ok = any(
                item.get("kind") == row["expected_type"]
                and candidate_payload(item).get("preference_value") == row["expected_value"]
                for item in target
            )
            subtype_correct += subtype_ok
            value_exact += value_ok
            if not subtype_ok or not value_ok:
                failed.append({
                    "id": row["id"], "text": row["text"],
                    "expected_type": row["expected_type"],
                    "expected_value": row["expected_value"],
                    "triggered_types": row["triggered_types"],
                    "candidates": row["candidates"],
                    "raw_head": row["raw_head"],
                })
        def expected_kind(row):
            if row["expected_type"] == "companionship_preference":
                return row.get("expected_subtype")
            return row["expected_type"]

        false_accept = [
            row for row in negatives
            if any(
                item.get("kind") in TARGET_TYPES
                for item in row["candidates"]
            )
        ]
        wrong_other_type = [
            row for row in negatives
            if expected_kind(row) in TARGET_TYPES
            and not any(
                item.get("kind") == expected_kind(row)
                for item in row["candidates"]
            )
        ]
        expected_route = [
            row for row in negatives
            if expected_kind(row) in PREFERENCE_TYPES
        ]
        route_correct = [
            row for row in expected_route
            if any(
                item.get("kind") == expected_kind(row)
                for item in row["candidates"]
            )
        ]
        summary[split] = {
            "positives": len(positives),
            "negative_cases": len(negatives),
            "raw_json_valid": sum(row["raw_json_valid"] for row in subset),
            "parse_ok": sum(row["parse_ok"] for row in subset),
            "http_error_count": sum(row.get("http_error", row["status"] != 200) for row in subset),
            "candidate_any_positives": candidates_any,
            "subtype_correct": subtype_correct,
            "value_exact": value_exact,
            "negative_target_false_accept": len(false_accept),
            "negative_target_false_accept_ids": [row["id"] for row in false_accept],
            "negative_expected_target_missed": len(wrong_other_type),
            "negative_expected_route_total": len(expected_route),
            "negative_expected_route_correct": len(route_correct),
            "negative_triggered": sum(row["triggered"] for row in negatives),
            "latency_ms_avg": round(mean(row["latency_ms"] for row in subset), 1),
            "positive_mismatches": failed,
            "negative_false_accepts": [
                {
                    "id": row["id"], "text": row["text"], "note": row["note"],
                    "candidates": row["candidates"], "raw_head": row["raw_head"],
                }
                for row in false_accept
            ],
        }
    return summary


def main():
    cases = load_case_sets()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(predict, cases))
    summary = summarize(rows)
    OUT.write_text(json.dumps(
        {"endpoint": ENDPOINT, "model": "exp029", "summary": summary, "rows": rows},
        ensure_ascii=False, indent=2,
    ), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
