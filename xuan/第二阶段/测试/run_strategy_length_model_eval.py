"""Evaluate strategy/communication model extraction with independent triggers and prompts."""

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
GOLD = ROOT / "新数据集" / "策略与篇幅模型提取-独立金标-2026-12-20.json"
OUT = ROOT / "结果" / "记忆重构验收" / "策略与篇幅模型提取-对照.json"
PREFERENCE_TYPES = ("strategy_preference", "communication_style", "advice_style", "emotional_support")
TARGET_TYPES = ("strategy_preference", "communication_style")


def call_type(text, type_id):
    body = {"current": {"turn_id": "t1", "text": text}, "previous_user_turns": []}
    payload = {
        "model": "exp029",
        "messages": [
            {"role": "system", "content": type_instruction(type_id)},
            {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    status, error, raw, finish = 0, None, "", None
    try:
        with httpx.Client(timeout=60, trust_env=False) as client:
            response = client.post(ENDPOINT, json=payload)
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
        "raw_json_valid": data is not None,
        "parse_ok": candidates is not None,
        "candidates": [
            {
                "kind": item.kind,
                "payload": item.payload,
                "scope_key": item.scope_key,
                "relation": item.relation,
            }
            for item in (candidates or [])
        ],
        "raw_head": raw[:300],
        "error": error,
        "latency_ms": round(latency, 1),
    }


def predict(case):
    text = case["utterance"]
    triggered = tuple(t for t in triggered_extraction_types(text, has_history=False) if t in PREFERENCE_TYPES)
    runs = [call_type(text, type_id) for type_id in TARGET_TYPES if type_id in triggered]
    status = 200 if all(run["status"] == 200 for run in runs) else next(
        run["status"] for run in runs if run["status"] != 200
    )
    return {
        **case,
        "triggered_types": list(triggered),
        "runs": runs,
        "status": status,
        "candidates": [item for run in runs for item in run["candidates"]],
        "raw_head": " | ".join(run["raw_head"] for run in runs)[:600],
        "error": next((run["error"] for run in runs if run["error"]), None),
        "latency_ms": round(sum(run["latency_ms"] for run in runs), 1),
    }


def summarize(rows):
    positives = [row for row in rows if not row["id"].startswith(("sn", "cn", "xn"))]
    negatives = [row for row in rows if row["id"].startswith(("sn", "cn"))]
    route_negatives = [row for row in rows if row["id"].startswith("xn")]
    exact_candidates = []
    failed = []
    for row in positives:
        match = [
            item for item in row["candidates"]
            if item["kind"] == row["type"]
            and (item["payload"] or {}).get("preference_value") == row["value"]
            and (row["type"] != "communication_style" or item["scope_key"] == row["scope"])
        ]
        exact_candidates.append(bool(match))
        if not match or row["triggered_types"] != [row["type"]]:
            failed.append({
                "id": row["id"], "utterance": row["utterance"],
                "expected": [row["type"], row["value"], row["scope"]],
                "triggered_types": row["triggered_types"],
                "candidates": row["candidates"],
                "raw_head": row["raw_head"],
            })
    false_accepts = [
        row for row in negatives
        if row["triggered_types"] or any(item["kind"] in TARGET_TYPES for item in row["candidates"])
    ]
    route_ok = [
        row for row in route_negatives
        if row["triggered_types"] == [row["expected_type"]]
        and not any(item["kind"] in TARGET_TYPES for item in row["candidates"])
    ]
    return {
        "positives": len(positives),
        "trigger_exact": sum(row["triggered_types"] == [row["type"]] for row in positives),
        "subtype_value_scope_exact": sum(exact_candidates),
        "negative_cases": len(negatives),
        "negative_false_accept": len(false_accepts),
        "negative_false_accept_ids": [row["id"] for row in false_accepts],
        "route_negatives": len(route_negatives),
        "route_negatives_correct": len(route_ok),
        "http_error_count": sum(row["status"] != 200 for row in rows if row["runs"]),
        "parse_error_count": sum(not run["parse_ok"] for row in rows for run in row["runs"]),
        "positive_mismatches": failed,
        "negative_false_accepts": [
            {
                "id": row["id"], "utterance": row["utterance"],
                "triggered_types": row["triggered_types"], "candidates": row["candidates"],
            }
            for row in false_accepts
        ],
        "latency_ms_avg": round(mean([row["latency_ms"] for row in rows]), 1),
    }


def main():
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    cases = [
        {**case, "kind": "positive"} for case in gold["positives"]
    ] + [
        {**case, "kind": "negative"} for case in gold["negatives"]
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(predict, cases))
    summary = summarize(rows)
    payload = {"endpoint": ENDPOINT, "model": "exp029", "gold": str(GOLD), "summary": summary, "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("positive_mismatches", "negative_false_accepts")}, ensure_ascii=False, indent=2))
    for item in summary["positive_mismatches"]:
        print("MISMATCH", item["id"], item["utterance"], item["expected"], item["candidates"])
    for item in summary["negative_false_accepts"]:
        print("FALSE_ACCEPT", item)


if __name__ == "__main__":
    main()
