"""画像后台模型提取独立金标：触发 + 真实模型候选对照。"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx

from app.memory_extraction import parse_candidates, triggered_extraction_types, type_instruction

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "新数据集/画像模型提取-独立金标-2026-12-20.json"
OUTPUT = ROOT / "结果/记忆重构验收/画像模型提取-对照.json"
ENDPOINT = "http://127.0.0.1:18791/v1/chat/completions"
MODEL = "exp029"


def call_model(text):
    body = {
        "current": {"turn_id": "t1", "text": text},
        "previous_user_turns": [],
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": type_instruction("user_profile")},
            {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = perf_counter()
    with httpx.Client(timeout=60, trust_env=False) as client:
        response = client.post(ENDPOINT, json=payload)
    latency = round((perf_counter() - started) * 1000, 1)
    raw = (
        response.json()["choices"][0]["message"].get("content") or ""
        if response.status_code == 200 else ""
    )
    candidates = parse_candidates(raw, "t1", text, [], [], kind="user_profile") if raw else None
    return response.status_code, latency, candidates, raw[:240]


def evaluate(case):
    text = case["text"]
    triggered = list(triggered_extraction_types(text))
    profile_triggered = "user_profile" in triggered
    status, latency, candidates, raw = call_model(text)
    got = [
        {"dimension": cand.payload.get("dimension"), "value": cand.payload.get("value")}
        for cand in (candidates or [])
    ]
    if case["polarity"] == "positive":
        required = set(case["required"])
        allowed = required | set(case.get("also_ok", []))
        values = {item["value"] for item in got}
        dimensions_ok = bool(got) and all(item["dimension"] == case["dimension"] for item in got)
        extraction_ok = (
            candidates is not None and required <= values and values <= allowed
            and dimensions_ok
        )
        trigger_ok = profile_triggered
    else:
        extraction_ok = candidates == [] if profile_triggered else True
        trigger_ok = not profile_triggered
    return {
        **case,
        "triggered": triggered,
        "trigger_ok": trigger_ok,
        "status": status,
        "latency_ms": latency,
        "candidates": got,
        "extraction_ok": extraction_ok,
        "raw_head": raw,
    }


def main():
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate, cases))
    positives = [row for row in rows if row["polarity"] == "positive"]
    negatives = [row for row in rows if row["polarity"] == "negative"]
    summary = {
        "model": MODEL,
        "dataset": str(DATASET),
        "cases": len(rows),
        "http_errors": sum(row["status"] != 200 for row in rows),
        "avg_latency_ms": round(sum(row["latency_ms"] for row in rows) / len(rows), 1),
        "positive": {
            "total": len(positives),
            "trigger_ok": sum(row["trigger_ok"] for row in positives),
            "extraction_ok": sum(row["extraction_ok"] for row in positives),
            "end_to_end_ok": sum(row["trigger_ok"] and row["extraction_ok"] for row in positives),
        },
        "negative": {
            "total": len(negatives),
            "false_trigger": sum(not row["trigger_ok"] for row in negatives),
            "false_extraction": sum(
                row["trigger_ok"] and not row["extraction_ok"] for row in negatives
            ),
        },
        "failed": [
            {"id": row["id"], "text": row["text"], "trigger_ok": row["trigger_ok"],
             "candidates": row["candidates"]}
            for row in rows if not row["trigger_ok"] or not row["extraction_ok"]
        ],
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "cases", "http_errors", "avg_latency_ms", "positive", "negative", "failed",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
