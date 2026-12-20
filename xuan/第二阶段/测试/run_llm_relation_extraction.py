"""真实模型关系字段提取实验（new/support/contradict/replace + target）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic

import httpx

ROOT = Path(__file__).resolve().parent
APP = ROOT.parent / "companion_web"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from app.memory_extraction import (  # noqa: E402
    EXTRACTION_MEMORIES, SYSTEM, extraction_mode, parse_candidates,
)

DATASET = ROOT / "新数据集" / "动态置信记忆-真实模型关系案例-2026-12-17.jsonl"
OUT_DIR = ROOT / "结果" / "动态置信记忆"
PREDICTIONS = OUT_DIR / "llm_relation_predictions.jsonl"
SUMMARY = OUT_DIR / "llm_relation_summary.json"
URL = "http://127.0.0.1:18791/v1/chat/completions"


def call(client, case):
    history = case.get("history", [])
    existing = case.get("existing", [])
    explicit = extraction_mode(case["current"], explicit=True, has_history=bool(history))
    mode = explicit or extraction_mode(case["current"], explicit=False, has_history=bool(history))
    if mode is None:
        return {
            "id": case["id"], "mode": None, "candidates": [], "raw": "", "gate_rejected": True,
        }
    previous_users = [
        item for item in history if item.get("role") != "assistant"
    ]
    previous_users = [
        {"turn_id": f"h{index + 1}", "text": item["text"]}
        for index, item in enumerate(previous_users)
    ]
    assistant = [
        {"role": "assistant", "text": item["text"]}
        for item in history if item.get("role") == "assistant"
    ]
    body = {"current": {"turn_id": "cur", "text": case["current"]}, "previous_user_turns": previous_users}
    if assistant:
        body["previous_assistant_turns"] = assistant
    if existing:
        body["existing_memories"] = [
            {"ref": item["ref"], "kind": item["kind"], "value": item["value"]} for item in existing
        ]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))},
    ]
    response = client.post(URL, json={
        "model": "exp029",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    response.raise_for_status()
    raw = response.json()["choices"][0]["message"]["content"]
    token = EXTRACTION_MEMORIES.set(tuple(existing))
    try:
        parsed = parse_candidates(raw, "cur", case["current"], previous_users, existing)
    finally:
        EXTRACTION_MEMORIES.reset(token)
    candidates = [] if parsed is None else [
        {
            "kind": item.kind,
            "payload": item.payload,
            "relation": item.relation,
            "strength": item.strength,
            "target": item.target_id,
        }
        for item in parsed
    ]
    return {
        "id": case["id"], "mode": mode, "gate_rejected": False, "raw": raw,
        "candidates": candidates, "parse_failed": parsed is None,
    }


def evaluate(case, prediction):
    expected = case.get("expected")
    if expected is None:
        return {
            "kind": "gate", "pass": bool(prediction.get("gate_rejected")),
            "relation_ok": None, "target_ok": None,
        }
    if prediction.get("parse_failed"):
        return {
            "kind": "relation", "pass": False, "relation_ok": False, "target_ok": False,
            "note": "parse_failed",
        }
    candidates = prediction.get("candidates", [])
    if not candidates:
        return {"kind": "relation", "pass": False, "relation_ok": False, "target_ok": False,
                "note": "no_candidate"}
    target = expected.get("target")
    chosen = next((item for item in candidates if item.get("target") == target), candidates[0])
    relation_ok = chosen.get("relation") == expected["relation"]
    target_ok = chosen.get("target") == target
    return {
        "kind": "relation", "pass": bool(relation_ok and target_ok),
        "relation_ok": relation_ok, "target_ok": target_ok,
        "predicted_relation": chosen.get("relation"), "predicted_target": chosen.get("target"),
        "predicted_strength": chosen.get("strength"),
        "strength_ok": (
            None if "strength" not in expected
            else chosen.get("strength") == expected["strength"]
        ),
    }


def main():
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120, trust_env=False) as client, ThreadPoolExecutor(max_workers=4) as pool:
        predictions = list(pool.map(lambda case: call(client, case), cases))
    by_id = {item["id"]: item for item in predictions}
    rows = []
    for case in cases:
        prediction = by_id[case["id"]]
        metrics = evaluate(case, prediction)
        rows.append({
            "id": case["id"], "current": case["current"], "expected": case.get("expected"),
            "prediction": prediction, "metrics": metrics,
        })
    PREDICTIONS.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8",
    )
    relation_rows = [row for row in rows if row["metrics"]["kind"] == "relation"]
    gate_rows = [row for row in rows if row["metrics"]["kind"] == "gate"]
    with_target = [row for row in relation_rows if row["expected"].get("target")]
    strength_rows = [row for row in relation_rows if "strength" in row["expected"]]
    confusion = {}
    for row in relation_rows:
        key = f"{row['expected']['relation']}->{row['metrics'].get('predicted_relation')}"
        confusion[key] = confusion.get(key, 0) + 1
    summary = {
        "total": len(rows),
        "relation_cases": len(relation_rows),
        "gate_cases": len(gate_rows),
        "parse_failed": sum(1 for row in relation_rows if row["prediction"].get("parse_failed")),
        "no_candidate": sum(1 for row in relation_rows if not row["prediction"].get("candidates")),
        "relation_accuracy": round(
            sum(1 for row in relation_rows if row["metrics"]["relation_ok"]) / max(1, len(relation_rows)), 4
        ),
        "target_accuracy": round(
            sum(1 for row in with_target if row["metrics"]["target_ok"]) / max(1, len(with_target)), 4
        ),
        "joint_accuracy": round(
            sum(1 for row in relation_rows if row["metrics"]["pass"]) / max(1, len(relation_rows)), 4
        ),
        "strength_accuracy": round(
            sum(1 for row in strength_rows if row["metrics"].get("strength_ok")) / max(1, len(strength_rows)), 4
        ),
        "gate_accuracy": round(
            sum(1 for row in gate_rows if row["metrics"]["pass"]) / max(1, len(gate_rows)), 4
        ),
        "relation_confusion": confusion,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
