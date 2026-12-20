"""跨轮关系提取输入消融：对比历史轮次、assistant 上下文与已有记忆数量/上限的影响。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))
sys.path.insert(0, str(ROOT))

import run_multiturn_relation_eval as base  # noqa: E402

from app import memory_repository as memories  # noqa: E402
from app.memory_extraction import (  # noqa: E402
    EXTRACTION_MEMORIES, EXTRACTION_MEMORY_LIMIT, RETRY_SUFFIX,
    _raw_has_candidates, is_explicit_extraction, parse_candidates,
    triggered_extraction_types, type_instruction,
)
from app.memory_types import get_type  # noqa: E402
from app.storage import Storage, timestamp  # noqa: E402

GOLD = base.GOLD
OUT = ROOT / "结果" / "记忆重构验收" / "跨轮关系-输入消融.json"
ENDPOINT = base.ENDPOINT

VARIANTS = {
    "full": {},
    "no_assistant": {"drop_assistant": True},
    "user0": {"drop_users": True, "drop_assistant": True},
    "no_existing": {"no_existing": True},
    "distractors_limit12": {"distractors": 12, "existing_limit": 12},
    "distractors_limit24": {"distractors": 12, "existing_limit": 24},
}


def distractor_payload(kind, index):
    if kind == "personal_fact":
        return {"subtype": "general", "fact_value": f"无关干扰事实{index}"}
    if kind == "user_profile":
        return {"dimension": "interests", "value": "reading_writing"}
    if kind == "strategy_preference":
        return {"preference_value": "reflect"}
    if kind == "communication_style":
        return {"preference_value": "brief"}
    if kind == "advice_style":
        return {"preference_value": f"给建议时先列无关干扰例子{index}"}
    if kind == "emotional_support":
        return {"preference_value": f"情绪场景下先讲无关干扰道理{index}"}
    if kind == "interaction_boundary":
        return {"boundary_type": "topic_restriction", "boundary_value": f"不要提无关干扰话题{index}",
                "topic_key": f"干扰{index}"}
    raise ValueError(kind)


def seed_distractors(storage, kind, count, base_time):
    from datetime import datetime, timedelta, timezone
    start = datetime.fromisoformat(base_time)
    with storage.connect(write=True) as db:
        for index in range(1, count + 1):
            payload = get_type(kind).validate_payload(distractor_payload(kind, index))
            later = (start + timedelta(minutes=index)).isoformat()
            item_id = memories._record(
                db, kind, payload, later, identity_key=f"ablation-{kind}-{index}",
            )
            db.execute(
                """INSERT OR REPLACE INTO memory_confidence(memory_id, score, updated_at)
                   VALUES (?, ?, ?)""",
                (item_id, base.SEED_SCORE, later),
            )


def call_model(client, instruction, turn_id, text, context, existing):
    users = [item for item in context if item.get("role") != "assistant"]
    assistant = [item for item in context if item.get("role") == "assistant"]
    body = {"current": {"turn_id": turn_id, "text": text}, "previous_user_turns": users}
    if assistant:
        body["previous_assistant_turns"] = assistant
    if existing:
        body["existing_memories"] = [
            {key: item[key] for key in ("ref", "kind", "value", "subtype", "scope_key")
             if item.get(key) is not None}
            for item in existing
        ]
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))},
    ]
    started = perf_counter()
    response = client.post(ENDPOINT, json={
        "model": "exp029",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    latency = (perf_counter() - started) * 1000
    response.raise_for_status()
    choice = response.json()["choices"][0]
    raw = choice["message"].get("content") or ""
    chars = sum(len(message["content"]) for message in messages)
    return raw, choice.get("finish_reason"), round(latency, 1), chars


def parse_once(raw, finish, turn_id, current, context, existing, type_id):
    if finish != "stop":
        return None
    token = EXTRACTION_MEMORIES.set(tuple(existing))
    try:
        return parse_candidates(raw, turn_id, current, context, existing, kind=type_id)
    finally:
        EXTRACTION_MEMORIES.reset(token)


def run_case_variant(client, case, settings):
    expect = case["expect"]
    type_id = expect["type"]
    current = case["current"]
    explicit = is_explicit_extraction(current)
    triggered = triggered_extraction_types(
        current, explicit=explicit, has_history=bool(case.get("history")),
    )
    trigger_ok = type_id in triggered
    result = {
        "id": case["id"], "type": type_id, "trigger_ok": trigger_ok,
    }
    with TemporaryDirectory() as directory:
        storage = Storage(Path(directory) / "ablation.sqlite3")
        storage.initialize()
        session_id = storage.create_session()["id"]
        base.seed_existing(storage, case)
        if settings.get("distractors"):
            seed_distractors(storage, type_id, settings["distractors"], timestamp())
        turn_id, context, history_map = base.prepare_turns(storage, session_id, case)
        limit = settings.get("existing_limit", EXTRACTION_MEMORY_LIMIT)
        query = " ".join(
            [current] + [item.get("text", "") for item in context if item.get("role") == "user"]
        )
        existing = storage.extraction_memory_context(
            limit=limit, type_id=type_id, query=query,
        )
        if settings.get("no_existing"):
            existing = []
        target_id = expect.get("target")
        target_in_context = (
            any(item["memory_id"] == target_id for item in existing) if target_id else None
        )
        if settings.get("drop_users"):
            context = [item for item in context if item.get("role") == "assistant"]
        if settings.get("drop_assistant"):
            context = [item for item in context if item.get("role") != "assistant"]
        check_expect = dict(expect)
        if check_expect.get("evidence_history") in history_map:
            check_expect["evidence_history"] = history_map[check_expect["evidence_history"]]
        instruction = type_instruction(type_id, has_existing=bool(existing))
        raw, finish, latency, chars = call_model(
            client, instruction, turn_id, current, context, existing,
        )
        attempts = 1
        parsed = parse_once(raw, finish, turn_id, current, context, existing, type_id)
        if (parsed is None or (not parsed and _raw_has_candidates(raw))) and attempts < 2:
            attempts += 1
            raw, finish, extra, extra_chars = call_model(
                client, instruction + RETRY_SUFFIX, turn_id, current, context, existing,
            )
            latency = round(latency + extra, 1)
            chars += extra_chars
            parsed = parse_once(raw, finish, turn_id, current, context, existing, type_id)
        candidates = [base.candidate_view(item) for item in (parsed or [])]
        semantic_pass = parsed is not None and any(
            base.evaluate_candidate(item, check_expect) for item in candidates
        )
        storage.finish_turn(
            turn_id, reply_text="收到。", reply_kind="normal",
            extraction_types=(type_id,), extraction_mode="explicit" if explicit else "ordinary",
        )
        storage.complete_memory_extraction(turn_id, type_id, parsed)
        e2e = base.check_end_state(storage, check_expect, target_id, parsed)
        result.update({
            "semantic_pass": semantic_pass,
            "case_pass": bool(trigger_ok and semantic_pass),
            "e2e_ok": e2e.get("ok", False),
            "attempts": attempts,
            "parse_ok": parsed is not None,
            "latency_ms": latency,
            "input_chars": chars,
            "existing_count": len(existing),
            "target_in_context": target_in_context,
            "candidates": [
                {
                    "relation": item["relation"], "target": item["target_id"],
                    "strength": item["strength"], "payload": item["payload"],
                }
                for item in candidates
            ],
        })
    return result


def summarize(rows):
    summary = {
        "cases": len(rows),
        "semantic_pass": sum(int(row["semantic_pass"]) for row in rows),
        "case_pass": sum(int(row["case_pass"]) for row in rows),
        "e2e_pass": sum(int(row["e2e_ok"]) for row in rows),
        "parse_fail": sum(int(not row["parse_ok"]) for row in rows),
        "target_missing": sum(int(row["target_in_context"] is False) for row in rows),
        "avg_attempts": round(sum(row["attempts"] for row in rows) / len(rows), 2),
        "avg_latency_ms": round(sum(row["latency_ms"] for row in rows) / len(rows), 1),
        "avg_input_chars": round(sum(row["input_chars"] for row in rows) / len(rows), 1),
    }
    summary["failures"] = [
        {
            "id": row["id"],
            "target_in_context": row["target_in_context"],
            "candidates": row["candidates"],
        }
        for row in rows if not row["semantic_pass"]
    ]
    return summary


def main():
    dataset = json.loads(GOLD.read_text(encoding="utf-8"))
    cases = [case for case in dataset["cases"] if case["group"] != "gate"]
    results = {}
    selected = sys.argv[1:] or list(VARIANTS)
    with httpx.Client(timeout=30, trust_env=False) as client:
        for name in selected:
            settings = VARIANTS[name]
            rows = []
            for case in cases:
                row = run_case_variant(client, case, settings)
                rows.append(row)
                print(name, case["id"], "PASS" if row["semantic_pass"] else "FAIL",
                      "e2e", row["e2e_ok"], "tgt", row["target_in_context"], flush=True)
            results[name] = rows
            summary = summarize(rows)
            print("==", name, json.dumps(
                {key: value for key, value in summary.items() if key != "failures"},
                ensure_ascii=False), flush=True)
    output = {
        "dataset": str(GOLD.name),
        "model": "exp029",
        "variants": {
            name: {"settings": VARIANTS[name], "summary": summarize(rows),
                   "cases": rows}
            for name, rows in results.items()
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, rows in results.items():
        summary = summarize(rows)
        print(name, json.dumps(summary, ensure_ascii=False))
    print("OUT", OUT)


if __name__ == "__main__":
    main()
