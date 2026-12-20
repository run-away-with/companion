"""跨轮记忆关系独立多轮金标：真实模型关系抽检 + 端到端旧值清理验证。"""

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

from app import memory_repository as memories  # noqa: E402
from app.memory_extraction import (  # noqa: E402
    EXTRACTION_MEMORIES,
    EXTRACTION_MEMORY_LIMIT,
    RETRY_SUFFIX,
    _raw_has_candidates,
    is_explicit_extraction,
    parse_candidates,
    triggered_extraction_types,
    type_instruction,
)
from app.memory_types import get_type  # noqa: E402
from app.storage import Storage, timestamp  # noqa: E402

GOLD = ROOT / "新数据集" / "跨轮记忆关系-独立多轮金标-2026-12-20.json"
OUT = ROOT / "结果" / "记忆重构验收" / "跨轮关系-真实模型抽检.json"
ENDPOINT = "http://127.0.0.1:18791/v1/chat/completions"
SEED_SCORE = 3.0


def existing_payload(item):
    kind = item["kind"]
    value = item["value"]
    if kind == "personal_fact":
        payload = {"subtype": item.get("subtype", "general"), "fact_value": value}
    elif kind == "user_profile":
        payload = {"dimension": item["dimension"], "value": value}
    elif kind == "interaction_boundary":
        payload = {
            "boundary_type": item.get("boundary_type", "topic_restriction"),
            "boundary_value": value,
        }
    else:
        payload = {"preference_value": value}
    return get_type(kind).validate_payload(payload)


def seed_existing(storage, case):
    now = timestamp()
    with storage.connect(write=True) as db:
        for item in case.get("existing", []):
            payload = existing_payload(item)
            memories._record(
                db, item["kind"], payload, now,
                item_id=item["memory_id"], scope=item.get("scope_key", "global"),
            )
            db.execute(
                """INSERT OR REPLACE INTO memory_confidence(memory_id, score, updated_at)
                   VALUES (?, ?, ?)""",
                (item["memory_id"], SEED_SCORE, now),
            )


def prepare_turns(storage, session_id, case):
    context = []
    history_map = {}
    history = case.get("history", [])
    for index, item in enumerate(history):
        text = item["text"]
        if item.get("role") == "assistant":
            context.append({"role": "assistant", "text": text})
            continue
        turn, _ = storage.begin_turn(session_id, str(uuid4()), text, "listen")
        following = history[index + 1] if index + 1 < len(history) else None
        reply = (
            following["text"]
            if following and following.get("role") == "assistant"
            else "嗯，我记住了。"
        )
        storage.finish_turn(turn["id"], reply_text=reply, reply_kind="normal")
        context.append({"turn_id": turn["id"], "role": "user", "text": text})
        if item.get("turn_id"):
            history_map[item["turn_id"]] = turn["id"]
    current_turn, _ = storage.begin_turn(session_id, str(uuid4()), case["current"], "listen")
    return current_turn["id"], context, history_map


def call_model(client, instruction, turn_id, text, context, existing):
    users = [item for item in context if item.get("role") != "assistant"]
    assistant = [item for item in context if item.get("role") == "assistant"]
    body = {
        "current": {"turn_id": turn_id, "text": text},
        "previous_user_turns": users,
    }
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
    return raw, choice.get("finish_reason"), round(latency, 1)


def parse_once(raw, finish, turn_id, current, context, existing, type_id):
    if finish != "stop":
        return None
    token = EXTRACTION_MEMORIES.set(tuple(existing))
    try:
        return parse_candidates(raw, turn_id, current, context, existing, kind=type_id)
    finally:
        EXTRACTION_MEMORIES.reset(token)


def candidate_view(item):
    return {
        "kind": item.kind,
        "payload": item.payload,
        "relation": item.relation,
        "strength": item.strength,
        "target_id": item.target_id,
        "scope_key": item.scope_key,
        "citations": [list(pair) for pair in item.citations],
    }


def payload_values(candidate):
    payload = candidate.get("payload") or {}
    return " ".join(str(value) for value in payload.values() if isinstance(value, str))


def relation_match(candidate, expect):
    relations = expect.get("relation")
    if isinstance(relations, str):
        relations = [relations]
    if relations and candidate.get("relation") not in relations:
        return False
    if "target" in expect and candidate.get("target_id") != expect["target"]:
        return False
    if "strength" in expect and candidate.get("strength") != expect["strength"]:
        return False
    if "scope_key" in expect and candidate.get("scope_key") != expect["scope_key"]:
        return False
    return True


def field_match(candidate, expect):
    text = payload_values(candidate)
    if "contains_any" in expect and not any(word in text for word in expect["contains_any"]):
        return False
    if "must_not_contain" in expect and any(word in text for word in expect["must_not_contain"]):
        return False
    return True


def evidence_match(candidate, expect):
    turn_id = expect.get("evidence_history")
    if not turn_id:
        return True
    return any(reference == turn_id for reference, _ in candidate.get("citations", ()))


def evaluate_candidate(candidate, expect):
    return (
        relation_match(candidate, expect)
        and field_match(candidate, expect)
        and evidence_match(candidate, expect)
    )


def item_active_recall_ids(storage):
    return {row["id"] for row in storage.active_recall_snapshot()}


def fetch_status(storage, memory_id):
    with storage.connect() as db:
        row = db.execute(
            "SELECT status FROM memory_items WHERE memory_id=?", (memory_id,),
        ).fetchone()
        return row["status"] if row else None


def fetch_events(storage, memory_id):
    with storage.connect() as db:
        return memories.confidence_events(db, memory_id)


def check_end_state(storage, expect, target_id, parsed):
    relations = expect.get("relation")
    relations = [relations] if isinstance(relations, str) else (relations or [])
    rows = storage.list_memory_items()
    active_ids = item_active_recall_ids(storage)
    target_status = fetch_status(storage, target_id) if target_id else None
    events = fetch_events(storage, target_id) if target_id else []
    event_relations = [event["relation"] for event in events]
    matched = [item for item in (parsed or []) if relation_match(candidate_view(item), expect)]
    actual = matched[0] if matched else (parsed[0] if parsed else None)
    relation = actual.relation if actual is not None else (relations[0] if relations else None)
    checks = {
        "actual_relation": relation,
        "target_status": target_status,
        "target_in_active_recall": target_id in active_ids if target_id else None,
        "event_relations": event_relations,
    }
    expected_words = expect.get("contains_any", [])
    if relation == "support":
        target = next((row for row in rows if row["id"] == target_id), None)
        checks["target_active"] = target is not None and target["status"] == "active"
        checks["support_event"] = "support" in event_relations
        checks["score_increased"] = bool(target and target["confidence"] > SEED_SCORE)
        ok = checks["target_active"] and checks["support_event"] and checks["score_increased"]
        return {"ok": ok, "checks": checks}
    if relation == "contradict":
        checks["contradict_event"] = "contradict" in event_relations
        checks["target_inactive"] = target_status not in (None, "active")
        checks["old_not_recalled"] = target_id not in active_ids
        ok = checks["contradict_event"] and checks["target_inactive"] and checks["old_not_recalled"]
        return {"ok": ok, "checks": checks}
    if relation == "replace":
        checks["replace_event"] = "replace" in event_relations
        checks["target_inactive"] = target_status not in (None, "active")
        checks["old_not_recalled"] = target_id not in active_ids
        new_rows = [row for row in rows if row["id"] != target_id and row["kind"] == expect["type"]]
        checks["new_pending"] = any(
            row["status"] == "pending"
            and (not expected_words or any(word in " ".join(
                str(value) for value in row["payload"].values() if isinstance(value, str)
            ) for word in expected_words))
            for row in new_rows
        )
        ok = (
            checks["replace_event"] and checks["target_inactive"]
            and checks["old_not_recalled"] and checks["new_pending"]
        )
        return {"ok": ok, "checks": checks}
    if relation == "new":
        unchanged = True
        if target_id:
            checks["existing_untouched"] = "support" not in event_relations and target_status == "active"
            unchanged = checks["existing_untouched"]
        checks["new_pending"] = any(
            row["status"] == "pending"
            and any(word in " ".join(
                str(value) for value in row["payload"].values() if isinstance(value, str)
            ) for word in expected_words)
            for row in rows
        )
        ok = unchanged and checks["new_pending"]
        return {"ok": ok, "checks": checks}
    return {"ok": False, "checks": checks}


def run_case(client, case):
    expect = case["expect"]
    type_id = expect["type"]
    current = case["current"]
    explicit = is_explicit_extraction(current)
    triggered = triggered_extraction_types(
        current, explicit=explicit, has_history=bool(case.get("history")),
    )
    trigger_ok = type_id in triggered
    result = {
        "id": case["id"],
        "group": case["group"],
        "type": type_id,
        "current": current,
        "explicit": explicit,
        "triggered_types": list(triggered),
        "trigger_ok": trigger_ok,
        "expected": expect,
    }
    if case["group"] == "gate" and not triggered:
        result.update({
            "gate_rejected": True, "candidates": [], "model_called": False,
            "case_pass": True, "e2e": {"ok": True, "skipped": "gate_rejected"},
        })
        return result
    with TemporaryDirectory() as directory:
        storage = Storage(Path(directory) / "relation.sqlite3")
        storage.initialize()
        session_id = storage.create_session()["id"]
        seed_existing(storage, case)
        turn_id, context, history_map = prepare_turns(storage, session_id, case)
        check_expect = dict(expect)
        if check_expect.get("evidence_history") in history_map:
            check_expect["evidence_history"] = history_map[check_expect["evidence_history"]]
        query = " ".join(
            [current] + [item.get("text", "") for item in context if item.get("role") == "user"]
        )
        existing = storage.extraction_memory_context(
            limit=EXTRACTION_MEMORY_LIMIT, type_id=type_id, query=query,
        )
        instruction = type_instruction(type_id, has_existing=bool(existing))
        raw, finish, latency = call_model(
            client, instruction, turn_id, current, context, existing,
        )
        attempts = 1
        parsed = parse_once(raw, finish, turn_id, current, context, existing, type_id)
        if (parsed is None or (not parsed and _raw_has_candidates(raw))) and attempts < 2:
            attempts += 1
            retry_instruction = instruction + RETRY_SUFFIX
            raw, finish, extra_latency = call_model(
                client, retry_instruction, turn_id, current, context, existing,
            )
            latency = round(latency + extra_latency, 1)
            parsed = parse_once(raw, finish, turn_id, current, context, existing, type_id)
        candidates = [candidate_view(item) for item in (parsed or [])]
        result.update({
            "gate_rejected": False, "model_called": True,
            "finish_reason": finish, "latency_ms": latency, "attempts": attempts,
            "parse_ok": parsed is not None, "raw_head": raw[:500],
            "candidates": candidates,
        })
        if case["group"] == "gate":
            result["case_pass"] = parsed is not None and not candidates
            result["e2e"] = {"ok": result["case_pass"], "skipped": "gate_model"}
            return result
        semantic_pass = parsed is not None and any(
            evaluate_candidate(item, check_expect) for item in candidates
        )
        result["semantic_pass"] = semantic_pass
        result["case_pass"] = bool(trigger_ok and semantic_pass)
        result["evidence_has_history"] = any(
            "evidence_history" not in check_expect or evidence_match(item, check_expect)
            for item in candidates
        )
        storage.finish_turn(
            turn_id, reply_text="收到。", reply_kind="normal",
            extraction_types=(type_id,), extraction_mode="explicit" if explicit else "ordinary",
        )
        storage.complete_memory_extraction(turn_id, type_id, parsed)
        result["e2e"] = check_end_state(
            storage, check_expect, expect.get("target"), parsed,
        )
        return result


def summarize(rows):
    relations = [row for row in rows if row["group"] != "gate"]
    gates = [row for row in rows if row["group"] == "gate"]
    summary = {
        "total": len(rows),
        "relation_cases": len(relations),
        "trigger_ok": sum(int(row.get("trigger_ok", False)) for row in relations),
        "semantic_pass": sum(int(row.get("semantic_pass", False)) for row in relations),
        "case_pass": sum(int(row.get("case_pass", False)) for row in relations),
        "e2e_pass": sum(int(row.get("e2e", {}).get("ok", False)) for row in relations),
        "gate_cases": len(gates),
        "gate_pass": sum(int(row.get("case_pass", False)) for row in gates),
    }
    failures = []
    for row in rows:
        if row.get("case_pass"):
            continue
        failures.append({
            "id": row["id"],
            "trigger_ok": row.get("trigger_ok"),
            "semantic_pass": row.get("semantic_pass"),
            "e2e_ok": row.get("e2e", {}).get("ok"),
            "candidates": [
                {
                    "relation": item["relation"], "target": item["target_id"],
                    "strength": item["strength"], "scope": item["scope_key"],
                    "payload": item["payload"],
                }
                for item in row.get("candidates", [])
            ],
            "expected": row["expected"],
        })
    summary["failures"] = failures
    return summary


def main():
    dataset = json.loads(GOLD.read_text(encoding="utf-8"))
    rows = []
    with httpx.Client(timeout=30, trust_env=False) as client:
        for case in dataset["cases"]:
            row = run_case(client, case)
            rows.append(row)
            print(
                case["id"], "PASS" if row.get("case_pass") else "FAIL",
                "trigger", row.get("trigger_ok"), "e2e", row.get("e2e", {}).get("ok"),
                flush=True,
            )
    summary = summarize(rows)
    output = {
        "dataset": str(GOLD.name),
        "settings": {
            "endpoint": ENDPOINT, "model": "exp029", "temperature": 0,
            "max_tokens": 512, "seed_score": SEED_SCORE,
        },
        "summary": summary,
        "cases": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("OUT", OUT)


if __name__ == "__main__":
    main()
