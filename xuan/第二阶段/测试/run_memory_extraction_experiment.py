"""后台五类提取：门控对照、扩样真实质量、输入消融与输出格式对照。"""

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
    EXTRACTION_TYPES,
    load_extraction_json,
    parse_candidates,
    should_extract_type,
    triggered_extraction_types,
    type_instruction,
)
from app.memory_types import get_type
from app.profile import PROFILE_LABELS

ENDPOINT = "http://127.0.0.1:18791/v1/chat/completions"
DATASET = ROOT / "新数据集" / "后台提取-五类合成金标-2026-12-19.jsonl"
OUT = ROOT / "结果" / "记忆重构验收" / "后台提取-扩样与消融.json"
ABLATION_IDS = [
    "EX001", "EX010", "EX011", "EX019", "EX020",
    "EX029", "EX037", "EX056", "EX057", "EX058",
]
FORMAT_IDS = [
    "EX001", "EX005", "EX010", "EX011", "EX012", "EX019",
    "EX020", "EX022", "EX029", "EX030", "EX037", "EX038",
]


def load_cases():
    cases = []
    with DATASET.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def triggered(case, method):
    text = case["text"]
    has_history = bool(case.get("history"))
    if method == "without_shared_guard":
        return tuple(
            type_id for type_id in EXTRACTION_TYPES
            if should_extract_type(type_id, text, explicit=False, has_history=has_history)
        )
    if method == "final":
        return triggered_extraction_types(text, has_history=has_history)
    raise ValueError(method)


def gate_summary(cases):
    methods = ["without_shared_guard", "final"]
    result = {}
    for method in methods:
        calls = tp = fp = fn = cases_exact = 0
        missed = []
        false = []
        per_type = {type_id: {"calls": 0, "tp": 0, "fp": 0, "fn": 0} for type_id in EXTRACTION_TYPES}
        for case in cases:
            gold = [case["expect"]["type"]] if case.get("expect") else []
            called = triggered(case, method)
            calls += len(called)
            gold_hit = 0
            for type_id in called:
                per_type[type_id]["calls"] += 1
                if type_id in gold:
                    tp += 1
                    per_type[type_id]["tp"] += 1
                    gold_hit += 1
                else:
                    fp += 1
                    per_type[type_id]["fp"] += 1
                    false.append({"id": case["id"], "type": type_id})
            for type_id in gold:
                if type_id not in called:
                    fn += 1
                    per_type[type_id]["fn"] += 1
                    missed.append({"id": case["id"], "type": type_id})
            if set(called) == set(gold):
                cases_exact += 1
        precision = round(tp / (tp + fp), 3) if tp + fp else 1.0
        recall = round(tp / (tp + fn), 3) if tp + fn else 1.0
        result[method] = {
            "total_calls": calls,
            "true_positive_types": tp,
            "false_triggered_types": fp,
            "missed_gold_types": fn,
            "type_precision": precision,
            "type_recall": recall,
            "case_exact_rate": round(cases_exact / len(cases), 3),
            "per_type": per_type,
            "missed": missed,
            "false_triggers": false[:20],
        }
    return result


def build_body(case, type_id, *, text=None, context=None, existing=None, turn_id="t1"):
    context = list(case.get("history", [])) if context is None else context
    existing = (
        [item for item in case.get("existing", []) if item.get("kind") == type_id]
        if existing is None else existing
    )
    memories = [
        {key: item[key] for key in ("ref", "kind", "value", "subtype", "scope_key")
         if item.get(key) is not None}
        for item in existing
        if isinstance(item, dict) and item.get("ref") and item.get("kind") and item.get("value")
    ]
    users = [item for item in context if item.get("role") != "assistant"]
    assistant = [item for item in context if item.get("role") == "assistant"]
    body = {"current": {"turn_id": turn_id, "text": case["text"] if text is None else text},
            "previous_user_turns": users}
    if assistant:
        body["previous_assistant_turns"] = assistant
    if memories:
        body["existing_memories"] = memories
    return body, context, existing


def call_model(case, type_id, *, context=None, existing=None, text=None,
               response_format=None, turn_id="t1"):
    body, context, existing = build_body(
        case, type_id, text=text, context=context, existing=existing, turn_id=turn_id)
    instruction = type_instruction(type_id)
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
    ]
    payload = {
        "model": "exp029",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if response_format is not None:
        payload["response_format"] = response_format
    started = time.perf_counter()
    status = 0
    error = None
    raw = ""
    finish = None
    try:
        with httpx.Client(timeout=30, trust_env=False) as client:
            response = client.post(ENDPOINT, json=payload)
        latency = (time.perf_counter() - started) * 1000
        status = response.status_code
        if status == 200:
            choice = response.json()["choices"][0]
            raw = choice["message"].get("content") or ""
            finish = choice.get("finish_reason")
        else:
            error = response.text[:200]
    except Exception as exc:
        latency = (time.perf_counter() - started) * 1000
        error = f"{type(exc).__name__}: {exc}"
    data = load_extraction_json(raw) if raw else None
    candidates = None
    if raw and finish == "stop":
        candidates = parse_candidates(
            raw, turn_id, case["text"] if text is None else text,
            context, existing, kind=type_id)
    return {
        "type": type_id,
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
        "latency_ms": round(latency, 1),
        "input_chars": len(messages[1]["content"]),
        "raw_head": raw[:200],
        "error": error,
    }


def field_match(candidate, expect):
    payload = candidate.get("payload") if isinstance(candidate, dict) else candidate.payload
    if not isinstance(payload, dict):
        return False
    for key, value in expect.get("exact", {}).items():
        if payload.get(key) != value:
            return False
    if "contains_any" in expect:
        text = " ".join(str(value) for value in payload.values() if isinstance(value, str))
        if not any(keyword in text for keyword in expect["contains_any"]):
            return False
    if "scope_key" in expect:
        scope = candidate.get("scope_key") if isinstance(candidate, dict) else candidate.scope_key
        if scope != expect["scope_key"]:
            return False
    return True


def relation_match(candidate, expect):
    if "relation" not in expect and "target" not in expect:
        return True
    relation = candidate.get("relation") if isinstance(candidate, dict) else candidate.relation
    target = candidate.get("target_id") if isinstance(candidate, dict) else candidate.target_id
    if "relation" in expect and relation not in expect["relation"]:
        return False
    if "target" in expect and target != expect["target"]:
        return False
    return True


def matches(candidate, expect):
    return field_match(candidate, expect) and relation_match(candidate, expect)


def summarize_calls(calls):
    n = len(calls)
    latencies = sorted(call["latency_ms"] for call in calls)
    return {
        "calls": n,
        "http_error_count": sum(call["status"] != 200 for call in calls),
        "raw_json_valid_rate": round(sum(call["raw_json_valid"] for call in calls) / n, 3) if n else 0,
        "parse_ok_rate": round(sum(call["parse_ok"] for call in calls) / n, 3) if n else 0,
        "finish_stop_rate": round(sum(call["finish_reason"] == "stop" for call in calls) / n, 3) if n else 0,
        "avg_latency_ms": round(mean(latencies), 1) if n else 0,
        "p95_latency_ms": latencies[min(n - 1, int(n * 0.95))] if n else 0,
    }


def quality_run(cases):
    jobs = []
    for case in cases:
        for type_id in triggered(case, "final"):
            jobs.append((case, type_id))

    def work(job):
        case, type_id = job
        return case["id"], type_id, call_model(case, type_id)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(work, jobs))
    calls_by_case = {}
    all_calls = []
    for case_id, type_id, call in results:
        calls_by_case.setdefault(case_id, {})[type_id] = call
        all_calls.append(call)

    rows = []
    type_stats = {type_id: {"gold": 0, "triggered": 0, "semantic_pass": 0,
                            "field_pass": 0, "relation_pass": 0, "calls": 0}
                  for type_id in EXTRACTION_TYPES}
    false_accepted = 0
    false_triggered_calls = 0
    missed = []
    failed = []
    for case in cases:
        expect = case.get("expect")
        calls = calls_by_case.get(case["id"], {})
        if expect is None:
            accepted_any = any(call["candidates"] for call in calls.values())
            if accepted_any:
                false_accepted += 1
            for call in calls.values():
                false_triggered_calls += 1
            rows.append({
                "id": case["id"], "gold": None, "triggered": sorted(calls),
                "nonempty_candidates": accepted_any,
                "candidate_counts": {key: len(val["candidates"]) for key, val in calls.items()},
            })
            continue
        gold = expect["type"]
        stats = type_stats[gold]
        stats["gold"] += 1
        call = calls.get(gold)
        if call is None:
            missed.append({"id": case["id"], "type": gold, "reason": "not_triggered"})
            rows.append({"id": case["id"], "gold": gold, "triggered": sorted(calls),
                         "semantic_pass": False, "reason": "not_triggered"})
            continue
        stats["triggered"] += 1
        stats["calls"] += 1
        field_pass = any(field_match(item, expect) for item in call["candidates"])
        relation_pass = any(relation_match(item, expect) for item in call["candidates"])
        semantic_pass = any(matches(item, expect) for item in call["candidates"])
        stats["field_pass"] += int(field_pass)
        stats["relation_pass"] += int(relation_pass)
        stats["semantic_pass"] += int(semantic_pass)
        for type_id, other in calls.items():
            if type_id != gold and other["candidates"]:
                false_triggered_calls += 1
                false_accepted += len(other["candidates"])
        if not semantic_pass:
            failed.append({
                "id": case["id"], "type": gold, "expect": expect,
                "raw_json_valid": call["raw_json_valid"],
                "candidates": call["candidates"],
                "raw_head": call["raw_head"],
            })
        rows.append({
            "id": case["id"], "gold": gold, "triggered": sorted(calls),
            "semantic_pass": semantic_pass, "field_pass": field_pass,
            "relation_pass": relation_pass,
            "candidates": call["candidates"],
        })

    summary = {
        "calls": summarize_calls(all_calls),
        "positive_cases": sum(1 for case in cases if case.get("expect")),
        "negative_cases": sum(1 for case in cases if not case.get("expect")),
        "positive_semantic_pass": sum(row.get("semantic_pass", False) for row in rows if row["gold"]),
        "negative_false_accept_cases": false_accepted,
        "false_triggered_calls_with_candidates": false_triggered_calls,
        "missed": missed,
        "failed_positive": failed,
        "per_type": type_stats,
    }
    return summary, rows


def ablation_run(cases):
    by_id = {case["id"]: case for case in cases}
    configs = {
        "full": lambda case: {"context": list(case.get("history", [])),
                              "existing": list(case.get("existing", []))},
        "no_history": lambda case: {"context": [],
                                    "existing": list(case.get("existing", []))},
        "no_existing": lambda case: {"context": list(case.get("history", [])),
                                     "existing": []},
        "turn_only": lambda case: {"context": [], "existing": []},
    }
    selected = [by_id[case_id] for case_id in ABLATION_IDS]
    jobs = []
    for case in selected:
        type_id = case["expect"]["type"]
        for name, factory in configs.items():
            jobs.append((case, type_id, name, factory(case)))

    def work(job):
        case, type_id, name, kwargs = job
        call = call_model(case, type_id, context=kwargs["context"],
                          existing=kwargs["existing"], turn_id="t1")
        expect = case["expect"]
        field_pass = any(field_match(item, expect) for item in call["candidates"])
        relation_pass = any(relation_match(item, expect) for item in call["candidates"])
        semantic_pass = any(matches(item, expect) for item in call["candidates"])
        return {
            "id": case["id"], "type": type_id, "config": name,
            "semantic_pass": semantic_pass, "field_pass": field_pass,
            "relation_pass": relation_pass,
            "candidate_count": len(call["candidates"]),
            "raw_json_valid": call["raw_json_valid"],
            "input_chars": call["input_chars"],
            "latency_ms": call["latency_ms"],
            "candidates": call["candidates"],
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, jobs))
    summary = {}
    for name in configs:
        subset = [row for row in rows if row["config"] == name]
        summary[name] = {
            "cases": len(subset),
            "semantic_pass": sum(row["semantic_pass"] for row in subset),
            "field_pass": sum(row["field_pass"] for row in subset),
            "relation_pass": sum(row["relation_pass"] for row in subset),
            "raw_json_valid": sum(row["raw_json_valid"] for row in subset),
            "avg_input_chars": round(mean(row["input_chars"] for row in subset), 1),
            "avg_latency_ms": round(mean(row["latency_ms"] for row in subset), 1),
        }
    return summary, rows


def schema_for(type_id):
    if type_id == "personal_fact":
        payload = {
            "type": "object",
            "properties": {"subtype": {"type": "string", "enum": ["nickname", "general"]},
                           "fact_value": {"type": "string"}},
            "required": ["subtype", "fact_value"], "additionalProperties": False,
        }
    elif type_id == "user_profile":
        labels = sorted({label for values in PROFILE_LABELS.values() for label in values})
        payload = {
            "type": "object",
            "properties": {"dimension": {"type": "string", "enum": sorted(PROFILE_LABELS)},
                           "value": {"type": "string", "enum": labels}},
            "required": ["dimension", "value"], "additionalProperties": False,
        }
    elif type_id == "companionship_preference":
        payload = {
            "type": "object",
            "properties": {"preference_type": {
                "type": "string",
                "enum": ["strategy_preference", "communication_style", "advice_style", "emotional_support"],
            }, "preference_value": {"type": "string"}},
            "required": ["preference_type", "preference_value"], "additionalProperties": False,
        }
    elif type_id == "interaction_boundary":
        payload = {
            "type": "object",
            "properties": {"boundary_type": {"type": "string", "enum": ["topic_restriction", "behavior_restriction"]},
                           "boundary_value": {"type": "string"}, "topic_key": {"type": "string"}},
            "required": ["boundary_type", "boundary_value"], "additionalProperties": False,
        }
    else:
        payload = {
            "type": "object",
            "properties": {"operation": {"type": "string", "enum": ["avoid_recording", "allow_recording"]},
                           "target": {"type": "string"}},
            "required": ["operation", "target"], "additionalProperties": False,
        }
    candidate = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "const": type_id},
            "payload": payload,
            "evidence": {
                "type": "array",
                "items": {"type": "object",
                          "properties": {"turn_id": {"type": "string"}, "text": {"type": "string"}},
                          "required": ["turn_id", "text"], "additionalProperties": False},
            },
            "retrieval_terms": {"type": "array", "items": {"type": "string"}},
            "relation": {"type": "string", "enum": ["new", "support", "contradict", "replace"]},
            "strength": {"type": "string", "enum": ["implicit", "explicit"]},
            "target": {"type": "string"},
        },
        "required": ["kind", "payload", "evidence", "relation", "strength"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"candidates": {
            "type": "array", "maxItems": get_type(type_id).extraction_max_candidates,
            "items": candidate,
        }},
        "required": ["candidates"], "additionalProperties": False,
    }


def format_run(cases):
    by_id = {case["id"]: case for case in cases}
    selected = [by_id[case_id] for case_id in FORMAT_IDS]
    formats = ["native_json", "json_object", "json_schema"]
    jobs = []
    for case in selected:
        type_id = case["expect"]["type"]
        for name in formats:
            if name == "native_json":
                response_format = None
            elif name == "json_object":
                response_format = {"type": "json_object"}
            else:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": "memory_extraction",
                                    "schema": schema_for(type_id)},
                }
            jobs.append((case, type_id, name, response_format))

    def work(job):
        case, type_id, name, response_format = job
        call = call_model(case, type_id, response_format=response_format, turn_id="t1")
        expect = case["expect"]
        semantic_pass = any(matches(item, expect) for item in call["candidates"])
        return {
            "id": case["id"], "type": type_id, "format": name,
            "status": call["status"], "finish_reason": call["finish_reason"],
            "raw_json_valid": call["raw_json_valid"], "parse_ok": call["parse_ok"],
            "semantic_pass": semantic_pass, "candidate_count": len(call["candidates"]),
            "latency_ms": call["latency_ms"], "error": call["error"],
            "raw_head": call["raw_head"],
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, jobs))
    summary = {}
    for name in formats:
        subset = [row for row in rows if row["format"] == name]
        summary[name] = {
            "calls": len(subset),
            "http_error_count": sum(row["status"] != 200 for row in subset),
            "raw_json_valid": sum(row["raw_json_valid"] for row in subset),
            "parse_ok": sum(row["parse_ok"] for row in subset),
            "semantic_pass": sum(row["semantic_pass"] for row in subset),
            "avg_latency_ms": round(mean(row["latency_ms"] for row in subset), 1),
        }
    probe = {
        "tool_call": _probe_tool_call(selected[0]),
        "json_object": _probe_json_object(selected[0]),
    }
    return summary, rows, probe


def _probe_tool_call(case):
    type_id = case["expect"]["type"]
    body, _, _ = build_body(case, type_id)
    schema = schema_for(type_id)
    payload = {
        "model": "exp029",
        "messages": [
            {"role": "system", "content": type_instruction(type_id)},
            {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
        ],
        "temperature": 0, "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": {
            "name": "emit_candidates", "parameters": schema}}],
        "tool_choice": {"type": "function", "function": {"name": "emit_candidates"}},
    }
    with httpx.Client(timeout=20, trust_env=False) as client:
        response = client.post(ENDPOINT, json=payload)
    return {"status": response.status_code, "error": response.text[:180]}


def _probe_json_object(case):
    type_id = case["expect"]["type"]
    call = call_model(case, type_id, response_format={"type": "json_object"})
    return {"status": call["status"], "raw_json_valid": call["raw_json_valid"]}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    gates = gate_summary(cases)
    quality, quality_rows = quality_run(cases)
    ablation, ablation_rows = ablation_run(cases)
    formats, format_rows, probe = format_run(cases)
    result = {
        "dataset": str(DATASET),
        "dataset_size": len(cases),
        "settings": {"endpoint": ENDPOINT, "max_tokens": 512, "temperature": 0,
                     "workers": 3},
        "gate_comparison": gates,
        "combined_quality": quality,
        "input_ablation": {"selected_ids": ABLATION_IDS, "summary": ablation},
        "output_format": {"selected_ids": FORMAT_IDS, "summary": formats, "probe": probe},
        "details": {
            "quality": quality_rows,
            "ablation": ablation_rows,
            "format": format_rows,
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {
        "gate_comparison": {key: {k: v for k, v in value.items()
                                  if k not in ("per_type", "missed", "false_triggers")}
                            for key, value in gates.items()},
        "combined_quality": {key: quality[key] for key in
                             ("calls", "positive_semantic_pass", "positive_cases",
                              "negative_false_accept_cases", "false_triggered_calls_with_candidates",
                              "per_type", "missed", "failed_positive")},
        "input_ablation": ablation,
        "output_format": formats,
        "probe": probe,
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
