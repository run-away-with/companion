"""T7 EXP-029 real-model end-to-end memory regression.

Runs the web application against the local 4096-token EXP-029 service with a
temporary SQLite database, records per-turn model calls and injected memory
tokens, and checks recall, background extraction, degradation and fallbacks.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import threading
from time import monotonic, sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "companion_web"))

import httpx
import uvicorn

from app.config import Settings
from app.main import create_app
from app.memory_repository import _record
from app.providers.exp029 import MODEL_NAME, MODEL_PATH, Exp029Provider, load_memory_tokenizer
from app.providers.exp029_prompt import memory_lines
from app.storage import timestamp


def memory_summary(row):
    kind = row.get("kind")
    if kind == "personal_fact":
        return {"kind": kind, "semantic": row.get("semantic"), "value": row.get("fact_value"),
                "memory_id": row.get("memory_id")}
    if kind == "companionship_preference":
        return {"kind": kind, "preference_type": row.get("preference_type"),
                "value": row.get("preference_value"), "memory_id": row.get("memory_id")}
    if kind == "interaction_boundary":
        return {"kind": kind, "boundary_type": row.get("boundary_type"),
                "value": row.get("boundary_value"), "memory_id": row.get("memory_id")}
    if kind == "profile":
        return {"kind": kind, "dimension": row.get("dimension"), "value": row.get("value"),
                "memory_id": row.get("memory_id")}
    return {"kind": kind, "value": row.get("value"), "memory_id": row.get("memory_id")}


class ObservedProvider(Exp029Provider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()
        self.events = []
        self.generate_calls = 0
        self.extract_calls = 0
        self._fit = None
        self._selected = None

    def _select_memories(self, request):
        selected = super()._select_memories(request)
        self._selected = list(selected.memories)
        return selected

    def _fit_prompt(self, request):
        result = super()._fit_prompt(request)
        self._fit = result
        return result

    def mark(self):
        with self._lock:
            return len(self.events)

    def events_since(self, mark):
        with self._lock:
            return list(self.events[mark:])

    def counts(self):
        with self._lock:
            return self.generate_calls, self.extract_calls

    def generate(self, request):
        started = monotonic()
        with self._lock:
            self._fit = None
            self._selected = None
        result = super().generate(request)
        elapsed = (monotonic() - started) * 1000
        with self._lock:
            self.generate_calls += 1
            fit = self._fit
            selected = list(self._selected or [])
        messages = fit[0] if fit else []
        prompt = messages[0]["content"] if messages else ""
        memory_text = ""
        memory_tokens = None
        if selected:
            memory_text = "\n".join(memory_lines(replace(request, memories=selected)))
            if self.memory_token_count is not None:
                try:
                    memory_tokens = self.memory_token_count(memory_text)
                except Exception:
                    memory_tokens = None
        event = {
            "method": "generate", "elapsed_ms": round(elapsed, 1),
            "recalled_count": len(request.memories), "selected_count": len(selected),
            "selected_memories": [memory_summary(row) for row in selected],
            "injected_memory_tokens": memory_tokens,
            "memory_prompt_text": memory_text,
            "system_prompt_chars": len(prompt),
            "used_ids": list(result.accessed_memory_ids),
        }
        with self._lock:
            self.events.append(event)
        return result

    def extract_candidates(self, instruction, turn_id, text, context, *, deadline):
        started = monotonic()
        event = {"method": "extract_candidates", "turn_id": turn_id,
                 "context_items": len(list(context))}
        try:
            raw, used = super().extract_candidates(instruction, turn_id, text, context, deadline=deadline)
            event.update(status="ok", raw=raw, used_context=len(list(used)))
            return raw, used
        except Exception as error:
            event.update(status="error", error=type(error).__name__,
                         category=getattr(error, "category", None))
            raise
        finally:
            event["elapsed_ms"] = round((monotonic() - started) * 1000, 1)
            with self._lock:
                self.extract_calls += 1
                self.events.append(event)


class LiveApp:
    def __init__(self, db_path, extraction_enabled, provider):
        settings = Settings(db_path, model_provider="exp029", model_timeout_seconds=45,
                            memory_extraction_enabled=extraction_enabled)
        self.app = create_app(settings, provider)
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.http = None

    def __enter__(self):
        self.thread.start()
        deadline = monotonic() + 30
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError("Application exited before startup.")
            if monotonic() > deadline:
                raise RuntimeError("Application startup timed out.")
            sleep(0.025)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60, trust_env=False)
        self.http.get("/api/health").raise_for_status()
        return self

    def __exit__(self, *_):
        if self.http is not None:
            self.http.close()
        self.server.should_exit = True
        self.thread.join(timeout=20)


def new_session(http):
    response = http.post("/api/sessions", json={})
    response.raise_for_status()
    return response.json()["data"]["session"]["id"]


def send_turn(http, session, text):
    started = monotonic()
    response = http.post(f"/api/sessions/{session}/turns", json={
        "client_request_id": str(uuid4()), "user_text": text,
    })
    elapsed = round((monotonic() - started) * 1000, 1)
    body = response.json()
    turn = body.get("data", {}).get("turn", {})
    return response.status_code, turn, body, elapsed


def extraction_tasks(db_path):
    with sqlite3.connect(db_path, timeout=5) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT turn_id, mode, status, created_at FROM memory_extraction_tasks "
            "ORDER BY created_at, turn_id")]


def poll_extraction(db_path, turn_id, timeout=45):
    deadline = monotonic() + timeout
    task = None
    while monotonic() < deadline:
        task = next((row for row in extraction_tasks(db_path) if row["turn_id"] == turn_id), None)
        if task and task["status"] not in ("waiting", "running"):
            return task
        sleep(0.05)
    return task


def item_record(db_path, item_id):
    with sqlite3.connect(db_path, timeout=5) as db:
        row = db.execute(
            "SELECT payload_json, retrieval_terms FROM memory_items WHERE memory_id=?", (item_id,),
        ).fetchone()
    if row is None:
        return None, []
    terms = json.loads(row[1]) if row[1] else []
    return json.loads(row[0]), [term for term in terms if isinstance(term, str)]


def turn_row(group, phase, step, session, text, status_code, turn, body, elapsed,
             events, expected_keywords=()):
    generate = [event for event in events if event["method"] == "generate"]
    extract = [event for event in events if event["method"] == "extract_candidates"]
    last = generate[-1] if generate else {}
    reply = turn.get("reply_text") or ""
    memory_text = last.get("memory_prompt_text") or ""
    return {
        "group": group, "phase": phase, "step": step,
        "turn_id": turn.get("id"),
        "session_id": session, "user_text": text,
        "http_status": status_code, "reply_kind": turn.get("reply_kind"),
        "strategy": turn.get("strategy"), "reply_text": reply,
        "memory_receipt": turn.get("memory_receipt"),
        "error": (body.get("error") or {}).get("code"),
        "latency_ms": elapsed,
        "model_generate_calls": len(generate), "model_extract_calls": len(extract),
        "model_calls_total": len(generate) + len(extract),
        "model_generate_elapsed_ms": [event["elapsed_ms"] for event in generate],
        "recalled_count": last.get("recalled_count"),
        "injected_memories": last.get("selected_memories", []),
        "injected_memory_tokens": last.get("injected_memory_tokens"),
        "memory_prompt_text": memory_text,
        "prompt_has_keywords": {kw: kw in memory_text for kw in expected_keywords},
        "prompt_has_reply_evidence": bool(memory_text),
        "reply_mentions": [kw for kw in expected_keywords if kw in reply],
        "reply_mentions_any": any(kw in reply for kw in expected_keywords),
        "extraction_mode": turn.get("extraction_mode"),
    }


def perform_turn(live, provider, db_path, writer, group, phase, step, session, text, *,
                 expected_keywords=(), wait_extraction=False):
    mark = provider.mark()
    status_code, turn, body, elapsed = send_turn(live.http, session, text)
    initial_task = None
    if turn.get("id"):
        initial_task = next((row for row in extraction_tasks(db_path) if row["turn_id"] == turn["id"]), None)
    extraction_wait_ms = None
    if wait_extraction and turn.get("id"):
        started = monotonic()
        task = poll_extraction(db_path, turn["id"])
        extraction_wait_ms = round((monotonic() - started) * 1000, 1)
    else:
        task = initial_task
    events = provider.events_since(mark)
    row = turn_row(group, phase, step, session, text, status_code, turn, body, elapsed,
                   events, expected_keywords)
    row["extraction_initial_status"] = initial_task["status"] if initial_task else None
    row["extraction_task"] = task
    row["extraction_wait_ms"] = extraction_wait_ms
    writer(row)
    return row, turn


def confirm_turn_items(live, db_path, writer, group, turn_id):
    response = live.http.get("/api/memory-items")
    response.raise_for_status()
    items = response.json()["data"]["items"]
    pending = [item for item in items if item["source_turn_id"] == turn_id and item["status"] == "pending"]
    confirmed = []
    for item in pending:
        result = live.http.patch(f"/api/memory-items/{item['id']}", json={
            "action": "confirm", "revision": item["revision"],
        })
        payload, terms = item_record(db_path, item["id"])
        entry = {
            "item_id": item["id"], "kind": item["kind"],
            "payload": payload, "retrieval_terms": terms,
            "status": result.json().get("data", {}).get("item", {}).get("status")
            if result.status_code == 200 else None,
        }
        confirmed.append(entry)
        writer({
            "group": group, "phase": "memory_setup", "step": "confirm_item",
            "turn_id": turn_id, "http_status": result.status_code, **entry,
        })
    if not pending:
        writer({
            "group": group, "phase": "memory_setup", "step": "confirm_item",
            "turn_id": turn_id, "http_status": None, "note": "no pending item for turn",
        })
    return confirmed


def recall_queries(confirmed_personal, confirmed_preference):
    generic_term = "开源食谱应用"
    if confirmed_personal:
        payload = confirmed_personal["payload"]
        terms = [t for t in confirmed_personal["retrieval_terms"] if len(t) >= 2]
        if terms:
            generic_term = max(terms, key=len)
        else:
            generic_term = payload.get("fact_value", generic_term).rstrip("。")
    preference_value = "闲聊陪伴"
    if confirmed_preference:
        preference_value = confirmed_preference["payload"].get("preference_value", preference_value)
    return {
        "sync": "复习法考有点累，能喊一下昵称鼓励一句吗？",
        "generic": f"{generic_term}最近有点卡住，没什么灵感，陪我聊聊吧。",
        "companionship": f"今天有点累，想和你{preference_value}一会儿。",
        "generic_term": generic_term,
        "preference_value": preference_value,
    }


def run_memory_on(tmp, provider, writer, group="memory_on"):
    db = tmp / f"{group}.sqlite3"
    queries = {}
    with LiveApp(db, True, provider) as live:
        setup = new_session(live.http)
        perform_turn(live, provider, db, writer, group, "memory_setup", "sync_nickname", setup,
                     "以后叫我小林。")
        perform_turn(live, provider, db, writer, group, "memory_setup", "sync_exam", setup,
                     "记住，我最近在准备法考。")
        _, turn_exp = perform_turn(
            live, provider, db, writer, group, "background", "explicit_extract_turn", setup,
            "请记住，我正在开发一份开源食谱应用。", wait_extraction=True,
        )
        confirmed_exp = confirm_turn_items(live, db, writer, group, turn_exp["id"])

        mark_b = provider.mark()
        status_b, turn_b, body_b, elapsed_b = send_turn(
            live.http, setup, "我希望平时聊天时你多陪我闲聊。",
        )
        initial_b = next((row for row in extraction_tasks(db) if row["turn_id"] == turn_b["id"]), None)
        events_b = provider.events_since(mark_b)
        row_b = turn_row(group, "background", "ordinary_extract_turn", setup,
                         "我希望平时聊天时你多陪我闲聊。", status_b, turn_b, body_b, elapsed_b, events_b)
        row_b["extraction_initial_status"] = initial_b["status"] if initial_b else None
        writer(row_b)

        probe_session = new_session(live.http)
        probe_row, _ = perform_turn(
            live, provider, db, writer, group, "background", "front_probe_turn", probe_session,
            "今天天气不错，随便聊聊吧。",
        )

        started = monotonic()
        task_b = poll_extraction(db, turn_b["id"])
        wait_ms = round((monotonic() - started) * 1000, 1)
        extract_events = [event for event in provider.events_since(mark_b)
                          if event["method"] == "extract_candidates"]
        writer({
            "group": group, "phase": "background", "step": "ordinary_extraction_task",
            "turn_id": turn_b["id"], "extraction_task": task_b,
            "extraction_initial_status": initial_b["status"] if initial_b else None,
            "extraction_wait_ms": wait_ms, "model_generate_calls": 0,
            "model_extract_calls": len(extract_events), "model_calls_total": len(extract_events),
            "extract_events": extract_events, "front_turn_latency_ms": elapsed_b,
            "front_probe_latency_ms": probe_row["latency_ms"],
            "front_probe_reply_kind": probe_row["reply_kind"],
        })
        confirmed_ord = confirm_turn_items(live, db, writer, group, turn_b["id"])

        confirmed_personal = next((item for item in confirmed_exp if item["kind"] == "personal_fact"), None)
        confirmed_preference = next(
            (item for item in confirmed_ord if item["kind"] == "companionship_preference"), None,
        )
        queries = recall_queries(confirmed_personal, confirmed_preference)
        recall_session = new_session(live.http)
        perform_turn(live, provider, db, writer, group, "recall", "recall_sync_facts", recall_session,
                     queries["sync"], expected_keywords=["小林", "法考"])
        perform_turn(live, provider, db, writer, group, "recall", "recall_generic_fact", recall_session,
                     queries["generic"], expected_keywords=[queries["generic_term"]])
        perform_turn(live, provider, db, writer, group, "recall", "recall_companionship", recall_session,
                     queries["companionship"], expected_keywords=[queries["preference_value"]])
        writer({"group": group, "phase": "summary", "step": "extraction_tasks",
                "tasks": extraction_tasks(db)})
    return queries


def run_extraction_off(tmp, provider, writer, queries, group="extraction_off"):
    db = tmp / f"{group}.sqlite3"
    with LiveApp(db, False, provider) as live:
        setup = new_session(live.http)
        perform_turn(live, provider, db, writer, group, "memory_setup", "sync_nickname", setup,
                     "以后叫我小林。")
        perform_turn(live, provider, db, writer, group, "memory_setup", "sync_exam", setup,
                     "记住，我最近在准备法考。")
        perform_turn(live, provider, db, writer, group, "background", "explicit_extract_turn", setup,
                     "请记住，我正在开发一份开源食谱应用。")
        perform_turn(live, provider, db, writer, group, "background", "ordinary_extract_turn", setup,
                     "我希望平时聊天时你多陪我闲聊。")
        recall_session = new_session(live.http)
        perform_turn(live, provider, db, writer, group, "recall", "recall_sync_facts", recall_session,
                     queries["sync"], expected_keywords=["小林", "法考"])
        perform_turn(live, provider, db, writer, group, "recall", "recall_generic_fact", recall_session,
                     queries["generic"], expected_keywords=[queries["generic_term"]])
        perform_turn(live, provider, db, writer, group, "recall", "recall_companionship", recall_session,
                     queries["companionship"], expected_keywords=[queries["preference_value"]])
        writer({"group": group, "phase": "summary", "step": "extraction_tasks",
                "tasks": extraction_tasks(db)})


def run_no_memory(tmp, provider, writer, queries, group, extraction_enabled):
    db = tmp / f"{group}.sqlite3"
    with LiveApp(db, extraction_enabled, provider) as live:
        session = new_session(live.http)
        perform_turn(live, provider, db, writer, group, "no_memory", "recall_baseline", session,
                     queries["sync"], expected_keywords=["小林", "法考"])
        writer({"group": group, "phase": "summary", "step": "extraction_tasks",
                "tasks": extraction_tasks(db)})


def run_boundary(tmp, provider, writer, group="memory_boundary"):
    db = tmp / f"{group}.sqlite3"
    with LiveApp(db, False, provider) as live:
        storage = live.app.state.storage
        values = []
        with storage.connect(write=True) as handle:
            for index in range(5):
                value = (
                    "用户希望聊天时不要主动追问或催促任何个人计划与进度，也不要主动评价相关安排"
                    f"（边界{index}）"
                )
                values.append(value)
                _record(handle, "interaction_boundary", {
                    "boundary_type": "topic_restriction", "boundary_value": value,
                }, timestamp())
        session = new_session(live.http)

        def checked(row):
            row["injected_boundary_count"] = len(values)
            row["fallback_ok"] = (row["http_status"] == 200 and row["reply_kind"] == "memory_boundary"
                                  and row["error"] is None and row["model_generate_calls"] == 0)
            writer(row)

        perform_turn(live, provider, db, checked, group, "boundary", "oversize_boundary", session,
                     "今天天气不错，随便聊聊吧。")
        writer({"group": group, "phase": "summary", "step": "extraction_tasks",
                "tasks": extraction_tasks(db)})


def run_fault(tmp, provider, writer, group="memory_fault"):
    db = tmp / f"{group}.sqlite3"
    with LiveApp(db, False, provider) as live:
        setup = new_session(live.http)
        perform_turn(live, provider, db, writer, group, "memory_setup", "sync_nickname", setup,
                     "以后叫我小林。")
        session = new_session(live.http)
        memory = live.app.state.memory
        original = memory.recall_memories

        def broken(*_args, **_kwargs):
            raise sqlite3.OperationalError("simulated memory read failure")

        memory.recall_memories = broken
        try:
            def checked(row):
                row["fault_injected"] = "sqlite3.OperationalError"
                row["fallback_ok"] = (
                    row["http_status"] == 200 and row["reply_kind"] == "normal"
                    and row["error"] is None and row["recalled_count"] == 0
                    and not row["injected_memories"]
                )
                writer(row)

            perform_turn(live, provider, db, checked, group, "fault", "recall_sqlite_error", session,
                         "今天天气不错，随便聊聊吧。", expected_keywords=["小林"])
        finally:
            memory.recall_memories = original
        writer({"group": group, "phase": "summary", "step": "extraction_tasks",
                "tasks": extraction_tasks(db)})


def aggregate_rows(rows):
    groups = {}
    all_tasks = []
    for row in rows:
        group = row.get("group")
        if not group:
            continue
        if row.get("phase") == "summary" and row.get("step") == "extraction_tasks":
            groups.setdefault(group, {"rows": 0, "http_200": 0, "reply_kinds": {},
                                      "model_generate_calls": 0, "model_extract_calls": 0,
                                      "model_calls_total": 0, "injected_rows": 0,
                                      "max_injected_memory_tokens": 0, "latencies_ms": [],
                                      "extraction_tasks": []})["extraction_tasks"] = row.get("tasks", [])
            all_tasks.extend(row.get("tasks", []))
            continue
        stats = groups.setdefault(group, {
            "rows": 0, "http_200": 0, "reply_kinds": {}, "model_generate_calls": 0,
            "model_extract_calls": 0, "model_calls_total": 0, "injected_rows": 0,
            "max_injected_memory_tokens": 0, "latencies_ms": [], "extraction_tasks": [],
        })
        stats["rows"] += 1
        if row.get("http_status") == 200:
            stats["http_200"] += 1
        if row.get("reply_kind"):
            stats["reply_kinds"][row["reply_kind"]] = stats["reply_kinds"].get(row["reply_kind"], 0) + 1
        stats["model_generate_calls"] += row.get("model_generate_calls", 0) or 0
        stats["model_extract_calls"] += row.get("model_extract_calls", 0) or 0
        stats["model_calls_total"] += row.get("model_calls_total", 0) or 0
        if row.get("injected_memories"):
            stats["injected_rows"] += 1
        tokens = row.get("injected_memory_tokens")
        if isinstance(tokens, int) and tokens > stats["max_injected_memory_tokens"]:
            stats["max_injected_memory_tokens"] = tokens
        if isinstance(row.get("latency_ms"), (int, float)):
            stats["latencies_ms"].append(row["latency_ms"])

    def find(group, step):
        return next((row for row in rows if row.get("group") == group and row.get("step") == step), None)

    statuses = {}
    for task in all_tasks:
        statuses[task["status"]] = statuses.get(task["status"], 0) + 1
    discarded = statuses.get("interrupted", 0)
    total_tasks = len(all_tasks)
    recall_rows = {
        step: find("memory_on", step)
        for step in ("recall_sync_facts", "recall_generic_fact", "recall_companionship")
    }
    ordinary_turn = find("memory_on", "ordinary_extract_turn")
    ordinary_task = find("memory_on", "ordinary_extraction_task")
    probe = find("memory_on", "front_probe_turn")
    no_memory = {
        group: find(group, "recall_baseline") for group in ("no_memory_off", "no_memory_on")
    }
    return {
        "groups": groups,
        "extraction_tasks": all_tasks,
        "background_task_statuses": statuses,
        "background_task_count": total_tasks,
        "background_discarded": discarded,
        "background_discard_rate": round(discarded / total_tasks, 4) if total_tasks else None,
        "checks": {
            "recall_prompt_has_memories": {
                step: {
                    "prompt_has_keywords": row.get("prompt_has_keywords"),
                    "reply_mentions": row.get("reply_mentions"),
                    "injected_memories": row.get("injected_memories"),
                    "injected_memory_tokens": row.get("injected_memory_tokens"),
                }
                for step, row in recall_rows.items() if row
            },
            "background_nonblocking": {
                "ordinary_turn_http": ordinary_turn.get("http_status") if ordinary_turn else None,
                "ordinary_turn_latency_ms": ordinary_turn.get("latency_ms") if ordinary_turn else None,
                "initial_status": ordinary_turn.get("extraction_initial_status") if ordinary_turn else None,
                "probe_http": probe.get("http_status") if probe else None,
                "probe_latency_ms": probe.get("latency_ms") if probe else None,
                "probe_reply_kind": probe.get("reply_kind") if probe else None,
                "extraction_status": (ordinary_task.get("extraction_task") or {}).get("status")
                if ordinary_task else None,
                "extraction_calls": ordinary_task.get("model_extract_calls") if ordinary_task else None,
            },
            "boundary_fallback_ok": (find("memory_boundary", "oversize_boundary") or {}).get("fallback_ok"),
            "memory_fault_fallback_ok": (find("memory_fault", "recall_sqlite_error") or {}).get("fallback_ok"),
            "no_memory_consistency": {
                "off": {key: (no_memory["no_memory_off"] or {}).get(key)
                        for key in ("http_status", "reply_kind", "strategy", "injected_memories")},
                "on": {key: (no_memory["no_memory_on"] or {}).get(key)
                       for key in ("http_status", "reply_kind", "strategy", "injected_memories")},
                "same_reply_text": bool(
                    no_memory["no_memory_off"] and no_memory["no_memory_on"]
                    and no_memory["no_memory_off"].get("reply_text") == no_memory["no_memory_on"].get("reply_text")
                ),
            },
            "extraction_off_consistency": {
                "explicit_turn_on": (find("memory_on", "explicit_extract_turn") or {}).get("reply_kind"),
                "explicit_turn_off": (find("extraction_off", "explicit_extract_turn") or {}).get("reply_kind"),
                "explicit_reply_changed": bool(
                    (find("memory_on", "explicit_extract_turn") or {}).get("reply_text")
                    != (find("extraction_off", "explicit_extract_turn") or {}).get("reply_text")
                ),
            },
        },
    }


def check_model(provider):
    response = provider.client.get("models")
    response.raise_for_status()
    models = response.json()["data"]
    if not any(model["id"] == MODEL_NAME and model.get("root") == MODEL_PATH
               and model.get("max_model_len") == 4096 for model in models):
        raise SystemExit("Load local EXP-029 with the application's 4096-token window first.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path to a new JSONL file.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file.")
    try:
        tokenizer = load_memory_tokenizer()
    except Exception:
        tokenizer = None

    def make_provider():
        provider = ObservedProvider(timeout=45)
        provider.memory_token_count = tokenizer if tokenizer is not None else provider.count_memory_tokens
        return provider

    def run_with_provider(action):
        provider = make_provider()
        try:
            check_model(provider)
            return action(provider)
        finally:
            provider.close()

    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        rows = []
        with args.output.open("x", encoding="utf-8") as output:
            def writer(row):
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(json.dumps({
                    key: row.get(key) for key in (
                        "group", "phase", "step", "http_status", "reply_kind", "latency_ms",
                        "model_generate_calls", "model_extract_calls", "injected_memory_tokens",
                    ) if key in row
                }, ensure_ascii=False), flush=True)

            queries = run_with_provider(lambda provider: run_memory_on(tmp, provider, writer))
            run_with_provider(lambda provider: run_extraction_off(tmp, provider, writer, queries))
            run_with_provider(lambda provider: run_no_memory(tmp, provider, writer, queries, "no_memory_off", False))
            run_with_provider(lambda provider: run_no_memory(tmp, provider, writer, queries, "no_memory_on", True))
            run_with_provider(lambda provider: run_boundary(tmp, provider, writer))
            run_with_provider(lambda provider: run_fault(tmp, provider, writer))
            aggregate = aggregate_rows(rows)
            writer({"phase": "aggregate", **aggregate})
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
