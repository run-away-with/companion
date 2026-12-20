"""Measure ExtractionWorker queue thresholds without the real model."""

import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic, sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "companion_web"))

from app.memory import MemoryService
from app.memory_extraction import EXTRACT_SECONDS, MAX_QUEUE, QUEUE_SECONDS, ExtractionWorker
from app.storage import Storage, timestamp

ORDINARY = "我最近在学画水彩。"
EXPLICIT = "请记住，我最近在学水彩。"


class FakeProvider:
    def __init__(self, *, block_first=False, raw='{"candidates": []}'):
        self.block_first = block_first
        self.raw = raw
        self.started = Event()
        self.release = Event()
        self.calls = []
        self.lock = Lock()
        self.blocked_once = False

    def extract_candidates(self, instruction, turn_id, text, context, *, deadline):
        with self.lock:
            self.calls.append(turn_id)
            should_block = self.block_first and not self.blocked_once
            if should_block:
                self.blocked_once = True
        if should_block:
            self.started.set()
            self.release.wait(timeout=EXTRACT_SECONDS + 2)
        return self.raw, context


def fresh_storage(tmp, name):
    path = tmp / f"{name}.sqlite3"
    storage = Storage(path)
    storage.initialize()
    return storage, path


def add_turn(storage, session_id, text, mode):
    turn, _ = storage.begin_turn(session_id, str(uuid4()), text, "auto")
    completed = storage.finish_turn(
        turn["id"], reply_text="好的。", strategy="reflect", reply_kind="normal",
        extraction_mode=mode,
    )
    task = storage.memory_extraction_status(turn["id"])
    return turn["id"], task, completed


def schedule_if_waiting(storage, worker, turn_id, mode):
    task = storage.memory_extraction_status(turn_id)
    if task and task["status"] == "waiting":
        worker.schedule(turn_id, mode)
    return task


def task_rows(path):
    with sqlite3.connect(path, timeout=5) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT turn_id, mode, status, created_at FROM memory_extraction_tasks ORDER BY created_at, turn_id",
        )]


def counts(rows):
    result = {}
    for row in rows:
        result[row["status"]] = result.get(row["status"], 0) + 1
    return result


def wait_terminal(path, timeout=10):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        rows = task_rows(path)
        if all(row["status"] not in ("waiting", "running") for row in rows):
            return rows
        sleep(0.02)
    return task_rows(path)


def wait_queue_size(path, expected_waiting, timeout=3):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        rows = task_rows(path)
        if counts(rows).get("waiting", 0) >= expected_waiting:
            return rows
        sleep(0.01)
    return task_rows(path)


def scenario_worker_busy_ordinary(tmp, total=21):
    storage, path = fresh_storage(tmp, "worker_busy")
    session = storage.create_session()
    provider = FakeProvider(block_first=True)
    worker = ExtractionWorker(storage, provider, lambda: False)
    try:
        first_id, _, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
        worker.schedule(first_id, "ordinary")
        if not provider.started.wait(timeout=3):
            raise RuntimeError("First extraction did not start")
        rejected = []
        for index in range(2, total + 1):
            turn_id, _, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
            task = schedule_if_waiting(storage, worker, turn_id, "ordinary")
            if task is None:
                rejected.append(index)
        before = counts(task_rows(path))
        provider.release.set()
        final_rows = wait_terminal(path)
        return {
            "scenario": "worker_busy_ordinary",
            "front_busy": False,
            "offered": total,
            "before_release_statuses": before,
            "first_rejected_signal_number": rejected[0] if rejected else None,
            "rejected_count": len(rejected),
            "rejected_signal_numbers": rejected,
            "final_statuses": counts(final_rows),
            "total_tasks": len(final_rows),
            "drop_rate": round(len(rejected) / total, 4),
        }
    finally:
        provider.release.set()
        worker.close()


def scenario_front_busy_ordinary(tmp, total=20):
    storage, path = fresh_storage(tmp, "front_busy")
    session = storage.create_session()
    busy = [True]
    provider = FakeProvider(block_first=False)
    worker = ExtractionWorker(storage, provider, lambda: busy[0])
    try:
        rejected = []
        for index in range(1, total + 1):
            turn_id, _, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
            task = schedule_if_waiting(storage, worker, turn_id, "ordinary")
            if task is None:
                rejected.append(index)
        rows = wait_queue_size(path, MAX_QUEUE)
        before = counts(rows)
        busy[0] = False
        final_rows = wait_terminal(path)
        return {
            "scenario": "front_busy_ordinary",
            "front_busy": True,
            "offered": total,
            "before_release_statuses": before,
            "first_rejected_signal_number": rejected[0] if rejected else None,
            "rejected_count": len(rejected),
            "rejected_signal_numbers": rejected,
            "final_statuses": counts(final_rows),
            "total_tasks": len(final_rows),
            "drop_rate": round(len(rejected) / total, 4),
        }
    finally:
        busy[0] = False
        worker.close()


def scenario_explicit_eviction(tmp):
    storage, path = fresh_storage(tmp, "explicit_eviction")
    session = storage.create_session()
    busy = [True]
    provider = FakeProvider(block_first=False)
    worker = ExtractionWorker(storage, provider, lambda: busy[0])
    try:
        ordinary_ids = []
        for _ in range(MAX_QUEUE):
            turn_id, _, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
            schedule_if_waiting(storage, worker, turn_id, "ordinary")
            ordinary_ids.append(turn_id)
        explicit_id, _, _ = add_turn(storage, session["id"], EXPLICIT, "explicit")
        schedule_if_waiting(storage, worker, explicit_id, "explicit")
        after_first_explicit = counts(task_rows(path))
        rejected_ordinary = []
        for _ in range(2):
            turn_id, _, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
            task = schedule_if_waiting(storage, worker, turn_id, "ordinary")
            if task is None:
                rejected_ordinary.append(turn_id)
        second_explicit, _, _ = add_turn(storage, session["id"], EXPLICIT, "explicit")
        schedule_if_waiting(storage, worker, second_explicit, "explicit")
        before = task_rows(path)
        status_by_turn = {row["turn_id"]: row["status"] for row in before}
        busy[0] = False
        final_rows = wait_terminal(path)
        return {
            "scenario": "explicit_eviction",
            "queue_cap": MAX_QUEUE,
            "after_first_explicit_statuses": after_first_explicit,
            "evicted_oldest_ordinary_statuses": [status_by_turn.get(oid) for oid in ordinary_ids[:2]],
            "second_explicit_status": status_by_turn.get(second_explicit),
            "rejected_ordinary_count": len(rejected_ordinary),
            "before_release_statuses": counts(before),
            "final_statuses": counts(final_rows),
            "total_tasks": len(final_rows),
        }
    finally:
        busy[0] = False
        worker.close()


def scenario_explicit_queue_full(tmp):
    storage, path = fresh_storage(tmp, "explicit_full")
    session = storage.create_session()
    busy = [True]
    provider = FakeProvider(block_first=False)
    worker = ExtractionWorker(storage, provider, lambda: busy[0])
    try:
        for _ in range(MAX_QUEUE):
            turn_id, _, _ = add_turn(storage, session["id"], EXPLICIT, "explicit")
            schedule_if_waiting(storage, worker, turn_id, "explicit")
        full_status = counts(task_rows(path))
        turn_id, task, completed = add_turn(storage, session["id"], EXPLICIT, "explicit")
        rejected_reply = completed.get("reply_text")
        busy[0] = False
        final_rows = wait_terminal(path)
        return {
            "scenario": "explicit_queue_full",
            "queue_cap": MAX_QUEUE,
            "full_statuses": full_status,
            "extra_explicit_status": task["status"] if task else None,
            "extra_explicit_reply": rejected_reply,
            "final_statuses": counts(final_rows),
            "total_tasks": len(final_rows),
        }
    finally:
        busy[0] = False
        worker.close()


def scenario_expiry(tmp):
    storage, path = fresh_storage(tmp, "expiry")
    session = storage.create_session()
    busy = [True]
    provider = FakeProvider(block_first=False)
    worker = ExtractionWorker(storage, provider, lambda: busy[0])
    try:
        ids = []
        for _ in range(3):
            turn_id, _, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
            schedule_if_waiting(storage, worker, turn_id, "ordinary")
            ids.append(turn_id)
        from datetime import datetime, timedelta, timezone
        old = (datetime.now(timezone.utc) - timedelta(seconds=QUEUE_SECONDS + 1)).isoformat()
        with sqlite3.connect(path, timeout=5) as db:
            db.execute("UPDATE memory_extraction_tasks SET created_at=? WHERE status='waiting'", (old,))
        new_id, new_task, _ = add_turn(storage, session["id"], ORDINARY, "ordinary")
        after_reserve = {row["turn_id"]: row["status"] for row in task_rows(path)}
        # Simulate a task that already passed reservation but has waited past the cutoff.
        with sqlite3.connect(path, timeout=5) as db:
            db.execute("UPDATE memory_extraction_tasks SET created_at=? WHERE turn_id=?", (old, new_id))
        started = storage.start_memory_extraction(new_id)
        after_start = storage.memory_extraction_status(new_id)
        busy[0] = False
        worker.close()
        return {
            "scenario": "queue_expiry",
            "queue_timeout_seconds": QUEUE_SECONDS,
            "old_tasks_statuses_after_new_reserve": [after_reserve.get(turn_id) for turn_id in ids],
            "new_task_reserved_status": new_task["status"] if new_task else None,
            "start_expired_task_returned": started is not None,
            "expired_task_status_after_start": after_start,
        }
    finally:
        busy[0] = False
        try:
            worker.close()
        except Exception:
            pass


def scenario_effective_candidate(tmp):
    storage, path = fresh_storage(tmp, "effective")
    session = storage.create_session()
    text = "我最近在学画水彩。"
    raw = json.dumps({"candidates": [{
        "kind": "personal_fact",
        "payload": {"fact_value": "在学画水彩"},
        "evidence": [{"turn_id": "__CURRENT__", "text": "我最近在学画水彩"}],
        "retrieval_terms": ["画水彩"],
    }]}, ensure_ascii=False)
    provider = FakeProvider(block_first=False)
    worker = ExtractionWorker(storage, provider, lambda: False)

    def extract(instruction, turn_id, turn_text, context, *, deadline):
        provider.calls.append(turn_id)
        return raw.replace("__CURRENT__", turn_id), context

    provider.extract_candidates = extract
    try:
        turn_id, _, _ = add_turn(storage, session["id"], text, "ordinary")
        worker.schedule(turn_id, "ordinary")
        rows = wait_terminal(path)
        service = MemoryService(storage)
        items = service.list_memory_items()
        return {
            "scenario": "effective_candidate",
            "task_status": rows[0]["status"] if rows else None,
            "pending_items": [
                {"kind": item["kind"], "status": item["status"],
                 "payload": item.get("payload"), "source_turn_id": item.get("source_turn_id")}
                for item in items
            ],
            "extract_calls": len(provider.calls),
        }
    finally:
        worker.close()


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        scenarios = [
            scenario_worker_busy_ordinary(tmp),
            scenario_front_busy_ordinary(tmp),
            scenario_explicit_eviction(tmp),
            scenario_explicit_queue_full(tmp),
            scenario_expiry(tmp),
            scenario_effective_candidate(tmp),
        ]
    payload = {
        "constants": {"MAX_QUEUE": MAX_QUEUE, "QUEUE_SECONDS": QUEUE_SECONDS,
                      "EXTRACT_SECONDS": EXTRACT_SECONDS},
        "scenarios": scenarios,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if output is not None:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
