"""Evaluate memory extraction on synthetic, frozen fixtures using the app's real gates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.config import Settings
from app.contracts import ModelResult
from app.main import create_app
from app.memory_content import content_permitted
from app.memory_extraction import load_extraction_json, parse_candidates
from app.providers.exp029 import DEFAULT_URL, MODEL_NAME, Exp029Provider
from app.storage import Storage

KINDS = {
    "companionship_preference": ("preference_type", "preference_value"),
    "personal_fact": (None, "fact_value"),
    "user_profile": ("dimension", "value"),
    "interaction_boundary": ("boundary_type", "boundary_value"),
}


class EvaluationProvider(Exp029Provider):
    def __init__(self, mode, url):
        super().__init__(url)
        self.mode = mode
        self.extraction = None

    def generate(self, request):
        # Keep this an extraction benchmark. Model reply quality and latency are T7.
        return ModelResult("我在听。")

    def extract_candidates(self, instruction, turn_id, text, context, *, deadline):
        started = monotonic()
        self.extraction = {"state": "called", "history_sent": len(context)}
        try:
            if self.mode == "rules":
                return '{"candidates":[]}', context
            raw, sent = super().extract_candidates(instruction, turn_id, text, context, deadline=deadline)
            self.extraction.update(history_sent=len(sent), raw=raw)
            parsed = parse_candidates(raw, turn_id, text, sent)
            self.extraction["validated_count"] = len(parsed) if parsed is not None else None
            strict_error = None
            try:
                output = json.loads(raw)
                strict_json_ok = True
            except ValueError as error:
                strict_json_ok = False
                strict_error = error.msg
                output = load_extraction_json(raw)
            self.extraction["strict_json_ok"] = strict_json_ok
            self.extraction["app_parse_ok"] = parsed is not None
            if strict_error is not None:
                self.extraction["strict_json_error"] = strict_error
            if output is None:
                if strict_error is not None:
                    self.extraction["contract_issue"] = f"JSON 语法错误（{strict_error}）"
                else:
                    self.extraction["contract_issue"] = "顶层结构错误"
            elif not isinstance(output, dict) or not isinstance(output.get("candidates"), list):
                self.extraction["contract_issue"] = "顶层结构错误"
            elif parsed is None:
                self.extraction["contract_issue"] = "候选列表长度或类型不合规"
            elif len(parsed) < len(output["candidates"]):
                self.extraction["contract_issue"] = "部分候选的字段、枚举或证据未通过校验"
            return raw, sent
        except Exception as error:
            self.extraction.update(error=getattr(error, "category", type(error).__name__))
            raise
        finally:
            self.extraction["milliseconds"] = round((monotonic() - started) * 1000, 2)


def seed_history(storage, session_id, history):
    pending = None
    for message in history:
        if message["role"] == "user":
            if pending is not None:
                storage.finish_turn(pending, reply_text="我在听。", reply_kind="normal")
            pending = storage.begin_turn(session_id, str(uuid4()), message["text"], "auto")[0]["id"]
        else:
            if pending is None:
                pending = storage.begin_turn(session_id, str(uuid4()), "我们聊聊吧。", "auto")[0]["id"]
            storage.finish_turn(pending, reply_text=message["text"], reply_kind="normal")
            pending = None
    if pending is not None:
        storage.finish_turn(pending, reply_text="我在听。", reply_kind="normal")


def score(case, mode, items, task, reply_kind, extraction):
    expected = case["expected"]
    disposition = expected["disposition"]
    should_call = disposition == "pending"
    actual_gate = task is not None
    reasons = []
    if should_call != actual_gate:
        reasons.append("G1/G2 调用决策与期望不符")
    if mode == "rules" and should_call:
        return {"pass": not reasons, "gate_match": not reasons, "scored_items": False, "reasons": reasons}

    actual = "none"
    if items:
        actual = "candidate" if any(item["status"] == "active" for item in items) else "pending"
    elif not actual_gate and not content_permitted(case["current"]):
        actual = "reject"
    if actual != disposition:
        reasons.append(f"期望去向 {disposition}，实际 {actual}")
    remaining = items.copy()
    matches = []
    for want in expected["items"]:
        item = next((item for item in remaining if item["kind"] == want["kind"]
                     and want["term"].casefold() in item["value"].casefold()), None)
        if item is None:
            reasons.append(f"缺少 {want['kind']} 或内容未命中 {want['term']}")
            continue
        remaining.remove(item)
        evidence = item["evidence_count"] == want["evidence_count"]
        matches.append({"evidence_correct": evidence, "slot_correct": True, "has_expected_slot": False})
        if not evidence:
            reasons.append(f"证据条数期望 {want['evidence_count']}，实际 {item['evidence_count']}")
    if remaining:
        reasons.append("出现未匹配或重复条目")
    if task and task["status"] == "interrupted":
        reasons.append("后台任务未完成" + (f"（{extraction['error']}）" if extraction and "error" in extraction else ""))
    if reasons and extraction and extraction.get("contract_issue"):
        reasons.append(extraction["contract_issue"])
    return {"pass": not reasons, "gate_match": should_call == actual_gate, "scored_items": True,
            "actual_disposition": actual, "matches": matches, "unmatched_outputs": len(remaining), "reasons": reasons}


def run_case(case, mode, url):
    provider = EvaluationProvider(mode, url)
    try:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "eval.sqlite3"
            app = create_app(Settings(path, "exp029", memory_extraction_enabled=True), provider)
            with TestClient(app) as client:
                storage = Storage(path)
                session = storage.create_session()["id"]
                seed_history(storage, session, case["history"])
                response = client.post(f"/api/sessions/{session}/turns", json={
                    "client_request_id": str(uuid4()), "user_text": case["current"],
                })
                response.raise_for_status()
                turn = response.json()["data"]["turn"]
                task = storage.memory_extraction_status(turn["id"])
                deadline = monotonic() + 35
                while task and task["status"] in ("waiting", "running") and monotonic() < deadline:
                    sleep(0.01)
                    task = storage.memory_extraction_status(turn["id"])
                with sqlite3.connect(path) as db:
                    counts = dict(db.execute("SELECT memory_id, count(turn_id) FROM memory_evidence GROUP BY memory_id"))
                items = []
                for item in storage.list_memory_items():
                    subtype, value = KINDS[item["kind"]]
                    items.append({"kind": item["kind"],
                                  "subtype": item.get("semantic") if subtype is None else item["payload"][subtype],
                                  "value": item["payload"][value], "slot": item.get("semantic"),
                                  "evidence_count": counts.get(item["id"], 0), "status": item["status"]})
                return {"id": case["id"], "group": case["group"], "expected": case["expected"],
                        "reply_kind": turn["reply_kind"], "task": task, "items": items,
                        "extraction": provider.extraction,
                        **score(case, mode, items, task, turn["reply_kind"], provider.extraction)}
    finally:
        provider.close()


def summarize(rows):
    scored = [row for row in rows if row["scored_items"]]
    matches = [match for row in scored for match in row["matches"]]
    negatives = [row for row in scored if not row["expected"]["items"]]
    with_slots = [match for match in matches if match["has_expected_slot"]]

    def rate(numerator, denominator):
        return {"numerator": numerator, "denominator": denominator,
                "value": round(numerator / denominator, 4) if denominator else None}

    semantic = [row for row in scored if row["expected"]["disposition"] == "pending"]
    semantic_matches = sum(len(row["matches"]) for row in semantic)
    return {
        "cases": len(rows), "full_pass": sum(row["pass"] for row in rows),
        "gate_accuracy": rate(sum(row["gate_match"] for row in rows), len(rows)),
        "precision": rate(len(matches), len(matches) + sum(row["unmatched_outputs"] for row in scored)),
        "recall": rate(len(matches), sum(len(row["expected"]["items"]) for row in scored)),
        "semantic_recall": rate(semantic_matches, sum(len(row["expected"]["items"]) for row in semantic)),
        "false_positive_rate": rate(sum(bool(row["items"]) for row in negatives), len(negatives)),
        "evidence_count_accuracy": rate(sum(match["evidence_correct"] for match in matches), len(matches)),
        "slot_accuracy": rate(sum(match["slot_correct"] for match in with_slots), len(with_slots)),
        "task_errors": sum(bool(row["extraction"] and row["extraction"].get("error")) for row in rows),
        "scored_item_cases": len(scored),
        "group_pass": dict(Counter(row["group"] for row in rows if row["pass"])),
        "group_total": dict(Counter(row["group"] for row in rows)),
    }


def replay_old_evidence_check(cases):
    case = next(case for case in cases if case["group"] == "context")
    user = next(message["text"] for message in case["history"] if message["role"] == "user")
    previous = {"turn_id": "prior", "text": user}
    evidence = [{"turn_id": "now", "text": case["current"]}, previous]
    raw = json.dumps({"candidates": [{
        "kind": "personal_fact", "payload": {"fact_value": "星图项目已经完成。"},
        "evidence": evidence,
    }]})
    # Replay the old single-evidence length guard against the same fixture payload.
    return {"case": case["id"], "input": "fixed_two_quote_candidate", "legacy_accepts": len(evidence) == 1,
            "current_accepts": bool(parse_candidates(raw, "now", case["current"], [previous]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rules", "exp029"), required=True)
    parser.add_argument("--cases", type=Path, default=ROOT / "新数据集" / "memory_cases.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    data = args.cases.read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(cases) != 50 or len({case["id"] for case in cases}) != 50:
        parser.error("The frozen suite must contain 50 unique cases.")
    if args.mode == "exp029":
        provider = Exp029Provider(args.url)
        try:
            reply = provider.client.get("models")
            reply.raise_for_status()
            if MODEL_NAME not in {model["id"] for model in reply.json()["data"]}:
                parser.error("The loopback service has not loaded exp029.")
        finally:
            provider.close()
    date = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    folder = ROOT / "结果" / "记忆提取"
    output = args.output or folder / f"记忆提取评测-{date}-{args.mode}.jsonl"
    report = args.report or output.with_suffix(".summary.json")
    for path in (output, report):
        path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, output.open("w", encoding="utf-8") as stream:
        for row in pool.map(lambda case: run_case(case, args.mode, args.url), cases):
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if len(rows) % 10 == 0:
                print(f"{len(rows)}/{len(cases)}", flush=True)
    summary = {"mode": args.mode, "fixture_sha256": hashlib.sha256(data).hexdigest(),
               "scoring": "rules scores deterministic items only and reports pending-case gates separately; EXP-029 scores all cases",
               "legacy_replay": replay_old_evidence_check(cases), **summarize(rows)}
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

