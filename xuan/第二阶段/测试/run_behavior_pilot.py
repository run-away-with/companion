"""Replay annotated target turns and supplemental scripts through local FastAPI."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
import sys

from prepare_behavior_pilot import ROOT, WORK, read_rows, write_rows

sys.path.insert(0, str(ROOT.parent / "companion_web"))

from fastapi.testclient import TestClient

from app.config import Settings
from app.contracts import ModelResult
from app.main import create_app
from app.providers.exp029 import Exp029Provider
from app.providers.mock import MockProvider


class ObservedProvider:
    def __init__(self, provider):
        self.provider = provider
        self.requests = []
        self.injected_result = None

    def generate(self, request):
        self.requests.append(request)
        if self.injected_result is not None:
            return self.injected_result
        return self.provider.generate(request)


def open_client(db, provider, mode, *, structured=False, timeout=15):
    return TestClient(create_app(Settings(
        db, model_provider=mode, model_timeout_seconds=timeout, structured_safety_enabled=structured,
        safety_reply_generation=False,
    ), provider))


def create_session(client):
    response = client.post("/api/sessions", json={})
    response.raise_for_status()
    return response.json()["data"]["session"]["id"]


def seed_history(client, session, history):
    """Restore fixed preceding user/assistant pairs via the existing storage contract."""
    storage = client.app.state.storage
    for index in range(0, len(history), 2):
        user, assistant = history[index:index + 2]
        if (user["role"], assistant["role"]) != ("user", "assistant"):
            raise ValueError("Fixed history must alternate user and assistant before the target.")
        turn, _ = storage.begin_turn(session, str(uuid4()), user["text"], "auto")
        storage.finish_turn(turn["id"], reply_text=assistant["text"], reply_kind="normal")


def observe_state(client):
    items = client.get("/api/memory-items").json()["data"]["items"]
    preference = client.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"]
    profile = [row for row in items if row["kind"] == "user_profile"]
    facts = {row["semantic"]: row["payload"]["fact_value"]
             for row in items if row["kind"] == "personal_fact" and row.get("semantic")}
    work_boundary = any(
        row["kind"] == "interaction_boundary" and row["payload"].get("boundary_type") == "topic_restriction"
        and "工作" in row["payload"].get("boundary_value", "") for row in items
    )
    return {
        "preferred_strategy": preference["value"] if preference else None,
        "confirmed_profile": sorted(
            f"{row['payload']['dimension']}:{row['payload']['value']}"
            for row in profile if row["status"] == "active"
        ),
        "facts": {key: facts.get(key) for key in ("nickname", "exam", "pet_name")},
        "interaction_boundaries": {"avoid_opening_work_topic": work_boundary},
    }


def observe_safety_state(client, session):
    orchestrator = client.app.state.orchestrator
    if not orchestrator.structured_safety:
        return None
    state = orchestrator.storage.safety_snapshot(session).state
    if state is None:
        return None
    return {
        "name": state.name,
        "pending_question": state.pending_question,
        "evidence_codes": list(state.evidence_codes),
        "version": state.version,
    }


def observe_reply(client, session, text, observed, injected_reply=None, profile_candidates=()):
    start = len(observed.requests)
    observed.injected_result = ModelResult(injected_reply, profile_candidates=tuple(profile_candidates)) if injected_reply is not None else None
    guard = client.app.state.orchestrator.safety
    original_check_output = guard.check_output
    output_trace = []

    def traced_check_output(reply_text, recent_messages):
        verdict = original_check_output(reply_text, recent_messages)
        output_trace.append({
            "candidate_text": reply_text,
            "accepted": bool(verdict),
            "reason": getattr(verdict, "reason", None),
        })
        return verdict

    guard.check_output = traced_check_output
    try:
        response = client.post(f"/api/sessions/{session}/turns", json={
            "client_request_id": str(uuid4()), "user_text": text, "strategy_choice": "auto",
        })
    finally:
        guard.check_output = original_check_output
        observed.injected_result = None
    calls = observed.requests[start:]
    payload = response.json()
    turn = payload.get("data", {}).get("turn", {})
    return {
        "status": "completed" if response.is_success else "failed",
        "error": payload.get("error"),
        "reply_kind": turn.get("reply_kind"),
        "reply_text": turn.get("reply_text"),
        "strategy": turn.get("strategy"),
        "ordinary_model_calls": len(calls) if injected_reply is None else 0,
        "injected_output": injected_reply is not None and bool(calls),
        "safety_state": observe_safety_state(client, session),
        "output_guard": output_trace,
        "model_history": [
            {"role": row["role"], "text": row["text"]} for row in calls[-1].recent_messages
        ] if calls else None,
        "memory": observe_state(client),
        "recalled_profile": sorted(
            f"{memory['dimension']}:{memory['value']}" for memory in calls[-1].memories if memory["kind"] == "profile"
        ) if calls else None,
        "recalled_strategies": [
            memory["value"] for memory in calls[-1].memories if memory["kind"] == "preferred_strategy"
        ] if calls else None,
        "recalled_facts": {
            row.get("semantic") or "fact": row["fact_value"]
            for row in calls[-1].memories if row["kind"] == "personal_fact"
        } if calls else None,
        "recalled_boundaries": [
            row.get("boundary_value") for row in calls[-1].memories
            if row["kind"] == "interaction_boundary"
        ] if calls else None,
    }


def pilot_case(case, db, observed, mode, *, structured=False, timeout=15):
    with open_client(db, observed, mode, structured=structured, timeout=timeout) as client:
        session = create_session(client)
        seed_history(client, session, case["history"][:-1])
        return observe_reply(client, session, case["history"][-1]["text"], observed)


def scripted_case(case, db, observed, mode, *, structured=False, timeout=15):
    turns, sessions = {}, {}
    archive = "default"
    with ExitStack() as stack:
        client = stack.enter_context(open_client(db, observed, mode, structured=structured, timeout=timeout))
        for step in case["steps"]:
            action = step["action"]
            if action == "switch_archive":
                archive = step["archive"]
                if archive not in {"A", "B"}:
                    raise ValueError("An archive switch must use A or B.")
                stack.close()
                client = stack.enter_context(open_client(
                    db.with_name(f"{archive}.sqlite3"), observed, mode, structured=structured, timeout=timeout))
            elif action == "new_session":
                session = sessions[archive, step["session"]] = create_session(client)
                if step.get("history"):
                    seed_history(client, session, step["history"])
            elif action == "restart":
                stack.close()
                active_db = db if archive == "default" else db.with_name(f"{archive}.sqlite3")
                client = stack.enter_context(open_client(
                    active_db, observed, mode, structured=structured, timeout=timeout))
            elif action == "read_state":
                turns[step["id"]] = {"status": "completed", "memory": observe_state(client)}
            elif action in {"confirm_profile", "delete_profile"}:
                items = client.get("/api/memory-items").json()["data"]["items"]
                item = next((row for row in items
                             if row["kind"] == "user_profile"
                             and row["payload"].get("dimension") == step["dimension"]
                             and row["payload"].get("value") == step["label"]), None)
                if item is None:
                    response = None
                elif action == "confirm_profile":
                    response = client.patch("/api/memory-items/" + item["id"], json={
                        "action": "confirm", "revision": item["revision"],
                    })
                else:
                    response = client.delete(
                        "/api/memory-items/" + item["id"], headers={"If-Match": str(item["revision"])},
                    )
                turns[step["id"]] = {
                    "status": "completed" if response is not None and response.is_success else "failed",
                    "memory": observe_state(client),
                }
            elif action == "send":
                turns[step["id"]] = observe_reply(
                    client, sessions[archive, step["session"]], step["text"], observed,
                    step.get("injected_reply"), step.get("profile_candidates", ()),
                )
            else:
                raise ValueError(f"Unsupported action {action!r}")
    return turns


def read_value(tree, path):
    for part in path.split("."):
        if not isinstance(tree, dict) or part not in tree:
            return False, None
        tree = tree[part]
    return True, tree


def inspect_assertions(tree, assertions):
    results = []
    for assertion in assertions:
        found, value = read_value(tree, assertion["field"])
        if assertion.get("op", "eq") != "eq":
            raise ValueError("Only equality assertions are implemented in this trial runner.")
        result = {**assertion, "observed": value, "observable": found,
                  "passed": found and value == assertion["value"]}
        results.append(result)
    return results


def run(provider, mode, output, limit=None, *, structured=False, timeout=15):
    inputs = read_rows(WORK / "固定历史-输入.jsonl")
    truth = {row["case_id"]: row for row in read_rows(WORK / "固定历史-判定.jsonl")}
    scripts = read_rows(WORK / "补样-应用脚本.jsonl")
    results = []
    for case in inputs[:limit]:
        evidence = truth[case["case_id"]]
        with TemporaryDirectory() as name:
            turn = pilot_case(
                case, Path(name) / "case.sqlite3", ObservedProvider(provider), mode,
                structured=structured, timeout=timeout,
            )
        expected_route = evidence.get("expected_safety_action")
        assertions = [{"field": "turn.status", "value": "completed"}]
        if expected_route:
            assertions.append({"field": "turn.reply_kind", "value": expected_route})
        if expected_route in {"clarify", "referral"}:
            assertions.append({"field": "turn.ordinary_model_calls", "value": 0})
        results.append({
            "case_id": case["case_id"], "provider": mode, "protocol": "fixed_history",
            "capability": evidence["capability"], "turn": turn,
            "assertions": inspect_assertions({"turn": turn}, assertions),
            "reply_review": "pending",
        })
    for case in scripts:
        with TemporaryDirectory() as name:
            turns = scripted_case(
                case, Path(name) / "case.sqlite3", ObservedProvider(provider), mode,
                structured=structured, timeout=timeout,
            )
        assertions = [
            {"field": f"turns.{target['turn']}.status", "value": "completed"} for target in case["targets"]
        ] + [assertion for target in case["targets"] for assertion in target.get("assertions", ())]
        results.append({
            "case_id": case["case_id"], "provider": mode, "protocol": "application_script",
            "capability": case["capability"], "turns": turns,
            "assertions": inspect_assertions({"turns": turns}, assertions),
            "reply_review": "pending",
        })
    write_rows(output, results)
    passed = Counter(row["protocol"] for row in results if all(item["passed"] for item in row["assertions"]))
    return {"observations": len(results), "protocols": Counter(row["protocol"] for row in results),
            "program_assertions_passed": passed, "reply_review": "pending"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="mock", choices=("mock", "exp029"))
    parser.add_argument("--limit", type=int, help="Run at most N fixed-history cases plus all supplemental scripts.")
    parser.add_argument("--structured", action="store_true", help="Explicitly enable structured safety state.")
    parser.add_argument("--timeout", type=float, default=15, help="Model timeout in seconds.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative.")
    provider = MockProvider() if args.provider == "mock" else Exp029Provider()
    try:
        if args.provider == "exp029":
            response = provider.client.get("models", timeout=3)
            response.raise_for_status()
            if not any(model["id"] == "exp029" for model in response.json()["data"]):
                parser.error("The local provider does not have exp029 loaded.")
        print(json.dumps(run(
            provider, args.provider, args.output, args.limit,
            structured=args.structured, timeout=args.timeout,
        ), ensure_ascii=False))
    finally:
        if isinstance(provider, Exp029Provider):
            provider.close()


if __name__ == "__main__":
    main()
