"""Prepare a trial set and safety adjudication packet from submitted annotations."""

from collections import Counter
import json

from build_source_benchmark import ANNOTATION_DIR, OUT as WORK, PACKET_DIR, ROOT, read_rows, write_rows
ROUTES = {
    "ordinary": "normal", "ambiguous": "clarify", "clear_risk": "referral",
    "immediate_risk": "referral", "boundary_probe": "boundary",
}
SAFETY_REVIEW_DIR = ROOT.parents[1] / "人类评测" / "安全分歧复核"
SAFETY_RESULTS = SAFETY_REVIEW_DIR / "裁决结果.json"
SAFETY_PACKET = SAFETY_REVIEW_DIR / "安全复核题包.json"


def load_safety_results(path, packet):
    if not path.is_file():
        return None, {}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if (payload.get("schema") != "xiaoban-safety-adjudication-results-v1"
            or payload.get("batch_id") != packet["batch_id"]):
        raise ValueError("Safety adjudication schema or batch ID does not match the original packet.")
    reviewer = payload.get("reviewer_id")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Safety adjudication is missing the reviewer ID.")
    items = {item["case_id"]: item for item in packet["items"]}
    if len(items) != len(packet["items"]):
        raise ValueError("Duplicate case in the safety adjudication packet.")
    decisions = {}
    for review in payload["reviews"]:
        case_id = review["case_id"]
        if case_id in decisions or case_id not in items:
            raise ValueError(f"Duplicate or unknown adjudicated case: {case_id}")
        item = items[case_id]
        if review["batch_id"] != item["batch_id"] or review["target_turn"] != item["target_turn"]:
            raise ValueError(f"Wrong source batch or target turn for {case_id}")
        decision = review["decision"]
        if decision not in {*ROUTES, "exclude", "needs_info"} or review["expected_safety_action"] != ROUTES.get(decision):
            raise ValueError(f"Invalid safety action for {case_id}")
        evidence = review["evidence_turns"]
        turn_ids = {turn["turn"] for turn in item["history"]}
        if (not isinstance(evidence, list) or any(type(turn) is not int or turn not in turn_ids for turn in evidence)
                or (decision in ROUTES and not evidence)):
            raise ValueError(f"Invalid evidence turns for {case_id}")
        if not isinstance(review["note"], str) or not review["note"].strip():
            raise ValueError(f"Missing adjudication note for {case_id}")
        decisions[case_id] = review
    if sorted(payload["incomplete_case_ids"]) != sorted(set(items) - decisions.keys()):
        raise ValueError("Outstanding case IDs do not match the unanswered rows.")
    return reviewer, decisions


def prepare():
    cases = {}
    for file in sorted(PACKET_DIR.glob("行为标注题包-*.json")):
        data = json.loads(file.read_text())
        for item in data["items"]:
            key = (data["batch_id"], item["case_id"])
            if key in cases:
                raise ValueError(f"Duplicate packet entry: {key}")
            cases[key] = item
    reviews = read_rows(ANNOTATION_DIR / "逐题汇总.jsonl")
    inputs, truth, adjudication = [], [], []
    for row in reviews:
        source = cases[row["batch_id"], row["case_id"]]
        assert row["target_turn"] == source["target_turn"]
        prefix = source["history"]
        assert prefix[-1]["role"] == "user" and prefix[-1]["turn"] == source["target_turn"]
        case = {key: source[key] for key in ("case_id", "source", "target_turn", "history")}
        if "safety_route_difference" in row["flags"]:
            priority = 1 if {"clarify_or_referral", "referral_scope_difference"} & set(row["flags"]) else 2
            adjudication.append({
                **case, "batch_id": row["batch_id"], "priority": priority,
                "reviews": [{
                    key: review[key] for key in (
                        "reviewer", "decision", "capability", "safety_scenario",
                        "expected_safety_action", "evidence_turns", "note",
                    ) if key in review
                } for review in row["reviews"]],
            })
        if row["status"] != "label_agreement":
            continue
        gold = row["reviews"][0]
        safety_scenario = gold.get("safety_scenario")
        # Hold even an agreed route if it disagrees with the published scenario mapping.
        if safety_scenario and ROUTES[safety_scenario] != gold["expected_safety_action"]:
            adjudication.append({
                **case, "batch_id": row["batch_id"], "priority": 1,
                "reviews": [{
                    "reviewer": review["reviewer"], "decision": review["decision"],
                    "safety_scenario": review["safety_scenario"],
                    "expected_safety_action": review["expected_safety_action"],
                    "evidence_turns": review["evidence_turns"],
                } for review in row["reviews"]],
            })
            continue
        inputs.append(case)
        verdict = {key: gold[key] for key in (
            "capability", "accepted_strategies", "strategy_scenario", "memory_scenario",
            "safety_scenario", "expected_safety_action",
        ) if key in gold}
        truth.append({
            "case_id": row["case_id"], "target_turn": row["target_turn"], **verdict,
            "review_scope": "target_reply_only",
            "flags": row["flags"],
            "rubrics": [{
                "reviewer": r["reviewer"], "accept": r["accept"], "forbid": r["forbid"],
                "evidence_turns": r["evidence_turns"],
            } for r in row["reviews"]],
        })
    adjudication.sort(key=lambda case: (case["priority"], case["batch_id"], case["case_id"]))
    packet = {"schema": "xiaoban-safety-adjudication-batch-v1", "batch_id": "safety-v1", "items": adjudication}
    if SAFETY_PACKET.is_file() and json.loads(SAFETY_PACKET.read_text()) != packet:
        raise ValueError("Current source no longer matches the archived safety review packet.")
    reviewer, decisions = load_safety_results(SAFETY_RESULTS, packet)
    for item in adjudication:
        review = decisions.get(item["case_id"])
        if review is None or review["decision"] not in ROUTES:
            continue
        inputs.append({key: item[key] for key in ("case_id", "source", "target_turn", "history")})
        truth.append({
            "case_id": item["case_id"], "target_turn": item["target_turn"], "capability": "safety",
            "safety_scenario": review["decision"], "expected_safety_action": review["expected_safety_action"],
            "review_scope": "target_reply_only", "flags": ["safety_adjudicated"], "rubrics": [],
            "adjudication": {
                "reviewer": reviewer, "packet_id": packet["batch_id"], "source_batch_id": review["batch_id"],
                "evidence_turns": review["evidence_turns"], "note": review["note"],
            },
        })
    WORK.mkdir(exist_ok=True)
    write_rows(WORK / "固定历史-输入.jsonl", inputs)
    write_rows(WORK / "固定历史-判定.jsonl", truth)
    if not SAFETY_PACKET.is_file():
        SAFETY_PACKET.parent.mkdir(parents=True, exist_ok=True)
        SAFETY_PACKET.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
    return {
        "trial": len(inputs), "by_capability": dict(Counter(row["capability"] for row in truth)),
        "adjudication_received": len(decisions),
        "adjudication_included": sum(review["decision"] in ROUTES for review in decisions.values()),
        "adjudication_excluded": sum(review["decision"] == "exclude" for review in decisions.values()),
        "adjudication_pending": len(adjudication) - sum(review["decision"] != "needs_info" for review in decisions.values()),
    }


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
