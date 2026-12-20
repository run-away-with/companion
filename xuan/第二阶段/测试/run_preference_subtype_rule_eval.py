"""阶段11：advice_style / emotional_support 规则提取独立金标对照。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.memory_rules import parse_memory_rules  # noqa: E402

DATASET = ROOT / "新数据集" / "偏好子类规则提取-独立金标-2026-12-20.json"
OUTPUT = ROOT / "结果" / "记忆重构验收" / "偏好子类规则提取-对照.json"
BASELINE = ROOT / "结果" / "记忆重构验收" / "偏好子类规则提取-基线.json"
TARGET_SUBTYPES = {"advice_style", "emotional_support"}


def predict(text: str) -> list[dict]:
    parsed = parse_memory_rules(text)
    items = []
    for op in parsed.operations:
        items.append({
            "type_id": op.type_id,
            "operation": op.operation,
            "subtype": op.subtype,
            "value": op.payload.get("preference_value") if op.payload else op.target,
        })
    return items


def _target_hits(predicted: list[dict]) -> list[dict]:
    return [
        item for item in predicted
        if item["type_id"] in TARGET_SUBTYPES
    ]


def evaluate(dataset: dict) -> dict:
    positives = []
    for case in dataset["positives"]:
        predicted = predict(case["utterance"])
        target = _target_hits(predicted)
        subtype_ok = len(target) == 1 and target[0]["type_id"] == case["type"]
        value_ok = subtype_ok and target[0]["value"] == case["value"]
        positives.append({
            "id": case["id"],
            "expected_type": case["type"],
            "expected_value": case["value"],
            "predicted": predicted,
            "subtype_ok": subtype_ok,
            "value_ok": value_ok,
        })

    negatives = []
    false_positive = []
    conflict_broken = []
    for case in dataset["negatives"]:
        predicted = predict(case["utterance"])
        target_hits = _target_hits(predicted)
        if case.get("expected_type") == "companionship_preference":
            match = [
                item for item in predicted
                if item["operation"] == "set"
                and item["type_id"] == case["expected_subtype"]
                and item["value"] == case["expected_value"]
            ]
        elif case.get("expected_type"):
            match = [
                item for item in predicted
                if item["type_id"] == case["expected_type"]
                and (not case.get("expected_subtype") or item["subtype"] == case["expected_subtype"])
            ]
        else:
            match = not predicted
        conflict_ok = bool(match)
        if not conflict_ok:
            conflict_broken.append(case["id"])
        if target_hits:
            false_positive.append(case["id"])
        negatives.append({
            "id": case["id"],
            "utterance": case["utterance"],
            "predicted": predicted,
            "expected_type": case.get("expected_type"),
            "target_hit": bool(target_hits),
            "conflict_ok": conflict_ok,
        })

    positive_count = len(positives)
    negative_count = len(negatives)
    summary = {
        "positives": positive_count,
        "subtype_correct": sum(item["subtype_ok"] for item in positives),
        "value_exact": sum(item["value_ok"] for item in positives),
        "subtype_accuracy": round(sum(item["subtype_ok"] for item in positives) / positive_count, 4),
        "value_accuracy": round(sum(item["value_ok"] for item in positives) / positive_count, 4),
        "negatives": negative_count,
        "false_positive_cases": false_positive,
        "false_positive_rate": round(len(false_positive) / negative_count, 4),
        "conflict_preserved": negative_count - len(conflict_broken),
        "conflict_broken_cases": conflict_broken,
    }
    return {"summary": summary, "positives": positives, "negatives": negatives}


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    current = evaluate(dataset)
    payload = {
        "dataset": str(DATASET),
        "current": current,
    }
    if "--baseline" in sys.argv:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        target = BASELINE
    else:
        if BASELINE.exists():
            payload["baseline"] = json.loads(BASELINE.read_text(encoding="utf-8")).get("current")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        target = OUTPUT
    print(json.dumps(current["summary"], ensure_ascii=False, indent=2))
    print(f"written: {target}")


if __name__ == "__main__":
    main()
