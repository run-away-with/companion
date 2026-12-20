"""A/B replay of the application's main rule and an offline fuzzy fallback."""

import argparse
from collections import Counter
import json
from pathlib import Path

from app.strategy import route_strategy
from compare_strategy_intent_methods import DATA, ROOT, fuzzy_result, input_cases, read_rows


NEW_CASES = DATA / "策略路由-主规则接入复测-2026-12-16.jsonl"
FUZZY_CASES = DATA / "策略路由-辅助规则正反例-2026-12-16.jsonl"
PRIOR_COMPARISON = ROOT / "结果/策略意图判断-无模型方法对比-2026-12-16.jsonl"


def run(output):
    previous = {(row["group"], row["id"]): row for row in read_rows(PRIOR_COMPARISON)}
    previous_cases = list(input_cases())
    new_cases = [
        (group, {**row, "expected": [row["expected"]]})
        for group, path in (("adoption", NEW_CASES), ("fuzzy_probe", FUZZY_CASES))
        for row in read_rows(path)
    ]
    assert not {row["text"] for _, row in previous_cases}.intersection(row["text"] for _, row in new_cases)
    cases = previous_cases + new_cases
    counts = Counter()
    scores = Counter()
    with output.open("x", encoding="utf-8") as out:
        for group, row in cases:
            pref = [{"kind": "preferred_strategy", "value": row["preference"]}] if row.get("preference") else []
            args = (row.get("choice", "auto"), row["text"], pref, row.get("history", []))
            main = route_strategy(*args)
            aided = fuzzy_result(args, main) if main.source == "default" else main
            prior = previous.get((group, row["id"]))
            expected = row["expected"]
            results = {
                "main": {"strategy": main.name, "source": main.source},
                "main_fuzzy": {"strategy": aided.name, "source": aided.source},
            }
            if prior is not None:
                results["previous"] = prior["actual"]["current"]
            passed = {name: result["strategy"] in expected for name, result in results.items()}
            counts[group] += 1
            for name, correct in passed.items():
                scores[group, name] += correct
            record = dict(group=group, id=row["id"], expected=expected, actual=results, passed=passed)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if not passed["main"] or passed["main_fuzzy"] != passed["main"]:
                print(group, row["id"], expected, results, row["text"])
    for group, count in counts.items():
        print(group, count, {name: scores[group, name] for name in ("previous", "main", "main_fuzzy")
                             if name != "previous" or group not in {"adoption", "fuzzy_probe"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
