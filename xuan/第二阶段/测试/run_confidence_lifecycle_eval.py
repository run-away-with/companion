"""置信度参数与生命周期对照评测（阶段9）。

对比线性/指数衰减、统一参数、快慢衰减倍率与按类型校准方案；
指标以活性召回的错误率优先：误召回（期望不召回但预测召回）先于漏召回。
"""

import json
import math
from pathlib import Path

DATASET = Path(__file__).parent / "新数据集" / "置信度与生命周期-独立金标-2026-12-20.json"
OUTPUT = Path(__file__).parent / "结果" / "记忆重构验收" / "置信度与生命周期-对照.json"

ACTIVATION = 2.5
FLOOR = 0.5
RULE_MARGIN_DAYS = 31
MIN_SCORE = -10.0

BASE_POLICIES = {
    "personal_fact": {
        "support": 1.5, "implicit": -1.5, "explicit": -2.5,
        "replace": -3.0, "cap": 10.0, "decay_per_day": 0.020,
        "minimal_active": 3.0,
    },
    "user_profile": {
        "support": 1.0, "implicit": -1.0, "explicit": -2.0,
        "replace": -3.0, "cap": 7.5, "decay_per_day": 0.012,
        "minimal_active": 3.0,
    },
    "companionship_preference": {
        "support": 0.8, "implicit": -1.0, "explicit": -1.8,
        "replace": -3.0, "cap": 6.5, "decay_per_day": 0.008,
        "minimal_active": 3.2,
    },
    "interaction_boundary": {
        "support": 1.0, "implicit": -1.5, "explicit": -3.0,
        "replace": -3.0, "cap": 7.5, "decay_per_day": 0.003,
        "minimal_active": 3.0,
    },
}


def calibrated_half_life(base):
    days = (base["minimal_active"] - ACTIVATION) / base["decay_per_day"]
    return round(days / math.log2(base["minimal_active"] / ACTIVATION), 1)


def policy_set(mode, *, scale=1.0, uniform=False):
    policies = {}
    for kind, base in BASE_POLICIES.items():
        selected = dict(base)
        if uniform:
            selected.update({
                "support": 1.0, "implicit": -1.0, "explicit": -2.0,
                "replace": -3.0, "cap": 7.5, "decay_per_day": 0.020,
            })
        selected["decay_mode"] = "linear" if mode == "linear" else "exponential"
        if mode == "exponential":
            selected["half_life"] = round(calibrated_half_life(BASE_POLICIES[kind]) * scale, 1)
        else:
            selected["decay_per_day"] = round(selected["decay_per_day"] * scale, 6)
        policies[kind] = selected
    return policies


def rule_initial(policy):
    if policy["decay_mode"] == "exponential":
        return round(ACTIVATION * (2 ** (RULE_MARGIN_DAYS / policy["half_life"])), 2)
    return round(ACTIVATION + RULE_MARGIN_DAYS * policy["decay_per_day"], 2)


def decayed(score, last_day, day, policy):
    if score <= 0 or last_day is None or day <= last_day:
        return float(score)
    if score < FLOOR:
        return float(score)
    elapsed = day - last_day
    if policy["decay_mode"] == "exponential":
        return max(FLOOR, float(score) * (0.5 ** (elapsed / policy["half_life"])))
    return max(FLOOR, float(score) - policy["decay_per_day"] * elapsed)


def delta(relation, strength, policy):
    if relation in ("new", "support"):
        return policy["support"]
    if relation == "replace":
        return policy["replace"]
    return policy["explicit"] if strength == "explicit" else policy["implicit"]


def score_at(events, checkpoint_day, kind, policies):
    policy = policies[kind]
    scores = {}
    for event in sorted(events, key=lambda item: (item["day"], item.get("memory", "A"))):
        if event["day"] > checkpoint_day:
            break
        memory = event.get("memory", "A")
        previous = scores.get(memory, (0.0, None))
        score = decayed(previous[0], previous[1], event["day"], policy)
        day = event["day"]
        if event.get("channel") == "rule":
            score = max(score, rule_initial(policy))
        else:
            score = max(MIN_SCORE, min(policy["cap"], score + delta(
                event["relation"], event.get("strength", "implicit"), policy,
            )))
        scores[memory] = (score, day)
    return {
        memory: decayed(score, last_day, checkpoint_day, policy)
        for memory, (score, last_day) in scores.items()
    }


def evaluate(scenarios, policies):
    stats = {
        "tp": 0, "fp": 0, "fn": 0, "exact": 0, "checkpoints": 0,
        "empty_checkpoints": 0, "false_activation": 0,
        "closed_total": 0, "closed_correct": 0,
        "kind_fp": {}, "kind_fn": {},
        "failures": [],
    }
    for scenario in scenarios:
        kind = scenario["kind"]
        selection = scenario.get("selection", "multi")
        for checkpoint in sorted(scenario["checkpoints"], key=lambda item: item["day"]):
            scores = score_at(scenario["events"], checkpoint["day"], kind, policies)
            active = [(memory, score) for memory, score in scores.items() if score >= ACTIVATION]
            if selection == "single":
                active.sort(key=lambda pair: (-pair[1], pair[0]))
                predicted = [active[0][0]] if active else []
                stats["closed_total"] += 1
                if set(predicted) == set(checkpoint["active"]):
                    stats["closed_correct"] += 1
            else:
                predicted = sorted(memory for memory, _ in active)
            expected = sorted(checkpoint["active"])
            predicted_set, expected_set = set(predicted), set(expected)
            stats["tp"] += len(predicted_set & expected_set)
            fp = len(predicted_set - expected_set)
            fn = len(expected_set - predicted_set)
            stats["fp"] += fp
            stats["fn"] += fn
            if fp:
                stats["kind_fp"][kind] = stats["kind_fp"].get(kind, 0) + fp
            if fn:
                stats["kind_fn"][kind] = stats["kind_fn"].get(kind, 0) + fn
            stats["checkpoints"] += 1
            if predicted_set == expected_set:
                stats["exact"] += 1
            else:
                stats["failures"].append({
                    "id": scenario["id"], "day": checkpoint["day"],
                    "expected": expected, "predicted": predicted,
                    "scores": {memory: round(score, 3) for memory, score in scores.items()},
                })
            if not expected_set:
                stats["empty_checkpoints"] += 1
                if predicted_set:
                    stats["false_activation"] += 1
    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "exact": f"{stats['exact']}/{stats['checkpoints']}",
        "exact_rate": round(stats["exact"] / stats["checkpoints"], 4) if stats["checkpoints"] else 0.0,
        "false_recall": stats["fp"],
        "missed_recall": stats["fn"],
        "false_activation": stats["false_activation"],
        "false_activation_rate": (
            round(stats["false_activation"] / stats["empty_checkpoints"], 4)
            if stats["empty_checkpoints"] else 0.0
        ),
        "closed_winner": f"{stats['closed_correct']}/{stats['closed_total']}",
        "kind_fp": stats["kind_fp"],
        "kind_fn": stats["kind_fn"],
        "failures": stats["failures"],
    }


def summarize_policies(policies):
    return {
        kind: {
            "decay_mode": policy["decay_mode"],
            "decay_per_day": policy.get("decay_per_day"),
            "half_life": policy.get("half_life"),
            "cap": policy["cap"],
            "rule_initial": rule_initial(policy),
        }
        for kind, policy in policies.items()
    }


def main():
    gold = json.loads(DATASET.read_text(encoding="utf-8"))
    scenarios = gold["scenarios"]
    calibration = [item for item in scenarios if item["split"] == "calibration"]
    holdout = [item for item in scenarios if item["split"] == "holdout"]
    candidates = {
        "linear_current": policy_set("linear"),
        "linear_uniform": policy_set("linear", uniform=True),
        "linear_decay_x2": policy_set("linear", scale=2.0),
        "linear_decay_half": policy_set("linear", scale=0.5),
        "exp_calibrated": policy_set("exponential"),
        "exp_faster_0.8": policy_set("exponential", scale=0.8),
        "exp_slower_1.25": policy_set("exponential", scale=1.25),
    }
    results = {}
    for name, policies in candidates.items():
        results[name] = {
            "policies": summarize_policies(policies),
            "all": evaluate(scenarios, policies),
            "calibration": evaluate(calibration, policies),
            "holdout": evaluate(holdout, policies),
        }
    output = {
        "dataset": str(DATASET),
        "scenario_count": len(scenarios),
        "calibration_count": len(calibration),
        "holdout_count": len(holdout),
        "results": results,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"scenarios={len(scenarios)} calibration={len(calibration)} holdout={len(holdout)}")
    print(f"{'candidate':20s} {'exact':>8s} {'P':>6s} {'R':>6s} {'FP':>3s} {'FN':>3s} {'falseAct':>8s} {'winner':>6s}")
    for name, payload in results.items():
        row = payload["all"]
        print(
            f"{name:20s} {row['exact']:>8s} {row['precision']:>6.3f} {row['recall']:>6.3f} "
            f"{row['false_recall']:>3d} {row['missed_recall']:>3d} "
            f"{row['false_activation']:>8d} {row['closed_winner']:>6s}"
        )
        print(" " * 20, "holdout", payload["holdout"]["exact"],
              "FP", payload["holdout"]["false_recall"], "FN", payload["holdout"]["missed_recall"])
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
