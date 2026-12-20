"""动态置信记忆离线对比实验。

对比：
A. 单一综合可信度（证据加减 + 时间衰减合并进分数）
B. 多指标（原始可信度 + 最近时间 + 一致性）

同时评估阈值/参数标定、同回合去重、助手回声过滤、高优先级回写门控。
"""

import itertools
import json
import random
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

DATASET = Path(__file__).parent / "新数据集" / "动态置信记忆实验-2026-12-17.jsonl"
RESULT_DIR = Path(__file__).parent / "结果" / "动态置信记忆"
RESULT_FILE = RESULT_DIR / "confidence_compare_summary.json"

IMPLICIT_CONTRADICT = -2.0
EXPLICIT_CONTRADICT = -3.0
MIN_SCORE = -10.0


def load_scenarios():
    with DATASET.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def delta_for(event, support_delta):
    relation = event["relation"]
    if relation in ("new", "support"):
        return support_delta
    if relation == "contradict":
        return EXPLICIT_CONTRADICT if event.get("strength") == "explicit" else IMPLICIT_CONTRADICT
    if relation == "replace":
        return EXPLICIT_CONTRADICT
    raise ValueError(relation)


def decay_score(score, days, params):
    if days <= 0:
        return float(score)
    if score <= 0:
        return float(score)
    if params["decay_mode"] == "exponential":
        return float(score) * (0.5 ** (days / params["half_life"]))
    return max(0.0, float(score) - params["decay_per_day"] * days)


def _accepted_events(events, *, dedup=True, ignore_non_user=True):
    accepted = []
    seen = set()
    for event in sorted(events, key=lambda item: item["day"]):
        if ignore_non_user and event.get("source", "user") != "user":
            continue
        key = (event["memory"], event["turn"])
        if dedup and key in seen:
            continue
        seen.add(key)
        accepted.append(event)
    return accepted


class SingleScoreState:
    def __init__(self, params):
        self.params = params
        self.items = defaultdict(lambda: {
            "score": 0.0, "last_day": None, "active": False,
            "supports": 0, "contradicts": 0,
        })

    def _decay_to(self, state, day):
        if state["last_day"] is None:
            state["last_day"] = day
            return state["score"]
        days = day - state["last_day"]
        decayed = decay_score(state["score"], days, self.params)
        state["score"] = decayed
        state["last_day"] = day
        if state["active"] and state["score"] < self.params["retention"]:
            state["active"] = False
        return state["score"]

    def advance(self, day):
        for state in self.items.values():
            if state["last_day"] is not None:
                self._decay_to(state, day)

    def apply(self, event):
        state = self.items[event["memory"]]
        self._decay_to(state, event["day"])
        state["score"] = max(MIN_SCORE, state["score"] + delta_for(event, self.params["support"]))
        if event["relation"] in ("new", "support"):
            state["supports"] += 1
        else:
            state["contradicts"] += 1
        if not state["active"] and state["score"] >= self.params["activation"]:
            state["active"] = True
        if state["active"] and state["score"] < self.params["retention"]:
            state["active"] = False

    def active_memories(self, kind):
        candidates = [
            (memory, state["score"])
            for memory, state in self.items.items()
            if state["active"] and state["score"] >= self.params["retention"]
        ]
        if not candidates:
            return []
        if kind == "closed":
            candidates.sort(key=lambda pair: (-pair[1], pair[0]))
            return [candidates[0][0]]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        return [memory for memory, _ in candidates]


class MultiMetricState:
    def __init__(self, params):
        self.params = params
        self.items = defaultdict(lambda: {
            "score": 0.0, "last_day": None, "supports": 0, "contradicts": 0,
        })

    def advance(self, day):
        return None

    def apply(self, event):
        state = self.items[event["memory"]]
        state["score"] = max(MIN_SCORE, state["score"] + delta_for(event, self.params["support"]))
        state["last_day"] = event["day"]
        if event["relation"] in ("new", "support"):
            state["supports"] += 1
        else:
            state["contradicts"] += 1

    def _metrics(self, state, day):
        days = max(0, day - state["last_day"]) if state["last_day"] is not None else 10**6
        recency = 0.5 ** (days / self.params["half_life"])
        total = state["supports"] + state["contradicts"]
        consistency = state["supports"] / total if total else 0.0
        return recency, consistency

    def active_memories(self, kind, day):
        candidates = []
        for memory, state in self.items.items():
            recency, consistency = self._metrics(state, day)
            if (
                state["score"] >= self.params["activation"]
                and recency >= self.params["min_recency"]
                and consistency >= self.params["min_consistency"]
            ):
                normalized = max(0.0, min(1.0, state["score"] / (self.params["activation"] * 2)))
                rank = 0.6 * normalized + 0.3 * recency + 0.1 * consistency
                candidates.append((memory, rank))
        if not candidates:
            return []
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        if kind == "closed":
            return [candidates[0][0]]
        return [memory for memory, _ in candidates]


def evaluate(scenarios, state_factory, *, dedup=True, ignore_non_user=True):
    tp = fp = fn = 0
    exact = 0
    checkpoints = 0
    empty_checkpoints = 0
    false_activation = 0
    closed_total = 0
    closed_correct = 0
    for scenario in scenarios:
        kind = scenario["kind"]
        state = state_factory()
        events = _accepted_events(
            scenario["events"], dedup=dedup, ignore_non_user=ignore_non_user,
        )
        event_index = 0
        memory_ids = sorted({event["memory"] for event in scenario["events"]})
        for checkpoint in sorted(scenario["checkpoints"], key=lambda item: item["day"]):
            day = checkpoint["day"]
            while event_index < len(events) and events[event_index]["day"] <= day:
                state.apply(events[event_index])
                event_index += 1
            state.advance(day)
            if isinstance(state, MultiMetricState):
                predicted = state.active_memories(kind, day)
            else:
                predicted = state.active_memories(kind)
            expected = list(checkpoint["active"])
            predicted_set, expected_set = set(predicted), set(expected)
            tp += len(predicted_set & expected_set)
            fp += len(predicted_set - expected_set)
            fn += len(expected_set - predicted_set)
            checkpoints += 1
            if predicted_set == expected_set:
                exact += 1
            if not expected_set:
                empty_checkpoints += 1
                if predicted_set:
                    false_activation += 1
            if kind == "closed":
                closed_total += 1
                if predicted_set == expected_set:
                    closed_correct += 1
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_rate": round(exact / checkpoints, 4) if checkpoints else 0.0,
        "exact_count": exact,
        "checkpoints": checkpoints,
        "false_activation_rate": round(false_activation / empty_checkpoints, 4) if empty_checkpoints else 0.0,
        "false_activation": false_activation,
        "closed_winner_accuracy": round(closed_correct / closed_total, 4) if closed_total else 1.0,
        "closed_correct": closed_correct,
        "closed_total": closed_total,
    }


def objective(metrics):
    return (
        metrics["f1"]
        + metrics["exact_rate"]
        + metrics["closed_winner_accuracy"]
        - 0.5 * metrics["false_activation_rate"]
    )


def grid_search(scenarios, split):
    calibration = [scenario for scenario in scenarios if scenario["split"] == split]
    single_linear_results = []
    for support, activation, decay, retention in itertools.product(
        (1.0, 1.2), (2.5, 3.0, 3.5), (0.01, 0.02, 0.03, 0.05, 0.08), (0.0, 0.5),
    ):
        params = {
            "decay_mode": "linear", "support": support, "activation": activation,
            "decay_per_day": decay, "retention": retention,
            "half_life": None,
        }
        metrics = evaluate(calibration, lambda: SingleScoreState(params))
        single_linear_results.append({
            "params": params, "metrics": metrics, "objective": round(objective(metrics), 4),
            "parameter_count": 4,
        })
    single_linear_results.sort(key=lambda row: (-row["objective"], row["metrics"]["false_activation"]))

    single_exponential_results = []
    for support, activation, half_life, retention in itertools.product(
        (1.0, 1.2), (2.5, 3.0, 3.5), (30, 60, 120, 240), (0.0, 0.3, 0.5, 0.8),
    ):
        params = {
            "decay_mode": "exponential", "support": support, "activation": activation,
            "decay_per_day": None, "retention": retention, "half_life": half_life,
        }
        metrics = evaluate(calibration, lambda: SingleScoreState(params))
        single_exponential_results.append({
            "params": params, "metrics": metrics, "objective": round(objective(metrics), 4),
            "parameter_count": 4,
        })
    single_exponential_results.sort(key=lambda row: (-row["objective"], row["metrics"]["false_activation"]))

    multi_results = []
    for support, activation, half_life, min_recency, min_consistency in itertools.product(
        (1.0, 1.2), (2.5, 3.0, 3.5), (60, 120, 240), (0.2, 0.35, 0.5), (0.4, 0.5, 0.6),
    ):
        params = {
            "support": support, "activation": activation,
            "half_life": half_life, "min_recency": min_recency,
            "min_consistency": min_consistency,
        }
        metrics = evaluate(calibration, lambda: MultiMetricState(params))
        multi_results.append({
            "params": params, "metrics": metrics, "objective": round(objective(metrics), 4),
            "parameter_count": 5,
        })
    multi_results.sort(key=lambda row: (-row["objective"], row["metrics"]["false_activation"]))
    return single_linear_results, single_exponential_results, multi_results


def ablation(scenarios, best_single):
    params = best_single["params"]
    factory = lambda: SingleScoreState(params)
    return {
        "single_score_full": evaluate(scenarios, factory, dedup=True, ignore_non_user=True),
        "no_turn_dedup": evaluate(scenarios, factory, dedup=False, ignore_non_user=True),
        "count_non_user_echo": evaluate(scenarios, factory, dedup=True, ignore_non_user=False),
    }


def feedback_shadow_experiment():
    cases = [
        {"id": "F01", "source": "user", "durable": True, "temporary": False, "relation": "contradict", "apply": True},
        {"id": "F02", "source": "user", "durable": True, "temporary": False, "relation": "new", "apply": False},
        {"id": "F03", "source": "user", "durable": False, "temporary": True, "relation": "contradict", "apply": False},
        {"id": "F04", "source": "assistant", "durable": False, "temporary": False, "relation": "contradict", "apply": False},
        {"id": "F05", "source": "summary", "durable": False, "temporary": False, "relation": "contradict", "apply": False},
        {"id": "F06", "source": "recall", "durable": False, "temporary": False, "relation": "support", "apply": False},
        {"id": "F07", "source": "user", "durable": True, "temporary": False, "relation": "contradict", "apply": True},
        {"id": "F08", "source": "user", "durable": False, "temporary": True, "relation": "contradict", "apply": False},
        {"id": "F09", "source": "user", "durable": True, "temporary": False, "relation": "contradict", "apply": True},
        {"id": "F10", "source": "assistant", "durable": False, "temporary": False, "relation": "contradict", "apply": False},
        {"id": "F11", "source": "user", "durable": True, "temporary": False, "relation": "contradict", "apply": True},
        {"id": "F12", "source": "summary", "durable": False, "temporary": False, "relation": "contradict", "apply": False},
    ]
    policies = {
        "no_writeback": lambda case: False,
        "all_context_contradict": lambda case: case["relation"] == "contradict",
        "user_raw_any_contradict": lambda case: case["source"] == "user" and case["relation"] == "contradict",
        "user_raw_durable_contradict": lambda case: (
            case["source"] == "user" and case["relation"] == "contradict"
            and case["durable"] and not case["temporary"]
        ),
    }
    results = {}
    for name, policy in policies.items():
        tp = fp = fn = 0
        for case in cases:
            predicted = bool(policy(case))
            expected = bool(case["apply"])
            if predicted and expected:
                tp += 1
            elif predicted and not expected:
                fp += 1
            elif not predicted and expected:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        results[name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
            "false_corrections": fp,
        }
    return results


def relation_noise_experiment(scenarios, best_single):
    holdout = [scenario for scenario in scenarios if scenario["split"] == "holdout"]
    params = best_single["params"]
    baseline = evaluate(holdout, lambda: SingleScoreState(params))
    result = {"oracle_relation": baseline, "noise_trials": []}
    for noise_rate in (0.0, 0.05, 0.1, 0.2):
        f1_values = []
        for seed in range(20):
            rng = random.Random(seed)
            perturbed = []
            for scenario in holdout:
                copy = deepcopy(scenario)
                for event in copy["events"]:
                    if event["relation"] in ("new", "support") and rng.random() < noise_rate:
                        event["relation"] = "contradict"
                        event["strength"] = "implicit"
                perturbed.append(copy)
            metrics = evaluate(perturbed, lambda: SingleScoreState(params))
            f1_values.append(metrics["f1"])
        result["noise_trials"].append({
            "false_contradiction_rate": noise_rate,
            "mean_f1": round(sum(f1_values) / len(f1_values), 4),
            "min_f1": round(min(f1_values), 4),
        })
    return result


def main():
    scenarios = load_scenarios()
    calibration = [scenario for scenario in scenarios if scenario["split"] == "calibration"]
    holdout = [scenario for scenario in scenarios if scenario["split"] == "holdout"]

    single_linear_grid, single_exponential_grid, multi_grid = grid_search(scenarios, "calibration")
    best_linear = single_linear_grid[0]
    best_exponential = single_exponential_grid[0]
    best_single = max(
        (best_linear, best_exponential),
        key=lambda row: (row["objective"], -row["metrics"]["false_activation"]),
    )
    best_multi = multi_grid[0]

    single_holdout = evaluate(holdout, lambda: SingleScoreState(best_single["params"]))
    linear_holdout = evaluate(holdout, lambda: SingleScoreState(best_linear["params"]))
    exponential_holdout = evaluate(holdout, lambda: SingleScoreState(best_exponential["params"]))
    multi_holdout = evaluate(holdout, lambda: MultiMetricState(best_multi["params"]))

    summary = {
        "dataset": str(DATASET),
        "scenario_count": len(scenarios),
        "calibration_count": len(calibration),
        "holdout_count": len(holdout),
        "single_score": {
            "selected_mode": best_single["params"]["decay_mode"],
            "best_calibration": best_single,
            "holdout": single_holdout,
            "parameter_count": 4,
            "linear": {
                "best_calibration": best_linear,
                "top_calibration": single_linear_grid[:5],
                "holdout": linear_holdout,
            },
            "exponential": {
                "best_calibration": best_exponential,
                "top_calibration": single_exponential_grid[:5],
                "holdout": exponential_holdout,
            },
        },
        "multi_metric": {
            "best_calibration": best_multi,
            "top_calibration": multi_grid[:5],
            "holdout": multi_holdout,
            "parameter_count": 5,
        },
        "ablation": ablation(scenarios, best_single),
        "feedback_shadow": feedback_shadow_experiment(),
        "relation_noise_sensitivity": relation_noise_experiment(scenarios, best_single),
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("single linear calib  :", best_linear["params"], best_linear["metrics"], "obj", best_linear["objective"])
    print("single linear holdout:", linear_holdout)
    print("single exp calib     :", best_exponential["params"], best_exponential["metrics"], "obj", best_exponential["objective"])
    print("single exp holdout   :", exponential_holdout)
    print("selected single mode :", best_single["params"]["decay_mode"])
    print("single selected holdout:", single_holdout)
    print("multi calibration best:", best_multi["params"], best_multi["metrics"], "obj", best_multi["objective"])
    print("multi holdout        :", multi_holdout)
    print("ablation:")
    for name, metrics in summary["ablation"].items():
        print(f"  {name:24s} f1={metrics['f1']} exact={metrics['exact_rate']} false={metrics['false_activation_rate']}")
    print("feedback shadow:")
    for name, metrics in summary["feedback_shadow"].items():
        print(f"  {name:28s} P={metrics['precision']} R={metrics['recall']} F1={metrics['f1']} fp={metrics['false_corrections']}")
    print("relation noise sensitivity:")
    for row in summary["relation_noise_sensitivity"]["noise_trials"]:
        print(f"  noise={row['false_contradiction_rate']:.2f} mean_f1={row['mean_f1']} min_f1={row['min_f1']}")
    print("saved:", RESULT_FILE)


if __name__ == "__main__":
    main()
