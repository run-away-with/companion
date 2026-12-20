"""生成置信度参数与生命周期独立金标（2026-12-20）。

场景只表达业务不变量：未达支持次数不激活、矛盾后不召回、规则写入约 31 天余量、
事实快出/偏好慢出、高频支持达到上限后仍应按时失活、间隔强化可维持、无证据弱提及不可复活。
不针对某一组参数生成期望值。
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent / "新数据集" / "置信度与生命周期-独立金标-2026-12-20.json"

TYPE_SPECS = {
    "personal_fact": {
        "supports": 2,
        "early_day": 10,
        "late_day": 60,
        "saturation_events": 8,
        "saturation_check_day": 300,
        "spaced_days": (0, 20, 40, 60),
        "recover_day": 60,
    },
    "user_profile": {
        "supports": 3,
        "early_day": 20,
        "late_day": 90,
        "saturation_events": 9,
        "saturation_check_day": 300,
        "spaced_days": (0, 30, 60, 90),
        "recover_day": 60,
    },
    "companionship_preference": {
        "supports": 4,
        "early_day": 60,
        "late_day": 160,
        "saturation_events": 10,
        "saturation_check_day": 480,
        "spaced_days": (0, 30, 60, 90, 120),
        "recover_day": 150,
    },
    "interaction_boundary": {
        "supports": 3,
        "early_day": 100,
        "late_day": 300,
        "saturation_events": 9,
        "saturation_check_day": 1200,
        "spaced_days": (0, 90, 180, 270),
        "recover_day": 200,
    },
}


def evidence(count, *, day=0, relation="support"):
    return [
        {
            "day": day, "memory": "A",
            "relation": "new" if index == 0 else relation,
            "strength": "implicit", "channel": "model",
        }
        for index in range(count)
    ]


def build_scenarios():
    scenarios = []
    for kind, spec in TYPE_SPECS.items():
        prefix = kind
        count = spec["supports"]

        scenarios.append({
            "id": f"{prefix}-weak-single",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "单次模型提及未达阈值，不进入召回",
            "events": evidence(1),
            "checkpoints": [{"day": 0, "active": []}],
        })
        scenarios.append({
            "id": f"{prefix}-accumulate",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "累计足够支持后激活",
            "events": evidence(count),
            "checkpoints": [{"day": 0, "active": ["A"]}],
        })
        scenarios.append({
            "id": f"{prefix}-explicit-contradict",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "激活后显式矛盾，检查点不再召回",
            "events": evidence(count) + [{
                "day": 10, "memory": "A", "relation": "contradict",
                "strength": "explicit", "channel": "model",
            }],
            "checkpoints": [{"day": 10, "active": []}],
        })
        scenarios.append({
            "id": f"{prefix}-implicit-contradict",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "激活后隐式矛盾，检查点不再召回",
            "events": evidence(count) + [{
                "day": 10, "memory": "A", "relation": "contradict",
                "strength": "implicit", "channel": "model",
            }],
            "checkpoints": [{"day": 10, "active": []}],
        })
        scenarios.append({
            "id": f"{prefix}-rule-margin",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "规则正向写入约 31 天余量：第 25 天可用，第 40 天失活",
            "events": [{
                "day": 0, "memory": "A", "relation": "new",
                "strength": "implicit", "channel": "rule",
            }],
            "checkpoints": [
                {"day": 25, "active": ["A"]},
                {"day": 40, "active": []},
            ],
        })
        scenarios.append({
            "id": f"{prefix}-normal-fade",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "正常激活后按类型节奏失活：早段召回、长尾不再召回",
            "events": evidence(count),
            "checkpoints": [
                {"day": spec["early_day"], "active": ["A"]},
                {"day": spec["late_day"], "active": []},
            ],
        })
        scenarios.append({
            "id": f"{prefix}-saturated-stale",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "短时间高频支持达到上限，长期无新证据后不应仍被召回",
            "events": evidence(spec["saturation_events"]),
            "checkpoints": [{"day": spec["saturation_check_day"], "active": []}],
        })
        scenarios.append({
            "id": f"{prefix}-spaced-reinforce",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "按合理间隔持续强化，检查点保持召回",
            "events": [
                {
                    "day": day, "memory": "A",
                    "relation": "new" if index == 0 else "support",
                    "strength": "implicit", "channel": "model",
                }
                for index, day in enumerate(spec["spaced_days"])
            ],
            "checkpoints": [{"day": spec["spaced_days"][-1], "active": ["A"]}],
        })
        scenarios.append({
            "id": f"{prefix}-recover-after-fade",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "失活后重新出现一次明确支持，可恢复召回",
            "events": evidence(count) + [{
                "day": spec["recover_day"], "memory": "A", "relation": "support",
                "strength": "implicit", "channel": "model",
            }],
            "checkpoints": [{"day": spec["recover_day"], "active": ["A"]}],
        })
        scenarios.append({
            "id": f"{prefix}-floor-weak-revive",
            "split": "calibration" if kind in ("personal_fact", "companionship_preference") else "holdout",
            "kind": kind,
            "description": "长时间后仅一次弱支持，衰减下限不应让候选被轻易推回阈值",
            "events": evidence(1) + [{
                "day": 300, "memory": "A", "relation": "support",
                "strength": "implicit", "channel": "model",
            }],
            "checkpoints": [{"day": 300, "active": []}],
        })

    scenarios.append({
        "id": "preference-winner-highest-score",
        "split": "holdout",
        "kind": "companionship_preference",
        "selection": "single",
        "description": "单值偏好槽内，多个候选均激活时选当前分数最高者",
        "events": (
            [{
                "day": 0, "memory": "A", "relation": "new" if index == 0 else "support",
                "strength": "implicit", "channel": "model",
            } for index in range(4)]
            + [{
                "day": 0, "memory": "B", "relation": "new" if index == 0 else "support",
                "strength": "implicit", "channel": "model",
            } for index in range(5)]
        ),
        "checkpoints": [{"day": 0, "active": ["B"]}],
    })
    return {
        "note": "独立于历史 动态置信记忆实验 数据集；覆盖 4 类记忆的激活、矛盾、规则余量、衰减、饱和失活、间隔强化与恢复。split 仅用于结果分组，不参与调参。",
        "created_at": "2026-12-20",
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data = build_scenarios()
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("scenarios:", len(data["scenarios"]), "saved:", OUTPUT)
