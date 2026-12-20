"""Evaluate deterministic synonym/cue expansion against an independent natural-expression gold set."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app import memory_repository as memories  # noqa: E402
from app.memory import MemoryService  # noqa: E402
from app.memory_content import validate_payload  # noqa: E402
from app.memory_types.base import bigram_overlap  # noqa: E402
from app.profile import INTEREST_CUES, interest_topics  # noqa: E402
from app.storage import Storage, timestamp  # noqa: E402

GOLD = ROOT / "新数据集" / "召回线索与同义扩展-独立金标-2026-12-20.json"
OUT = ROOT / "结果" / "记忆重构验收" / "召回线索与同义扩展-对照.json"

LEGACY_INTEREST_CUES = {
    "art_design": ("画画", "绘画", "设计", "艺术"),
    "career_development": ("职业", "求职", "面试", "换工作"),
    "film_animation": ("电影", "影视", "动漫", "动画", "追剧"),
    "games": ("游戏", "手游"),
    "music": ("音乐", "唱歌", "乐器", "听歌", "演唱会", "钢琴", "吉他"),
    "pets": ("宠物", "小猫", "小狗", "养猫", "养狗"),
    "programming_technology": ("编程", "代码", "写程序", "技术"),
    "reading_writing": ("阅读", "读书", "写作", "小说"),
    "social": ("社交", "聚会", "交朋友"),
    "sports_fitness": ("运动", "健身", "跑步", "篮球", "足球"),
    "study_exam": ("学习", "考试", "复习", "备考"),
    "travel_outdoor": ("旅行", "旅游", "户外", "露营", "徒步"),
}
LEGACY_ADVICE_CUE = re.compile(
    r"建议|意见|方案|方法|指导|该不该|要不要|选哪个|怎么选|利弊|你觉得我|怎么处理|如何解决|该选|分析一下"
)
LEGACY_EMOTION_CUE = re.compile(
    r"难过|伤心|委屈|想哭|难受|崩溃|压力|焦虑|紧张|害怕|孤独|寂寞|心情不好|好累|很累|"
    r"安慰|共情|理解我|倾听|陪我|心事|烦躁|低落|失落|沮丧|疲惫|心疼|被骂|催婚|好烦|很烦"
)


def topics_from(cues, text):
    value = normalize("NFKC", text).casefold()
    return {
        label for label, terms in cues.items()
        if any(normalize("NFKC", term).casefold() in value for term in terms)
    }


class Bank:
    def __init__(self, spec, directory):
        self.storage = Storage(Path(directory) / "cue-gold.sqlite3")
        self.storage.initialize()
        self.boundary_ids = {}
        self.boundary_order = []
        self.boundary_score_rows = []
        self._load(spec["bank"])
        self.session = self.storage.create_session()["id"]

    def _record(self, db, kind, payload, *, score=3.5, updated_at=None):
        payload = validate_payload(kind, payload)
        item_id = memories._record(db, kind, payload, updated_at or timestamp(), scope="global")
        db.execute(
            "INSERT INTO memory_confidence(memory_id, score, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(memory_id) DO UPDATE SET score=excluded.score, updated_at=excluded.updated_at",
            (item_id, score, updated_at or timestamp()),
        )
        return item_id

    def _load(self, bank):
        now = datetime.now(timezone.utc)
        with self.storage.connect(write=True) as db:
            for label in bank["interests"]:
                self._record(
                    db, "user_profile", {"dimension": "interests", "value": label}, score=3.6,
                )
            for pref in bank["preferences"]:
                self._record(
                    db, "companionship_preference",
                    {"preference_type": pref["subtype"], "preference_value": pref["value"]},
                    score=3.8,
                )
            for boundary in bank["boundaries"]:
                payload = {
                    "boundary_type": boundary["boundary_type"],
                    "boundary_value": boundary["boundary_value"],
                }
                if boundary.get("topic_key"):
                    payload["topic_key"] = boundary["topic_key"]
                updated = (now - timedelta(days=boundary.get("days_ago", 0))).isoformat()
                item_id = self._record(
                    db, "interaction_boundary", payload, score=3.5, updated_at=updated,
                )
                self.boundary_ids[item_id] = boundary["key"]
                self.boundary_order.append((item_id, updated))
                self.boundary_score_rows.append((
                    boundary["key"], boundary["boundary_type"],
                    boundary.get("topic_key") or boundary["boundary_value"], updated,
                ))
        self.boundary_order.sort(key=lambda item: item[1], reverse=True)


def score_group(cases, predicted, *, boundary=False):
    if boundary:
        hits = sum(case["expected"] in predicted[case["id"]][:5] for case in cases)
        ranks = {}
        for case in cases:
            found = predicted[case["id"]]
            ranks[case["id"]] = found.index(case["expected"]) + 1 if case["expected"] in found else None
        return {"target_in_top5": f"{hits}/{len(cases)}", "ranks": ranks}
    tp = fp = fn = exact = 0
    details = {}
    for case in cases:
        expected = set(case["expected"])
        got = set(predicted[case["id"]])
        hit = len(expected & got)
        tp += hit
        fp += len(got - expected)
        fn += len(expected - got)
        exact += int(expected == got)
        if expected != got:
            details[case["id"]] = {"query": case["query"], "expected": sorted(expected), "got": sorted(got)}
    negative_fp = sum(
        len(predicted[case["id"]]) for case in cases if not case["expected"]
    )
    return {
        "precision": round(tp / max(1, tp + fp), 3),
        "recall": round(tp / max(1, tp + fn), 3),
        "exact": f"{exact}/{len(cases)}",
        "negative_fp": negative_fp,
        "mismatches": details,
    }


def run_stage(gold, bank, legacy):
    cases = gold["cases"]
    interest = {}
    preference = {}
    boundary = {}
    service = MemoryService(bank.storage)
    for case in cases:
        group, case_id, query = case["group"], case["id"], case["query"]
        if group == "interest":
            if legacy:
                interest[case_id] = topics_from(LEGACY_INTEREST_CUES, query)
            else:
                interest[case_id] = interest_topics(query)
        elif group == "preference":
            if legacy:
                preference[case_id] = set()
                if LEGACY_ADVICE_CUE.search(query):
                    preference[case_id].add("advice_style")
                if LEGACY_EMOTION_CUE.search(query):
                    preference[case_id].add("emotional_support")
            else:
                rows = service.recall_memories(bank.session, query, [])
                preference[case_id] = {
                    row.get("preference_type") for row in rows
                    if row.get("kind") == "companionship_preference"
                    and row.get("preference_type") in ("advice_style", "emotional_support")
                }
        elif group == "boundary":
            if legacy:
                normalized = normalize("NFKC", query).casefold()
                scored = []
                for key, boundary_type, topic, updated in bank.boundary_score_rows:
                    if boundary_type == "topic_restriction":
                        mentioned = bool(topic) and normalize("NFKC", topic).casefold() in normalized
                        score = 1.0 if mentioned else 0.30 + 0.20 * bigram_overlap(normalized, topic)
                    else:
                        score = 0.35 + 0.25 * bigram_overlap(normalized, topic)
                    scored.append((score, updated, key))
                scored.sort(reverse=True)
                boundary[case_id] = [key for _, _, key in scored[:5]]
            else:
                rows = service.recall_memories(bank.session, query, [])
                boundary[case_id] = [
                    bank.boundary_ids[row["memory_id"]] for row in rows
                    if row.get("kind") == "interaction_boundary" and row.get("memory_id") in bank.boundary_ids
                ]
    return {
        "interest": score_group([c for c in cases if c["group"] == "interest"], interest),
        "preference": score_group([c for c in cases if c["group"] == "preference"], preference),
        "boundary": score_group([c for c in cases if c["group"] == "boundary"], boundary, boundary=True),
    }


def main():
    gold = json.loads(GOLD.read_text())
    results = {}
    with TemporaryDirectory() as directory:
        bank = Bank(gold, directory)
        results["before_optimization"] = run_stage(gold, bank, legacy=True)
        results["after_optimization"] = run_stage(gold, bank, legacy=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("interest cue labels:", len(INTEREST_CUES))


if __name__ == "__main__":
    main()
