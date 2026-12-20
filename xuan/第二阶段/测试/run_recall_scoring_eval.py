"""Compare current recall scoring/budget rules with deterministic candidates.

The gold set is independent of the earlier 20-fact and 25-open-scope samples.
Run with the project virtualenv:
    ../companion_web/.venv/bin/python run_recall_scoring_eval.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
sys_path = str(ROOT.parent / "companion_web")
import sys
sys.path.insert(0, sys_path)

from app import memory_repository as memories  # noqa: E402
from app.contracts import ModelRequest  # noqa: E402
from app.memory import (  # noqa: E402
    FOLLOW_UP, MemoryService, explicit_length_request, scene_of,
)
from app.memory_content import validate_payload  # noqa: E402
from app.memory_types import get_type  # noqa: E402
from app.memory_types.base import (  # noqa: E402
    RECALL_STOP_CHARS, RecallContext, bigram_overlap, recall_relevance,
)
from app.persona import load_persona  # noqa: E402
from app.profile import PROFILE_LABELS, interest_topics  # noqa: E402
from app.providers.exp029 import Exp029Provider, load_memory_tokenizer  # noqa: E402
import app.providers.exp029 as exp029  # noqa: E402
from app.providers.exp029_prompt import memory_lines  # noqa: E402
from app.storage import Storage, timestamp  # noqa: E402

GOLD = ROOT / "新数据集" / "召回评分与预算-独立金标-2026-12-20.json"
OUT = ROOT / "结果" / "记忆重构验收" / "召回评分与预算-对照.json"

GENERIC_WORDS = tuple(sorted({
    "准备", "喜欢", "最近", "今天", "明天", "觉得", "知道", "想要", "希望", "可以",
    "一个", "一下", "什么", "怎么", "时候", "现在", "已经", "还是", "然后", "因为",
    "所以", "但是", "如果", "真的", "告诉", "不是", "没有", "就是", "有点", "比较",
    "感觉", "东西", "事情", "帮忙", "帮我", "看看", "适合", "应该", "需要", "打算",
    "正在", "开始", "继续", "一直", "平时", "经常", "周末", "每天", "以后",
    "之前", "以前", "刚才", "前面", "提到", "提过", "说过", "我说", "还记得", "记得",
    "多少", "哪个", "哪里", "我们", "你们", "他们", "我的", "你的", "他的", "项目",
}, key=len, reverse=True))

PREFERENCE_KINDS = frozenset((
    "strategy_preference", "communication_style", "advice_style", "emotional_support",
))

ADVICE_CUE = re.compile(
    r"建议|意见|方案|方法|指导|该不该|要不要|选哪个|怎么选|利弊|你觉得我|怎么处理|如何解决|该选|分析一下"
)
EMOTION_CUE = re.compile(
    r"难过|伤心|委屈|想哭|难受|崩溃|压力|焦虑|紧张|害怕|孤独|寂寞|心情不好|好累|很累|"
    r"安慰|共情|理解我|倾听|陪我|心事|烦躁|低落|失落|沮丧|疲惫|心疼|被骂|催婚|好烦|很烦"
)


def clean_content(text):
    value = normalize("NFKC", text or "").casefold()
    for word in GENERIC_WORDS:
        value = value.replace(word, " ")
    return "".join(
        char for char in value if char.isalnum() and char not in RECALL_STOP_CHARS
    )


def content_bigrams(text):
    value = clean_content(text)
    return set(zip(value, value[1:]))


def filtered_features(value, terms, context):
    terms = {term.casefold() for term in terms if len(term) > 1}
    terms.add(normalize("NFKC", value).casefold())
    matched = [term for term in terms if term in context.contextual]
    keywords = any(term in context.current for term in matched)
    context_match = bool(matched) and not keywords and context.contextual != context.current
    value_chars = set(clean_content(value))
    query_chars = set(clean_content(context.contextual))
    current_chars = set(clean_content(context.current))
    shared_chars = value_chars & query_chars
    char_cov = len(shared_chars) / len(query_chars) if query_chars else 0.0
    char_jac = (
        len(shared_chars) / len(value_chars | query_chars)
        if value_chars and query_chars else 0.0
    )
    value_bg = content_bigrams(value)
    query_bg = content_bigrams(context.contextual)
    current_bg = content_bigrams(context.current)
    shared_bg = value_bg & query_bg
    bg_cov = (
        len(shared_bg) / min(len(value_bg), len(query_bg))
        if value_bg and query_bg else 0.0
    )
    shared_current_bg = value_bg & current_bg
    return {
        "matched": matched,
        "keywords": keywords,
        "context": context_match,
        "char_cov": char_cov,
        "char_jac": char_jac,
        "bg_cov": bg_cov,
        "shared_bg": len(shared_bg),
        "shared_current_bg": len(shared_current_bg),
    }


def fact_admitted(features):
    return bool(
        features["keywords"] or features["context"]
        or features["shared_bg"] >= 1
        or (features["char_cov"] >= 0.5 and features["char_jac"] >= 0.15)
    )


def fact_score(features):
    return (
        0.15 + 0.40 * int(features["keywords"]) + 0.20 * int(features["context"])
        + 0.30 * features["bg_cov"] + 0.15 * features["char_cov"]
    )


def legacy_relevance(value, terms, context):
    """改造前的 recall_relevance：不区分通用词，char/bigram 用 Jaccard。"""
    terms = {term.casefold() for term in terms if len(term) > 1}
    terms.add(normalize("NFKC", value).casefold())
    matched = [term for term in terms if term in context.contextual]
    keywords = any(term in context.current for term in matched)
    context_match = bool(matched) and not keywords and context.contextual != context.current
    value_chars = {
        char for char in value.casefold()
        if char not in RECALL_STOP_CHARS and not char.isspace()
    }
    query_chars = {
        char for char in context.contextual
        if char not in RECALL_STOP_CHARS and not char.isspace()
    }
    char_match = (
        len(value_chars & query_chars) / len(value_chars | query_chars)
        if value_chars and query_chars else 0.0
    )

    def bigrams(text):
        chars = [
            char for char in normalize("NFKC", text).casefold()
            if char not in RECALL_STOP_CHARS and not char.isspace()
        ]
        return set(zip(chars, chars[1:]))

    a, b = bigrams(context.current), bigrams(value)
    bigram = len(a & b) / len(a | b) if a and b else 0.0
    return {
        "matched": matched, "keywords": keywords, "context": context_match,
        "char_match": char_match, "bigram": bigram,
    }


class Bank:
    def __init__(self, spec, directory):
        self.spec = spec
        self.directory = directory
        self.storage = Storage(Path(directory) / "recall-gold.sqlite3")
        self.storage.initialize()
        self.ids = {}
        self.fact_by_id = {}
        self.fact_by_key = {}
        self.profile_by_id = {}
        self.profile_by_key = {}
        self.pref_by_id = {}
        self.pref_by_key = {}
        self.boundary_by_id = {}
        self.boundary_by_key = {}
        self._load()
        self.session = self.storage.create_session()["id"]

    def _add(self, db, kind, payload, *, key=None, scope="global", terms=(), score=3.5,
             updated_at=None):
        payload = get_type(kind).validate_payload(payload)
        item_id = memories._record(db, kind, payload, updated_at or timestamp(), scope=scope)
        db.execute(
            "INSERT INTO memory_confidence(memory_id, score, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(memory_id) DO UPDATE SET score=excluded.score, updated_at=excluded.updated_at",
            (item_id, score, updated_at or timestamp()),
        )
        if terms:
            db.execute(
                "UPDATE memory_items SET retrieval_terms=? WHERE memory_id=?",
                (json.dumps(list(terms), ensure_ascii=False), item_id),
            )
        if key:
            self.ids[key] = item_id
        return item_id

    def _load(self):
        bank = self.spec["bank"]
        now = datetime.now(timezone.utc)
        with self.storage.connect(write=True) as db:
            for fact in bank["facts"]:
                item_id = self._add(
                    db, "personal_fact",
                    {"subtype": "general", "fact_value": fact["value"]},
                    key=fact["key"], terms=fact.get("terms", ()), score=3.4,
                )
                self.fact_by_id[item_id] = fact["key"]
                self.fact_by_key[fact["key"]] = item_id
            for index, profile in enumerate(bank["profile"]):
                # 让匹配标签故意更旧，验证选取是看相关性而不是快照顺序。
                label = profile["label"]
                old = (label in ("introverted", "direct"))
                updated = (now - timedelta(days=20 if old else 1 + index * 0.1)).isoformat()
                item_id = self._add(
                    db, "user_profile",
                    {"dimension": profile["dimension"], "value": label},
                    key=(profile["dimension"], label), score=3.0 if old else 3.6,
                    updated_at=updated,
                )
                self.profile_by_id[item_id] = (profile["dimension"], label)
                self.profile_by_key[(profile["dimension"], label)] = item_id
            nickname_id = self._add(
                db, "personal_fact",
                {"subtype": "nickname", "fact_value": bank["nickname"]},
                key="nickname", score=3.6,
            )
            self.fact_by_id[nickname_id] = "nickname"
            self.fact_by_key["nickname"] = nickname_id
            pref_scores = {
                "strategy_preference": 4.0, "communication_style": 3.5,
                "advice_style": 3.8, "emotional_support": 3.6,
            }
            for index, pref in enumerate(bank["preferences"]):
                subtype, value, scope = pref["subtype"], pref["value"], pref.get("scope", "global")
                key = subtype if scope == "global" else f"{subtype}@{scope}"
                item_id = self._add(
                    db, subtype,
                    {"preference_value": value},
                    key=key, scope=scope, score=pref_scores.get(subtype, 3.5),
                    updated_at=(now - timedelta(days=index * 0.1)).isoformat(),
                )
                self.pref_by_id[item_id] = key
                self.pref_by_key[key] = item_id
            for index, boundary in enumerate(bank["boundaries"]):
                # B1 最旧，快照倒序取 5 条时会先丢掉它。
                updated = (now - timedelta(days=10 - index)).isoformat()
                payload = {
                    "boundary_type": boundary["boundary_type"],
                    "boundary_value": boundary["boundary_value"],
                }
                if boundary.get("topic_key"):
                    payload["topic_key"] = boundary["topic_key"]
                item_id = self._add(
                    db, "interaction_boundary", payload, key=boundary["key"],
                    score=3.5 if boundary["key"] != "B1" else 3.0, updated_at=updated,
                )
                self.boundary_by_id[item_id] = boundary["key"]
                self.boundary_by_key[boundary["key"]] = item_id


def make_context(user_text, recent_messages):
    topics = interest_topics(user_text)
    topic_text = user_text
    if FOLLOW_UP.match(user_text.strip()):
        previous = next((message["text"] for message in reversed(recent_messages)
                         if message["role"] == "user"), "")
        topic_text += " " + previous
        if not topics:
            topics = interest_topics(previous)
    scope = scene_of(user_text)
    if scope is None and topic_text != user_text:
        scope = scene_of(previous)
    return RecallContext(
        session_id="gold-session",
        scope=scope,
        topics=frozenset(topics),
        current=normalize("NFKC", user_text).casefold(),
        contextual=normalize("NFKC", topic_text).casefold(),
        current_length=explicit_length_request(user_text),
    )


def candidate_recall(bank, user_text, recent_messages, *, profile_cap=2,
                     profile_mode="ranked_low", profile_total_cap=None,
                     pref_mode="gated", boundary_mode="ranked",
                     fact_mode="filtered", total_limit=12, fact_limit=3):
    context = make_context(user_text, recent_messages)
    rows = bank.storage.active_recall_snapshot()
    profile_rows = [
        {
            "dimension": row["payload"]["dimension"], "label": row["payload"]["value"],
            "status": "confirmed", "kind": "profile", "memory_id": row["id"],
            **{key: row[key] for key in ("source_turn_id", "source_session_id", "updated_at", "confidence")},
        }
        for row in rows if row["kind"] == "user_profile"
    ]
    generic = [row for row in rows if row["kind"] != "user_profile"]

    selected = []
    profile_type = get_type("user_profile")
    fact_type = get_type("personal_fact")
    boundary_type = get_type("interaction_boundary")

    # profile selection
    if profile_mode == "legacy":
        counts = {}
        for row in profile_rows:
            dimension, label = row["dimension"], row["label"]
            if counts.get(dimension, 0) >= 3:
                continue
            if dimension == "interests" and label not in context.topics:
                continue
            entry = {**row, "kind": "profile", "value": label}
            score = 0.35 + 0.30 * bigram_overlap(context.current, label)
            selected.append((entry, score))
            counts[dimension] = counts.get(dimension, 0) + 1
    else:
        scored_by_dim = {}
        for row in profile_rows:
            dimension, label = row["dimension"], row["label"]
            if dimension == "interests":
                if label not in context.topics:
                    continue
                score = 0.45 + 0.05 * bigram_overlap(context.current, label)
            else:
                display = PROFILE_LABELS[dimension].get(label, label)
                in_query = display.casefold() in context.contextual
                score = (
                    0.18 + (0.35 if in_query else 0.0)
                    + 0.10 * bigram_overlap(context.current, display)
                    + 0.15 * min(row.get("confidence", 0.0), 5.0) / 5.0
                )
            entry = {**row, "kind": "profile", "value": label}
            scored_by_dim.setdefault(dimension, []).append((score, row, entry))
        chosen = []
        for dimension in ("personality_traits", "interests", "style"):
            items = sorted(
                scored_by_dim.get(dimension, []),
                key=lambda item: (
                    -item[0], -item[1].get("confidence", 0.0),
                    "".join(reversed(item[1].get("updated_at") or "")),
                ),
            )
            chosen.extend(items[:profile_cap])
        if profile_total_cap is not None:
            chosen = sorted(chosen, key=lambda item: -item[0])[:profile_total_cap]
        selected.extend((entry, score) for score, _, entry in chosen)

    # fact selection
    if fact_mode == "legacy":
        nickname_winners = {}
        for row in generic:
            payload = row["payload"]
            if row["kind"] != "personal_fact" or payload.get("subtype") != "nickname":
                continue
            slot = row.get("scope_key") or "global"
            best = nickname_winners.get(slot)
            if best is None or (row.get("confidence", 0.0), row.get("updated_at", "")) > (
                    best.get("confidence", 0.0), best.get("updated_at", "")):
                nickname_winners[slot] = row
        for row in generic:
            if row["kind"] != "personal_fact":
                continue
            payload = row["payload"]
            subtype = payload.get("subtype", "general")
            if subtype == "nickname" and nickname_winners.get(row.get("scope_key") or "global") is not row:
                continue
            entry = {
                "kind": "personal_fact", **payload, "memory_id": row["id"],
                "confidence": row["confidence"], "updated_at": row["updated_at"],
            }
            if subtype == "nickname":
                entry["semantic"] = "nickname"
            if row.get("source_session_id") == context.session_id:
                entry["source_turn_id"] = row.get("source_turn_id")
            value = payload["fact_value"]
            if subtype == "nickname":
                score = 0.35 + 0.30 * bigram_overlap(context.current, value)
                selected.append((entry, score))
                continue
            features = legacy_relevance(value, row.get("terms", ()), context)
            if not (features["keywords"] or features["matched"]
                    or features["bigram"] >= 0.1 or features["char_match"] >= 0.15):
                continue
            score = (
                0.15 + 0.35 * int(features["keywords"]) + 0.30 * features["bigram"]
                + 0.25 * features["char_match"] + 0.20 * int(features["context"])
            )
            selected.append((entry, score))
    else:
        nickname_winners = {}
        for row in generic:
            payload = row["payload"]
            if row["kind"] != "personal_fact" or payload.get("subtype") != "nickname":
                continue
            slot = row.get("scope_key") or "global"
            best = nickname_winners.get(slot)
            if best is None or (row.get("confidence", 0.0), row.get("updated_at", "")) > (
                    best.get("confidence", 0.0), best.get("updated_at", "")):
                nickname_winners[slot] = row
        for row in generic:
            if row["kind"] != "personal_fact":
                continue
            payload = row["payload"]
            subtype = payload.get("subtype", "general")
            if subtype == "nickname" and nickname_winners.get(row.get("scope_key") or "global") is not row:
                continue
            entry = {
                "kind": "personal_fact", **payload, "memory_id": row["id"],
                "confidence": row["confidence"], "updated_at": row["updated_at"],
            }
            if subtype == "nickname":
                entry["semantic"] = "nickname"
            if row.get("source_session_id") == context.session_id:
                entry["source_turn_id"] = row.get("source_turn_id")
            value = payload["fact_value"]
            if subtype == "nickname":
                score = 0.35 + 0.30 * bigram_overlap(context.current, value)
                selected.append((entry, score))
                continue
            features = filtered_features(value, row.get("terms", ()), context)
            if not fact_admitted(features):
                continue
            selected.append((entry, fact_score(features)))

    # preference selection (stage16: four independent preference kinds)
    strategy_winners = {}
    length_global = length_scoped = None
    length_values = ("brief", "detailed")
    pref_winners = {}
    for row in generic:
        kind = row["kind"]
        if kind not in PREFERENCE_KINDS:
            continue
        payload = row["payload"]
        value = payload.get("preference_value")
        scope = row.get("scope_key") or "global"
        if kind == "strategy_preference":
            if scope != "global" or value not in ("listen", "reflect", "next_step"):
                continue
            best = strategy_winners.get("global")
            if best is None or (row.get("confidence", 0.0), row.get("updated_at", "")) > (
                    best.get("confidence", 0.0), best.get("updated_at", "")):
                strategy_winners["global"] = row
        elif kind == "communication_style" and value in length_values:
            if context.current_length:
                continue
            if scope == "global":
                if length_global is None or (row.get("confidence", 0.0), row.get("updated_at", "")) > (
                        length_global.get("confidence", 0.0), length_global.get("updated_at", "")):
                    length_global = row
            elif scope == context.scope:
                if length_scoped is None or (row.get("confidence", 0.0), row.get("updated_at", "")) > (
                        length_scoped.get("confidence", 0.0), length_scoped.get("updated_at", "")):
                    length_scoped = row
        elif kind in ("advice_style", "emotional_support") and value:
            slot = (kind, scope)
            best = pref_winners.get(slot)
            if best is None or (row.get("confidence", 0.0), row.get("updated_at", "")) > (
                    best.get("confidence", 0.0), best.get("updated_at", "")):
                pref_winners[slot] = row

    def pref_entry(row):
        value = str((row.get("payload") or {}).get("preference_value", ""))
        return {
            "kind": row["kind"], "preference_value": value, "value": value,
            "memory_id": row["id"], "confidence": row["confidence"],
            "updated_at": row["updated_at"],
        }

    def pref_score(row, *, legacy):
        value = str((row.get("payload") or {}).get("preference_value", ""))
        if legacy:
            features = legacy_relevance(value, row.get("terms", ()), context)
            score = (
                0.15 + 0.35 * int(features["keywords"]) + 0.30 * features["bigram"]
                + 0.25 * features["char_match"] + 0.20 * int(features["context"])
            )
        else:
            features = filtered_features(value, row.get("terms", ()), context)
            score = (
                0.15 + 0.35 * int(features["keywords"]) + 0.30 * features["bg_cov"]
                + 0.15 * features["char_cov"] + 0.20 * int(features["context"])
            )
        return pref_entry(row), score

    if strategy_winners:
        selected.append((pref_entry(strategy_winners["global"]), 0.35))
    chosen_length = length_scoped if length_scoped is not None else length_global
    if chosen_length is not None:
        selected.append(pref_score(chosen_length, legacy=pref_mode == "legacy"))
    for row in pref_winners.values():
        cue = (ADVICE_CUE if row["kind"] == "advice_style" else EMOTION_CUE).search(context.current)
        if pref_mode == "legacy":
            selected.append(pref_score(row, legacy=True))
            continue
        features = filtered_features(
            str(row["payload"].get("preference_value", "")), row.get("terms", ()), context)
        lexical = bool(features["keywords"] or features["shared_bg"] >= 1 or features["char_cov"] >= 0.5)
        if not (cue or lexical):
            continue
        entry, score = pref_score(row, legacy=False)
        selected.append((entry, score + (0.15 if cue else 0.0)))

    # boundary selection
    if boundary_mode == "legacy":
        boundaries = []
        for row in generic:
            if row["kind"] != "interaction_boundary":
                continue
            entry = {
                "kind": "interaction_boundary", **row["payload"], "memory_id": row["id"],
                "confidence": row["confidence"], "updated_at": row["updated_at"],
            }
            boundaries.append((entry, 0.35))
            if len(boundaries) >= boundary_type.recall_max_items:
                break
    else:
        scored = []
        for row in generic:
            if row["kind"] != "interaction_boundary":
                continue
            entry = {
                "kind": "interaction_boundary", **row["payload"], "memory_id": row["id"],
                "confidence": row["confidence"], "updated_at": row["updated_at"],
            }
            topic = row["payload"].get("topic_key") or row["payload"].get("boundary_value", "")
            if row["payload"].get("boundary_type") == "topic_restriction":
                mentioned = normalize("NFKC", topic).casefold() in context.contextual
                score = 1.0 if mentioned else 0.30 + 0.20 * bigram_overlap(context.current, topic)
            else:
                score = 0.35 + 0.25 * bigram_overlap(context.current, topic)
            scored.append((entry, score, row))
        scored.sort(
            key=lambda item: (
                -item[1], -item[2].get("confidence", 0.0), item[2].get("updated_at", ""),
            ),
            reverse=False,
        )
        # 上面按降序写法：分数、置信度降序，更新时间降序
        scored.sort(
            key=lambda item: (
                item[1], item[2].get("confidence", 0.0), item[2].get("updated_at", ""),
            ),
            reverse=True,
        )
        boundaries = [(entry, score) for entry, score, _ in scored[:boundary_type.recall_max_items]]

    scores = {id(entry): score for entry, score in selected}

    def type_for(row):
        return get_type("user_profile" if row["kind"] == "profile" else row["kind"])

    ordinary = [entry for entry, _ in selected]
    ordered = sorted(ordinary, key=lambda row: str(row.get("memory_id") or row.get("id") or ""))
    ordered.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
    ordered.sort(key=lambda row: (
        not type_for(row).is_fixed_recall(row),
        -scores.get(id(row), 0.35),
        type_for(row).recall_priority,
        -row.get("confidence", 0.0),
    ))
    result = []
    facts_general = 0
    for row in ordered:
        if row.get("kind") == "personal_fact" and row.get("subtype") == "general":
            if facts_general >= fact_limit:
                continue
            facts_general += 1
        result.append(row)
        if len(result) >= total_limit:
            break
    return [*(entry for entry, _ in boundaries), *result]


def key_sets(rows, bank):
    facts, profiles, prefs, boundaries = set(), set(), set(), []
    for row in rows:
        kind = row.get("kind")
        if kind == "personal_fact" and row.get("subtype") != "nickname":
            key = bank.fact_by_id.get(row.get("memory_id"))
            if key:
                facts.add(key)
        elif kind == "profile":
            key = (row.get("dimension"), row.get("value"))
            if key in bank.profile_by_key:
                profiles.add(key[1])
        elif kind in ("advice_style", "emotional_support"):
            prefs.add(kind)
        elif kind == "interaction_boundary":
            key = bank.boundary_by_id.get(row.get("memory_id"))
            if key:
                boundaries.append(key)
    return facts, profiles, prefs, boundaries


def score_predictions(cases, predictions, bank, group):
    tp = fp = fn = exact = 0
    rows = []
    for case in cases:
        row = predictions[case["id"]]
        if group == "fact":
            expected, predicted = set(case.get("expected_facts", [])), row["facts"]
        elif group == "profile":
            if "expected_interests" in case:
                expected = set(case["expected_interests"])
                predicted = row["interests"]
                forbidden = set(row["interests"]) - expected
            else:
                expected = set(case.get("expected_profiles", []))
                predicted = row["profiles"]
                forbidden = set()
            if case["id"] in ("p06", "p07"):
                # 这些样例只验证指定标签是否被保留；同时记录兴趣误召回。
                row["matched_required"] = expected <= predicted
                rows.append(row)
                continue
        elif group == "preference":
            expected, predicted = set(case.get("expected_prefs", [])), row["prefs"]
        else:
            continue
        hit = len(expected & predicted)
        tp += hit
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        exact += int(expected == predicted)
        rows.append(row | {"processed": True})
    return {
        "tp": tp, "fp": fp, "fn": fn, "exact": exact,
        "cases": len(cases),
        "precision": round(tp / max(1, tp + fp), 3),
        "recall": round(tp / max(1, tp + fn), 3),
        "exact_rate": round(exact / max(1, len(cases)), 3),
    }


def evaluate(gold, bank, method):
    cases = gold["cases"]
    predictions = {}
    service = MemoryService(bank.storage)
    for case in cases:
        recent = [{"role": "user", "text": text} for text in case.get("recent", ())]
        if method == "baseline":
            rows = service.recall_memories(bank.session, case["query"], recent)
        else:
            rows = candidate_recall(bank, case["query"], recent, **method)
        facts, profiles, prefs, boundaries = key_sets(rows, bank)
        profile_map = {}
        for row in rows:
            if row.get("kind") == "profile":
                profile_map[row["value"]] = row["dimension"]
        predictions[case["id"]] = {
            "case": case,
            "query": case["query"],
            "facts": facts,
            "profiles": profiles,
            "interests": {label for label in profiles if profile_map.get(label) == "interests"},
            "prefs": prefs,
            "boundaries": boundaries,
            "boundary_in_top5": (
                case.get("expected_boundary") in boundaries[:5]
                if case.get("expected_boundary") else None
            ),
            "boundary_rank": (
                boundaries.index(case["expected_boundary"]) + 1
                if case.get("expected_boundary") in boundaries else None
            ),
            "profile_count": sum(1 for row in rows if row.get("kind") == "profile"),
            "ordinary_count": sum(1 for row in rows if row.get("kind") != "interaction_boundary"),
        }
    result = {
        "fact": score_predictions([c for c in cases if c["group"] == "fact"], predictions, bank, "fact"),
        "profile_interest": score_predictions(
            [c for c in cases if c["group"] == "profile" and "expected_interests" in c],
            predictions, bank, "profile",
        ),
        "preference": score_predictions(
            [c for c in cases if c["group"] == "preference"], predictions, bank, "preference",
        ),
    }
    result["profile_required_recall"] = sum(
        set(case.get("expected_profiles", [])) <= predictions[case["id"]]["profiles"]
        for case in cases if case["id"] in ("p06", "p07")
    )
    boundary_cases = [c for c in cases if c["group"] == "boundary" and c.get("expected_boundary")]
    hits = sum(bool(predictions[c["id"]]["boundary_in_top5"]) for c in boundary_cases)
    result["boundary"] = {
        "target_in_top5": f"{hits}/{len(boundary_cases)}",
        "avg_rank": round(sum(
            predictions[c["id"]]["boundary_rank"]
            for c in boundary_cases if predictions[c["id"]]["boundary_rank"]
        ) / max(1, hits), 2),
        "rows": {c["id"]: predictions[c["id"]]["boundary_rank"] for c in boundary_cases},
    }
    result["profile_stats"] = {
        "avg_selected": round(sum(p["profile_count"] for p in predictions.values()) / len(predictions), 2),
        "max_selected": max(p["profile_count"] for p in predictions.values()),
    }
    result["negative_fact_fp"] = sum(
        len(predictions[c["id"]]["facts"]) for c in cases
        if c["group"] == "fact" and not c.get("expected_facts")
    )
    result["negative_pref_fp"] = sum(
        len(predictions[c["id"]]["prefs"]) for c in cases
        if c["group"] == "preference" and not c.get("expected_prefs")
    )
    result["near_miss_f2_on_f11"] = (
        "F2" in predictions["f11"]["facts"]
    )
    result["p06_introverted"] = "introverted" in predictions["p06"]["profiles"]
    result["p07_direct"] = "direct" in predictions["p07"]["profiles"]
    result["details"] = {
        key: {
            "facts": sorted(value["facts"]), "profiles": sorted(value["profiles"]),
            "prefs": sorted(value["prefs"]), "boundaries": value["boundaries"],
        }
        for key, value in predictions.items()
    }
    return result


def build_request(bank, query, recent_messages, method):
    if method == "baseline":
        service = MemoryService(bank.storage)
        rows = service.recall_memories(bank.session, query, recent_messages)
    else:
        rows = candidate_recall(bank, query, recent_messages, **method)
    return ModelRequest(load_persona(), "listen", recent_messages, query, rows, "")


def fixed_row(row):
    if row["kind"] == "personal_fact" and row.get("subtype") == "nickname":
        return True
    return row["kind"] in ("strategy_preference", "communication_style")


def memory_order(request, order):
    boundaries = [row for row in request.memories if row["kind"] == "interaction_boundary"][:5]
    ordinary = [
        row for row in request.memories
        if row["kind"] != "interaction_boundary"
        and not (row["kind"] == "strategy_preference"
                 and row.get("value") != request.strategy)
    ]
    if order == "ordinary_boundary":
        return [*ordinary, *boundaries]
    fixed = [row for row in ordinary if fixed_row(row)]
    rest = [row for row in ordinary if not fixed_row(row)]
    return [*fixed, *boundaries, *rest]


def select_tokens(request, token_count, budget, order, *, strict_prefix=False):
    selected = []
    for row in memory_order(request, order):
        candidate = [*selected, row]
        text = "\n".join(memory_lines(replace(request, memories=candidate)))
        if token_count(text) <= budget:
            selected = candidate
        elif strict_prefix:
            break
    return selected


def evaluate_tokens(bank, token_count, method):
    cases = [
        ("t01", "星图项目的封面进展怎么样", [], {"nickname", "strategy_preference", "communication_style", "F1"}),
        ("t02", "摄影怎么拍更有氛围", [], {"nickname", "strategy_preference", "communication_style", "F3"}),
        ("t03", "最近工作压力好大", [], {"nickname", "strategy_preference", "communication_style", "B1"}),
        ("t04", "我该不该换工作，家里也在催", [], {"advice_style", "B1", "career_development"}),
    ]
    budgets = (128, 160, 192, 224, 256, 320)
    output = {}
    for threshold in budgets:
        for order in ("ordinary_boundary", "fixed_boundary_ordinary"):
          for mode in ("greedy", "prefix"):
            retained = total_required = boundary_retained = boundary_total = 0
            selected_counts = []
            token_counts = []
            per_case = {}
            for case_id, query, recent, required in cases:
                request = build_request(bank, query, recent, method)
                selected = select_tokens(
                    request, token_count, threshold, order, strict_prefix=(mode == "prefix"),
                )
                keys = set()
                has_boundary = False
                for row in selected:
                    kind = row["kind"]
                    if kind == "personal_fact":
                        if row.get("subtype") == "nickname":
                            keys.add("nickname")
                        else:
                            key = bank.fact_by_id.get(row.get("memory_id"))
                            if key:
                                keys.add(key)
                    elif kind == "profile":
                        keys.add(row.get("value"))
                    elif kind in PREFERENCE_KINDS:
                        keys.add(kind)
                    elif kind == "interaction_boundary":
                        key = bank.boundary_by_id.get(row.get("memory_id"))
                        if key:
                            keys.add(key)
                            has_boundary = True
                retained += len(required & keys)
                total_required += len(required)
                if "B1" in required:
                    boundary_total += 1
                    boundary_retained += int("B1" in keys)
                text = "\n".join(memory_lines(replace(request, memories=selected)))
                token_counts.append(token_count(text))
                selected_counts.append(sum(1 for row in selected if row["kind"] != "interaction_boundary"))
                per_case[case_id] = {
                    "selected": len(selected),
                    "required_ok": sorted(required & keys),
                    "required_missing": sorted(required - keys),
                    "boundary": has_boundary,
                    "tokens": token_count(text),
                }
            output[f"{threshold}-{order}-{mode}"] = {
                "required_retention": round(retained / max(1, total_required), 3),
                "boundary_retained": f"{boundary_retained}/{boundary_total}",
                "avg_ordinary": round(sum(selected_counts) / len(selected_counts), 2),
                "avg_tokens": round(sum(token_counts) / len(token_counts), 1),
                "max_tokens": max(token_counts),
                "rows": per_case,
            }
    return output


def main():
    gold = json.loads(GOLD.read_text())
    methods = {
        "before_optimization": {
            "profile_cap": 3, "profile_mode": "legacy", "profile_total_cap": None,
            "pref_mode": "legacy", "boundary_mode": "legacy", "fact_mode": "legacy",
        },
        "after_optimization": "baseline",
        "ablation_profile_cap3": {
            "profile_cap": 3, "profile_mode": "ranked_low", "profile_total_cap": None,
            "pref_mode": "gated", "boundary_mode": "ranked", "fact_mode": "filtered",
        },
        "ablation_profile_total4": {
            "profile_cap": 3, "profile_mode": "ranked_low", "profile_total_cap": 4,
            "pref_mode": "gated", "boundary_mode": "ranked", "fact_mode": "filtered",
        },
    }
    results = {}
    with TemporaryDirectory() as directory:
        bank = Bank(gold, directory)
        for name, method in methods.items():
            results[name] = evaluate(gold, bank, method)
        token_count = load_memory_tokenizer()
        results["token_budget"] = {
            "before_optimization": evaluate_tokens(bank, token_count, methods["before_optimization"]),
            "after_optimization": evaluate_tokens(bank, token_count, methods["after_optimization"]),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=list) + "\n")
    summary = {
        name: {
            "fact": (result["fact"]["precision"], result["fact"]["recall"], result["fact"]["exact"]),
            "profile_interest": (
                result["profile_interest"]["precision"], result["profile_interest"]["recall"],
                result["profile_interest"]["exact"],
            ),
            "preference": (
                result["preference"]["precision"], result["preference"]["recall"],
                result["preference"]["exact"],
            ),
            "profile_required": result["profile_required_recall"],
            "boundary_top5": result["boundary"]["target_in_top5"],
            "neg_fact_fp": result["negative_fact_fp"],
            "neg_pref_fp": result["negative_pref_fp"],
            "f2_on_f11": result["near_miss_f2_on_f11"],
            "avg_profiles": result["profile_stats"]["avg_selected"],
        }
        for name, result in results.items() if name != "token_budget"
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("TOKEN BUDGET")
    for stage, table in results["token_budget"].items():
        for key, value in table.items():
            if key.startswith(("128-", "192-", "224-", "256-")):
                print(stage, key, {k: v for k, v in value.items() if k != "rows"})


if __name__ == "__main__":
    main()
