import re
import sqlite3
from unicodedata import normalize
from typing import Protocol

from app.contracts import AppError, GenerationLimit, LengthPreference, PreferenceChange, Strategy
from app.memory_rules import (
    AVOIDS_WORK, CONTEXT_CORRECTION, FACT_TOPICS, WORK_TOPIC, MemoryEdits, compound_edits, fact_subject,
)
from app.profile import INTEREST_CUES, known_profile_label
from app.storage import Storage
from app.strategy import ConversationIntent, analyze_intent

# Whole-message commands keep a request about this turn from becoming a lasting preference.
PREFERENCE_COMMANDS: dict[PreferenceChange, re.Pattern[str]] = {
    "listen": re.compile(
        r"(?:以后|今后|请长期记住[，,：:]\s*刚说起烦心事的时候[，,]?)"
        r"(?:我(?:烦|难过)的时候[，,]?)?(?:都|请)?(?:先听我[说讲](?:完)?|先倾听)"
        r"(?:[，,](?:别急着给办法|再问问题))?(?:[，,]这条长期记着)?"
    ),
    "reflect": re.compile(
        r"(?:修改刚才那条长期偏好[。！.]\s*)?(?:以后|今后)(?:请)?(?:先)?"
        r"(?:帮我(?:梳理|理一理)(?:感受)?"
        r"|我刚说起烦心事[，,]请先问我一个简短[、，,]好回答的问题[，,]帮我开个头)"
    ),
    "next_step": re.compile(r"(?:以后|今后)(?:请)?(?:先)?(?:给我(?:一些)?建议|和我一起想下一步)"),
    "forget": re.compile(r"(?:请)?(?:忘掉|忘记|删除)(?:我的|之前的|我之前的)?陪伴偏好"),
    "forget_latest": re.compile(
        r"(?:请)?(?:把刚才记的(?:那条)?(?:删掉|忘掉)|(?:删掉|忘掉)刚才记的(?:那条)?)"
        r"(?:吧)?(?:[，,](?:我)?不想被记着)?"
    ),
    "clarify_forget": re.compile(
        r"(?:请)?(?:把之前记的(?:那条)?(?:删掉|忘掉)|(?:删掉|忘掉)之前记的(?:那条)?)"
        r"(?:吧)?(?:[，,](?:我)?不想被记着)?"
    ),
}
LENGTH_COMMAND = re.compile(
    r"(?:以后|今后)(?:请)?(?:一直|都)?(?:回复|回答|说)?(?:得)?"
    r"(?P<length>简短|简洁|详细)(?:一?点)?"
    r"(?:[。！!，,]\s*(?:这是我的偏好[，,]\s*)?请(?:长期)?记住)?"
)
FORGET_LENGTH = re.compile(r"(?:请)?(?:忘记|忘掉|删除)(?:我的|之前的)?(?:回复)?篇幅偏好")
MEMORY_QUERIES = {
    "length": re.compile(
        r"(?:你)?(?:还)?记(?:得|不记得)我(?:之前|以前)?(?:说过)?"
        r"(?:希望你|想让你|让你)?(?:用)?(?:怎样|什么样|多长)的?篇幅(?:回复|回答|说话)?"
        r"|我(?:的)?(?:长期|已保存的|已确认的)?(?:回复)?篇幅偏好(?:是|有)(?:什么|哪一种)"
        r"|我(?:之前|以前)?有没有(?:保存|设置|确认)过?(?:回复)?篇幅偏好"
    ),
    "strategy": re.compile(
        r"(?:你)?(?:还)?记(?:得|不记得)我(?:之前|以前)?(?:说过)?(?:希望你|想让你|让你)"
        r"(?:怎么|怎样|如何)(?:陪我|陪伴我|跟我聊)"
        r"|我(?:的)?(?:长期|已保存的|已确认的)?陪伴偏好(?:是|有)(?:什么|哪一种)"
        r"|我(?:之前|以前)?有没有(?:保存|设置|确认)过?陪伴偏好"
    ),
}
FACT_QUERIES = {
    "nickname": re.compile(r"(?:你)?(?:还)?记得我(?:想让你)?(?:叫什么|怎么称呼)|我保存的称呼(?:是)?什么"),
    "pet_name": re.compile(r"(?:你)?(?:还)?记得我(?:的)?(?:猫|狗|宠物)(?:名字)?叫什么|我保存的宠物名(?:是)?什么"),
}
EXAM_QUERY = re.compile(
    r"(?:你)?(?:还)?记(?:得|不记得)我(?:最近|现在|之前)?(?:在)?(?:备考|准备)"
    r"(?:(?:考)?(?:什么|啥)(?:考试)?|的是(?:什么|啥)(?:考试)?)"
    r"|我(?:保存|记下)的备考(?:信息)?是(?:什么|啥)"
)
SAVED_STRATEGY_NAMES = {
    "listen": "先倾听，给你留出表达空间",
    "reflect": "先陪你梳理感受",
    "next_step": "一起讨论可行的下一步",
}
FOLLOW_UP = re.compile(
    r"^(?:那(?:个|件事)?呢|这个呢|它呢|(?:那个|这个|这件事|它)(?:该|要|有什么|怎么|可以|还能)"
    r"|刚才说的|接着说|继续说)"
)


def bigram_overlap(left, right):
    left, right = (re.sub(r"[\W_]+", "", normalize("NFKC", text).casefold()) for text in (left, right))
    a = set(zip(left, left[1:]))
    b = set(zip(right, right[1:]))
    return len(a & b) / len(a | b) if a and b else 0.0


class MemoryBackend(Protocol):
    def recall_memories(
        self, session_id: str, user_text: str, recent_messages: list[dict[str, str]],
        *, intent: ConversationIntent | None = None,
    ) -> list[dict]: ...
    def interpret_preference(self, text: str) -> PreferenceChange | None: ...
    def interpret_length_preference(self, text: str) -> LengthPreference | None: ...
    def answer_memory_query(self, text: str) -> str | None: ...
    def interpret_memory_edits(self, text: str, session_id: str) -> MemoryEdits: ...
    def filter_profile_candidates(self, candidates: tuple[str, ...]) -> tuple[tuple[str, str], ...]: ...


class MemoryService:
    def __init__(self, storage: Storage):
        self.storage = storage

    def read_preference(self):
        return self.storage.read_preference()

    def update_preference(self, value, source_turn_id=None):
        return self.storage.update_preference(value, source_turn_id)

    def delete_preference(self):
        self.storage.delete_preference()

    def list_memory_items(self):
        return self.storage.list_memory_items()

    def list_memory_evidence(self, item_id):
        return self.storage.list_memory_evidence(item_id)

    def memory_timeline(self, item_id):
        return self.storage.memory_timeline(item_id)

    def recent_memory_extractions(self):
        return self.storage.list_recent_memory_extractions()

    def change_memory_item(self, item_id, revision, action, payload, replace_id=None, replace_revision=None):
        return self.storage.change_memory_item(item_id, revision, action, payload, replace_id, replace_revision)

    def delete_memory_item(self, item_id, revision):
        self.storage.delete_memory_item(item_id, revision)

    def recall_memories(
        self, session_id: str, user_text: str, recent_messages: list[dict[str, str]],
        *, intent: ConversationIntent | None = None,
    ) -> list[dict]:
        intent = intent or analyze_intent(user_text)
        topics = {label for label, cues in INTEREST_CUES.items() if any(cue in user_text for cue in cues)}
        topic_text = user_text
        if FOLLOW_UP.match(user_text.strip()):
            previous = next((message["text"] for message in reversed(recent_messages)
                             if message["role"] == "user"), "")
            topic_text += " " + previous
            if not topics:
                topics = {label for label, cues in INTEREST_CUES.items() if any(cue in previous for cue in cues)}
        scope = intent.scope
        if scope is None and topic_text != user_text:
            scope = analyze_intent(previous).scope
        try:
            preferences, profile, generic = self.storage.recall_snapshot(include_generic=True, scope=scope)
        except (sqlite3.Error, TypeError, ValueError, KeyError):
            raise GenerationLimit("memory_boundary") from None
        counts: dict[str, int] = {}
        length_recalled = False
        explicit_length = any(row.get("reply_length") for row in profile)
        current = normalize("NFKC", user_text).casefold()
        contextual = normalize("NFKC", topic_text).casefold()
        scores: dict[int, float] = {}
        for row in preferences:
            scores[id(row)] = 0.35
        for row in profile:
            dimension, label = row["dimension"], row["label"]
            if counts.get(dimension, 0) >= 3:
                continue
            if dimension == "interests" and label not in topics:
                continue
            if dimension == "style" and label in ("brief", "detailed"):
                if length_recalled or intent.current_length or explicit_length and not row.get("reply_length"):
                    continue
                length_recalled = True
            entry = {**row, "kind": "profile", "value": label}
            scores[id(entry)] = 0.35 + 0.30 * bigram_overlap(current, label)
            preferences.append(entry)
            counts[dimension] = counts.get(dimension, 0) + 1
        intent_bonus = 0.15 if intent.strategies else 0.0
        winners: dict[tuple, dict] = {}
        for row in generic:
            payload = row["payload"]
            slot = None
            if row["kind"] == "companionship_preference" and payload.get("preference_type") in (
                "companionship_style", "advice_style",
            ):
                slot = (row["kind"], payload["preference_type"], row.get("scope_key"))
            elif row["kind"] == "personal_fact" and row.get("semantic") == "nickname":
                slot = (row["kind"], row["semantic"], row.get("scope_key"))
            if slot is None:
                continue
            current_best = winners.get(slot)
            if current_best is None or row.get("confidence", 0.0) > current_best.get("confidence", 0.0):
                winners[slot] = row
        filtered_generic = []
        for row in generic:
            payload = row["payload"]
            slot = None
            if row["kind"] == "companionship_preference" and payload.get("preference_type") in (
                "companionship_style", "advice_style",
            ):
                slot = (row["kind"], payload["preference_type"], row.get("scope_key"))
            elif row["kind"] == "personal_fact" and row.get("semantic") == "nickname":
                slot = (row["kind"], row["semantic"], row.get("scope_key"))
            if slot is None or winners.get(slot) is row:
                filtered_generic.append(row)
        related = []
        for row in filtered_generic:
            kind = row["kind"]
            payload = row["payload"]
            entry = {"kind": kind, **payload, "memory_id": row["id"]}
            if row.get("semantic"):
                entry["semantic"] = row["semantic"]
            if kind == "personal_fact" and row.get("source_session_id") == session_id:
                entry["source_turn_id"] = row.get("source_turn_id")
            if kind == "interaction_boundary":
                work_boundary = (payload.get("boundary_type") == "topic_restriction"
                                 and bool(WORK_TOPIC.search(payload.get("boundary_value", ""))))
                if work_boundary:
                    opened = not AVOIDS_WORK.search(user_text) and bool(WORK_TOPIC.search(topic_text))
                    entry.update({"work_topic": True, "topic_open": opened})
                preferences.append(entry)
                continue
            semantic = row.get("semantic") if kind == "personal_fact" else None
            value_key = "fact_value" if kind == "personal_fact" else "preference_value"
            value = payload[value_key]
            terms = {term.casefold() for term in row["terms"] if len(term) > 1}
            terms.add(normalize("NFKC", value).casefold())
            if semantic == "nickname":
                score = 0.35 + 0.30 * bigram_overlap(current, value) + intent_bonus
                scores[id(entry)] = score
                related.append((score, row.get("confidence", 0.0), entry))
                continue
            fact = fact_subject(value) if kind == "personal_fact" else None
            if fact and (FACT_TOPICS[fact[0]].search(topic_text) or fact[1] in topic_text):
                score = 0.35 + 0.30 * bigram_overlap(current, value) + intent_bonus
                scores[id(entry)] = score
                related.append((score, row.get("confidence", 0.0), entry))
                continue
            matched = [term for term in terms if term in contextual]
            if matched:
                keywords = any(term in current for term in matched)
                context = not keywords and contextual != current
                if semantic:
                    intent_match = False
                else:
                    intent_match = kind in ("personal_fact", "companionship_preference") and bool(intent.strategies)
                score = (0.35 * keywords + 0.30 * bigram_overlap(current, value)
                         + 0.20 * context + 0.15 * intent_match)
                scores[id(entry)] = score
                related.append((score, row.get("confidence", 0.0), entry))
        related.sort(key=lambda item: (item[0], item[1]), reverse=True)
        preferences.extend(entry for _, _, entry in related)
        constraints = [row for row in preferences if row["kind"] == "interaction_boundary"]

        def priority(row):
            if row["kind"] == "personal_fact":
                return 0
            if row.get("reply_length") or row["kind"] in ("companionship_preference", "preferred_strategy"):
                return 1
            return 2

        ordinary = [
            row for row in preferences if row["kind"] != "interaction_boundary"
            and not (row["kind"] == "preferred_strategy" and intent.strategies
                     and row["value"] not in intent.strategies)
        ]
        ordered = sorted(ordinary, key=lambda row: str(row.get("memory_id") or row.get("id") or ""))
        ordered.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
        ordered.sort(key=lambda row: (-scores.get(id(row), 0.35), priority(row)))
        return [*constraints, *ordered[:12]]

    def interpret_preference(self, text: str) -> PreferenceChange | None:
        command = text.strip().rstrip("。！.!").rstrip()
        for change, pattern in PREFERENCE_COMMANDS.items():
            if pattern.fullmatch(command):
                return change
        return None

    def interpret_length_preference(self, text: str) -> LengthPreference | None:
        command = text.strip().rstrip("。！.!").rstrip()
        if FORGET_LENGTH.fullmatch(command):
            return "forget"
        match = LENGTH_COMMAND.fullmatch(command)
        if match:
            return "detailed" if match["length"] == "详细" else "brief"
        return None

    def interpret_memory_edits(self, text: str, session_id: str) -> MemoryEdits:
        change = self.interpret_preference(text)
        if change is not None:
            return MemoryEdits(strategy=change)
        length = self.interpret_length_preference(text)
        if length is not None:
            return MemoryEdits(length=length)
        if CONTEXT_CORRECTION.fullmatch(text.strip()):
            saved = self.storage.last_listening_preference(session_id)
            if saved is not None:
                return MemoryEdits(strategy="reflect", expected_strategy_version=saved)
        return compound_edits(text, self.interpret_length_preference, self.interpret_preference)

    def answer_memory_query(self, text: str) -> str | None:
        question = text.strip().rstrip("。?!？！.").strip()
        variants = (question, question[:-1]) if question.endswith(("吗", "么", "呢")) else (question,)
        if any(MEMORY_QUERIES["length"].fullmatch(variant) for variant in variants):
            label = self.storage.read_length_preference()
            if label is None:
                return "目前没有已确认的长期回复篇幅偏好。你可以告诉我这次想听简短一点，还是详细一点。"
            preference = "简短" if label == "brief" else "详细"
            return f"你已确认的长期偏好是回复{preference}一点。这一轮想换个篇幅也可以直接告诉我。"
        if any(MEMORY_QUERIES["strategy"].fullmatch(variant) for variant in variants):
            preference = self.storage.read_preference()
            value = preference["value"] if preference else None
            name = SAVED_STRATEGY_NAMES.get(value)
            if name is None:
                return "目前没有已确认的长期陪伴偏好。你可以告诉我这次希望我怎么陪你聊。"
            return f"你已确认的长期偏好是{name}。这一轮想换个方式，也可以直接说。"
        if any(EXAM_QUERY.fullmatch(variant) for variant in variants):
            exams = self.storage.read_facts("exam")
            if not exams:
                return "我没有查到已保存的备考信息。你愿意的话，可以告诉我你最近在准备什么。"
            values = "、".join(f"「{exam}」" for exam in exams)
            return f"你保存的备考信息是{values}。"
        for kind, pattern in FACT_QUERIES.items():
            if any(pattern.fullmatch(variant) for variant in variants):
                name = "称呼" if kind == "nickname" else "宠物名"
                animal = re.search(r"猫|狗", question) if kind == "pet_name" else None
                saved = self.storage.read_facts(kind, subject=animal[0] if animal else None)
                values = "、".join(f"「{value}」" for value in saved)
                if kind == "pet_name" and len(saved) > 1:
                    return f"你保存的宠物名有{values}。"
                return f"你保存的{name}是{values}。" if saved else f"我没有查到已保存的{name}。"
        return None

    def filter_profile_candidates(self, candidates: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
        valid = {}
        for candidate in candidates:
            dimension, _, label = candidate.partition(":")
            if known_profile_label(dimension, label):
                valid[dimension, label] = None
        return tuple(valid)
