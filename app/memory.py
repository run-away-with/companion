"""主对话记忆的召回、查询与写入协调入口。"""

import re
from unicodedata import normalize
from typing import Protocol

from app.memory_rules import CURRENT_LENGTH, EMOTION_STATE, QUOTED, SCOPE_CUES, TECHNICAL_CUE
from app.memory_scope import mentioned_scope
from app.memory_types import get_type
from app.memory_types.base import RecallContext, bigram_overlap
from app.profile import interest_topics
from app.storage import Storage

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
    "nickname": re.compile(
        r"(?:你)?(?:还)?记得我(?:想让你)?(?:叫什么|怎么称呼)"
        r"|(?:你)?(?:还)?记得我(?:的)?名字"
        r"|你(?:以后|平时|之前|一直)?(?:想|要|会)?叫我什么(?:名字)?"
        r"|你(?:以后|平时|之前|一直)?(?:想|要|会)?怎么称呼我"
        r"|我保存的称呼(?:是)?什么"
    ),
    "assistant_name": re.compile(
        r"(?:你)?(?:还)?记得我(?:想)?叫你什么(?:名字)?|我叫你什么(?:名字)?"
        r"|我保存的(?:助手称呼|对你的称呼)(?:是)?什么"
    ),
}
FACT_QUERY_NAMES = {"nickname": "称呼", "assistant_name": "助手称呼"}
SAVED_STRATEGY_NAMES = {
    "listen": "先倾听，给你留出表达空间",
    "reflect": "先陪你梳理感受",
    "next_step": "一起讨论可行的下一步",
}
FOLLOW_UP = re.compile(
    r"^(?:那(?:个|件事)?呢|这个呢|它呢|(?:那个|这个|这件事|它)(?:该|要|有什么|怎么|可以|还能)"
    r"|刚才说的|接着说|继续说)"
)
EMOTIONAL_SCENE = re.compile(EMOTION_STATE + r"|安慰|共情|抱抱|抱一抱|理解(?:我)?的?感受")


def scene_of(text: str) -> str | None:
    cleaned = QUOTED.sub(" ", normalize("NFKC", text))
    technical = bool(TECHNICAL_CUE.search(cleaned))
    emotional = bool(EMOTIONAL_SCENE.search(cleaned))
    if technical == emotional:
        return None
    return "technical" if technical else "emotional_support"


def explicit_length_request(text: str) -> bool:
    return bool(CURRENT_LENGTH.search(QUOTED.sub(" ", normalize("NFKC", text))))


class MemoryBackend(Protocol):
    def recall_memories(
        self, session_id: str, user_text: str, recent_messages: list[dict[str, str]],
        *, consumer: str = "chat",
    ) -> list[dict]: ...
    def answer_memory_query(self, text: str) -> str | None: ...


class MemoryService:
    def __init__(self, storage: Storage):
        self.storage = storage

    def recall_memories(
        self, session_id: str, user_text: str, recent_messages: list[dict[str, str]],
        *, consumer: str = "chat",
    ) -> list[dict]:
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
        rows = self.storage.active_recall_snapshot()
        profile = [
            {
                "dimension": row["payload"]["dimension"], "label": row["payload"]["value"],
                "status": "confirmed", "kind": "profile", "memory_id": row["id"],
                **{key: row[key] for key in ("source_turn_id", "source_session_id", "updated_at", "confidence")},
            }
            for row in rows if row["kind"] == "user_profile"
        ]
        generic = [row for row in rows if row["kind"] != "user_profile"]
        custom_scopes = {
            row["scope_key"] for row in generic if row["kind"] == "communication_style"
            and row["scope_key"] != "global" and row["scope_key"] not in SCOPE_CUES
        }
        custom_scope = mentioned_scope(topic_text, custom_scopes)
        if custom_scope:
            scope = custom_scope
        context = RecallContext(
            session_id=session_id,
            scope=scope,
            topics=frozenset(topics),
            current=normalize("NFKC", user_text).casefold(),
            contextual=normalize("NFKC", topic_text).casefold(),
            current_length=explicit_length_request(user_text),
        )
        selected = []
        profile_type = get_type("user_profile")
        fact_type = get_type("personal_fact")
        boundary_type = get_type("interaction_boundary")
        selected.extend(profile_type.select_for_recall(profile, context))
        selected.extend(fact_type.select_for_recall(generic, context))
        for preference_id in (
            "strategy_preference", "communication_style", "advice_style", "emotional_support",
        ):
            selected.extend(get_type(preference_id).select_for_recall(generic, context))
        boundaries = boundary_type.select_for_recall(generic, context)[:boundary_type.recall_max_items]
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
                if facts_general >= fact_type.general_recall_limit:
                    continue
                facts_general += 1
            result.append(row)
            if len(result) >= 12:
                break
        return [*(entry for entry, _ in boundaries), *result]

    def answer_memory_query(self, text: str) -> str | None:
        question = text.strip().rstrip("。?!？！.").strip()
        variants = (question, question[:-1]) if question.endswith(("吗", "么", "呢")) else (question,)
        rows = self.storage.active_recall_snapshot() if any(
            any(pattern.fullmatch(variant) for variant in variants)
            for pattern in (*MEMORY_QUERIES.values(), *FACT_QUERIES.values())
        ) else []
        if any(MEMORY_QUERIES["length"].fullmatch(variant) for variant in variants):
            candidates = [
                row for row in rows
                if row["kind"] == "communication_style" and row["scope_key"] == "global"
                and row["payload"].get("preference_value") in ("brief", "detailed")
            ]
            winner = max(candidates, key=lambda row: (row["confidence"], row["updated_at"]), default=None)
            label = winner["payload"]["preference_value"] if winner else None
            if label is None:
                return "目前没有已确认的长期回复篇幅偏好。你可以告诉我这次想听简短一点，还是详细一点。"
            preference = "简短" if label == "brief" else "详细"
            return f"你已确认的长期偏好是回复{preference}一点。这一轮想换个篇幅也可以直接告诉我。"
        if any(MEMORY_QUERIES["strategy"].fullmatch(variant) for variant in variants):
            candidates = [
                row for row in rows
                if row["kind"] == "strategy_preference" and row["scope_key"] == "global"
            ]
            winner = max(candidates, key=lambda row: (row["confidence"], row["updated_at"]), default=None)
            value = winner["payload"]["preference_value"] if winner else None
            name = SAVED_STRATEGY_NAMES.get(value)
            if name is None:
                return "目前没有已确认的长期陪伴偏好。你可以告诉我这次希望我怎么陪你聊。"
            return f"你已确认的长期偏好是{name}。这一轮想换个方式，也可以直接说。"
        for kind, pattern in FACT_QUERIES.items():
            if any(pattern.fullmatch(variant) for variant in variants):
                name = FACT_QUERY_NAMES[kind]
                candidates = [
                    row for row in rows
                    if row["kind"] == "personal_fact" and row["payload"].get("subtype") == kind
                ]
                winner = max(candidates, key=lambda row: (row["confidence"], row["updated_at"]), default=None)
                if winner is None:
                    if kind == "assistant_name":
                        return "你还没有给我设置其他称呼。"
                    return f"我没有查到已保存的{name}。"
                if kind == "assistant_name":
                    return f"你给我的称呼是「{winner['payload']['fact_value']}」。"
                return f"你保存的{name}是「{winner['payload']['fact_value']}」。"
        return None
