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
