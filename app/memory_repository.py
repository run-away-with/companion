"""统一的 SQLite 记忆记录、画像标签与偏好配置存储。"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from hmac import digest as hmac_digest
from secrets import token_bytes
import json
import logging
import re
from unicodedata import normalize
from uuid import uuid4

from app.contracts import AppError
from app.memory_content import (
    BOUNDARY_TYPES,
    FACT_SUBTYPES,
    LENGTH_VALUES,
    OPERATION_VALUES,
    STRATEGY_VALUES,
    canonical_operation_target,
    content_permitted,
    validate_payload,
)
from app.memory_types import ACTIVATION_THRESHOLD, PENDING_FLOOR, get_type


logger = logging.getLogger(__name__)
# 全局统一阈值：可用/激活 2.5，pending 衰减下限 0.5（类型参数由注册表声明）
RETENTION_THRESHOLD = PENDING_FLOOR
MIN_CONFIDENCE = 0.0
PENDING_TTL_DAYS = 365
CONFIDENCE_RELATIONS = ("new", "support", "contradict", "replace")
CONFIDENCE_STRENGTHS = ("explicit", "implicit")

LENGTH_LABELS = ("brief", "detailed")
STRATEGY_LABELS = ("listen", "reflect", "next_step")
VISIBLE_STATES = ("active", "pending")
AMBIGUOUS_DELETE = "告诉我具体是哪一条，例如陪伴偏好、回复篇幅或保存的个人事实，我再处理。"
OPERATION_TYPE = "memory_operation_preference"
BOUNDARY_NAMES = {"nickname": "称呼", "assistant_name": "助手称呼", "general": "个人事实"}

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS memory_metadata (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
        migration_version INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0, block_secret BLOB NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_items (
        memory_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL DEFAULT 'local' CHECK(owner_id='local'),
        kind TEXT, payload_json TEXT, scope_key TEXT NOT NULL DEFAULT 'global',
        identity_key TEXT, retrieval_terms TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL CHECK(status IN ('active','pending','staged','superseded','expired','deleted')),
        revision INTEGER NOT NULL DEFAULT 1,
        superseded_by TEXT REFERENCES memory_items(memory_id),
        created_at TEXT, updated_at TEXT, deleted_at TEXT,
        last_accessed_at TEXT, access_count INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS memory_live_identity
        ON memory_items(identity_key, status) WHERE status IN ('active','pending')""",
    """CREATE INDEX IF NOT EXISTS memory_owner_status_kind ON memory_items(owner_id, status, kind)""",
    """CREATE TABLE IF NOT EXISTS memory_evidence (
        evidence_id INTEGER PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES memory_items(memory_id) ON DELETE CASCADE,
        turn_id TEXT REFERENCES turns(id), session_id TEXT REFERENCES sessions(id), source_type TEXT NOT NULL,
        evidence_text TEXT, created_at TEXT NOT NULL, UNIQUE(memory_id, turn_id)
    )""",
    """CREATE TABLE IF NOT EXISTS memory_confidence (
        memory_id TEXT PRIMARY KEY REFERENCES memory_items(memory_id) ON DELETE CASCADE,
        score REAL NOT NULL, updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_evidence_events (
        event_id INTEGER PRIMARY KEY,
        memory_id TEXT NOT NULL REFERENCES memory_items(memory_id) ON DELETE CASCADE,
        turn_id TEXT REFERENCES turns(id) ON DELETE CASCADE,
        relation TEXT NOT NULL CHECK(relation IN ('new','support','contradict','replace')),
        strength TEXT NOT NULL CHECK(strength IN ('explicit','implicit')),
        delta REAL NOT NULL,
        source TEXT NOT NULL,
        score_after REAL NOT NULL,
        evidence_text TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(memory_id, turn_id)
    )""",
    """CREATE TABLE IF NOT EXISTS memory_confidence_audit (
        event_id INTEGER PRIMARY KEY,
        memory_id TEXT NOT NULL REFERENCES memory_items(memory_id) ON DELETE CASCADE,
        event_type TEXT NOT NULL,
        score REAL NOT NULL,
        detail TEXT,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_profile_blocks (
        dimension TEXT NOT NULL, label TEXT NOT NULL, PRIMARY KEY(dimension, label)
    )""",
    """CREATE TABLE IF NOT EXISTS memory_content_blocks (
        digest BLOB PRIMARY KEY
    )""",
    """CREATE TABLE IF NOT EXISTS memory_extraction_tasks (
        turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
        type_id TEXT NOT NULL,
        mode TEXT NOT NULL CHECK(mode IN ('ordinary','explicit')),
        status TEXT NOT NULL CHECK(status IN ('waiting','running','accumulated','empty','interrupted')),
        candidate_count INTEGER NOT NULL DEFAULT 0,
        error_category TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY(turn_id, type_id)
    )""",
    """CREATE TABLE IF NOT EXISTS memory_turn_operations (
        turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
        receipt TEXT NOT NULL, remaining_text TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_sweep_buffer (
        turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        user_text TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS memory_sweep_session
        ON memory_sweep_buffer(session_id, seq)""",
    """CREATE TABLE IF NOT EXISTS memory_turn_revisions (
        turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE, revision INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_write_batches (
        id INTEGER PRIMARY KEY, targets TEXT NOT NULL, strategy_id TEXT, strategy_updated_at TEXT
    )""",
)

SELECT_ITEM = """
SELECT m.*, e.turn_id AS source_turn_id, e.session_id AS source_session_id,
       e.source_type AS source_type
FROM memory_items m
LEFT JOIN memory_evidence e ON e.evidence_id=(
    SELECT evidence_id FROM memory_evidence
    WHERE memory_id=m.memory_id AND turn_id IS NOT NULL ORDER BY evidence_id LIMIT 1
)
"""


def _normalize_value(value):
    return " ".join(re.sub(r"[A-Z]", lambda letter: letter[0].lower(),
                           normalize("NFKC", value)).strip().strip("。.!！?？，,；;：:").split())


def _text_similarity(left, right):
    left, right = _normalize_value(left), _normalize_value(right)
    if not left or not right:
        return 0.0
    if left in right or right in left:
        return 1.0
    a = set(zip(left, left[1:]))
    b = set(zip(right, right[1:]))
    return len(a & b) / len(a | b) if a and b else 0.0


def _content_key(kind, payload, scope="global"):
    return get_type(kind).identity_key(payload, scope)


def _identity(kind, payload, scope="global"):
    return _content_key(kind, payload, scope)


def _content_blocked(db, kind, payload, scope="global"):
    return db.execute(
        "SELECT 1 FROM memory_content_blocks WHERE digest=?",
        (blocked_digest(db, _content_key(kind, payload, scope)),),
    ).fetchone() is not None


def _block_content(db, kind, payload, scope="global"):
    db.execute(
        "INSERT OR IGNORE INTO memory_content_blocks(digest) VALUES (?)",
        (blocked_digest(db, _content_key(kind, payload, scope)),),
    )


def _copy_evidence(db, source_id, target_id):
    db.execute(
        """INSERT OR IGNORE INTO memory_evidence(memory_id, turn_id, session_id, source_type, evidence_text, created_at)
           SELECT ?, turn_id, session_id, source_type, evidence_text, created_at
           FROM memory_evidence WHERE memory_id=?""",
        (target_id, source_id),
    )


def _record(db, kind, payload, now, *, state="active", item_id=None,
            created=None, scope="global", identity_key=None):
    item_id = item_id or str(uuid4())
    db.execute(
        """INSERT INTO memory_items(memory_id, kind, payload_json, identity_key,
           status, created_at, updated_at, scope_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (item_id, kind, json.dumps(payload, ensure_ascii=False),
         identity_key or _identity(kind, payload, scope), state, created or now, now, scope),
    )
    return item_id


def _evidence(db, item_id, source, now, turn_id=None, text=None):
    session_id = None
    if turn_id is not None:
        session_id = db.execute("SELECT session_id FROM turns WHERE id=?", (turn_id,)).fetchone()[0]
    db.execute(
        """INSERT INTO memory_evidence(memory_id, turn_id, session_id, source_type, created_at, evidence_text)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(memory_id, turn_id) DO UPDATE SET
              source_type=excluded.source_type, evidence_text=excluded.evidence_text
           WHERE memory_evidence.evidence_text IS NULL AND excluded.evidence_text IS NOT NULL""",
        (item_id, turn_id, session_id, source, now, text),
    )


def _parse_time(value):
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def elapsed_days(last_at, now):
    return max(0.0, (_parse_time(now) - _parse_time(last_at)).total_seconds() / 86400.0)


def _policy(kind):
    """按规范类型取置信度策略；未知/空类型回退到最灵敏的个人事实档。"""
    if kind:
        try:
            return get_type(kind).confidence
        except ValueError:
            pass
    return get_type("personal_fact").confidence


def _kind_of(db, memory_id):
    row = db.execute("SELECT kind FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    return row["kind"] if row is not None else None


def evidence_delta(relation, strength="implicit", *, policy=None):
    if relation not in CONFIDENCE_RELATIONS:
        raise ValueError(f"unknown confidence relation: {relation}")
    if strength not in CONFIDENCE_STRENGTHS:
        raise ValueError(f"unknown confidence strength: {strength}")
    policy = policy or _policy(None)
    if relation in ("new", "support"):
        return policy.support
    if relation == "replace":
        return policy.replace
    return policy.explicit_contradict if strength == "explicit" else policy.implicit_contradict


def decayed_score(score, last_at, now, *, decay_per_day=None, floor=None, policy=None):
    policy = policy or _policy(None)
    low = policy.pending_floor if floor is None else floor
    if last_at is None or score <= 0:
        return float(score)
    days = int(elapsed_days(last_at, now))
    # 自然衰减只保护正分并且不抬高已低于下限的分数
    if score < low:
        return float(score)
    if policy.decay_mode == "exponential" and decay_per_day is None:
        return max(float(low), float(score) * (0.5 ** (days / policy.half_life_days)))
    decay = policy.decay_per_day if decay_per_day is None else decay_per_day
    return max(float(low), float(score) - decay * days)


def apply_delta(score, relation, strength="implicit", *, policy=None):
    policy = policy or _policy(None)
    delta = evidence_delta(relation, strength, policy=policy)
    return max(MIN_CONFIDENCE, min(policy.cap, float(score) + delta))


def apply_evidence(score, last_at, now, relation, strength="implicit", *, policy=None):
    policy = policy or _policy(None)
    base = decayed_score(score, last_at, now, policy=policy)
    return apply_delta(base, relation, strength, policy=policy)


def threshold_reached(score):
    return score >= ACTIVATION_THRESHOLD


def should_retain(score):
    """保留在 pending 候选集合中的最低分数（半衰下限）。"""
    return score >= RETENTION_THRESHOLD


def _default_confidence(db, memory_id):
    item = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    if item is None:
        return 0.0
    return ACTIVATION_THRESHOLD if item["status"] == "active" else 0.0


def get_confidence(db, memory_id, now=None):
    row = db.execute(
        """SELECT c.score, c.updated_at, m.kind FROM memory_confidence c
           LEFT JOIN memory_items m ON m.memory_id=c.memory_id WHERE c.memory_id=?""",
        (memory_id,),
    ).fetchone()
    if row is None:
        return _default_confidence(db, memory_id)
    if now is None:
        return float(row["score"])
    return decayed_score(row["score"], row["updated_at"], now, policy=_policy(row["kind"]))


def confidence_events(db, memory_id):
    return [dict(row) for row in db.execute(
        """SELECT relation, strength, delta, source, score_after, turn_id, evidence_text, created_at
           FROM memory_evidence_events WHERE memory_id=? ORDER BY event_id""", (memory_id,),
    )]


def record_confidence_event(db, memory_id, turn_id, relation, source, now, *,
                            strength="implicit", evidence_text=None):
    if db.execute(
        "SELECT 1 FROM memory_evidence_events WHERE memory_id=? AND turn_id IS ?",
        (memory_id, turn_id),
    ).fetchone():
        return None
    policy = _policy(_kind_of(db, memory_id))
    delta = evidence_delta(relation, strength, policy=policy)
    row = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    if row is None:
        base = _default_confidence(db, memory_id)
        new_score = apply_delta(base, relation, strength, policy=policy)
    else:
        new_score = apply_evidence(row["score"], row["updated_at"], now, relation, strength, policy=policy)
    db.execute(
        """INSERT INTO memory_confidence(memory_id, score, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(memory_id) DO UPDATE SET score=excluded.score, updated_at=excluded.updated_at""",
        (memory_id, new_score, now),
    )
    db.execute(
        """INSERT INTO memory_evidence_events(
               memory_id, turn_id, relation, strength, delta, source, score_after, evidence_text, created_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (memory_id, turn_id, relation, strength, delta, source, new_score, evidence_text, now),
    )
    return new_score


def record_audit(db, memory_id, event_type, score, now, detail=None):
    db.execute(
        """INSERT INTO memory_confidence_audit(memory_id, event_type, score, detail, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (memory_id, event_type, float(score), detail, now),
    )
    logger.info(
        "memory_confidence_audit memory_id=%s event=%s score=%.3f detail=%s",
        memory_id, event_type, float(score), detail,
    )


def _set_confidence(db, memory_id, score, now):
    db.execute(
        """INSERT INTO memory_confidence(memory_id, score, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(memory_id) DO UPDATE SET score=excluded.score, updated_at=excluded.updated_at""",
        (memory_id, float(score), now),
    )


def _confirm_confidence(db, memory_id, now, *, event_type="confirmed", detail="user_confirmation"):
    """规则/手工正向写入：直接提升到该类型的规则初值（阈值 + 约 31 天余量）。"""
    policy = _policy(_kind_of(db, memory_id))
    row = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    current = (
        decayed_score(row["score"], row["updated_at"], now, policy=policy)
        if row is not None else _default_confidence(db, memory_id)
    )
    score = max(current, policy.rule_initial)
    _set_confidence(db, memory_id, score, now)
    db.execute(
        "UPDATE memory_items SET status='active', updated_at=?, revision=revision+1 "
        "WHERE memory_id=? AND status='pending'",
        (now, memory_id),
    )
    record_audit(db, memory_id, event_type, score, now, detail)
    return score


def _rule_write_confidence(db, memory_id, now, detail="rule_write"):
    return _confirm_confidence(db, memory_id, now, event_type="rule_write", detail=detail)


def _zero_confidence(db, memory_id, now, *, detail="rule_zero"):
    _set_confidence(db, memory_id, 0.0, now)
    record_audit(db, memory_id, "rule_zero", 0.0, now, detail)


def _slot_filter(identity_key):
    parts = identity_key.split("|") if identity_key else []
    if len(parts) == 4 and parts[0] == "personal_fact" and parts[1] in ("nickname", "assistant_name"):
        return "identity_key GLOB ?", ("|".join(parts[:3]) + "|*",)
    return None


def _slot_rows(db, slot, states=("active", "pending")):
    condition, values = slot
    placeholders = ", ".join("?" for _ in states)
    return db.execute(
        f"SELECT * FROM memory_items WHERE {condition} AND status IN ({placeholders})",
        (*values, *states),
    ).fetchall()


def _activate_candidate(db, memory_id, now):
    """pending 达到激活阈值后转为 active；同身份已有 active 时按分数裁决版本。"""
    row = db.execute("SELECT * FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    if row is None or row["status"] != "pending":
        return False
    if not threshold_reached(get_confidence(db, memory_id, now)):
        return False
    other = db.execute(
        "SELECT * FROM memory_items WHERE identity_key=? AND status='active' AND memory_id<>?",
        (row["identity_key"], memory_id),
    ).fetchone()
    if other is not None:
        if row["kind"] == "user_profile":
            return False
        if get_confidence(db, memory_id, now) < get_confidence(db, other["memory_id"], now):
            return False
        _copy_evidence(db, other["memory_id"], memory_id)
        _replace_version(db, other, memory_id, now)
    if row["kind"] == "user_profile" and row["payload_json"]:
        payload = json.loads(row["payload_json"])
        db.execute("DELETE FROM memory_profile_blocks WHERE dimension=? AND label=?",
                   (payload["dimension"], payload["value"]))
    db.execute(
        """UPDATE memory_items SET status='superseded', superseded_by=?, revision=revision+1, updated_at=?
           WHERE identity_key=? AND status='pending' AND memory_id<>?""",
        (memory_id, now, row["identity_key"], memory_id),
    )
    db.execute(
        "UPDATE memory_items SET status='active', revision=revision+1, updated_at=? WHERE memory_id=?",
        (now, memory_id),
    )
    record_audit(db, memory_id, "activated", get_confidence(db, memory_id, now), now,
                 f"threshold={ACTIVATION_THRESHOLD}")
    invalidate(db)
    return True


def _reconcile_status(db, memory_id, now):
    """按当前衰减后的分数收敛生命周期状态。

    active: >=2.5 保持；[0.5,2.5) 回落 pending；<0.5 过期。
    pending: >=2.5 激活；[0.5,2.5) 保持；<0.5 过期。
    """
    row = db.execute("SELECT * FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    if row is None or row["status"] not in ("active", "pending"):
        return False
    confidence = db.execute(
        "SELECT 1 FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    if confidence is None:
        return False
    score = get_confidence(db, memory_id, now)
    if row["status"] == "active":
        if threshold_reached(score):
            return False
        if score >= RETENTION_THRESHOLD:
            db.execute(
                "UPDATE memory_items SET status='pending', revision=revision+1, updated_at=? WHERE memory_id=?",
                (now, memory_id),
            )
            record_audit(db, memory_id, "faded", score, now, f"below_activation={ACTIVATION_THRESHOLD}")
        else:
            db.execute(
                "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
                (now, memory_id),
            )
            record_audit(db, memory_id, "faded", score, now, f"below_retention={RETENTION_THRESHOLD}")
        invalidate(db)
        return True
    if score < RETENTION_THRESHOLD:
        db.execute(
            "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
            (now, memory_id),
        )
        record_audit(db, memory_id, "faded", score, now, f"below_retention={RETENTION_THRESHOLD}")
        invalidate(db)
        return True
    if threshold_reached(score):
        return _activate_candidate(db, memory_id, now)
    return False


def expire_faded(db, now):
    """召回前统一推进生命周期：active 跌破激活阈值回落 pending，pending 按 365 天过期。

    自然衰减有 0.5 下限，不会把 pending 归零；pending 直接过期只由矛盾扣分或 365 天无活动触发。
    """
    rows = db.execute(
        """SELECT m.memory_id FROM memory_items m
           JOIN memory_confidence c ON c.memory_id=m.memory_id
           WHERE m.status='active'""",
    ).fetchall()
    changed = False
    for row in rows:
        score = get_confidence(db, row["memory_id"], now)
        if threshold_reached(score):
            continue
        target = "pending" if score >= RETENTION_THRESHOLD else "expired"
        detail = (f"below_activation={ACTIVATION_THRESHOLD}" if target == "pending"
                  else f"below_retention={RETENTION_THRESHOLD}")
        db.execute(
            "UPDATE memory_items SET status=?, revision=revision+1, updated_at=? WHERE memory_id=?",
            (target, now, row["memory_id"]),
        )
        record_audit(db, row["memory_id"], "faded", score, now, detail)
        changed = True
    changed = expire_stale_pending(db, now) or changed
    if changed:
        invalidate(db)
    return changed


def expire_stale_pending(db, now):
    cutoff = (_parse_time(now) - timedelta(days=PENDING_TTL_DAYS)).isoformat()
    rows = db.execute(
        """SELECT m.memory_id, COALESCE(c.updated_at, m.updated_at, m.created_at) AS last_activity
           FROM memory_items m LEFT JOIN memory_confidence c ON c.memory_id=m.memory_id
           WHERE m.status='pending'""",
    ).fetchall()
    changed = False
    for row in rows:
        if row["last_activity"] is None or row["last_activity"] >= cutoff:
            continue
        db.execute(
            "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
            (now, row["memory_id"]),
        )
        score = get_confidence(db, row["memory_id"], now)
        record_audit(db, row["memory_id"], "candidate_expired", score, now,
                     f"stale_after_{PENDING_TTL_DAYS}d")
        changed = True
    return changed


def _overlap_score(query, value):
    q = normalize("NFKC", query).casefold()
    v = normalize("NFKC", value).casefold()
    if not q or not v:
        return 0
    if v in q:
        return 1024 + len(v)
    def bigrams(text):
        return {text[i:i + 2] for i in range(len(text) - 1)} if len(text) > 1 else {text}
    return len(bigrams(q) & bigrams(v))


def extraction_memory_context(db, limit=None, *, kind=None, query=None):
    sql = """SELECT memory_id, kind, scope_key, payload_json FROM memory_items
           WHERE status IN ('active','pending') AND kind IS NOT NULL"""
    params = []
    if kind is not None:
        sql += " AND kind=?"
        params.append(kind)
    sql += " ORDER BY updated_at DESC, memory_id"
    rows = db.execute(sql, params).fetchall()
    fields = {
        "user_profile": "value", "personal_fact": "fact_value",
        "strategy_preference": "preference_value",
        "communication_style": "preference_value",
        "advice_style": "preference_value",
        "emotional_support": "preference_value",
        "interaction_boundary": "boundary_value",
        OPERATION_TYPE: "target",
    }
    entries = []
    for row in rows:
        field = fields.get(row["kind"])
        if field is None or not row["payload_json"]:
            continue
        try:
            payload = json.loads(row["payload_json"])
            value = payload.get(field)
        except (TypeError, ValueError):
            continue
        if not isinstance(value, str) or not value:
            continue
        entries.append({
            "memory_id": row["memory_id"],
            "kind": row["kind"], "value": value, "scope_key": row["scope_key"],
            "subtype": payload.get("subtype") or payload.get("boundary_type"),
        })
    if query:
        indexed = list(enumerate(entries))
        indexed.sort(key=lambda pair: (-_overlap_score(query, pair[1]["value"]), pair[0]))
        entries = [entry for _, entry in indexed]
    if limit is not None:
        entries = entries[:limit]
    result = []
    for index, entry in enumerate(entries):
        result.append({"ref": f"M{index + 1}", **entry})
    return result


def initialize(db):
    for statement in SCHEMA:
        db.execute(statement)
    now = datetime.now(timezone.utc).isoformat()
    for state, score in (("active", ACTIVATION_THRESHOLD), ("pending", 0.0)):
        db.execute(
            """INSERT OR IGNORE INTO memory_confidence(memory_id, score, updated_at)
               SELECT memory_id, ?, ? FROM memory_items
               WHERE status=? AND kind IS NOT NULL""",
            (score, now, state),
        )
    if db.execute("SELECT 1 FROM memory_metadata WHERE singleton=1").fetchone() is None:
        db.execute("INSERT INTO memory_metadata(singleton, migration_version, block_secret) VALUES (1, 2, ?)",
                   (token_bytes(32),))


def invalidate(db):
    db.execute("UPDATE memory_metadata SET revision=revision+1 WHERE singleton=1")


def capture_turn_revision(db, turn_id):
    db.execute(
        """INSERT INTO memory_turn_revisions(turn_id, revision)
           SELECT ?, revision FROM memory_metadata WHERE singleton=1
           ON CONFLICT(turn_id) DO UPDATE SET revision=excluded.revision""", (turn_id,),
    )


def turn_revision_current(db, turn_id):
    return db.execute(
        """SELECT 1 FROM memory_turn_revisions t JOIN memory_metadata m ON m.revision=t.revision
           WHERE t.turn_id=?""", (turn_id,),
    ).fetchone() is not None


def blocked_digest(db, key):
    salt = db.execute("SELECT block_secret FROM memory_metadata WHERE singleton=1").fetchone()[0]
    return hmac_digest(salt, key.encode(), "sha256")


def _replace_version(db, old, item_id=None, now=None):
    if now is None:
        db.execute(
            "UPDATE memory_items SET status='superseded', superseded_by=?, revision=revision+1 WHERE memory_id=?",
            (item_id, old["memory_id"]),
        )
    else:
        score = get_confidence(db, old["memory_id"], now)
        db.execute(
            """UPDATE memory_items SET status='superseded', superseded_by=?, revision=revision+1, updated_at=?
               WHERE memory_id=?""",
            (item_id, now, old["memory_id"]),
        )
        record_audit(db, old["memory_id"], "superseded", score, now, f"superseded_by={item_id}")


def _clear_items(db, ids, now):
    for item_id in ids:
        db.execute("DELETE FROM memory_evidence WHERE memory_id=?", (item_id,))
        db.execute("DELETE FROM memory_confidence WHERE memory_id=?", (item_id,))
        db.execute("DELETE FROM memory_evidence_events WHERE memory_id=?", (item_id,))
        db.execute(
            """UPDATE memory_items SET status='deleted', kind=NULL, payload_json=NULL, identity_key=NULL,
               superseded_by=NULL, created_at=NULL, updated_at=NULL,
               retrieval_terms='[]', access_count=0, last_accessed_at=NULL,
               revision=revision+1, deleted_at=? WHERE memory_id=?""",
            (now, item_id),
        )


def _preference_rows(db, type_id, scope=None, states=("active", "pending")):
    rows = db.execute(
        SELECT_ITEM + " WHERE m.kind=? AND m.status IN (?, ?)"
        + (" AND m.scope_key=?" if scope is not None else "")
        + " ORDER BY m.updated_at DESC, m.memory_id",
        (type_id, states[0], states[1], *((scope,) if scope is not None else ())),
    ).fetchall()
    return [dict(row) | {"value": json.loads(row["payload_json"])["preference_value"]} for row in rows]


def _scored_preference(db, subtype, scope, now, *, include_faded=False):
    for row in _preference_rows(db, subtype, scope, states=("active",)):
        if include_faded or threshold_reached(get_confidence(db, row["memory_id"], now)):
            row["preference_id"] = row["memory_id"]
            return row
    return None


def strategy_preference_row(db, *, include_faded=False, now=None):
    now = now or datetime.now(timezone.utc).isoformat()
    rows = _preference_rows(db, "strategy_preference", "global")
    scored = [
        (get_confidence(db, row["memory_id"], now), row) for row in rows
        if row["status"] == "active"
    ]
    if not include_faded:
        scored = [(score, row) for score, row in scored if threshold_reached(score)]
    if not scored:
        return None
    score, row = max(scored, key=lambda pair: (pair[0], pair[1]["updated_at"]))
    row.update(preference_id=row["memory_id"], score=score)
    return row


def preference_view(row, db=None):
    if row is None:
        return None
    view = {
        "id": row["preference_id"],
        "kind": "strategy_preference",
        "value": row["value"],
    }
    for key in ("source_turn_id", "created_at", "updated_at"):
        if row.get(key) is not None:
            view[key] = row[key]
    if db is not None and row.get("source_turn_id"):
        source = db.execute(
            "SELECT session_id FROM turns WHERE id=?", (row["source_turn_id"],),
        ).fetchone()
        if source:
            view["source_session_id"] = source["session_id"]
    return view


def _write_preference(db, type_id, value, now, *, scope="global", turn_id=None,
                      replace_same_slot=True, detail=None):
    kind = type_id
    payload = validate_payload(kind, {"preference_value": value})
    identity = _content_key(kind, payload, scope)
    source = "explicit_memory_request" if turn_id else "user_confirmation"
    existing = db.execute(
        "SELECT * FROM memory_items WHERE identity_key=? AND status IN ('active','pending')",
        (identity,),
    ).fetchone()
    if existing is not None:
        _rule_write_confidence(db, existing["memory_id"], now, detail or f"rule_{type_id}")
        if turn_id:
            _evidence(db, existing["memory_id"], source, now, turn_id)
        invalidate(db)
        row = db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (existing["memory_id"],)).fetchone()
        return dict(row) | {"preference_id": row["memory_id"], "value": payload["preference_value"]}, False
    old_rows = []
    if replace_same_slot:
        old_rows = [
            row for row in _preference_rows(db, type_id, scope)
            if row["identity_key"] != identity
        ]
    item_id = str(uuid4())
    _record(db, kind, payload, now, state="active", item_id=item_id, scope=scope, identity_key=identity)
    for old in old_rows:
        _zero_confidence(db, old["memory_id"], now, detail="rule_replaced")
        _replace_version(db, old, item_id, now)
    _rule_write_confidence(db, item_id, now, detail or f"rule_{type_id}")
    _evidence(db, item_id, source, now, turn_id)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?",
               (blocked_digest(db, identity),))
    invalidate(db)
    row = db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone()
    return dict(row) | {"preference_id": item_id, "value": payload["preference_value"]}, True


def write_strategy_preference(db, value, now, turn_id=None, *, replace_same_slot=True):
    if value not in STRATEGY_LABELS:
        raise AppError(422, "INVALID_INPUT", "请选择有效的陪伴偏好。")
    return _write_preference(
        db, "strategy_preference", value, now, turn_id=turn_id,
        replace_same_slot=replace_same_slot,
    )


def _delete_preference(db, type_id, now, *, scope=None, value=None, all_values=True):
    rows = _preference_rows(db, type_id, scope)
    if value is not None:
        rows = [row for row in rows if row["value"] == value]
    elif not all_values:
        rows = []
    if not rows:
        return False
    for row in rows:
        _block_content(db, type_id, json.loads(row["payload_json"]), row["scope_key"])
    _clear_items(db, [row["memory_id"] for row in rows], now)
    invalidate(db)
    return True


def delete_strategy_preference(db, now, *, value=None, all_values=True):
    return _delete_preference(db, "strategy_preference", now, scope="global",
                              value=value, all_values=all_values)


def record_batch(db, targets):
    db.execute(
        "INSERT INTO memory_write_batches(targets, strategy_id, strategy_updated_at) VALUES (?, NULL, NULL)",
        (json.dumps(targets),),
    )


def delete_last_preference(db, now):
    batch = db.execute("SELECT * FROM memory_write_batches ORDER BY id DESC LIMIT 1").fetchone()
    if batch is None or not strategy_preference_row(db, include_faded=True):
        return AMBIGUOUS_DELETE
    delete_strategy_preference(db, now)
    return "刚才记下的陪伴偏好已清除。"


# ---- profile labels（style 是用户本人的交流风格，不再承载回复篇幅偏好） ----

def _block_profile(db, dimension, label):
    db.execute("INSERT OR IGNORE INTO memory_profile_blocks VALUES (?, ?)", (dimension, label))


def _profile_key(dimension, label):
    return f"user_profile|{dimension}|{label}"


def find_profile(db, dimension, label):
    return db.execute(
        SELECT_ITEM + " WHERE m.identity_key=? AND m.status IN ('active','pending') ORDER BY m.status",
        (_profile_key(dimension, label),),
    ).fetchone()


def profile_view(row):
    payload = json.loads(row["payload_json"])
    return {"dimension": payload.get("dimension", "style"), "label": payload["value"],
            "status": "confirmed" if row["status"] == "active" else "candidate",
            **{key: row[key] for key in ("source_turn_id", "source_session_id", "updated_at")}}


def profile_rows(db, confirmed_only=False, *, with_ids=False):
    states = ("active",) if confirmed_only else ("active", "pending")
    placeholders = ", ".join("?" for _ in states)
    rows = db.execute(
        SELECT_ITEM + f""" WHERE m.kind='user_profile'
           AND m.scope_key='global' AND m.status IN ({placeholders})
           ORDER BY m.updated_at DESC, m.memory_id""",
        states,
    )
    result = []
    for row in rows:
        profile = profile_view(row)
        if with_ids:
            profile["memory_id"] = row["memory_id"]
        result.append(profile)
    return result


def dismiss_profile(db, dimension, label, now):
    _block_profile(db, dimension, label)
    ids = [row[0] for row in db.execute(
        "SELECT memory_id FROM memory_items WHERE identity_key=?", (_profile_key(dimension, label),),
    )]
    _clear_items(db, ids, now)
    invalidate(db)


def activate_profile(db, dimension, label, now, *, original=None, turn_id=None):
    db.execute("DELETE FROM memory_profile_blocks WHERE dimension=? AND label=?", (dimension, label))
    row = original or find_profile(db, dimension, label)
    if row is None:
        item_id = _record(db, "user_profile", {"dimension": dimension, "value": label}, now)
    else:
        item_id = row["memory_id"]
        db.execute(
            """UPDATE memory_items SET status='active', updated_at=?, revision=revision+1 WHERE memory_id=?""",
            (now, item_id),
        )
    if turn_id:
        _rule_write_confidence(db, item_id, now, "rule_profile_write")
    else:
        _confirm_confidence(db, item_id, now)
    _evidence(db, item_id, "explicit_memory_request" if turn_id else "user_confirmation", now, turn_id)
    invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone()


# ---- scoped length preference (communication_style) ----

def active_scoped_length(db, scope, now=None):
    """同作用域内的回复篇幅偏好按单值选取：取达到阈值且置信度最高者。"""
    now = now or datetime.now(timezone.utc).isoformat()
    rows = db.execute(
        SELECT_ITEM + """ WHERE m.kind='communication_style' AND m.scope_key=? AND m.status='active'""",
        (scope,),
    ).fetchall()
    candidates = []
    for row in rows:
        payload = json.loads(row["payload_json"])
        if payload.get("preference_value") in LENGTH_LABELS:
            score = get_confidence(db, row["memory_id"], now)
            if threshold_reached(score):
                candidates.append((score, row["updated_at"] or "", row["memory_id"], row))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[:3], reverse=True)
    return candidates[0][3]


def write_scoped_length(db, scope, label, now, turn_id=None):
    if label not in LENGTH_VALUES:
        raise AppError(422, "INVALID_INPUT", "请选择有效的回复篇幅。")
    return _write_preference(db, "communication_style", label, now, scope=scope,
                             turn_id=turn_id, detail="rule_scoped_length_write")


def delete_scoped_length(db, scope, now, value=None):
    return _delete_preference(db, "communication_style", now, scope=scope,
                              value=value, all_values=True)


def delete_length_preference(db, now, scope=None, value=None, all_scopes=False):
    if scope is not None:
        return delete_scoped_length(db, scope, now, value=value)
    if all_scopes:
        return _delete_preference(db, "communication_style", now, scope=None,
                                  value=value, all_values=True)
    return delete_scoped_length(db, "global", now, value=value)


def read_length_preference(db, scope="global"):
    row = active_scoped_length(db, scope)
    return json.loads(row["payload_json"])["preference_value"] if row is not None else None


# ---- personal facts（称呼为显式单值子类，其余统一为普通事实） ----

def matching_facts(db, subtype, now, *, value=None, target=None, active_only=True):
    if subtype not in FACT_SUBTYPES:
        return []
    rows = db.execute(
        SELECT_ITEM + " WHERE m.kind='personal_fact' AND m.status<>'deleted'"
        + (" AND m.status='active'" if active_only else ""),
    ).fetchall()
    matched = []
    for row in rows:
        payload = json.loads(row["payload_json"])
        if payload.get("subtype", "general") != subtype:
            continue
        text = payload["fact_value"]
        if value is not None and _normalize_value(text) != _normalize_value(value):
            continue
        if target is not None and _normalize_value(target) not in _normalize_value(text):
            continue
        score = get_confidence(db, row["memory_id"], now)
        if not active_only or threshold_reached(score):
            matched.append((score, row, text))
    matched.sort(key=lambda result: (result[0], result[1]["updated_at"], result[1]["memory_id"]), reverse=True)
    if active_only and value is None and target is None and subtype in ("nickname", "assistant_name"):
        matched = matched[:1]
    return [(row, fact_value) for _, row, fact_value in matched]


def fact_values(db, topic, now):
    if topic not in FACT_SUBTYPES:
        return []
    return [value for _, value in matching_facts(db, topic, now)]

def write_fact(db, subtype, value, now, turn_id=None, *, statement=None, replace_current=False):
    if subtype not in FACT_SUBTYPES:
        raise AppError(422, "INVALID_INPUT", "请检查个人事实类型。")
    text = statement if subtype == "general" and statement else value
    payload = validate_payload("personal_fact", {"subtype": subtype, "fact_value": text})
    key = _content_key("personal_fact", payload, "global")
    slot = _slot_filter(key) if subtype in ("nickname", "assistant_name") else None
    contenders = _slot_rows(db, slot or ("identity_key=?", (key,)))
    candidate = next((row for row in contenders if row["identity_key"] == key), None)
    source = "explicit_memory_request" if turn_id else "user_confirmation"
    item_id = candidate["memory_id"] if candidate else _record(
        db, "personal_fact", payload, now, state="active", identity_key=key,
    )
    changed = candidate is None or candidate["status"] != "active"
    if subtype in ("nickname", "assistant_name"):
        for old in [row for row in contenders if row["status"] in ("active", "pending") and row["memory_id"] != item_id]:
            _zero_confidence(db, old["memory_id"], now, detail="rule_replaced")
            _replace_version(db, old, item_id, now)
    db.execute(
        "UPDATE memory_items SET status='active', payload_json=?, scope_key='global', revision=revision+1, updated_at=? "
        "WHERE memory_id=?", (json.dumps(payload, ensure_ascii=False), now, item_id),
    )
    _rule_write_confidence(db, item_id, now, "rule_fact_write")
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?", (blocked_digest(db, key),))
    if turn_id or changed:
        _evidence(db, item_id, source, now, turn_id)
    if changed:
        invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone(), changed


def delete_facts(db, subtype, now, *, value=None, target=None, all_values=True):
    rows = matching_facts(db, subtype, now, value=value, target=target, active_only=False)
    if not rows:
        return False
    if value is None and target is None and not all_values:
        return False
    for row, _ in rows:
        _block_content(db, row["kind"], json.loads(row["payload_json"]), row["scope_key"])
    _clear_items(db, [row["memory_id"] for row, _ in rows], now)
    invalidate(db)
    return True


# ---- interaction boundaries（开放主题与行为限制，统一边界类型） ----

def write_boundary(db, payload, now, turn_id=None):
    payload = validate_payload("interaction_boundary", payload)
    key = _content_key("interaction_boundary", payload)
    source = "explicit_memory_request" if turn_id else "user_confirmation"
    existing = db.execute(
        "SELECT memory_id FROM memory_items WHERE identity_key=? AND status IN ('active','pending')",
        (key,),
    ).fetchone()
    if existing is not None:
        item_id = existing["memory_id"]
        db.execute("UPDATE memory_items SET status='active', updated_at=?, revision=revision+1 WHERE memory_id=?",
                   (now, item_id))
        _rule_write_confidence(db, item_id, now, "rule_boundary_write")
        if turn_id:
            _evidence(db, item_id, source, now, turn_id)
        invalidate(db)
        return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone(), False
    item_id = _record(db, "interaction_boundary", payload, now, state="active", identity_key=key)
    _rule_write_confidence(db, item_id, now, "rule_boundary_write")
    _evidence(db, item_id, source, now, turn_id)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?", (blocked_digest(db, key),))
    invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone(), True


def delete_boundaries(db, now, *, subtype=None, target=None, all_values=False):
    rows = db.execute(
        SELECT_ITEM + " WHERE m.kind='interaction_boundary' AND m.status IN ('active','pending')",
    ).fetchall()
    matched = []
    for row in rows:
        payload = json.loads(row["payload_json"])
        boundary_type = payload.get("boundary_type")
        if subtype and boundary_type != subtype:
            continue
        if target:
            haystack = " ".join(filter(None, (payload.get("topic_key"), payload.get("boundary_value"))))
            if _normalize_value(target) not in _normalize_value(haystack):
                continue
        elif not all_values and not subtype:
            continue
        matched.append(row)
    if not matched:
        return False
    for row in matched:
        _block_content(db, "interaction_boundary", json.loads(row["payload_json"]), row["scope_key"])
    _clear_items(db, [row["memory_id"] for row in matched], now)
    invalidate(db)
    return True


# ---- generic memory items ----

def list_items(db):
    now = datetime.now(timezone.utc).isoformat()
    result = []
    for row in db.execute(
        SELECT_ITEM + " WHERE m.status IN ('active','pending') ORDER BY m.updated_at DESC, m.memory_id",
    ):
        view = item_view(row)
        view["confidence"] = round(get_confidence(db, view["id"], now), 3)
        result.append(view)
    return result


def confidence_audit(db, memory_id):
    return [dict(row) for row in db.execute(
        """SELECT event_type, score, detail, created_at FROM memory_confidence_audit
           WHERE memory_id=? ORDER BY event_id""", (memory_id,),
    )]


def memory_timeline(db, memory_id, now=None):
    row = db.execute(
        "SELECT status, updated_at FROM memory_items WHERE memory_id=?", (memory_id,),
    ).fetchone()
    if row is None:
        return None
    now = now or datetime.now(timezone.utc).isoformat()
    raw = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    events = []
    for event in confidence_events(db, memory_id):
        events.append({"type": "evidence", **event})
    for event in confidence_audit(db, memory_id):
        events.append({"type": "audit", "event": event["event_type"], **event})
    events.sort(key=lambda item: item.get("created_at") or "")
    return {
        "memory_id": memory_id, "status": row["status"],
        "confidence": round(get_confidence(db, memory_id, now), 3),
        "score": raw["score"] if raw is not None else None,
        "score_updated_at": raw["updated_at"] if raw is not None else None,
        "events": events,
    }


def item_view(row):
    payload = json.loads(row["payload_json"])
    view = {
        "id": row["memory_id"], "kind": row["kind"], "payload": payload,
        **{key: row[key] for key in ("scope_key", "status", "revision", "source_turn_id",
                                     "source_session_id", "source_type", "created_at", "updated_at")},
    }
    if row["kind"] == "personal_fact" and payload.get("subtype") in ("nickname", "assistant_name"):
        view["semantic"] = payload["subtype"]
    return view


def active_recall_items(db, now=None):
    now = now or datetime.now(timezone.utc).isoformat()
    rows = db.execute(
        SELECT_ITEM + """ WHERE m.status='active'
            AND m.kind<>'memory_operation_preference'
            ORDER BY m.updated_at DESC, m.memory_id""",
    )
    result = []
    for row in rows:
        try:
            item = item_view(row)
            item["confidence"] = get_confidence(db, item["id"], now)
            if not threshold_reached(item["confidence"]):
                continue
            item["payload"] = validate_payload(item["kind"], item["payload"])
            terms = json.loads(row["retrieval_terms"])
            item["terms"] = [term for term in terms if isinstance(term, str)] if isinstance(terms, list) else []
            result.append(item)
        except (AppError, TypeError, ValueError, KeyError):
            continue
    return result


def record_access(db, ids, now):
    db.executemany(
        """UPDATE memory_items SET last_accessed_at=?, access_count=access_count+1
           WHERE memory_id=? AND status='active'""", ((now, item_id) for item_id in dict.fromkeys(ids)),
    )


def delete_item(db, row, now, *, block_profile=True):
    if row["kind"] == "user_profile" and block_profile:
        payload = json.loads(row["payload_json"])
        dismiss_profile(db, payload["dimension"], payload["value"], now)
        return
    if row["status"] == "pending":
        if row["payload_json"]:
            _block_content(db, row["kind"], json.loads(row["payload_json"]), row["scope_key"])
        _clear_items(db, [row["memory_id"]], now)
        invalidate(db)
        return
    payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
    if (row["kind"] == "personal_fact" and payload.get("subtype") in ("nickname", "assistant_name")
            and row["status"] == "active"):
        prefix = "|".join(row["identity_key"].split("|")[:3])
        related = db.execute(
            "SELECT memory_id, kind, payload_json, scope_key FROM memory_items WHERE identity_key GLOB ? AND status<>'deleted'",
            (prefix + "|*",),
        ).fetchall()
    else:
        related = db.execute(
            """WITH RECURSIVE family(id) AS (
                SELECT memory_id FROM memory_items WHERE identity_key=?
                UNION SELECT m.memory_id FROM family f JOIN memory_items m ON m.superseded_by=f.id
                UNION SELECT m.superseded_by FROM family f JOIN memory_items m ON m.memory_id=f.id
                      WHERE m.superseded_by IS NOT NULL
            ) SELECT DISTINCT m.memory_id, m.kind, m.payload_json, m.scope_key
              FROM memory_items m JOIN family f ON f.id=m.memory_id""",
            (row["identity_key"],),
        ).fetchall()
    for item in related:
        if item["payload_json"] and item["kind"]:
            _block_content(db, item["kind"], json.loads(item["payload_json"]), item["scope_key"])
    _clear_items(db, [item["memory_id"] for item in related], now)
    invalidate(db)


def register_pending(db, kind, payload, turn_id, evidence, now, terms=(), *,
                     relation="new", strength="implicit", target_id=None, scope_key="global", check_revision=True):
    if check_revision and not turn_revision_current(db, turn_id):
        return False
    payload = validate_payload(kind, payload)
    if _content_blocked(db, kind, payload, scope_key):
        return False
    if kind == "user_profile":
        if db.execute(
            "SELECT 1 FROM memory_profile_blocks WHERE dimension=? AND label=?",
            (payload["dimension"], payload["value"]),
        ).fetchone():
            return False
    relation = relation if relation in CONFIDENCE_RELATIONS else "new"
    strength = strength if strength in CONFIDENCE_STRENGTHS else "implicit"
    key = _identity(kind, payload, scope_key)
    evidence_text = evidence[0][1] if evidence else None
    target = None
    if target_id and relation in ("support", "contradict", "replace"):
        target = db.execute(
            """SELECT * FROM memory_items WHERE memory_id=?
               AND status IN ('active','pending')""",
            (target_id,),
        ).fetchone()
        if target is not None and not target["payload_json"]:
            target = None
        if target is not None and (target["kind"] != kind or target["scope_key"] != scope_key):
            target = None
        if target is not None and relation in ("contradict", "replace") and kind == "personal_fact":
            target_payload = json.loads(target["payload_json"])
            if target_payload.get("subtype", "general") != payload.get("subtype", "general"):
                target = None
        if (target is not None and relation == "support"
                and target["identity_key"] != key and kind == "personal_fact"):
            target_payload = json.loads(target["payload_json"])
            if target_payload.get("subtype") != payload.get("subtype"):
                target = None
    if relation in ("support", "contradict", "replace") and target is None:
        return False
    if target is not None and relation == "support":
        same = target["identity_key"] == key and json.loads(target["payload_json"]) == payload
        for reference, quote in evidence:
            _evidence(db, target["memory_id"], "user_statement_extraction", now, reference, quote)
        record_confidence_event(
            db, target["memory_id"], turn_id, "support", "model_extraction", now,
            strength=strength, evidence_text=evidence_text,
        )
        _reconcile_status(db, target["memory_id"], now)
        if same:
            status = db.execute(
                "SELECT status FROM memory_items WHERE memory_id=?", (target["memory_id"],),
            ).fetchone()["status"]
            return status == "pending"
        return False
    if target is not None and relation in ("contradict", "replace"):
        same_target = target["identity_key"] == key
        for reference, quote in evidence:
            _evidence(db, target["memory_id"], "user_statement_extraction", now, reference, quote)
        score = record_confidence_event(
            db, target["memory_id"], turn_id, relation, "model_extraction", now,
            strength=strength, evidence_text=evidence_text,
        )
        if score is not None:
            _reconcile_status(db, target["memory_id"], now)
        if same_target:
            return False
    row = db.execute(
        """SELECT memory_id, status FROM memory_items WHERE identity_key=?
           AND status IN ('active','pending') ORDER BY status""", (key,),
    ).fetchone()
    item_id = row["memory_id"] if row else _record(db, kind, payload, now, state="pending", scope=scope_key, identity_key=key)
    record_confidence_event(
        db, item_id, turn_id, "support" if row else "new", "model_extraction", now,
        strength=strength, evidence_text=evidence_text,
    )
    if row and row["status"] == "active":
        for reference, quote in evidence:
            _evidence(db, item_id, "user_statement_extraction", now, reference, quote)
        return False
    if terms:
        db.execute("UPDATE memory_items SET retrieval_terms=? WHERE memory_id=?",
                   (json.dumps(terms, ensure_ascii=False), item_id))
    for reference, quote in evidence:
        _evidence(db, item_id, "user_statement_extraction", now, reference, quote)
    _reconcile_status(db, item_id, now)
    return True


def resolve_generic(db, row, payload, now, *, conflict=None, scope_key=None):
    kind = row["kind"]
    scope = scope_key or row["scope_key"]
    key = _identity(kind, payload, scope)
    other = db.execute(
        SELECT_ITEM + " WHERE m.identity_key=? AND m.status='active' AND m.memory_id<>?",
        (key, row["memory_id"]),
    ).fetchone()
    if other:
        _copy_evidence(db, row["memory_id"], other["memory_id"])
        _zero_confidence(db, row["memory_id"], now, detail="rule_replaced")
        _replace_version(db, row, other["memory_id"], now)
        _confirm_confidence(db, other["memory_id"], now)
        invalidate(db)
        return other, False
    if conflict:
        _replace_version(db, conflict, None, now)
    same_content = json.loads(row["payload_json"]) == payload and row["scope_key"] == scope
    if row["status"] != "active" and same_content:
        item_id = row["memory_id"]
        db.execute(
            "UPDATE memory_items SET status='active', scope_key=?, updated_at=?, revision=revision+1 WHERE memory_id=?",
            (scope, now, item_id),
        )
        _evidence(db, item_id, "user_confirmation", now)
    else:
        item_id = _record(db, kind, payload, now, scope=scope, identity_key=key)
        _copy_evidence(db, row["memory_id"], item_id)
        terms = json.loads(row["retrieval_terms"] or "[]")
        values = " ".join(str(value) for value in payload.values())
        texts = [record[0] for record in db.execute(
            "SELECT evidence_text FROM memory_evidence WHERE memory_id=?", (row["memory_id"],),
        ).fetchall() if record[0]]
        kept = [
            term for term in terms if isinstance(term, str)
            and (term in values or any(term in text for text in texts))
        ]
        if kept:
            db.execute("UPDATE memory_items SET retrieval_terms=? WHERE memory_id=?",
                       (json.dumps(kept, ensure_ascii=False), item_id))
        _zero_confidence(db, row["memory_id"], now, detail="rule_replaced")
        _replace_version(db, row, item_id, now)
        _evidence(db, item_id, "user_confirmation", now)
    if conflict:
        db.execute("UPDATE memory_items SET superseded_by=? WHERE memory_id=?", (item_id, conflict["memory_id"]))
    _confirm_confidence(db, item_id, now)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?",
               (blocked_digest(db, _content_key(kind, payload, scope)),))
    invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone(), True


def resolve_semantic_fact(db, row, value, now, *, conflict=None):
    payload = json.loads(row["payload_json"])
    subtype = payload.get("subtype", "general")
    slot = _slot_filter(row["identity_key"])
    active = matching_facts(db, subtype, now)
    if row["status"] != "active" and active and conflict is None:
        raise AppError(409, "MEMORY_CONFLICT", "请选择要替换的记忆。")
    if conflict is not None and (conflict["status"] != "active" or _slot_filter(conflict["identity_key"]) != slot):
        raise AppError(422, "INVALID_INPUT", "请选择一条同类且仍生效的记忆作为替换目标。")
    updated, changed = write_fact(db, subtype, value, now)
    if row["status"] != "active" and updated["memory_id"] != row["memory_id"]:
        _zero_confidence(db, row["memory_id"], now, detail="user_corrected_candidate")
        _replace_version(db, row, updated["memory_id"], now)
        invalidate(db)
    return updated, changed


# ---- memory_operation_preference（软偏好，只影响后台提取提示） ----

def write_operation_preference(db, operation, target, now, turn_id=None):
    payload = validate_payload(
        OPERATION_TYPE, {"operation": operation, "target": target},
    )
    key = _content_key(OPERATION_TYPE, payload, "global")
    existing = db.execute(
        "SELECT * FROM memory_items WHERE identity_key=? AND status IN ('active','pending')", (key,),
    ).fetchone()
    if existing is not None:
        _rule_write_confidence(db, existing["memory_id"], now, "rule_operation_preference")
        if turn_id:
            _evidence(db, existing["memory_id"], "explicit_memory_request", now, turn_id)
        invalidate(db)
        return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (existing["memory_id"],)).fetchone(), False
    item_id = str(uuid4())
    opposite = "allow_recording" if operation == "avoid_recording" else "avoid_recording"
    rows = db.execute(
        "SELECT memory_id, payload_json FROM memory_items WHERE kind=? AND status IN ('active','pending')",
        (OPERATION_TYPE,),
    ).fetchall()
    normalized_target = canonical_operation_target(payload["target"])
    old_rows = []
    for row in rows:
        old_payload = json.loads(row["payload_json"])
        if (old_payload.get("operation") == opposite
                and canonical_operation_target(old_payload.get("target", "")) == normalized_target):
            old_rows.append(row)
    _record(db, OPERATION_TYPE, payload, now, state="active", item_id=item_id, identity_key=key)
    for old in old_rows:
        _zero_confidence(db, old["memory_id"], now, detail="rule_replaced")
        _replace_version(db, old, item_id, now)
    _rule_write_confidence(db, item_id, now, "rule_operation_preference")
    _evidence(db, item_id, "explicit_memory_request", now, turn_id)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?", (blocked_digest(db, key),))
    invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone(), True


def operation_preference_rows(db, now=None):
    rows = db.execute(
        SELECT_ITEM + " WHERE m.kind=? AND m.status='active' ORDER BY m.updated_at DESC, m.memory_id",
        (OPERATION_TYPE,),
    ).fetchall()
    if now is None:
        return [dict(row) for row in rows]
    result = []
    for row in rows:
        if threshold_reached(get_confidence(db, row["memory_id"], now)):
            result.append(dict(row))
    return result


def _resolve_operation_preferences(rows, confidence_of):
    result = {"avoid_recording": [], "allow_recording": []}
    resolved = {}
    for row in rows:
        payload = json.loads(row["payload_json"])
        operation = payload.get("operation")
        target = payload.get("target")
        if operation not in result or not isinstance(target, str):
            continue
        canonical = canonical_operation_target(target)
        if not canonical:
            continue
        key = _normalize_value(canonical)
        candidate = (
            confidence_of(row),
            row.get("updated_at") or "",
            row.get("memory_id") or "",
        )
        if key not in resolved or candidate > resolved[key][0]:
            resolved[key] = (candidate, operation, canonical)
    for _, operation, target in resolved.values():
        if target not in result[operation]:
            result[operation].append(target)
    return result


def active_operation_preferences(db, now=None):
    now = now or datetime.now(timezone.utc).isoformat()
    rows = operation_preference_rows(db, now)
    return _resolve_operation_preferences(
        rows, lambda row: get_confidence(db, row["memory_id"], now),
    )


def active_avoid_targets(db, now=None):
    return active_operation_preferences(db, now)["avoid_recording"]


def delete_operation_preference(db, now, *, target=None):
    rows = operation_preference_rows(db)
    if target:
        normalized = _normalize_value(canonical_operation_target(target))
        rows = [
            row for row in rows
            if normalized in _normalize_value(canonical_operation_target(
                json.loads(row["payload_json"]).get("target", "")))
            or _normalize_value(canonical_operation_target(
                json.loads(row["payload_json"]).get("target", ""))) in normalized
        ]
    if not rows:
        return False
    for row in rows:
        _block_content(db, OPERATION_TYPE, json.loads(row["payload_json"]), row["scope_key"])
    _clear_items(db, [row["memory_id"] for row in rows], now)
    invalidate(db)
    return True


def _delete_other_preferences(db, type_id, now):
    return _delete_preference(db, type_id, now, scope=None, value=None, all_values=True)


def _expire_facts(db, subtype, now, target=None):
    matches = matching_facts(db, subtype, now, target=target)
    if not matches:
        return False
    for row, _ in matches:
        db.execute(
            "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
            (now, row["memory_id"]),
        )
        _zero_confidence(db, row["memory_id"], now, detail="rule_expire")
    invalidate(db)
    return True


def apply_rule_operations(db, turn_id, now, operations):
    targets = []
    saved_names = []
    replies = []

    def add_target(target):
        if target not in targets:
            targets.append(target)

    for operation in operations:
        type_id = operation.type_id
        action = operation.operation
        if action == "clarify":
            if operation.target == "save":
                return "你希望我具体记住哪一项？请把要保存的内容再说一下。"
            return AMBIGUOUS_DELETE
        payload = validate_payload(type_id, operation.payload or {}) if action == "set" else None
        changed, target, reply, saved_name = get_type(type_id).apply_rule_action(
            db, operation, now, turn_id, payload=payload,
        )
        if changed and target:
            add_target(target)
        if saved_name and saved_name not in saved_names:
            saved_names.append(saved_name)
        if reply is not None:
            replies.append(reply)

    parts = []
    if saved_names:
        parts.append("已保存你的" + "、".join(saved_names) + "。")
    parts.extend(replies)
    if targets:
        record_batch(db, targets)
    if parts:
        return "".join(parts)
    if operations and all(op.operation == "delete" for op in operations):
        return "目前没有对应的记忆需要清除。"
    return "已处理你的记忆请求。"
