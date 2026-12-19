"""Unified SQLite memory records, profile labels and preference configuration."""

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
from app.memory_content import content_permitted, payload_value, validate_payload
from app.memory_rules import FACT_NAMES, FACT_VALUE, MULTI_VALUE_FACTS, fact_statement, fact_subject, match_fact_input
from app.profile import known_profile_label, current_profile_evidence


logger = logging.getLogger(__name__)
SUPPORT_DELTA = 1.0
IMPLICIT_CONTRADICT_DELTA = -2.0
EXPLICIT_CONTRADICT_DELTA = -3.0
ACTIVATION_THRESHOLD = 2.5
RETENTION_THRESHOLD = 0.5
DECAY_PER_DAY = 0.02
MIN_CONFIDENCE = -10.0
PENDING_TTL_DAYS = 365
CONFIDENCE_RELATIONS = ("new", "support", "contradict", "replace")
CONFIDENCE_STRENGTHS = ("explicit", "implicit")

LENGTH_LABELS = ("brief", "detailed")
STRATEGY_LABELS = ("listen", "reflect", "next_step")
PREFERRED_STRATEGY_KEY = "companionship_preference|preferred_strategy|global"
FACT_COMMANDS = MULTI_VALUE_FACTS | {"nickname"}
VISIBLE_STATES = ("active", "pending", "conflict_pending")
AMBIGUOUS_DELETE = "告诉我具体是哪一条，例如陪伴方式、回复篇幅或保存的事实，我再处理。"
BOUNDARY_NAMES = {
    **FACT_NAMES,
    "preferred_strategy": "陪伴偏好", "reply_length": "回复篇幅偏好",
    "personal_fact": "个人事实", "user_profile": "用户画像",
}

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
        status TEXT NOT NULL CHECK(status IN ('active','pending','staged','superseded','conflict_pending','expired','deleted')),
        revision INTEGER NOT NULL DEFAULT 1,
        superseded_by TEXT REFERENCES memory_items(memory_id),
        created_at TEXT, updated_at TEXT, deleted_at TEXT,
        last_accessed_at TEXT, access_count INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS memory_live_identity
        ON memory_items(identity_key, status) WHERE status IN ('active','pending','conflict_pending')""",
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
        turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
        mode TEXT NOT NULL CHECK(mode IN ('ordinary','explicit')),
        status TEXT NOT NULL CHECK(status IN ('waiting','running','accumulated','empty','interrupted')),
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_scope_blocks (
        scope_key TEXT PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES memory_items(memory_id)
    )""",
    """CREATE TABLE IF NOT EXISTS memory_turn_operations (
        turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
        receipt TEXT NOT NULL, remaining_text TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_turn_revisions (
        turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE, revision INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memory_write_batches (
        id INTEGER PRIMARY KEY, targets TEXT NOT NULL, strategy_id TEXT, strategy_updated_at TEXT
    )""",
)

SELECT_ITEM = """
SELECT m.*, e.turn_id AS source_turn_id, e.session_id AS source_session_id,
       e.source_type AS source_type,
       EXISTS(SELECT 1 FROM memory_scope_blocks b WHERE b.memory_id=m.memory_id) AS controls_storage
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


def _semantic_identity(semantic, scope="global"):
    return f"personal_fact|semantic|{semantic}|{scope}"


def _semantic_of(identity_key):
    if not identity_key:
        return None
    parts = identity_key.split("|")
    if len(parts) in (4, 5) and parts[0] == "personal_fact" and parts[1] == "semantic":
        return parts[2]
    return None


def _content_key(kind, payload, scope="global"):
    if kind == "user_profile":
        return f"user_profile|{payload['dimension']}|{payload['value']}"
    digest = sha256(_normalize_value(payload_value(kind, payload)).encode()).hexdigest()
    if kind == "personal_fact":
        return f"personal_fact|{scope}|{digest}"
    subtype = payload[next(key for key in payload if key != "fact_value" and not key.endswith("_value"))]
    return f"{kind}|{subtype}|{scope}|{digest}"


def _identity(kind, payload, scope="global", semantic=None):
    if kind == "user_profile":
        return f"user_profile|{payload['dimension']}|{payload['value']}"
    if kind == "personal_fact" and semantic == "nickname":
        digest = sha256(_normalize_value(payload["fact_value"]).encode()).hexdigest()
        return f"{_semantic_identity(semantic, scope)}|{digest}"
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
            created=None, scope="global", semantic=None, identity_key=None):
    item_id = item_id or str(uuid4())
    db.execute(
        """INSERT INTO memory_items(memory_id, kind, payload_json, identity_key,
           status, created_at, updated_at, scope_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (item_id, kind, json.dumps(payload, ensure_ascii=False),
         identity_key or _identity(kind, payload, scope, semantic), state, created or now, now, scope),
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


def evidence_delta(relation, strength="implicit"):
    if relation not in CONFIDENCE_RELATIONS:
        raise ValueError(f"unknown confidence relation: {relation}")
    if strength not in CONFIDENCE_STRENGTHS:
        raise ValueError(f"unknown confidence strength: {strength}")
    if relation in ("new", "support"):
        return SUPPORT_DELTA
    if relation == "replace":
        return EXPLICIT_CONTRADICT_DELTA
    return EXPLICIT_CONTRADICT_DELTA if strength == "explicit" else IMPLICIT_CONTRADICT_DELTA


def decayed_score(score, last_at, now, *, decay_per_day=DECAY_PER_DAY):
    if last_at is None or score <= 0:
        return float(score)
    days = int(elapsed_days(last_at, now))
    return max(0.0, float(score) - decay_per_day * days)


def apply_delta(score, relation, strength="implicit"):
    return max(MIN_CONFIDENCE, float(score) + evidence_delta(relation, strength))


def apply_evidence(score, last_at, now, relation, strength="implicit", *, decay_per_day=DECAY_PER_DAY):
    base = decayed_score(score, last_at, now, decay_per_day=decay_per_day)
    return apply_delta(base, relation, strength)


def threshold_reached(score):
    return score >= ACTIVATION_THRESHOLD


def should_retain(score):
    return score >= RETENTION_THRESHOLD


def _default_confidence(db, memory_id):
    item = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    if item is None:
        return 0.0
    return ACTIVATION_THRESHOLD if item["status"] == "active" else 0.0


def get_confidence(db, memory_id, now=None):
    row = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    if row is None:
        return _default_confidence(db, memory_id)
    if now is None:
        return float(row["score"])
    return decayed_score(row["score"], row["updated_at"], now)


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
    delta = evidence_delta(relation, strength)
    row = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    if row is None:
        base = _default_confidence(db, memory_id)
        new_score = apply_delta(base, relation, strength)
    else:
        new_score = apply_evidence(row["score"], row["updated_at"], now, relation, strength)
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
    row = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    current = (
        decayed_score(row["score"], row["updated_at"], now)
        if row is not None else _default_confidence(db, memory_id)
    )
    score = max(current, ACTIVATION_THRESHOLD)
    _set_confidence(db, memory_id, score, now)
    record_audit(db, memory_id, event_type, score, now, detail)


def _rule_write_confidence(db, memory_id, now, detail="rule_write"):
    _confirm_confidence(db, memory_id, now, event_type="rule_write", detail=detail)


def _zero_confidence(db, memory_id, now, *, detail="rule_zero"):
    _set_confidence(db, memory_id, 0.0, now)
    record_audit(db, memory_id, "rule_zero", 0.0, now, detail)


def _slot_filter(identity_key):
    if _semantic_of(identity_key) == "nickname":
        prefix = "|".join(identity_key.split("|")[:4])
        return "identity_key GLOB ?", (prefix + "|*",)
    length_keys = tuple(_profile_key("style", label) for label in LENGTH_LABELS)
    if identity_key in length_keys:
        return "identity_key IN (?, ?)", length_keys
    return None


def _slot_rows(db, slot, states=("active", "pending", "conflict_pending")):
    condition, values = slot
    placeholders = ", ".join("?" for _ in states)
    return db.execute(
        f"SELECT * FROM memory_items WHERE {condition} AND status IN ({placeholders})",
        (*values, *states),
    ).fetchall()


def _compete_for_slot(db, slot, now):
    rows = _slot_rows(db, slot)
    eligible = []
    for row in rows:
        score = get_confidence(db, row["memory_id"], now)
        threshold = RETENTION_THRESHOLD if row["status"] == "active" else ACTIVATION_THRESHOLD
        if score >= threshold:
            eligible.append((score, row["status"] == "active", row["memory_id"]))
    winner = max(eligible, default=(0, False, None))[2]
    changed = False
    # Move the previous winner out of active before promoting its challenger.
    for row in sorted(rows, key=lambda row: row["status"] != "active"):
        item_id = row["memory_id"]
        state = "active" if item_id == winner else "conflict_pending" if winner else "pending"
        if state == row["status"]:
            continue
        db.execute(
            "UPDATE memory_items SET status=?, updated_at=?, revision=revision+1 WHERE memory_id=?",
            (state, now, item_id),
        )
        if state == "active" or row["status"] == "active":
            record_audit(db, item_id, "activated" if state == "active" else "slot_displaced",
                         get_confidence(db, item_id, now), now)
        changed = True
    if changed:
        invalidate(db)
    return changed


def _activate_candidate(db, memory_id, now):
    row = db.execute("SELECT * FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    if row is None or row["status"] not in ("pending", "conflict_pending"):
        return False
    slot = _slot_filter(row["identity_key"])
    if slot:
        _compete_for_slot(db, slot, now)
        return db.execute("SELECT status FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()[0] == "active"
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
           WHERE identity_key=? AND status IN ('pending','conflict_pending') AND memory_id<>?""",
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


def _fade_if_needed(db, memory_id, now):
    row = db.execute("SELECT * FROM memory_items WHERE memory_id=?", (memory_id,)).fetchone()
    if row is None or row["status"] != "active":
        return False
    confidence = db.execute(
        "SELECT score, updated_at FROM memory_confidence WHERE memory_id=?", (memory_id,),
    ).fetchone()
    if confidence is None:
        return False
    score = decayed_score(confidence["score"], confidence["updated_at"], now)
    slot = _slot_filter(row["identity_key"])
    if score >= RETENTION_THRESHOLD:
        return _compete_for_slot(db, slot, now) if slot else False
    db.execute(
        "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
        (now, memory_id),
    )
    record_audit(db, memory_id, "faded", score, now, f"below_retention={RETENTION_THRESHOLD}")
    if slot:
        _compete_for_slot(db, slot, now)
    elif not db.execute(
        "SELECT 1 FROM memory_items WHERE identity_key=? AND status='active'", (row["identity_key"],),
    ).fetchone():
        db.execute(
            """UPDATE memory_items SET status='pending', revision=revision+1, updated_at=?
               WHERE identity_key=? AND status='conflict_pending'""",
            (now, row["identity_key"]),
        )
    invalidate(db)
    return True


def expire_faded(db, now):
    rows = db.execute(
        """SELECT m.memory_id, m.identity_key, c.score, c.updated_at AS confidence_updated_at
           FROM memory_items m JOIN memory_confidence c ON c.memory_id=m.memory_id
           WHERE m.status='active'""",
    ).fetchall()
    changed = False
    faded_slots = set()
    for row in rows:
        score = decayed_score(row["score"], row["confidence_updated_at"], now)
        if score >= RETENTION_THRESHOLD:
            continue
        db.execute(
            "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
            (now, row["memory_id"]),
        )
        record_audit(db, row["memory_id"], "faded", score, now, f"below_retention={RETENTION_THRESHOLD}")
        slot = _slot_filter(row["identity_key"])
        if slot:
            faded_slots.add(slot)
        elif not db.execute(
            "SELECT 1 FROM memory_items WHERE identity_key=? AND status='active'", (row["identity_key"],),
        ).fetchone():
            db.execute(
                """UPDATE memory_items SET status='pending', revision=revision+1, updated_at=?
                   WHERE identity_key=? AND status='conflict_pending'""",
                (now, row["identity_key"]),
            )
        changed = True
    for slot in faded_slots:
        _compete_for_slot(db, slot, now)
    changed = expire_stale_pending(db, now) or changed
    if changed:
        invalidate(db)
    return changed


def expire_stale_pending(db, now):
    cutoff = (_parse_time(now) - timedelta(days=PENDING_TTL_DAYS)).isoformat()
    rows = db.execute(
        """SELECT m.memory_id, COALESCE(c.updated_at, m.updated_at, m.created_at) AS last_activity
           FROM memory_items m LEFT JOIN memory_confidence c ON c.memory_id=m.memory_id
           WHERE m.status IN ('pending','conflict_pending')""",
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


def extraction_memory_context(db, limit=24):
    rows = db.execute(
        """SELECT memory_id, kind, payload_json FROM memory_items
           WHERE status IN ('active','pending','conflict_pending') AND kind IS NOT NULL
           ORDER BY updated_at DESC, memory_id LIMIT ?""",
        (limit,),
    ).fetchall()
    fields = {
        "user_profile": "value", "personal_fact": "fact_value",
        "companionship_preference": "preference_value",
        "interaction_boundary": "boundary_value",
    }
    result = []
    for row in rows:
        field = fields.get(row["kind"])
        if field is None or not row["payload_json"]:
            continue
        try:
            value = json.loads(row["payload_json"]).get(field)
        except (TypeError, ValueError):
            continue
        if not isinstance(value, str) or not value:
            continue
        result.append({
            "ref": f"M{len(result) + 1}", "memory_id": row["memory_id"],
            "kind": row["kind"], "value": value,
        })
    return result


def initialize(db):
    for statement in SCHEMA:
        db.execute(statement)
    now = datetime.now(timezone.utc).isoformat()
    for state, score in (("active", ACTIVATION_THRESHOLD), ("pending", 1.0), ("conflict_pending", 1.0)):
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
        db.execute("DELETE FROM memory_scope_blocks WHERE memory_id=?", (item_id,))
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


def preference_view(row, db=None):
    if row is None:
        return None
    view = {"id": row["preference_id"], "kind": "preferred_strategy", "value": row["value"],
            **{key: row[key] for key in ("source_turn_id", "created_at", "updated_at")}}
    if db is not None:
        # Keep the public preference ID stable while each value has its own memory ID.
        initial = db.execute(
            """SELECT memory_id, created_at FROM memory_items WHERE identity_key=?
               ORDER BY created_at, rowid LIMIT 1""",
            (PREFERRED_STRATEGY_KEY,),
        ).fetchone()
        if initial:
            view.update(id=initial["memory_id"], created_at=initial["created_at"])
        if row["source_turn_id"]:
            view["source_session_id"] = row["source_session_id"]
    return view


def _preference_payload(value):
    return {"preference_type": "companionship_style", "preference_value": value}


def preference_row(db, *, include_faded=False):
    row = db.execute(
        SELECT_ITEM + " WHERE m.identity_key=? AND m.status='active'",
        (PREFERRED_STRATEGY_KEY,),
    ).fetchone()
    if row is None:
        return None
    if not include_faded:
        now = datetime.now(timezone.utc).isoformat()
        if not should_retain(get_confidence(db, row["memory_id"], now)):
            return None
    return {**dict(row), "preference_id": row["memory_id"],
            "value": json.loads(row["payload_json"])["preference_value"]}


def write_preference(db, value, now, turn_id=None):
    if value not in STRATEGY_LABELS:
        raise AppError(422, "INVALID_INPUT", "请选择有效的陪伴偏好。")
    if scope_blocked(db, "preferred_strategy"):
        raise AppError(409, "MEMORY_RESTRICTED", "你已限制保存这类记忆。可以先到记忆中调整限制。")
    old = preference_row(db, include_faded=True)
    source = "explicit_memory_request" if turn_id else "user_confirmation"
    if old and old["value"] == value:
        _rule_write_confidence(db, old["preference_id"], now, "rule_preferred_strategy")
        if turn_id:
            _evidence(db, old["preference_id"], source, now, turn_id)
        return old, False
    payload = _preference_payload(value)
    item_id = _record(db, "companionship_preference", payload, now, state="staged",
                      identity_key=PREFERRED_STRATEGY_KEY)
    if old:
        _zero_confidence(db, old["preference_id"], now, detail="rule_replaced")
        _replace_version(db, old, item_id, now)
    db.execute("UPDATE memory_items SET status='active' WHERE memory_id=?", (item_id,))
    _rule_write_confidence(db, item_id, now, "rule_preferred_strategy")
    _evidence(db, item_id, source, now, turn_id)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?",
               (blocked_digest(db, _content_key("companionship_preference", payload)),))
    invalidate(db)
    return preference_row(db, include_faded=True), True


def delete_preference(db, now):
    rows = db.execute(
        "SELECT memory_id, payload_json FROM memory_items WHERE identity_key=?",
        (PREFERRED_STRATEGY_KEY,),
    ).fetchall()
    if not rows:
        return False
    for row in rows:
        _block_content(db, "companionship_preference", json.loads(row["payload_json"]))
    _clear_items(db, [row["memory_id"] for row in rows], now)
    db.execute("UPDATE memory_write_batches SET strategy_id=NULL, strategy_updated_at=NULL")
    invalidate(db)
    return True


def record_batch(db, targets):
    strategy = preference_row(db) if targets == ["preferred_strategy"] else None
    db.execute(
        "INSERT INTO memory_write_batches(targets, strategy_id, strategy_updated_at) VALUES (?, ?, ?)",
        (json.dumps(targets), strategy["preference_id"] if strategy else None,
         strategy["updated_at"] if strategy else None),
    )


def delete_last_preference(db, now):
    batch = db.execute("SELECT * FROM memory_write_batches ORDER BY id DESC LIMIT 1").fetchone()
    strategy = preference_row(db)
    if (batch is None or strategy is None or batch["strategy_id"] != strategy["preference_id"]
            or batch["strategy_updated_at"] != strategy["updated_at"]):
        return AMBIGUOUS_DELETE
    delete_preference(db, now)
    return "刚才记下的长期陪伴偏好已清除。"


# ---- profile labels (style brief/detailed are the global reply-length preference) ----

def _block_profile(db, dimension, label):
    db.execute("INSERT OR IGNORE INTO memory_profile_blocks VALUES (?, ?)", (dimension, label))


def _profile_key(dimension, label):
    return f"user_profile|{dimension}|{label}"


def find_profile(db, dimension, label):
    return db.execute(
        SELECT_ITEM + " WHERE m.identity_key=? AND m.status IN ('active','pending','conflict_pending') ORDER BY m.status",
        (_profile_key(dimension, label),),
    ).fetchone()


def profile_view(row):
    payload = json.loads(row["payload_json"])
    return {"dimension": payload.get("dimension", "style"), "label": payload["value"],
            "status": "confirmed" if row["status"] == "active" else "candidate",
            **{key: row[key] for key in ("source_turn_id", "source_session_id", "updated_at")}}


def profile_rows(db, confirmed_only=False, *, with_ids=False):
    candidates = "active" if confirmed_only else "pending"
    conflicts = "active" if confirmed_only else "conflict_pending"
    rows = db.execute(
        SELECT_ITEM + """ WHERE m.kind='user_profile'
           AND m.scope_key='global' AND m.status IN ('active', ?, ?) ORDER BY m.updated_at DESC, m.memory_id""",
        (candidates, conflicts),
    )
    result = []
    for row in rows:
        profile = profile_view(row)
        if with_ids:
            profile["memory_id"] = row["memory_id"]
            profile["reply_length"] = (profile["dimension"] == "style" and profile["label"] in LENGTH_LABELS)
        result.append(profile)
    return result


def clear_length_candidates(db, now):
    for label in LENGTH_LABELS:
        _block_profile(db, "style", label)
        pending = db.execute(
            "SELECT memory_id FROM memory_items WHERE identity_key=? AND status IN ('pending','conflict_pending')",
            (_profile_key("style", label),),
        ).fetchall()
        _clear_items(db, [row["memory_id"] for row in pending], now)


def dismiss_profile(db, dimension, label, now):
    _block_profile(db, dimension, label)
    ids = [row[0] for row in db.execute(
        "SELECT memory_id FROM memory_items WHERE identity_key=?", (_profile_key(dimension, label),),
    )]
    _clear_items(db, ids, now)
    invalidate(db)


def register_profile_candidates(db, candidates, turn_id, now, *, user_text=""):
    if not candidates or not turn_revision_current(db, turn_id) or scope_blocked(db, "user_profile"):
        return
    for dimension, label in candidates:
        if not known_profile_label(dimension, label):
            continue
        if db.execute(
            "SELECT 1 FROM memory_profile_blocks WHERE dimension=? AND label=?", (dimension, label),
        ).fetchone():
            continue
        row = find_profile(db, dimension, label)
        quote = current_profile_evidence(dimension, label, user_text) if content_permitted(user_text) else None
        if row and row["status"] == "active" and quote is None:
            continue
        item_id = row["memory_id"] if row else _record(
            db, "user_profile", {"dimension": dimension, "value": label}, now, state="pending",
        )
        if quote:
            _evidence(db, item_id, "user_statement_extraction", now, turn_id, quote)
            record_confidence_event(db, item_id, turn_id, "support" if row else "new",
                                    "model_profile_output", now, evidence_text=quote)
            _activate_candidate(db, item_id, now)
        else:
            _evidence(db, item_id, "model_profile_output", now, turn_id)
            if row is None:
                _set_confidence(db, item_id, 0.0, now)


def activate_profile(db, dimension, label, now, *, original=None, turn_id=None):
    if scope_blocked(db, "user_profile"):
        raise AppError(409, "MEMORY_RESTRICTED", "你已限制保存画像。可以先到记忆中调整限制。")
    if dimension == "style" and label in LENGTH_LABELS:
        opposite = "detailed" if label == "brief" else "brief"
        dismiss_profile(db, dimension, opposite, now)
        clear_length_candidates(db, now)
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


# ---- scoped length preference (companionship_preference communication_style) ----

def active_scoped_length(db, scope):
    rows = db.execute(
        SELECT_ITEM + """ WHERE m.kind='companionship_preference' AND m.scope_key=? AND m.status='active'""",
        (scope,),
    ).fetchall()
    for row in rows:
        payload = json.loads(row["payload_json"])
        if (payload.get("preference_type") == "communication_style"
                and payload.get("preference_value") in LENGTH_LABELS):
            return row
    return None


def write_scoped_length(db, scope, label, now, turn_id=None):
    if label not in LENGTH_LABELS:
        raise AppError(422, "INVALID_INPUT", "请选择有效的回复篇幅。")
    if scope_blocked(db, "reply_length") or scope_blocked(db, "companionship_preference"):
        raise AppError(409, "MEMORY_RESTRICTED", "你已限制保存篇幅偏好。可以先到记忆中调整限制。")
    payload = {"preference_type": "communication_style", "preference_value": label}
    old_rows = [row for row in db.execute(
        "SELECT memory_id, payload_json FROM memory_items WHERE kind='companionship_preference' AND scope_key=? "
        "AND status IN ('active','pending','conflict_pending')", (scope,),
    ).fetchall() if json.loads(row["payload_json"]).get("preference_type") == "communication_style"
        and json.loads(row["payload_json"]).get("preference_value") in LENGTH_LABELS]
    old = next((row for row in old_rows if json.loads(row["payload_json"]) == payload), None)
    if old is not None:
        _rule_write_confidence(db, old["memory_id"], now, "rule_scoped_length_write")
        _evidence(db, old["memory_id"], "explicit_memory_request" if turn_id else "user_confirmation", now, turn_id)
        return old, False
    new_id = _record(db, "companionship_preference", payload, now, scope=scope)
    _rule_write_confidence(db, new_id, now, "rule_scoped_length_write")
    for row in old_rows:
        _zero_confidence(db, row["memory_id"], now, detail="rule_replaced")
        _replace_version(db, row, new_id, now)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?",
               (blocked_digest(db, _content_key("companionship_preference", payload, scope)),))
    _evidence(db, new_id, "explicit_memory_request" if turn_id else "user_confirmation", now, turn_id)
    invalidate(db)
    return active_scoped_length(db, scope), True


def delete_scoped_length(db, scope, now):
    rows = [row for row in db.execute(
        "SELECT memory_id, payload_json FROM memory_items WHERE kind='companionship_preference' AND scope_key=? "
        "AND status IN ('active','pending','conflict_pending','superseded')", (scope,),
    ).fetchall() if json.loads(row["payload_json"]).get("preference_type") == "communication_style"
        and json.loads(row["payload_json"]).get("preference_value") in LENGTH_LABELS]
    if not rows:
        return False
    for row in rows:
        _block_content(db, "companionship_preference", json.loads(row["payload_json"]), scope)
    _clear_items(db, [row["memory_id"] for row in rows], now)
    invalidate(db)
    return True


def delete_scoped_length_value(db, scope, now, value=None):
    if value in LENGTH_LABELS:
        row = active_scoped_length(db, scope)
        if row is None or json.loads(row["payload_json"]).get("preference_value") != value:
            return False
    return delete_scoped_length(db, scope, now)


def delete_global_length(db, now, label=None):
    if label in LENGTH_LABELS:
        if read_length_preference(db) != label:
            return False
        dismiss_profile(db, "style", label, now)
        return True
    changed = False
    for label in LENGTH_LABELS:
        if find_profile(db, "style", label) is not None or db.execute(
            "SELECT 1 FROM memory_profile_blocks WHERE dimension='style' AND label=?", (label,),
        ).fetchone() is None:
            dismiss_profile(db, "style", label, now)
            changed = True
    return changed


def delete_preference_value(db, now, value=None):
    old = preference_row(db)
    if old is None:
        return False
    if value is not None and old["value"] != value:
        return False
    return delete_preference(db, now)


def delete_length_preference(db, now, scope=None):
    if scope is not None:
        return delete_scoped_length(db, scope, now)
    changed = False
    for label in LENGTH_LABELS:
        if find_profile(db, "style", label) is not None or db.execute(
            "SELECT 1 FROM memory_profile_blocks WHERE dimension='style' AND label=?", (label,),
        ).fetchone() is None:
            dismiss_profile(db, "style", label, now)
            changed = True
    for row in db.execute("SELECT DISTINCT scope_key FROM memory_items WHERE kind='companionship_preference' "
                          "AND scope_key<>'global'").fetchall():
        changed = delete_scoped_length(db, row["scope_key"], now) or changed
    return changed


def read_length_preference(db):
    row = db.execute(
        SELECT_ITEM + """ WHERE m.kind='user_profile' AND m.scope_key='global' AND m.status='active'
            AND m.identity_key IN (?, ?) """,
        (_profile_key("style", "brief"), _profile_key("style", "detailed")),
    ).fetchone()
    return json.loads(row["payload_json"])["value"] if row is not None else None


# ---- semantic personal facts (nickname / exam / pet_name) ----

def matching_facts(db, topic, now, *, value=None, subject=None, active_only=True):
    """Resolve a fact from its content and require an exact value when supplied."""
    rows = db.execute(
        SELECT_ITEM + " WHERE m.kind='personal_fact' AND m.status<>'deleted'"
        + (" AND m.status='active'" if active_only else ""),
    ).fetchall()
    matched = []
    for row in rows:
        text = json.loads(row["payload_json"])["fact_value"]
        if subject and not re.match(r"^我(?:的|家(?:的)?)" + re.escape(subject), text):
            continue
        if _semantic_of(row["identity_key"]) == "nickname":
            fact = ("nickname", text)
        else:
            fact = fact_subject(text)
        if not fact or fact[0] != topic or (value is not None and _normalize_value(fact[1]) != _normalize_value(value)):
            continue
        score = get_confidence(db, row["memory_id"], now)
        if not active_only or should_retain(score):
            matched.append((score, row, fact[1]))
    matched.sort(key=lambda result: (result[0], result[1]["updated_at"], result[1]["memory_id"]), reverse=True)
    return [(row, fact_value) for _, row, fact_value in matched]


def fact_values(db, topic, now, *, subject=None):
    return [value for _, value in matching_facts(db, topic, now, subject=subject)]


def semantic_permitted(db, semantic):
    return not (scope_blocked(db, semantic) or scope_blocked(db, "personal_fact"))


def write_fact(db, topic, value, now, turn_id=None, *, statement=None):
    semantic = "nickname" if topic == "nickname" else None
    if topic not in FACT_COMMANDS or not FACT_VALUE.fullmatch(value):
        raise AppError(422, "INVALID_INPUT", "请输入 1 至 16 个字的称呼、考试名或宠物名。")
    if not content_permitted(value):
        raise AppError(422, "MEMORY_UNSUPPORTED", "这类个人信息暂时无法保存。")
    if not semantic_permitted(db, topic):
        raise AppError(409, "MEMORY_RESTRICTED", "你已限制保存这类记忆。可以先到记忆中调整限制。")
    if topic in MULTI_VALUE_FACTS:
        if statement is None and turn_id is not None:
            source = db.execute("SELECT user_text FROM turns WHERE id=?", (turn_id,)).fetchone()
            statement = fact_statement(topic, value, source[0] if source else "")
        payload = {"fact_value": statement or fact_statement(topic, value)}
    else:
        payload = {"fact_value": value}
    slot = _slot_filter(_semantic_identity(semantic)) if semantic else None
    key = _identity("personal_fact", payload, semantic=semantic)
    contenders = _slot_rows(db, slot or ("identity_key=?", (key,)))
    old = next((row for row in contenders if row["status"] == "active"), None)
    candidate = next((row for row in contenders if row["identity_key"] == key), None)
    source = "explicit_memory_request" if turn_id else "user_confirmation"
    item_id = candidate["memory_id"] if candidate else _record(
        db, "personal_fact", payload, now, state="staged", semantic=semantic,
    )
    changed = old is None or old["memory_id"] != item_id
    if changed and old:
        _zero_confidence(db, old["memory_id"], now, detail="rule_replaced")
        _replace_version(db, old, item_id, now)
    edited = candidate is not None and json.loads(candidate["payload_json"]) != payload
    if changed or edited:
        db.execute("UPDATE memory_items SET status='active', payload_json=?, revision=revision+1, updated_at=? "
                   "WHERE memory_id=?", (json.dumps(payload, ensure_ascii=False), now, item_id))
    # An explicit choice takes precedence, including over a previously qualified challenger.
    score = max([ACTIVATION_THRESHOLD, get_confidence(db, item_id, now)] + [
        get_confidence(db, row["memory_id"], now) for row in contenders
        if row["status"] != "active" and row["memory_id"] != item_id
    ])
    _set_confidence(db, item_id, score, now)
    record_audit(db, item_id, "rule_write", score, now, "rule_semantic_write")
    db.executemany("DELETE FROM memory_content_blocks WHERE digest=?", [
        (blocked_digest(db, _content_key("personal_fact", content)),)
        for content in (payload, {"fact_value": value})
    ])
    if turn_id or changed or edited:
        _evidence(db, item_id, source, now, turn_id)
    if slot:
        _compete_for_slot(db, slot, now)
    if changed or edited:
        invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone(), changed or edited


def delete_facts(db, topic, now, *, value=None, all_matches=False):
    matches = matching_facts(db, topic, now, value=value, active_only=False)
    if not all_matches and topic != "nickname":
        active = matching_facts(db, topic, now, value=value)
        if len(active) != 1:
            return False
        key = active[0][0]["identity_key"]
        matches = [(row, v) for row, v in matches if row["identity_key"] == key]
    for row, _ in matches:
        _block_content(db, row["kind"], json.loads(row["payload_json"]), row["scope_key"])
    if matches:
        _clear_items(db, [row["memory_id"] for row, _ in matches], now)
        invalidate(db)
    return bool(matches)


def expire_fact(db, topic, now=None, *, value=None):
    stamp = now or datetime.now(timezone.utc).isoformat()
    matches = matching_facts(db, topic, stamp, value=value)
    if len(matches) != 1:
        return False
    row, _ = matches[0]
    db.execute(
        "UPDATE memory_items SET status='expired', revision=revision+1, updated_at=? WHERE memory_id=?",
        (stamp, row["memory_id"]),
    )
    _zero_confidence(db, row["memory_id"], stamp, detail="rule_expire")
    invalidate(db)
    return True


# ---- work topic boundary as an ordinary interaction_boundary ----

WORK_BOUNDARY_VALUE = "未经用户主动提及，不要主动讨论工作、项目或进度。"


def is_work_boundary(payload):
    if payload.get("boundary_type") != "topic_restriction":
        return False
    value = payload.get("boundary_value", "")
    return any(cue in value for cue in ("工作", "上班", "加班", "公司", "职场", "项目"))


def write_work_boundary(db, now, turn_id=None):
    if scope_blocked(db, "interaction_boundary"):
        raise AppError(409, "MEMORY_RESTRICTED", "你已限制保存这类记忆。可以先到记忆中调整限制。")
    payload = {"boundary_type": "topic_restriction", "boundary_value": WORK_BOUNDARY_VALUE}
    key = _content_key("interaction_boundary", payload)
    existing = db.execute(
        "SELECT memory_id FROM memory_items WHERE identity_key=? AND status='active'", (key,),
    ).fetchone()
    item = existing["memory_id"] if existing else _record(db, "interaction_boundary", payload, now)
    _rule_write_confidence(db, item, now, "rule_boundary_write")
    _evidence(db, item, "explicit_memory_request", now, turn_id)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?", (blocked_digest(db, key),))
    if not existing:
        invalidate(db)
    return db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item,)).fetchone(), existing is None


def delete_work_boundary(db, now):
    rows = [row for row in db.execute(
        "SELECT memory_id, payload_json FROM memory_items WHERE kind='interaction_boundary' AND status='active'",
    ).fetchall() if is_work_boundary(json.loads(row["payload_json"]))]
    if not rows:
        return False
    for row in rows:
        _block_content(db, "interaction_boundary", json.loads(row["payload_json"]))
    _clear_items(db, [row["memory_id"] for row in rows], now)
    invalidate(db)
    return True


def is_family_boundary(payload):
    if payload.get("boundary_type") != "topic_restriction":
        return False
    value = payload.get("boundary_value", "")
    return any(cue in value for cue in ("家庭", "家人", "家里", "父母"))


def delete_family_boundary(db, now):
    rows = [row for row in db.execute(
        "SELECT memory_id, payload_json FROM memory_items WHERE kind='interaction_boundary' AND status='active'",
    ).fetchall() if is_family_boundary(json.loads(row["payload_json"]))]
    if not rows:
        return False
    for row in rows:
        _block_content(db, "interaction_boundary", json.loads(row["payload_json"]))
    _clear_items(db, [row["memory_id"] for row in rows], now)
    invalidate(db)
    return True


# ---- generic memory items ----

def list_items(db):
    now = datetime.now(timezone.utc).isoformat()
    result = []
    for row in db.execute(
        SELECT_ITEM + """ WHERE m.status IN ('active','pending','conflict_pending')
           AND m.identity_key<>? ORDER BY m.updated_at DESC, m.memory_id""",
        (PREFERRED_STRATEGY_KEY,),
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
    view = {
        "id": row["memory_id"], "kind": row["kind"], "payload": json.loads(row["payload_json"]),
        "controls_storage": bool(row["controls_storage"]),
        **{key: row[key] for key in ("scope_key", "status", "revision", "source_turn_id",
                                     "source_session_id", "source_type", "created_at", "updated_at")},
    }
    semantic = _semantic_of(row["identity_key"]) if row["kind"] == "personal_fact" else None
    if semantic == "nickname":
        view["semantic"] = semantic
    return view


def require_item(db, item_id, revision):
    row = db.execute(SELECT_ITEM + " WHERE m.memory_id=?", (item_id,)).fetchone()
    if row is None or row["status"] == "deleted":
        raise AppError(404, "MEMORY_NOT_FOUND", "找不到这条记忆。")
    if row["revision"] != revision or row["status"] not in VISIBLE_STATES:
        raise AppError(409, "MEMORY_CHANGED", "这条记忆已变化，请重新查看。")
    return row


def active_generic(db, now=None):
    now = now or datetime.now(timezone.utc).isoformat()
    rows = db.execute(
        SELECT_ITEM + """ WHERE m.status='active'
            AND m.kind!='user_profile' AND m.identity_key<>? AND NOT EXISTS
                (SELECT 1 FROM memory_scope_blocks b WHERE b.memory_id=m.memory_id)
            ORDER BY m.updated_at DESC, m.memory_id""", (PREFERRED_STRATEGY_KEY,),
    )
    result = []
    for row in rows:
        try:
            item = item_view(row)
            item["confidence"] = get_confidence(db, item["id"], now)
            if item["confidence"] < RETENTION_THRESHOLD:
                continue
            item["payload"] = validate_payload(item["kind"], item["payload"])
            if (item["kind"] == "companionship_preference"
                    and item["payload"].get("preference_type") == "communication_style"
                    and item["payload"].get("preference_value") in LENGTH_LABELS
                    and item["scope_key"] != "global"):
                continue
            terms = json.loads(row["retrieval_terms"])
            item["terms"] = [term for term in terms if isinstance(term, str)] if isinstance(terms, list) else []
            result.append(item)
        except (AppError, TypeError, ValueError, KeyError):
            if row["kind"] == "interaction_boundary":
                raise ValueError("Saved interaction boundary is malformed") from None
    return result


def record_access(db, ids, now):
    db.executemany(
        """UPDATE memory_items SET last_accessed_at=?, access_count=access_count+1
           WHERE memory_id=? AND status='active'""", ((now, item_id) for item_id in dict.fromkeys(ids)),
    )


def delete_item(db, row, now, *, block_profile=True):
    if row["identity_key"] == PREFERRED_STRATEGY_KEY:
        delete_preference(db, now)
        return
    if row["kind"] == "user_profile" and block_profile:
        payload = json.loads(row["payload_json"])
        dismiss_profile(db, payload["dimension"], payload["value"], now)
        return
    semantic = _semantic_of(row["identity_key"]) if row["kind"] == "personal_fact" else None
    if row["status"] in ("pending", "conflict_pending"):
        if row["payload_json"]:
            _block_content(db, row["kind"], json.loads(row["payload_json"]), row["scope_key"])
        _clear_items(db, [row["memory_id"]], now)
        invalidate(db)
        return
    if semantic == "nickname" and row["status"] == "active":
        related = db.execute(
            "SELECT memory_id, kind, payload_json, scope_key FROM memory_items WHERE identity_key GLOB ? AND status<>'deleted'",
            (_semantic_identity(semantic, row["scope_key"]) + "|*",),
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
                     relation="new", strength="implicit", target_id=None, check_revision=True):
    if check_revision and not turn_revision_current(db, turn_id):
        return False
    if not extraction_allowed(db, kind, payload):
        return False
    semantic = None
    stated_fact = None
    if kind == "personal_fact" and evidence:
        matched = match_fact_input(evidence[0][1])
        if matched:
            candidate_semantic, value = matched
            stated = match_fact_input(payload["fact_value"])
            if (_normalize_value(payload["fact_value"]) == _normalize_value(value)
                    or stated and stated[0] == candidate_semantic
                    and _normalize_value(stated[1]) == _normalize_value(value)):
                if not semantic_permitted(db, candidate_semantic):
                    return False
                semantic = "nickname" if candidate_semantic == "nickname" else None
                payload = {"fact_value": value if semantic else fact_statement(candidate_semantic, value, evidence[0][1])}
        stated_fact = fact_subject(payload["fact_value"])
        if stated_fact and not semantic_permitted(db, stated_fact[0]):
            return False
    if _content_blocked(db, kind, payload):
        return False
    if kind == "personal_fact" and stated_fact:
        if _content_blocked(db, kind, {"fact_value": stated_fact[1]}):
            return False
    if kind == "user_profile":
        if db.execute(
            "SELECT 1 FROM memory_profile_blocks WHERE dimension=? AND label=?",
            (payload["dimension"], payload["value"]),
        ).fetchone():
            return False
    relation = relation if relation in CONFIDENCE_RELATIONS else "new"
    strength = strength if strength in CONFIDENCE_STRENGTHS else "implicit"
    key = _identity(kind, payload, semantic=semantic)
    evidence_text = evidence[0][1] if evidence else None
    target = None
    if target_id and relation in ("support", "contradict", "replace"):
        target = db.execute(
            """SELECT * FROM memory_items WHERE memory_id=?
               AND status IN ('active','pending','conflict_pending')""",
            (target_id,),
        ).fetchone()
        if target is not None and not target["payload_json"]:
            target = None
        if (target is not None and relation in ("contradict", "replace")
                and target["kind"] == "personal_fact"):
            target_fact = fact_subject(json.loads(target["payload_json"])["fact_value"])
            if target_fact and _normalize_value(target_fact[1]) not in _normalize_value(evidence_text or ""):
                target = None
        if target is not None and relation == "support" and target["identity_key"] != key:
            target_key = target["identity_key"]
            ranked_preference_keys = ("companionship_preference|advice_style|",
                                      "companionship_preference|companionship_style|")
            if (_slot_filter(target_key) or _slot_filter(key)
                    or (target["kind"] == "personal_fact" and fact_subject(json.loads(target["payload_json"])["fact_value"]))
                    or (kind == "personal_fact" and fact_subject(payload["fact_value"]))
                    or target_key.startswith(ranked_preference_keys) or key.startswith(ranked_preference_keys)
                    or target_key == PREFERRED_STRATEGY_KEY):
                target = None
    if target is not None and relation == "support":
        same = target["identity_key"] == key and json.loads(target["payload_json"]) == payload
        if not same and target["kind"] == kind:
            try:
                same = _text_similarity(
                    payload_value(kind, payload), payload_value(kind, json.loads(target["payload_json"])),
                ) >= 0.35
            except (AppError, KeyError, TypeError, ValueError):
                same = False
        for reference, quote in evidence:
            _evidence(db, target["memory_id"], "user_statement_extraction", now, reference, quote)
        score = record_confidence_event(
            db, target["memory_id"], turn_id, "support", "model_extraction", now,
            strength=strength, evidence_text=evidence_text,
        )
        if target["status"] in ("pending", "conflict_pending") and threshold_reached(
            score if score is not None else get_confidence(db, target["memory_id"], now)
        ):
            _activate_candidate(db, target["memory_id"], now)
        if same:
            return target["status"] in ("pending", "conflict_pending")
    if target is not None and relation in ("contradict", "replace"):
        same_target = target["identity_key"] == key
        if not same_target and kind == target["kind"] == "personal_fact":
            target_value = json.loads(target["payload_json"])["fact_value"]
            target_fact = fact_subject(target_value)
            same_target = _normalize_value(target_fact[1] if target_fact else target_value) == _normalize_value(payload["fact_value"])
        for reference, quote in evidence:
            _evidence(db, target["memory_id"], "user_statement_extraction", now, reference, quote)
        score = record_confidence_event(
            db, target["memory_id"], turn_id, relation, "model_extraction", now,
            strength=strength, evidence_text=evidence_text,
        )
        if score is not None:
            _fade_if_needed(db, target["memory_id"], now)
        if same_target:
            return False
    row = db.execute(
        """SELECT memory_id, status FROM memory_items WHERE identity_key=?
           AND status IN ('active','pending','conflict_pending') ORDER BY status""", (key,),
    ).fetchone()
    item_id = row["memory_id"] if row else _record(db, kind, payload, now, state="pending", semantic=semantic)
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
    _activate_candidate(db, item_id, now)
    return True


def resolve_generic(db, row, payload, now, *, conflict=None):
    kind = row["kind"]
    scope = row["scope_key"]
    if db.execute("SELECT 1 FROM memory_scope_blocks WHERE memory_id=?", (row["memory_id"],)).fetchone():
        raise AppError(422, "INVALID_INPUT", "可删除这条不保存规则，再设置你希望限制的范围。")
    fact = fact_subject(payload["fact_value"]) if kind == "personal_fact" else None
    if not extraction_allowed(db, kind, payload) or (fact and not semantic_permitted(db, fact[0])):
        raise AppError(409, "MEMORY_RESTRICTED", "你已限制保存这类记忆。可以先到记忆中调整限制。")
    key = _identity(kind, payload, scope)
    other = db.execute(
        SELECT_ITEM + " WHERE m.identity_key=? AND m.status='active' AND m.memory_id<>?",
        (key, row["memory_id"]),
    ).fetchone()
    if other:
        _copy_evidence(db, row["memory_id"], other["memory_id"])
        _replace_version(db, row, other["memory_id"], now)
        _confirm_confidence(db, other["memory_id"], now)
        invalidate(db)
        return other, False
    if conflict:
        _replace_version(db, conflict, None, now)
    same_content = json.loads(row["payload_json"]) == payload
    if row["status"] != "active" and same_content:
        item_id = row["memory_id"]
        db.execute(
            "UPDATE memory_items SET status='active', scope_key=?, updated_at=?, revision=revision+1 WHERE memory_id=?",
            (scope, now, item_id),
        )
        _evidence(db, item_id, "user_confirmation", now)
    else:
        item_id = _record(db, kind, payload, now, scope=scope)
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
    semantic = _semantic_of(row["identity_key"])
    slot = _slot_filter(row["identity_key"])
    active = matching_facts(db, semantic, now)
    if row["status"] != "active" and active and conflict is None:
        raise AppError(409, "MEMORY_CONFLICT", "请选择要替换的记忆。")
    if conflict is not None and (conflict["status"] != "active" or _slot_filter(conflict["identity_key"]) != slot):
        raise AppError(422, "INVALID_INPUT", "请选择一条同类且仍生效的记忆作为替换目标。")
    updated, changed = write_fact(db, semantic, value, now)
    if row["status"] != "active" and updated["memory_id"] != row["memory_id"]:
        _zero_confidence(db, row["memory_id"], now, detail="user_corrected_candidate")
        _replace_version(db, row, updated["memory_id"], now)
        invalidate(db)
    return updated, changed


BLOCK_NAMES = BOUNDARY_NAMES


def scope_blocked(db, scope):
    return db.execute("SELECT 1 FROM memory_scope_blocks WHERE scope_key=?", (scope,)).fetchone() is not None


def scope_permitted(db, scope):
    if scope in FACT_COMMANDS:
        return semantic_permitted(db, scope)
    if scope == "personal_fact":
        return not scope_blocked("personal_fact")
    return not scope_blocked(db, scope)


EXTRACTION_SCOPE_CUES = {
    "nickname": re.compile(r"我叫|称呼|昵称|我的名字|叫我"),
    "exam": re.compile(r"备考|考试|考研|考证|考公|注会"),
    "pet_name": re.compile(r"宠物|猫|狗"),
}


def extraction_source_permitted(db, text):
    for scope, pattern in EXTRACTION_SCOPE_CUES.items():
        if pattern.search(text) and not semantic_permitted(db, scope):
            return False
    return True


def extraction_allowed(db, kind, payload):
    if scope_blocked(db, kind):
        return False
    if kind == "personal_fact" and scope_blocked(db, "personal_fact"):
        return False
    if kind == "companionship_preference":
        subtype = payload["preference_type"]
        if subtype == "communication_style" and scope_blocked(db, "reply_length"):
            return False
        if subtype == "companionship_style" and scope_blocked(db, "preferred_strategy"):
            return False
    return True


def block_scope(db, scope, turn_id, now):
    if scope_blocked(db, scope):
        return False
    if scope == "preferred_strategy":
        delete_preference(db, now)
    elif scope == "reply_length":
        delete_length_preference(db, now)
    elif scope in FACT_COMMANDS:
        delete_facts(db, scope, now, all_matches=True)
    elif scope in ("personal_fact", "user_profile"):
        rows = db.execute(
            "SELECT memory_id FROM memory_items WHERE kind=? AND status<>'deleted'", (scope,),
        ).fetchall()
        _clear_items(db, [row["memory_id"] for row in rows], now)
    payload = {"boundary_type": "privacy_restriction", "boundary_value": f"暂停记录{BOUNDARY_NAMES[scope]}"}
    item = _record(db, "interaction_boundary", payload, now)
    _rule_write_confidence(db, item, now, "rule_boundary_write")
    _evidence(db, item, "explicit_memory_request", now, turn_id)
    db.execute("INSERT INTO memory_scope_blocks VALUES (?, ?)", (scope, item))
    invalidate(db)
    return True


def allow_scope(db, scope, now):
    item = db.execute("SELECT memory_id FROM memory_scope_blocks WHERE scope_key=?", (scope,)).fetchone()
    if item is None:
        return False
    _clear_items(db, [item["memory_id"]], now)
    invalidate(db)
    return True


def expire_semantic(db, scope, now=None):
    return expire_fact(db, scope, now)


def record_family_boundary(db, turn_id, now):
    payload = {"boundary_type": "topic_restriction", "boundary_value": "未经用户主动提及，不要主动讨论其家庭情况。"}
    key = _content_key("interaction_boundary", payload)
    existing = db.execute(
        "SELECT memory_id FROM memory_items WHERE identity_key=? AND status='active'", (key,),
    ).fetchone()
    item = existing["memory_id"] if existing else _record(db, "interaction_boundary", payload, now)
    _rule_write_confidence(db, item, now, "rule_boundary_write")
    _evidence(db, item, "explicit_memory_request", now, turn_id)
    db.execute("DELETE FROM memory_content_blocks WHERE digest=?", (blocked_digest(db, key),))
    if not existing:
        invalidate(db)
    return existing is None


def apply_lifecycle_operations(db, turn_id, now, operations):
    restricted = "你已限制保存其中一类记忆，本次没有提交这些变更。可以先到记忆中调整限制。"
    for operation in operations:
        if operation.get("op") == "clarify":
            return AMBIGUOUS_DELETE
        if operation.get("op") != "set":
            continue
        kind = operation.get("type")
        if kind == "preferred_strategy" and not scope_permitted(db, "preferred_strategy"):
            return restricted
        if kind in ("reply_length_global", "reply_length_scoped") and (
            not scope_permitted(db, "reply_length")
            or scope_blocked(db, "companionship_preference")
        ):
            return restricted
        if kind in FACT_COMMANDS and not scope_permitted(db, kind):
            return restricted
        if kind in ("topic_boundary_work", "topic_boundary_family") and not scope_permitted(
            db, "interaction_boundary",
        ):
            return restricted

    for operation in operations:
        kind = operation.get("type")
        action = operation.get("op")
        if kind not in MULTI_VALUE_FACTS:
            continue
        needs_unique = operation.get("replace_current") or (
            action in ("delete", "expire") and operation.get("value") is None and not operation.get("all_values")
        )
        if needs_unique and len(matching_facts(db, kind, now)) > 1:
            return "我记得不止一条" + FACT_NAMES[kind] + "。你指的是哪一条？"

    targets = []
    saved_names = []
    deleted_names = []
    replies = []
    for operation in operations:
        action = operation.get("op")
        kind = operation.get("type")
        value = operation.get("value")
        scope = operation.get("scope")
        if action == "set":
            if kind == "reply_length_global":
                current = read_length_preference(db)
                activate_profile(db, "style", value, now, turn_id=turn_id)
                if current != value and "reply_length" not in targets:
                    targets.append("reply_length")
                replies.append(
                    "记下了。以后我会尽量说得简短一点。" if value == "brief"
                    else "记下了。以后我会尽量说得详细一点。"
                )
            elif kind == "reply_length_scoped":
                if write_scoped_length(db, scope, value, now, turn_id)[1] and "reply_length" not in targets:
                    targets.append("reply_length")
                context = "讨论技术时" if scope == "technical" else "你在倾诉时"
                length = "详细" if value == "detailed" else "简短"
                replies.append(f"记下了，{context}我会回答得{length}一些。")
            elif kind == "preferred_strategy":
                if write_preference(db, value, now, turn_id)[1] and "preferred_strategy" not in targets:
                    targets.append("preferred_strategy")
                reply = {
                    "listen": "记下了。以后我会先听你说，这一轮想换个方式也可以直接告诉我。",
                    "reflect": "记下了。以后我会先陪你梳理感受，你也可以随时换个方式。",
                    "next_step": "记下了。以后我会和你一起想下一步，你也可以随时换个方式。",
                }[value]
                replies.append(reply)
            elif kind == "topic_boundary_work":
                if write_work_boundary(db, now, turn_id)[1] and "work_topic_boundary" not in targets:
                    targets.append("work_topic_boundary")
                replies.append("记下了，工作话题由你先提起。")
            elif kind == "topic_boundary_family":
                if record_family_boundary(db, turn_id, now) and "boundary" not in targets:
                    targets.append("boundary")
                replies.append("记下了，家庭话题由你先提起。")
            elif kind in FACT_COMMANDS:
                previous = matching_facts(db, kind, now) if operation.get("replace_current") else []
                updated, changed = write_fact(db, kind, value, now, turn_id, statement=operation.get("statement"))
                if len(previous) == 1 and previous[0][0]["memory_id"] != updated["memory_id"]:
                    old = previous[0][0]
                    _zero_confidence(db, old["memory_id"], now, detail="rule_replaced")
                    _replace_version(db, old, updated["memory_id"], now)
                    invalidate(db)
                if changed and kind not in targets:
                    targets.append(kind)
                if FACT_NAMES[kind] not in saved_names:
                    saved_names.append(FACT_NAMES[kind])
        elif action == "delete":
            if kind == "reply_length_global":
                if delete_global_length(db, now, value):
                    if "reply_length" not in targets:
                        targets.append("reply_length")
                    replies.append("已清除你的回复篇幅偏好。")
                else:
                    replies.append("目前没有对应的回复篇幅偏好需要清除。")
            elif kind == "reply_length_scoped":
                context = "讨论技术时" if scope == "technical" else "倾诉时"
                if delete_scoped_length_value(db, scope, now, value):
                    if "reply_length" not in targets:
                        targets.append("reply_length")
                    replies.append(f"已清除你{context}的回复篇幅偏好。")
                else:
                    replies.append(f"目前没有你{context}的回复篇幅偏好需要清除。")
            elif kind == "preferred_strategy":
                if delete_preference_value(db, now, value):
                    if "preferred_strategy" not in targets:
                        targets.append("preferred_strategy")
                    replies.append("你的长期陪伴偏好已清除。")
                else:
                    replies.append("目前没有对应的陪伴偏好需要清除。")
            elif kind == "topic_boundary_work":
                if delete_work_boundary(db, now):
                    if "work_topic_boundary" not in targets:
                        targets.append("work_topic_boundary")
                    replies.append("已取消工作话题边界。")
                else:
                    replies.append("目前没有设置工作话题边界。")
            elif kind == "topic_boundary_family":
                if delete_family_boundary(db, now):
                    if "boundary" not in targets:
                        targets.append("boundary")
                    replies.append("已取消家庭话题边界。")
                else:
                    replies.append("目前没有设置家庭话题边界。")
            elif kind in FACT_COMMANDS:
                if kind in MULTI_VALUE_FACTS and value is None and not operation.get("all_values"):
                    existing = fact_values(db, kind, now)
                    if not existing:
                        replies.append("目前没有对应的生效记录需要清除。")
                        continue
                    value = existing[0]
                if delete_facts(db, kind, now, value=value, all_matches=operation.get("all_values", False)):
                    if kind not in targets:
                        targets.append(kind)
                    if FACT_NAMES[kind] not in deleted_names:
                        deleted_names.append(FACT_NAMES[kind])
        elif action == "expire" and kind == "exam":
            if expire_fact(db, "exam", now, value=value):
                replies.append("已把你的备考记忆标成结束。")
            else:
                replies.append("目前没有生效的备考记录。")

    parts = []
    if saved_names:
        parts.append("已保存你的" + "、".join(saved_names) + "。")
    if deleted_names:
        parts.append("已清除你指定的记忆（" + "、".join(deleted_names) + "）。")
    parts.extend(replies)
    if targets:
        record_batch(db, targets)
    return "".join(parts) if parts else "已处理你的记忆请求。"


def apply_supported_memory_operation(db, turn_id, now, action, target):
    if action == "lifecycle":
        return apply_lifecycle_operations(db, turn_id, now, target)
    if action == "clarify_save":
        return "你希望我具体记住哪一项？请把要保存的内容再说一下。"
    if action == "clarify_delete":
        return AMBIGUOUS_DELETE
    if action.startswith("length:"):
        scope = action.split(":", 1)[1]
        if not scope_permitted(db, "reply_length"):
            return "你已限制保存篇幅偏好。可以先到记忆中调整限制。"
        _, changed = write_scoped_length(db, scope, target, now, turn_id)
        if changed:
            record_batch(db, ["reply_length"])
        context = "讨论技术时" if scope == "technical" else "你在倾诉时"
        length = "详细" if target == "detailed" else "简短"
        return f"记下了，{context}我会回答得{length}一些。"
    if action == "boundary_length":
        if not scope_permitted(db, "reply_length"):
            return "你已限制保存篇幅偏好。可以先到记忆中调整限制。"
        targets = []
        if write_work_boundary(db, now, turn_id)[1]:
            targets.append("work_topic_boundary")
        replies = []
        for scope, label in target:
            if write_scoped_length(db, scope, label, now, turn_id)[1]:
                if "reply_length" not in targets:
                    targets.append("reply_length")
            context = "讨论技术时" if scope == "technical" else "你在倾诉时"
            length = "详细" if label == "detailed" else "简短"
            replies.append(f"{context}我会回答得{length}一些")
        if targets:
            record_batch(db, targets)
        return f"记下了，工作话题由你先提起；{'；'.join(replies)}。"
    if action == "length_multi":
        if not scope_permitted(db, "reply_length"):
            return "你已限制保存篇幅偏好。可以先到记忆中调整限制。"
        replies = []
        changed_any = False
        for scope, label in target:
            _, changed = write_scoped_length(db, scope, label, now, turn_id)
            changed_any = changed_any or changed
            context = "讨论技术时" if scope == "technical" else "你在倾诉时"
            length = "详细" if label == "detailed" else "简短"
            replies.append(f"{context}我会回答得{length}一些")
        if changed_any:
            record_batch(db, ["reply_length"])
        return f"记下了，{'；'.join(replies)}。"
    if target is None:
        return "你希望限制哪类记忆？我可以按称呼、宠物名、备考、陪伴偏好、篇幅、个人事实或画像处理。"
    if action == "block":
        if block_scope(db, target, turn_id, now):
            record_batch(db, ["privacy"])
        return f"已暂停记录你的{BLOCK_NAMES[target]}，该范围里已保存的记录也已移除。"
    if action == "allow":
        allow_scope(db, target, now)
        return f"可以重新记录你的{BLOCK_NAMES[target]}。之前清除的内容需要重新告诉我。"
    if action == "expire":
        return ("已把你的备考记忆标成结束。" if expire_semantic(db, target, now)
                else "目前没有生效的备考记录。")
    if action == "profile":
        if scope_blocked(db, "user_profile"):
            return "你已限制保存画像。可以先到记忆中调整限制。"
        existing = find_profile(db, "interests", target)
        if not existing or existing["status"] != "active":
            activate_profile(db, "interests", target, now, turn_id=turn_id)
            record_batch(db, ["profile"])
        return "已记下你喜欢宠物。"
    if target == "family_work":
        targets = []
        if record_family_boundary(db, turn_id, now):
            targets.append("boundary")
        if write_work_boundary(db, now, turn_id)[1]:
            targets.append("work_topic_boundary")
        if targets:
            record_batch(db, targets)
        return "记下了，工作和家庭话题都由你先提起。"
    if record_family_boundary(db, turn_id, now):
        record_batch(db, ["boundary"])
    return "记下了，家庭话题由你先提起。"


def apply_memory_edits(db, turn_id, reply_text, now, preference_change, length_preference, fact_changes, expected_strategy_version):
    if preference_change in ("forget_latest", "clarify_forget"):
        reply_text = (delete_last_preference(db, now) if preference_change == "forget_latest"
                      else AMBIGUOUS_DELETE)
        preference_change = None
    if expected_strategy_version is not None:
        current = preference_row(db)
        version = (current["preference_id"], current["updated_at"]) if current else None
        if version != expected_strategy_version:
            preference_change = None
            reply_text = "陪伴偏好刚刚有变化。你想把梳理感受设为今后的默认方式吗？"
    for key, value in (fact_changes or {}).items():
        if key in MULTI_VALUE_FACTS and value is None and len(matching_facts(db, key, now)) > 1:
            return "我记得不止一条" + FACT_NAMES[key] + "。你指的是哪一条？"
    targets = []
    if preference_change not in (None, "forget") and not scope_permitted(db, "preferred_strategy"):
        return "你已限制保存其中一类记忆，本次没有提交这些变更。可以先到记忆中调整限制。"
    if length_preference not in (None, "forget") and not scope_permitted(db, "reply_length"):
        return "你已限制保存其中一类记忆，本次没有提交这些变更。可以先到记忆中调整限制。"
    for key, value in (fact_changes or {}).items():
        if value is None:
            continue
        if key in FACT_COMMANDS and not scope_permitted(db, key):
            return "你已限制保存其中一类记忆，本次没有提交这些变更。可以先到记忆中调整限制。"
    if preference_change == "forget":
        delete_preference(db, now)
    elif preference_change is not None and write_preference(db, preference_change, now, turn_id)[1]:
        targets.append("preferred_strategy")
    if length_preference == "forget":
        delete_length_preference(db, now)
    elif length_preference is not None:
        current = read_length_preference(db)
        activate_profile(db, "style", length_preference, now, turn_id=turn_id)
        if current != length_preference:
            targets.append("reply_length")
    for key, value in (fact_changes or {}).items():
        if key in FACT_COMMANDS:
            if value is None:
                active = fact_values(db, key, now) if key in MULTI_VALUE_FACTS else []
                if key not in MULTI_VALUE_FACTS or active:
                    delete_facts(db, key, now, value=active[0] if active else None)
            elif write_fact(db, key, value, now, turn_id)[1]:
                targets.append(key)
        elif key == "work_topic_boundary":
            if value is None:
                delete_work_boundary(db, now)
            elif write_work_boundary(db, now, turn_id)[1]:
                targets.append(key)
    if targets:
        record_batch(db, targets)
    return reply_text
