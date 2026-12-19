from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import os
import json
from uuid import uuid4

from app import memory_repository as memories
from app.contracts import AppError, LengthPreference, PreferenceChange, SafetySnapshot, SafetyState, SafetyTransition
from app.memory_rules import FactKind
from app.memory_content import content_permitted, validate_payload
from app.memory_extraction import MAX_QUEUE, QUEUE_SECONDS

HISTORY_LIMIT = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), seq INTEGER NOT NULL,
    client_request_id TEXT NOT NULL, user_text TEXT NOT NULL, strategy_choice TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'completed', 'failed')),
    reply_text TEXT, strategy TEXT, reply_kind TEXT, emotion_label TEXT, error_code TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, execution_token TEXT,
    UNIQUE(session_id, seq), UNIQUE(session_id, client_request_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending_turn ON turns(session_id) WHERE status='pending';
"""

SAFETY_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_safety_state (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id),
    state TEXT NOT NULL CHECK(state IN ('normal', 'ambiguous', 'elevated', 'referred')),
    pending_question TEXT CHECK(pending_question IN ('current_safety', 'contact_status', 'current_safety_and_action')),
    source_turn_id TEXT NOT NULL REFERENCES turns(id),
    evidence_codes TEXT NOT NULL,
    state_version INTEGER NOT NULL CHECK(state_version >= 1),
    updated_at TEXT NOT NULL,
    followup_question TEXT CHECK(followup_question IN ('immediate_action')),
    evidence_updated_at TEXT
);
"""


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class Storage:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def initialize(self, *, structured_safety: bool = False):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        with self.connect() as db:
            db.executescript(SCHEMA)
            if structured_safety:
                db.executescript(SAFETY_SCHEMA)
        with self.connect(write=True) as db:
            memories.initialize(db)
            self._interrupt_extractions(db)
            db.execute(
                "UPDATE turns SET status='failed', error_code='TURN_INTERRUPTED', updated_at=? WHERE status='pending'",
                (timestamp(),),
            )
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _require(db, table, row_id, code):
        # Only internal identifiers from the methods below select a table.
        row = db.execute(f"SELECT * FROM {table} WHERE id=?", (row_id,)).fetchone()
        if row is None:
            raise AppError(404, code, "找不到这条记录。")
        return row

    def create_session(self):
        now = timestamp()
        session = {"id": str(uuid4()), "title": "新对话", "created_at": now, "updated_at": now}
        with self.connect(write=True) as db:
            db.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at) VALUES (:id, :title, :created_at, :updated_at)",
                session,
            )
        return session

    def list_sessions(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM sessions ORDER BY updated_at DESC, id")]

    def get_session(self, session_id):
        with self.connect() as db:
            session = self._require(db, "sessions", session_id, "SESSION_NOT_FOUND")
            turns = db.execute("SELECT * FROM turns WHERE session_id=? ORDER BY seq", (session_id,))
            return {"session": dict(session), "turns": [self._public_turn(db, turn) for turn in turns]}

    def begin_turn(self, session_id, request_id, text, choice):
        with self.connect(write=True) as db:
            self._require(db, "sessions", session_id, "SESSION_NOT_FOUND")
            existing = db.execute(
                "SELECT * FROM turns WHERE session_id=? AND client_request_id=?", (session_id, request_id),
            ).fetchone()
            if existing and (existing["user_text"], existing["strategy_choice"]) != (text, choice):
                raise AppError(409, "REQUEST_CONFLICT", "这条发送请求已被使用，请作为新消息发送。")
            if existing and existing["status"] == "completed":
                return self._public_turn(db, existing), True
            if db.execute("SELECT 1 FROM turns WHERE session_id=? AND status='pending'", (session_id,)).fetchone():
                raise AppError(409, "TURN_IN_PROGRESS", "上一条消息仍在处理中。")
            last = db.execute("SELECT MAX(seq) FROM turns WHERE session_id=?", (session_id,)).fetchone()[0] or 0
            now = timestamp()
            execution_token = str(uuid4())
            if existing:
                if existing["seq"] != last:
                    raise AppError(409, "TURN_NOT_RETRYABLE", "这条消息已有后续对话，请发送一条新消息。")
                turn_id = existing["id"]
                db.execute(
                    "UPDATE turns SET status='pending', error_code=NULL, updated_at=?, execution_token=? WHERE id=?",
                    (now, execution_token, turn_id),
                )
                memories.capture_turn_revision(db, turn_id)
            else:
                turn_id = str(uuid4())
                db.execute(
                    """INSERT INTO turns(id, session_id, seq, client_request_id, user_text, strategy_choice,
                    status, created_at, updated_at, execution_token) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                    (turn_id, session_id, last + 1, request_id, text, choice, now, now, execution_token),
                )
                memories.capture_turn_revision(db, turn_id)
                if last == 0:
                    db.execute("UPDATE sessions SET title=? WHERE id=?", (text[:20], session_id))
            db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
            turn = self._public_turn(db, self._require(db, "turns", turn_id, "TURN_NOT_FOUND"))
            turn["_execution_token"] = execution_token
            return turn, False

    def recent_turns(self, session_id, *, ordinary_only=False, limit=HISTORY_LIMIT):
        condition = "AND turns.reply_kind='normal'" if ordinary_only else ""
        text_column = "COALESCE(op.remaining_text, turns.user_text)" if ordinary_only else "turns.user_text"
        with self.connect() as db:
            turns = list(db.execute(
                f"""SELECT turns.id AS turn_id, turns.seq AS seq, {text_column} AS user_text,
                    turns.reply_text AS reply_text, turns.reply_kind AS reply_kind
                FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
                WHERE turns.session_id=? AND turns.status='completed' {condition}
                ORDER BY turns.seq DESC LIMIT ?""",
                (session_id, limit),
            ))
        return [dict(turn) for turn in turns]

    def recent_messages(self, session_id, *, ordinary_only=False, include_reply_kind=False):
        return self.history_messages(
            self.recent_turns(session_id, ordinary_only=ordinary_only), include_reply_kind,
        )

    def completed_turn_source(self, session_id, turn_id):
        with self.connect() as db:
            row = db.execute(
                """SELECT seq, user_text FROM turns
                   WHERE session_id=? AND id=? AND status='completed'""", (session_id, turn_id),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def history_messages(turns, include_reply_kind=False):
        messages = [
            {"role": role, "text": turn[field]}
            for turn in reversed(turns)
            for role, field in (("user", "user_text"), ("assistant", "reply_text"))
        ]
        if include_reply_kind and turns and turns[0]["reply_kind"] is not None:
            messages[-1]["reply_kind"] = turns[0]["reply_kind"]
        return messages

    def safety_snapshot(self, session_id: str) -> SafetySnapshot:
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                """SELECT state, COALESCE(followup_question, pending_question) AS pending_question,
                          source_turn_id, state_version, updated_at, evidence_codes, evidence_updated_at
                   FROM session_safety_state WHERE session_id=?""", (session_id,),
            ).fetchone()
            turns = db.execute(
                """SELECT id, user_text, reply_text, reply_kind, updated_at FROM turns
                   WHERE session_id=? AND status='completed' ORDER BY seq DESC LIMIT 6""", (session_id,),
            ).fetchall()
        state = (
            SafetyState(
                row["state"], row["pending_question"], row["source_turn_id"], row["state_version"],
                row["updated_at"], tuple(json.loads(row["evidence_codes"])), row["evidence_updated_at"],
            )
            if row else None
        )
        return SafetySnapshot(
            session_id, self.history_messages(turns, include_reply_kind=True),
            turns[0]["id"] if turns else None, turns[0]["updated_at"] if turns else None, state,
        )

    @staticmethod
    def _apply_safety_transition(db, turn, plan: SafetyTransition, now):
        if turn["status"] != "pending" or (turn["session_id"], turn["id"]) != (plan.session_id, plan.source_turn_id):
            raise AppError(409, "SAFETY_STATE_CONFLICT", "对话状态发生了变化，请重试。")
        followup = "immediate_action" if plan.pending_question == "immediate_action" else None
        question = None if followup else plan.pending_question
        recovery_codes = {
            code for code in plan.evidence_codes
            if code.startswith("recovery_") or code == "support_unreachable"
        }
        evidence_updated_at = None
        if recovery_codes:
            old = db.execute(
                "SELECT evidence_codes, evidence_updated_at, updated_at FROM session_safety_state WHERE session_id=?",
                (plan.session_id,),
            ).fetchone()
            evidence_updated_at = now
            if old:
                old_recovery = {
                    code for code in json.loads(old["evidence_codes"])
                    if code.startswith("recovery_") or code == "support_unreachable"
                }
                old_time = old["evidence_updated_at"] or old["updated_at"]
                age = datetime.fromisoformat(now) - datetime.fromisoformat(old_time)
                if old_recovery == recovery_codes and -timedelta(minutes=1) <= age <= timedelta(hours=24):
                    evidence_updated_at = old_time
        values = (
            plan.name, question, followup, plan.source_turn_id, json.dumps(plan.evidence_codes),
            evidence_updated_at, now, plan.session_id,
        )
        if plan.expected_version is None:
            result = db.execute(
                """INSERT INTO session_safety_state
                   (state, pending_question, followup_question, source_turn_id, evidence_codes,
                    evidence_updated_at, updated_at, session_id, state_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1) ON CONFLICT(session_id) DO NOTHING""", values,
            )
        else:
            result = db.execute(
                """UPDATE session_safety_state SET state=?, pending_question=?, followup_question=?, source_turn_id=?,
                   evidence_codes=?, evidence_updated_at=?, updated_at=?, state_version=state_version+1
                   WHERE session_id=? AND state_version=?""",
                (*values, plan.expected_version),
            )
        if result.rowcount != 1:
            raise AppError(409, "SAFETY_STATE_CONFLICT", "对话状态发生了变化，请重试。")

    def finish_turn(
        self, turn_id, *, reply_text=None, strategy=None, reply_kind=None, emotion_label=None,
        error_code=None, preference_change: PreferenceChange | None = None,
        profile_candidates: tuple[tuple[str, str], ...] = (),
        length_preference: LengthPreference | None = None,
        fact_changes: dict[FactKind, str | None] | None = None,
        expected_strategy_version: tuple[str, str] | None = None,
        accessed_memory_ids: tuple[str, ...] = (),
        extraction_mode: str | None = None,
        supported_memory_operation: tuple[str, str | None] | None = None,
        safety_transition: SafetyTransition | None = None,
        execution_token: str | None = None,
        mixed_memory: tuple[str, str, object] | None = None,
        mixed_lifecycle: tuple[str, tuple] | None = None,
        invalidate_memory: bool = False,
    ):
        with self.connect(write=True) as db:
            now = timestamp()
            turn = self._require(db, "turns", turn_id, "TURN_NOT_FOUND")
            if execution_token is not None and turn["execution_token"] != execution_token:
                if error_code:
                    return self._public_turn(db, turn)
                raise AppError(409, "TURN_STATE_CONFLICT", "这条消息已经处理结束，不能再次写入。")
            if error_code:
                if turn["status"] != "pending":
                    return self._public_turn(db, turn)
            elif turn["status"] != "pending":
                raise AppError(409, "TURN_STATE_CONFLICT", "这条消息已经处理结束，不能再次写入。")
            if safety_transition is not None and not error_code:
                self._apply_safety_transition(db, turn, safety_transition, now)
            if mixed_memory is not None and not error_code:
                receipt, remaining, edits = mixed_memory
                self._store_mixed_memory_edits(db, turn_id, receipt, remaining, edits, now)
            if mixed_lifecycle is not None and not error_code:
                remaining, operations = mixed_lifecycle
                self._store_mixed_memory_lifecycle(db, turn_id, remaining, operations, now)
            if supported_memory_operation is not None:
                reply_text = memories.apply_supported_memory_operation(db, turn_id, now, *supported_memory_operation)
            if preference_change or length_preference or fact_changes:
                reply_text = memories.apply_memory_edits(
                    db, turn_id, reply_text, now, preference_change, length_preference, fact_changes,
                    expected_strategy_version,
                )
            if reply_kind == "normal" and not error_code and not invalidate_memory:
                if memories.turn_revision_current(db, turn_id):
                    memories.register_profile_candidates(
                        db, profile_candidates, turn_id, now, user_text=turn["user_text"],
                    )
                    memories.capture_turn_revision(db, turn_id)
            if extraction_mode and not error_code and reply_kind in ("normal", "memory"):
                accepted = self._reserve_extraction(db, turn_id, extraction_mode, now)
                if extraction_mode == "explicit" and not accepted:
                    reply_text = "记忆整理暂时忙。你可以稍后再试，或说清要保存的称呼、备考或宠物名。"
            if invalidate_memory and not error_code:
                memories.invalidate(db)
            db.execute(
                """UPDATE turns SET status=?, reply_text=?, strategy=?, reply_kind=?, emotion_label=?,
                error_code=?, updated_at=? WHERE id=?""",
                ("failed" if error_code else "completed", reply_text, strategy, reply_kind,
                 emotion_label, error_code, now, turn_id),
            )
            db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, turn["session_id"]))
            if reply_kind == "normal" and not error_code:
                memories.record_access(db, accessed_memory_ids, now)
            return self._public_turn(db, self._require(db, "turns", turn_id, "TURN_NOT_FOUND"))

    def existing_mixed_memory_edits(self, turn_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT receipt, remaining_text FROM memory_turn_operations WHERE turn_id=?", (turn_id,),
            ).fetchone()
            return dict(row) if row else None

    def _store_mixed_memory_edits(self, db, turn_id, reply, remaining, edits, now):
        row = db.execute(
            "SELECT receipt, remaining_text FROM memory_turn_operations WHERE turn_id=?", (turn_id,),
        ).fetchone()
        if row:
            return dict(row)
        receipt = memories.apply_memory_edits(
            db, turn_id, reply, now, edits.strategy, edits.length, edits.facts,
            edits.expected_strategy_version,
        )
        db.execute("INSERT INTO memory_turn_operations VALUES (?, ?, ?)", (turn_id, receipt, remaining))
        db.execute(
            """UPDATE memory_turn_revisions SET revision=(SELECT revision FROM memory_metadata WHERE singleton=1)
               WHERE turn_id=?""", (turn_id,),
        )
        return {"receipt": receipt, "remaining_text": remaining}

    def apply_mixed_memory_edits(self, turn_id, reply, remaining, edits):
        with self.connect(write=True) as db:
            return self._store_mixed_memory_edits(db, turn_id, reply, remaining, edits, timestamp())

    def _store_mixed_memory_lifecycle(self, db, turn_id, remaining, operations, now):
        row = db.execute(
            "SELECT receipt, remaining_text FROM memory_turn_operations WHERE turn_id=?", (turn_id,),
        ).fetchone()
        if row:
            return dict(row)
        receipt = memories.apply_lifecycle_operations(db, turn_id, now, list(operations))
        db.execute("INSERT INTO memory_turn_operations VALUES (?, ?, ?)", (turn_id, receipt, remaining))
        db.execute(
            """UPDATE memory_turn_revisions SET revision=(SELECT revision FROM memory_metadata WHERE singleton=1)
               WHERE turn_id=?""", (turn_id,),
        )
        return {"receipt": receipt, "remaining_text": remaining}

    @staticmethod
    def _public_turn(db, row):
        turn = dict(row)
        turn.pop("execution_token", None)
        receipt = db.execute("SELECT receipt FROM memory_turn_operations WHERE turn_id=?", (row["id"],)).fetchone()
        if receipt:
            turn["memory_receipt"] = receipt[0]
        return turn

    def read_preference(self):
        with self.connect() as db:
            return memories.preference_view(memories.preference_row(db), db)

    def update_preference(self, value, source_turn_id=None):
        with self.connect(write=True) as db:
            if source_turn_id and not db.execute("SELECT 1 FROM turns WHERE id=?", (source_turn_id,)).fetchone():
                raise AppError(422, "INVALID_INPUT", "找不到偏好的来源回合。")
            row, changed = memories.write_preference(db, value, timestamp(), source_turn_id)
            if changed:
                memories.record_batch(db, ["preferred_strategy"])
            return memories.preference_view(row, db)

    def delete_preference(self):
        with self.connect(write=True) as db:
            if not memories.delete_preference(db, timestamp()):
                raise AppError(404, "MEMORY_NOT_FOUND", "找不到这条偏好。")

    def read_length_preference(self):
        with self.connect() as db:
            return memories.read_length_preference(db)

    def read_facts(self, topic, *, subject=None):
        with self.connect() as db:
            return memories.fact_values(db, topic, timestamp(), subject=subject)

    def last_listening_preference(self, session_id):
        with self.connect() as db:
            db.execute("BEGIN")
            row = memories.preference_row(db)
            if row is None or row["value"] != "listen":
                return None
            turn = db.execute(
                """SELECT strategy, created_at FROM turns WHERE session_id=? AND status='completed'
                   AND reply_kind='normal' ORDER BY seq DESC LIMIT 1""", (session_id,),
            ).fetchone()
            if turn and turn["strategy"] == "listen" and turn["created_at"] >= row["updated_at"]:
                return row["preference_id"], row["updated_at"]
            return None

    def recall_snapshot(self, *, include_generic=False, scope=None):
        with self.connect() as db:
            db.execute("BEGIN")
            memories.expire_faded(db, timestamp())
            row = memories.preference_row(db)
            preference = memories.preference_view(row, db)
            if preference and include_generic:
                preference["memory_id"] = row["preference_id"]
            profiles = memories.profile_rows(db, confirmed_only=True, with_ids=include_generic)
            if scope:
                scoped = memories.active_scoped_length(db, scope)
                if scoped is not None:
                    profiles = [profile for profile in profiles
                                if not (profile["dimension"] == "style"
                                        and profile["label"] in memories.LENGTH_LABELS)]
                    payload = json.loads(scoped["payload_json"])
                    profiles.insert(0, {
                        "dimension": "style", "label": payload["preference_value"], "status": "confirmed",
                        "memory_id": scoped["memory_id"], "reply_length": True,
                        **{key: scoped[key] for key in
                           ("source_turn_id", "source_session_id", "updated_at")},
                    })
            snapshot = ([preference] if preference else [], profiles)
            if include_generic:
                return (*snapshot, memories.active_generic(db))
            return snapshot


    def list_memory_items(self):
        with self.connect() as db:
            return memories.list_items(db)

    def list_memory_evidence(self, item_id):
        with self.connect() as db:
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            if row is None or row["status"] not in memories.VISIBLE_STATES:
                raise AppError(404, "MEMORY_NOT_FOUND", "找不到这条记忆。")
            return [
                {"turn_id": record["turn_id"], "session_id": record["session_id"],
                 "source_type": record["source_type"], "evidence_text": record["evidence_text"],
                 "created_at": record["created_at"]}
                for record in db.execute(
                    "SELECT * FROM memory_evidence WHERE memory_id=? ORDER BY evidence_id", (item_id,),
                )
            ]

    def memory_timeline(self, item_id):
        with self.connect() as db:
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            if row is None or row["status"] not in memories.VISIBLE_STATES:
                raise AppError(404, "MEMORY_NOT_FOUND", "找不到这条记忆。")
            return memories.memory_timeline(db, item_id)

    def change_memory_item(self, item_id, revision, action, payload, replace_id=None, replace_revision=None):
        with self.connect(write=True) as db:
            row = memories.require_item(db, item_id, revision)
            if action == "confirm" and row["status"] == "active":
                return memories.item_view(row)
            current = json.loads(row["payload_json"])
            value = validate_payload(row["kind"], payload if action == "correct" else current)
            now = timestamp()
            conflict = None
            if replace_id is not None:
                conflict = memories.require_item(db, replace_id, replace_revision)
                if (row["status"] == "active" or conflict["status"] != "active" or conflict["kind"] != row["kind"]
                        or conflict["scope_key"] != row["scope_key"]
                        or conflict["memory_id"] == item_id):
                    raise AppError(422, "INVALID_INPUT", "请选择一条同类且仍生效的记忆作为替换目标。")
            semantic = memories._semantic_of(row["identity_key"]) if row["kind"] == "personal_fact" else None
            if row["identity_key"] == memories.PREFERRED_STRATEGY_KEY:
                if value.get("preference_type") != "companionship_style":
                    raise AppError(422, "INVALID_INPUT", "请选择有效的陪伴偏好。")
                updated, changed = memories.write_preference(db, value["preference_value"], now)
            elif semantic:
                updated, changed = memories.resolve_semantic_fact(
                    db, row, value["fact_value"], now, conflict=conflict,
                )
            elif row["kind"] == "user_profile":
                if conflict is not None or value["dimension"] != current["dimension"]:
                    raise AppError(422, "INVALID_INPUT", "请选择同一个画像维度中的有效标签。")
                if current != value:
                    memories.dismiss_profile(db, current["dimension"], current["value"], now)
                updated = memories.activate_profile(db, value["dimension"], value["value"], now)
                changed = True
            else:
                updated, changed = memories.resolve_generic(db, row, value, now, conflict=conflict)
            if changed:
                logical_kind = "profile" if row["kind"] == "user_profile" else row["kind"]
                if row["identity_key"] == memories.PREFERRED_STRATEGY_KEY:
                    logical_kind = "preferred_strategy"
                memories.record_batch(db, [logical_kind])
            return memories.item_view(updated)

    def delete_memory_item(self, item_id, revision):
        with self.connect(write=True) as db:
            memories.delete_item(db, memories.require_item(db, item_id, revision), timestamp())


    @staticmethod
    def _interrupt_extractions(db):
        db.execute("UPDATE memory_extraction_tasks SET status='interrupted' WHERE status IN ('waiting','running')")

    def interrupt_memory_extraction(self):
        with self.connect(write=True) as db:
            self._interrupt_extractions(db)

    @staticmethod
    def _reserve_extraction(db, turn_id, mode, now):
        if not memories.turn_revision_current(db, turn_id):
            return False
        cutoff = (datetime.fromisoformat(now) - timedelta(seconds=QUEUE_SECONDS)).isoformat()
        db.execute(
            "UPDATE memory_extraction_tasks SET status='interrupted' WHERE status='waiting' AND created_at<?",
            (cutoff,),
        )
        count = db.execute("SELECT count(*) FROM memory_extraction_tasks WHERE status='waiting'").fetchone()[0]
        if count >= MAX_QUEUE:
            if mode != "explicit":
                return False
            evicted = db.execute(
                """UPDATE memory_extraction_tasks SET status='interrupted' WHERE turn_id=(
                       SELECT turn_id FROM memory_extraction_tasks WHERE status='waiting' AND mode='ordinary'
                       ORDER BY created_at LIMIT 1
                   )""",
            )
            if not evicted.rowcount:
                return False
        return bool(db.execute(
            """INSERT INTO memory_extraction_tasks(turn_id, mode, status, created_at) VALUES (?, ?, 'waiting', ?)
               ON CONFLICT(turn_id) DO NOTHING""", (turn_id, mode, now),
        ).rowcount)

    def memory_extraction_status(self, turn_id):
        with self.connect() as db:
            task = db.execute("SELECT mode, status FROM memory_extraction_tasks WHERE turn_id=?", (turn_id,)).fetchone()
            if task is None:
                return None
            return dict(task)

    def list_recent_memory_extractions(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                """SELECT turn_id, status FROM memory_extraction_tasks WHERE mode='explicit'
                   ORDER BY created_at DESC LIMIT 3""",
            )]

    def has_extraction_history(self, turn_id):
        with self.connect() as db:
            turn = db.execute("SELECT session_id, seq FROM turns WHERE id=?", (turn_id,)).fetchone()
            if turn is None:
                return False
            earlier = db.execute(
                """SELECT COALESCE(op.remaining_text, turns.user_text) AS user_text
                   FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
                   WHERE session_id=? AND seq<? AND status='completed' AND reply_kind='normal'
                   ORDER BY seq DESC LIMIT 4""", (turn["session_id"], turn["seq"]),
            ).fetchall()
            return any(content_permitted(row["user_text"])
                       and memories.extraction_source_permitted(db, row["user_text"]) for row in earlier)

    def start_memory_extraction(self, turn_id):
        with self.connect(write=True) as db:
            task = db.execute("SELECT * FROM memory_extraction_tasks WHERE turn_id=?", (turn_id,)).fetchone()
            turn = db.execute(
                """SELECT turns.*, COALESCE(op.remaining_text, turns.user_text) AS extraction_text
                   FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
                   WHERE turns.id=? AND status='completed' AND reply_kind IN ('normal','memory')""",
                (turn_id,),
            ).fetchone()
            if task is None or task["status"] != "waiting":
                return None
            cutoff = (datetime.now(timezone.utc) - timedelta(seconds=QUEUE_SECONDS)).isoformat()
            if (turn is None or task["created_at"] < cutoff or not memories.turn_revision_current(db, turn_id)
                    or not memories.extraction_source_permitted(db, turn["extraction_text"])):
                db.execute("UPDATE memory_extraction_tasks SET status='interrupted' WHERE turn_id=?", (turn_id,))
                return None
            db.execute("UPDATE memory_extraction_tasks SET status='running' WHERE turn_id=?", (turn_id,))
            earlier = db.execute(
                """SELECT turns.id, COALESCE(op.remaining_text, turns.user_text) AS user_text, turns.reply_text
                   FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
                   WHERE session_id=? AND seq<? AND status='completed' AND reply_kind='normal'
                   ORDER BY seq DESC LIMIT 4""", (turn["session_id"], turn["seq"]),
            ).fetchall()
            context = []
            for row in reversed(earlier):
                if not (content_permitted(row["user_text"])
                        and memories.extraction_source_permitted(db, row["user_text"])):
                    continue
                context.append({"turn_id": row["id"], "text": row["user_text"]})
                reply = row["reply_text"]
                if reply and content_permitted(reply) and memories.extraction_source_permitted(db, reply):
                    context.append({"role": "assistant", "text": reply})
            return turn["extraction_text"], context

    def extraction_memory_context(self, limit=24):
        with self.connect() as db:
            return memories.extraction_memory_context(db, limit)

    def complete_memory_extraction(self, turn_id, candidates):
        with self.connect(write=True) as db:
            task = db.execute("SELECT status FROM memory_extraction_tasks WHERE turn_id=?", (turn_id,)).fetchone()
            if task is None or task["status"] not in ("running", "waiting"):
                return "interrupted"
            if candidates is None or not memories.turn_revision_current(db, turn_id):
                status = "interrupted"
            else:
                count = 0
                for candidate in candidates:
                    kind, payload, evidence, terms = candidate
                    if memories.register_pending(
                        db, kind, payload, turn_id, evidence, timestamp(), terms,
                        relation=getattr(candidate, "relation", "new"),
                        strength=getattr(candidate, "strength", "implicit"),
                        target_id=getattr(candidate, "target_id", None),
                        check_revision=False,  # The task version was checked inside this write transaction.
                    ):
                        count += 1
                status = "accumulated" if count else "empty"
            db.execute("UPDATE memory_extraction_tasks SET status=? WHERE turn_id=?", (status, turn_id))
            return status
