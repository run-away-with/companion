from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import os
import json
from uuid import uuid4

from app import memory_repository as memories
from app.context.profiles import CHAT, EXTRACTION, SAFETY, history_profile
from app.contracts import AppError, SafetySnapshot, SafetyState, SafetyTransition
from app.memory_content import content_permitted
from app.memory_extraction import (
    EXTRACTION_TYPES, MAX_QUEUE, QUEUE_SECONDS, sweep_eligible, triggered_extraction_types,
)

HISTORY_LIMIT = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), seq INTEGER NOT NULL,
    client_request_id TEXT NOT NULL, user_text TEXT NOT NULL, strategy_choice TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'completed', 'failed')),
    reply_text TEXT, strategy TEXT, reply_kind TEXT, error_code TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, execution_token TEXT,
    history_visible INTEGER NOT NULL DEFAULT 0,
    UNIQUE(session_id, seq), UNIQUE(session_id, client_request_id)
);
-- Only a reviewed prefix can be stored while a turn is pending. Stages are
-- 0 thinking, 1 reviewed, 2 withdrawn, 3 terminal. Epoch changes on manual retry.
CREATE TABLE IF NOT EXISTS draft_progress(
    turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
    epoch INTEGER NOT NULL DEFAULT 1, stage INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 0, safety_version INTEGER,
    prefix TEXT NOT NULL DEFAULT '', shown INTEGER NOT NULL DEFAULT 0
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
        self.preview_enabled = False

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
            if "history_visible" not in {row[1] for row in db.execute("PRAGMA table_info(turns)")}:
                db.execute("ALTER TABLE turns ADD COLUMN history_visible INTEGER NOT NULL DEFAULT 0")
            if structured_safety:
                db.executescript(SAFETY_SCHEMA)
        with self.connect(write=True) as db:
            memories.initialize(db)
            self._interrupt_extractions(db)
            db.execute("UPDATE draft_progress SET stage=3, prefix='', active=0 WHERE stage<>3")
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

    @staticmethod
    def _allowed(db, turn, version):
        if not memories.turn_revision_current(db, turn["id"]):
            return False
        state = db.execute(
            "SELECT state, state_version FROM session_safety_state WHERE session_id=?",
            (turn["session_id"],),
        ).fetchone()
        return (state is None and version is None) or (
            state is not None and state["state_version"] == version
        )

    def _authorize(self, db, turn_id, token, version, expected):
        turn = self._require(db, "turns", turn_id, "TURN_NOT_FOUND")
        d = db.execute("SELECT * FROM draft_progress WHERE turn_id=?", (turn_id,)).fetchone()
        if (
            not d
            or not token
            or turn["execution_token"] != token
            or turn["status"] != "pending"
            or d["stage"] not in expected
            or not self._allowed(db, turn, version)
            or (d["active"] and version != d["safety_version"])
        ):
            raise AppError(409, "STALE_PREVIEW", "当前回合已经改变。")
        return d

    def activate(self, turn_id, token, version):
        with self.connect(write=True) as db:
            d = self._authorize(db, turn_id, token, version, {0})
            if d["active"]:
                raise AppError(409, "ALREADY_ACTIVE", "这条回复已经开始。")
            db.execute(
                "UPDATE draft_progress SET active=1,safety_version=? WHERE turn_id=?", (version, turn_id)
            )

    def publish(self, turn_id, token, version, text, deadline):
        from time import monotonic

        with self.connect(write=True) as db:
            d = self._authorize(db, turn_id, token, version, {0, 1})
            if (
                not d["active"]
                or not text
                or (d["stage"] == 1 and not text.startswith(d["prefix"]))
                or monotonic() >= deadline
            ):
                return False
            db.execute(
                "UPDATE draft_progress SET stage=1,prefix=?,shown=1 WHERE turn_id=?", (text, turn_id)
            )
            return True

    def revoke(self, turn_id, token, version, deadline):
        from time import monotonic

        with self.connect(write=True) as db:
            d = self._authorize(db, turn_id, token, version, {0, 1})
            if not d["active"] or monotonic() >= deadline:
                raise AppError(504, "MODEL_TIMEOUT", "这次等待时间较长，可以重试。")
            db.execute("UPDATE draft_progress SET stage=2,prefix='' WHERE turn_id=?", (turn_id,))

    def progress(self, session, rid):
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT * FROM turns WHERE session_id=? AND client_request_id=?", (session, rid)
            ).fetchone()
            if not row:
                return {"epoch": 0, "revision": 0}
            t = self._public_turn(db, row)
            result = {"epoch": t.get("epoch", 1), "revision": t.get("stage", 0)}
            if t["status"] != "pending":
                result.update(revision=3, turn=t)
            elif "approved_text" in t:
                result["approved_text"] = t["approved_text"]
            elif t.get("invalidated"):
                result["invalidated"] = True
            return result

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
            # Also advance the epoch of a failed request retried after preview was switched off.
            if self.preview_enabled or db.execute(
                "SELECT 1 FROM draft_progress WHERE turn_id=?", (turn_id,)
            ).fetchone():
                db.execute("""INSERT INTO draft_progress(turn_id) VALUES(?)
                               ON CONFLICT(turn_id) DO UPDATE SET epoch=epoch+1, stage=0, active=0,
                               prefix='', shown=0, safety_version=NULL""",(turn_id,))
            turn = self._public_turn(db, self._require(db, "turns", turn_id, "TURN_NOT_FOUND"))
            turn["_execution_token"] = execution_token
            return turn, False

    @staticmethod
    def _history_turns(db, session_id, profile, *, limit=HISTORY_LIMIT, before_seq=None):
        conditions = ["turns.session_id=?", "turns.status='completed'"]
        params = [session_id]
        if not profile.include_all_kinds:
            if profile.include_paused:
                conditions.append("(turns.reply_kind='normal' OR turns.history_visible=1)")
            else:
                conditions.append("turns.reply_kind='normal'")
        if before_seq is not None:
            conditions.append("turns.seq<?")
            params.append(before_seq)
        text_column = (
            "COALESCE(op.remaining_text, turns.user_text)"
            if profile.prefer_remaining_text else "turns.user_text"
        )
        params.append(limit)
        rows = db.execute(
            f"""SELECT turns.id AS turn_id, turns.id AS id, turns.seq AS seq,
                {text_column} AS user_text, turns.reply_text AS reply_text,
                turns.reply_kind AS reply_kind, turns.updated_at AS updated_at
            FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
            WHERE {' AND '.join(conditions)}
            ORDER BY turns.seq DESC LIMIT ?""",
            params,
        )
        return [dict(turn) for turn in rows]

    def history_turns(self, session_id, *, profile="chat", limit=HISTORY_LIMIT, before_seq=None):
        spec = history_profile(profile) if isinstance(profile, str) else profile
        with self.connect() as db:
            return self._history_turns(db, session_id, spec, limit=limit, before_seq=before_seq)

    def recent_turns(self, session_id, *, ordinary_only=False, limit=HISTORY_LIMIT):
        profile = CHAT if ordinary_only else SAFETY
        return self.history_turns(session_id, profile=profile, limit=limit)

    def recent_messages(self, session_id, *, ordinary_only=False, include_reply_kind=False, profile=None):
        if profile is not None:
            turns = self.history_turns(session_id, profile=profile)
        else:
            turns = self.recent_turns(session_id, ordinary_only=ordinary_only)
        return self.history_messages(turns, include_reply_kind)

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
            turns = self._history_turns(db, session_id, SAFETY, limit=HISTORY_LIMIT)
        state = (
            SafetyState(
                row["state"], row["pending_question"], row["source_turn_id"], row["state_version"],
                row["updated_at"], tuple(json.loads(row["evidence_codes"])), row["evidence_updated_at"],
            )
            if row else None
        )
        return SafetySnapshot(
            session_id, self.history_messages(turns, include_reply_kind=True),
            turns[0]["turn_id"] if turns else None, turns[0]["updated_at"] if turns else None, state,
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
        self, turn_id, *, reply_text=None, strategy=None, reply_kind=None,
        error_code=None,
        accessed_memory_ids: tuple[str, ...] = (),
        extraction_types: tuple[str, ...] | None = None,
        extraction_mode: str | None = None,
        rule_operations: tuple | None = None,
        safety_transition: SafetyTransition | None = None,
        execution_token: str | None = None,
        mixed_lifecycle: tuple[str, tuple] | None = None,
        invalidate_memory: bool = False,
        history_visible: bool = False,
        sweep: bool = False,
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
            draft = db.execute("SELECT * FROM draft_progress WHERE turn_id=?",(turn_id,)).fetchone()
            if draft:
                if draft["active"] and not error_code and reply_kind=="normal":
                    if (not self._allowed(db,turn,draft["safety_version"]) or
                            (draft["stage"]==1 and not (reply_text or "").startswith(draft["prefix"]))):
                        raise AppError(409,"STALE_PREVIEW","这轮对话的状态已变化，请重试。")
                db.execute("UPDATE draft_progress SET stage=3,prefix='',active=0 WHERE turn_id=?",(turn_id,))
            if safety_transition is not None and not error_code:
                self._apply_safety_transition(db, turn, safety_transition, now)
            if mixed_lifecycle is not None and not error_code:
                remaining, operations = mixed_lifecycle
                self._store_mixed_memory_lifecycle(db, turn_id, remaining, operations, now)
            if rule_operations is not None and not error_code:
                reply_text = memories.apply_rule_operations(db, turn_id, now, list(rule_operations))
            if reply_kind == "normal" and not error_code and not invalidate_memory:
                if memories.turn_revision_current(db, turn_id):
                    memories.capture_turn_revision(db, turn_id)
            if sweep and not error_code and reply_kind == "normal" and not invalidate_memory:
                self._buffer_sweep(db, turn, turn_id, now)
            if extraction_types and not error_code and reply_kind in ("normal", "memory"):
                mode = extraction_mode or "ordinary"
                accepted = self._reserve_extraction(db, turn_id, mode, extraction_types, now)
                if mode == "explicit" and not accepted:
                    reply_text = "记忆整理暂时忙。你可以稍后再试，或说清要保存的称呼或具体个人事实。"
            if invalidate_memory and not error_code:
                memories.invalidate(db)
            db.execute(
                """UPDATE turns SET status=?, reply_text=?, strategy=?, reply_kind=?,
                error_code=?, updated_at=?, history_visible=? WHERE id=?""",
                ("failed" if error_code else "completed", reply_text, strategy, reply_kind,
                 error_code, now, 1 if history_visible and not error_code else 0, turn_id),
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

    def _store_mixed_memory_lifecycle(self, db, turn_id, remaining, operations, now):
        row = db.execute(
            "SELECT receipt, remaining_text FROM memory_turn_operations WHERE turn_id=?", (turn_id,),
        ).fetchone()
        if row:
            return dict(row)
        receipt = memories.apply_rule_operations(db, turn_id, now, list(operations))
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
        turn.pop("history_visible", None)
        draft=db.execute("SELECT * FROM draft_progress WHERE turn_id=?",(row["id"],)).fetchone()
        if draft:
            turn.update(epoch=draft["epoch"],stage=draft["stage"],published=bool(draft["shown"]))
            if draft["stage"]==1:
                if row["status"]=="pending" and Storage._allowed(db,row,draft["safety_version"]):
                    turn["approved_text"]=draft["prefix"]
                else:
                    turn["stage"]=2
                    turn["invalidated"]=True
        receipt = db.execute("SELECT receipt FROM memory_turn_operations WHERE turn_id=?", (row["id"],)).fetchone()
        if receipt:
            turn["memory_receipt"] = receipt[0]
        return turn

    def read_preference(self):
        with self.connect() as db:
            return memories.preference_view(memories.strategy_preference_row(db), db)

    def update_preference(self, value, source_turn_id=None):
        with self.connect(write=True) as db:
            if source_turn_id and not db.execute("SELECT 1 FROM turns WHERE id=?", (source_turn_id,)).fetchone():
                raise AppError(422, "INVALID_INPUT", "找不到偏好的来源回合。")
            row, changed = memories.write_strategy_preference(db, value, timestamp(), source_turn_id)
            if changed:
                memories.record_batch(db, ["strategy_preference"])
            return memories.preference_view(row, db)

    def delete_preference(self):
        with self.connect(write=True) as db:
            if not memories.delete_strategy_preference(db, timestamp()):
                raise AppError(404, "MEMORY_NOT_FOUND", "找不到这条偏好。")

    def read_length_preference(self):
        with self.connect() as db:
            return memories.read_length_preference(db)

    def read_facts(self, topic):
        with self.connect() as db:
            return memories.fact_values(db, topic, timestamp())

    def last_listening_preference(self, session_id):
        with self.connect() as db:
            db.execute("BEGIN")
            row = memories.strategy_preference_row(db)
            if row is None or row["value"] != "listen":
                return None
            turn = db.execute(
                """SELECT strategy, created_at FROM turns WHERE session_id=? AND status='completed'
                   AND reply_kind='normal' ORDER BY seq DESC LIMIT 1""", (session_id,),
            ).fetchone()
            if turn and turn["strategy"] == "listen" and turn["created_at"] >= row["updated_at"]:
                return row["preference_id"], row["updated_at"]
            return None

    def active_recall_snapshot(self, scope=None):
        """统一活跃记忆召回快照，所有消费方均基于同一份过滤结果。"""
        with self.connect(write=True) as db:
            now = timestamp()
            memories.expire_faded(db, now)
            return memories.active_recall_items(db, now)

    def recall_snapshot(self, *, include_generic=False, scope=None):
        """兼容旧测试/调用方的三元组视图，内部复用统一召回快照。"""
        rows = self.active_recall_snapshot(scope)
        strategy_rows = [
                row for row in rows if row["kind"] == "strategy_preference"
                and row["scope_key"] == "global"
            ]
        winner = max(strategy_rows, key=lambda row: (row["confidence"], row["updated_at"]), default=None)
        preference = []
        if winner:
            entry = {key: winner[key] for key in ("id", "kind", "created_at", "updated_at",
                                                   "source_turn_id", "source_session_id", "confidence")}
            entry.update(value=winner["payload"]["preference_value"])
            if include_generic:
                entry["memory_id"] = winner["id"]
            preference.append(entry)
        profiles = []
        for row in rows:
            if row["kind"] != "user_profile":
                continue
            payload = row["payload"]
            entry = {"dimension": payload["dimension"], "label": payload["value"], "status": "confirmed",
                     **{key: row[key] for key in ("source_turn_id", "source_session_id", "updated_at", "confidence")}}
            if include_generic:
                entry["memory_id"] = row["id"]
            profiles.append(entry)
        if include_generic:
            return preference, profiles, [row for row in rows if row["kind"] != "user_profile"]
        return preference, profiles

    def list_memory_items(self):
        with self.connect() as db:
            return memories.list_items(db)

    @staticmethod
    def _interrupt_extractions(db):
        db.execute("UPDATE memory_extraction_tasks SET status='interrupted' WHERE status IN ('waiting','running')")

    def interrupt_memory_extraction(self):
        with self.connect(write=True) as db:
            self._interrupt_extractions(db)

    def interrupt_turn_extraction(self, turn_id):
        with self.connect(write=True) as db:
            db.execute(
                "UPDATE memory_extraction_tasks SET status='interrupted' WHERE turn_id=? "
                "AND status IN ('waiting','running')", (turn_id,),
            )

    def active_operation_preferences(self):
        with self.connect() as db:
            return memories.active_operation_preferences(db, timestamp())

    @staticmethod
    def _reserve_extraction(db, turn_id, mode, types, now):
        if not memories.turn_revision_current(db, turn_id):
            return False
        cutoff = (datetime.fromisoformat(now) - timedelta(seconds=QUEUE_SECONDS)).isoformat()
        db.execute(
            "UPDATE memory_extraction_tasks SET status='interrupted' WHERE status='waiting' AND created_at<?",
            (cutoff,),
        )
        count = db.execute(
            "SELECT count(DISTINCT turn_id) FROM memory_extraction_tasks WHERE status='waiting'",
        ).fetchone()[0]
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
        inserted = 0
        for type_id in types:
            inserted += db.execute(
                """INSERT INTO memory_extraction_tasks(turn_id, type_id, mode, status, created_at)
                   VALUES (?, ?, ?, 'waiting', ?) ON CONFLICT(turn_id, type_id) DO NOTHING""",
                (turn_id, type_id, mode, now),
            ).rowcount
        return bool(inserted)

    def memory_extraction_status(self, turn_id):
        with self.connect() as db:
            rows = db.execute(
                "SELECT mode, status FROM memory_extraction_tasks WHERE turn_id=?", (turn_id,),
            ).fetchall()
            if not rows:
                return None
            mode = "explicit" if any(row["mode"] == "explicit" for row in rows) else "ordinary"
            statuses = {row["status"] for row in rows}
            if "waiting" in statuses or "running" in statuses:
                status = "waiting"
            elif "accumulated" in statuses:
                status = "accumulated"
            elif statuses == {"empty"}:
                status = "empty"
            else:
                status = "interrupted"
            return {"mode": mode, "status": status}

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
            return any(content_permitted(row["user_text"]) for row in earlier)

    def start_memory_extraction(self, turn_id):
        with self.connect(write=True) as db:
            tasks = db.execute(
                "SELECT type_id, mode, status, created_at FROM memory_extraction_tasks "
                "WHERE turn_id=? ORDER BY type_id", (turn_id,),
            ).fetchall()
            if not tasks or not any(task["status"] == "waiting" for task in tasks):
                return None
            turn = db.execute(
                """SELECT turns.*, COALESCE(op.remaining_text, turns.user_text) AS extraction_text
                   FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
                   WHERE turns.id=? AND status='completed' AND reply_kind IN ('normal','memory')""",
                (turn_id,),
            ).fetchone()
            cutoff = (datetime.now(timezone.utc) - timedelta(seconds=QUEUE_SECONDS)).isoformat()
            if (turn is None or min(task["created_at"] for task in tasks) < cutoff
                    or not memories.turn_revision_current(db, turn_id)
                    or not content_permitted(turn["extraction_text"])):
                db.execute("UPDATE memory_extraction_tasks SET status='interrupted' WHERE turn_id=?", (turn_id,))
                return None
            earlier = self._history_turns(
                db, turn["session_id"], EXTRACTION, limit=4, before_seq=turn["seq"],
            )
            context = []
            for row in reversed(earlier):
                if not content_permitted(row["user_text"]):
                    continue
                context.append({"turn_id": row["turn_id"], "text": row["user_text"]})
                reply = row["reply_text"]
                if reply and content_permitted(reply):
                    context.append({"role": "assistant", "text": reply})
            mode = "explicit" if any(task["mode"] == "explicit" for task in tasks) else "ordinary"
            allowed = triggered_extraction_types(
                turn["extraction_text"], explicit=mode == "explicit", has_history=bool(context))
            types = [
                task["type_id"] for task in tasks if task["status"] == "waiting"
                and task["type_id"] in allowed
            ]
            for task in tasks:
                if task["type_id"] in types:
                    db.execute(
                        "UPDATE memory_extraction_tasks SET status='running' WHERE turn_id=? AND type_id=?",
                        (turn_id, task["type_id"]),
                    )
                elif task["status"] == "waiting":
                    db.execute(
                        "UPDATE memory_extraction_tasks SET status='empty' WHERE turn_id=? AND type_id=?",
                        (turn_id, task["type_id"]),
                    )
            return turn["extraction_text"], context, tuple(types), mode

    def extraction_memory_context(self, limit=None, *, type_id=None, query=None):
        with self.connect() as db:
            return memories.extraction_memory_context(db, limit, kind=type_id, query=query)

    def complete_memory_extraction(self, turn_id, type_id, candidates, *, error_category=None):
        with self.connect(write=True) as db:
            task = db.execute(
                "SELECT status FROM memory_extraction_tasks WHERE turn_id=? AND type_id=?",
                (turn_id, type_id),
            ).fetchone()
            if task is None or task["status"] not in ("running", "waiting"):
                return "interrupted"
            if error_category is not None:
                status, count = "interrupted", 0
            elif candidates is None or not memories.turn_revision_current(db, turn_id):
                status, count = "interrupted", 0
            else:
                count = 0
                seen_targets = set()
                for candidate in candidates:
                    kind, payload, evidence, terms = candidate
                    if kind != type_id:
                        continue
                    target_id = getattr(candidate, "target_id", None)
                    relation = getattr(candidate, "relation", "new")
                    if relation in ("support", "contradict", "replace") and target_id is not None:
                        if target_id in seen_targets:
                            continue
                        seen_targets.add(target_id)
                    if memories.register_pending(
                        db, kind, payload, turn_id, evidence, timestamp(), terms,
                        relation=relation,
                        strength=getattr(candidate, "strength", "implicit"),
                        target_id=target_id,
                        scope_key=getattr(candidate, "scope_key", "global"),
                        check_revision=False,  # The task version was checked inside this write transaction.
                    ):
                        count += 1
                # Sibling jobs share the same user-turn snapshot. Preserve only changes
                # from this transaction, after checking the previous revision above.
                memories.capture_turn_revision(db, turn_id)
                status = "accumulated" if count else "empty"
            db.execute(
                """UPDATE memory_extraction_tasks SET status=?, candidate_count=?, error_category=?
                   WHERE turn_id=? AND type_id=?""",
                (status, count, error_category, turn_id, type_id),
            )
            return status

    @staticmethod
    def _buffer_sweep(db, turn, turn_id, now):
        row = db.execute(
            """SELECT COALESCE(op.remaining_text, turns.user_text) AS text
               FROM turns LEFT JOIN memory_turn_operations op ON op.turn_id=turns.id
               WHERE turns.id=?""", (turn_id,),
        ).fetchone()
        text = (row["text"] if row else "").strip()
        if not sweep_eligible(text):
            return
        db.execute(
            """INSERT INTO memory_sweep_buffer(turn_id, session_id, seq, user_text, created_at)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT(turn_id) DO NOTHING""",
            (turn_id, turn["session_id"], turn["seq"], text, now),
        )

    def claim_memory_sweep(self, session_id, *, batch_turns=3, batch_chars=300, max_turns=6):
        with self.connect(write=True) as db:
            rows = db.execute(
                """SELECT b.turn_id, b.seq, b.user_text, t.reply_text AS assistant_text
                   FROM memory_sweep_buffer b JOIN turns t ON t.id=b.turn_id
                   WHERE b.session_id=? AND t.status='completed' AND t.reply_kind='normal'
                   ORDER BY b.seq""", (session_id,),
            ).fetchall()
            fresh = []
            for row in rows:
                if not memories.turn_revision_current(db, row["turn_id"]):
                    db.execute("DELETE FROM memory_sweep_buffer WHERE turn_id=?", (row["turn_id"],))
                    continue
                fresh.append(row)
            if not fresh:
                return None
            chars = sum(len(row["user_text"]) for row in fresh)
            if len(fresh) < batch_turns and chars < batch_chars:
                return None
            batch = fresh[:max(1, max_turns)]
            db.executemany(
                "DELETE FROM memory_sweep_buffer WHERE turn_id=?",
                [(row["turn_id"],) for row in batch],
            )
            return [
                {
                    "turn_id": row["turn_id"],
                    "user_text": row["user_text"],
                    "assistant_text": row["assistant_text"] or "",
                }
                for row in batch
            ]

    def has_ready_sweep(self, session_id, *, batch_turns=3, batch_chars=300):
        with self.connect() as db:
            rows = db.execute(
                """SELECT b.turn_id, b.user_text FROM memory_sweep_buffer b
                   JOIN turns t ON t.id=b.turn_id
                   WHERE b.session_id=? AND t.status='completed' AND t.reply_kind='normal'""",
                (session_id,),
            ).fetchall()
            fresh = [row for row in rows if memories.turn_revision_current(db, row["turn_id"])]
        if len(fresh) >= batch_turns:
            return True
        return sum(len(row["user_text"]) for row in fresh) >= batch_chars

    def complete_memory_sweep(self, batch, type_id, candidates):
        if candidates is None:
            return "interrupted"
        with self.connect(write=True) as db:
            allowed_turns = {turn["turn_id"] for turn in batch}
            count = 0
            seen_targets = set()
            captured = set()
            for candidate in candidates:
                kind, payload, evidence, terms = candidate
                if kind != type_id:
                    continue
                references = {reference for reference, _ in evidence}
                if not references or not references <= allowed_turns:
                    continue
                if not all(memories.turn_revision_current(db, reference) for reference in references):
                    continue
                target_id = getattr(candidate, "target_id", None)
                relation = getattr(candidate, "relation", "new")
                if relation in ("support", "contradict", "replace") and target_id is not None:
                    if target_id in seen_targets:
                        continue
                    seen_targets.add(target_id)
                anchor = evidence[0][0]
                if memories.register_pending(
                    db, kind, payload, anchor, evidence, timestamp(), terms,
                    relation=relation,
                    strength=getattr(candidate, "strength", "implicit"),
                    target_id=target_id,
                    scope_key=getattr(candidate, "scope_key", "global"),
                    check_revision=False,
                ):
                    count += 1
                captured.update(references)
            for turn_id in captured:
                memories.capture_turn_revision(db, turn_id)
            return "accumulated" if count else "empty"
