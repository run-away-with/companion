import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from app import memory_repository as memories
from app.memory import MemoryService
from app.memory_extraction import Candidate, parse_candidates
from app.storage import Storage, timestamp


class MemoryConfidenceScoringTests(unittest.TestCase):
    def test_relation_deltas_and_thresholds(self):
        self.assertEqual(memories.evidence_delta("new"), 1.0)
        self.assertEqual(memories.evidence_delta("support"), 1.0)
        self.assertEqual(memories.evidence_delta("contradict", "implicit"), -2.0)
        self.assertEqual(memories.evidence_delta("contradict", "explicit"), -3.0)
        self.assertEqual(memories.apply_delta(0, "new"), 1.0)
        self.assertEqual(memories.apply_delta(1, "support"), 2.0)
        self.assertEqual(memories.apply_delta(2, "support"), 3.0)
        self.assertTrue(memories.threshold_reached(2.5))
        self.assertFalse(memories.threshold_reached(2.4))
        self.assertTrue(memories.should_retain(0.5))
        self.assertFalse(memories.should_retain(0.4))
        with self.assertRaises(ValueError):
            memories.evidence_delta("unknown")

    def test_slow_decay_is_outweighed_by_one_mention(self):
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        last_at = now - timedelta(days=10)
        decayed = memories.decayed_score(3.0, last_at, now)
        self.assertLess(decayed, 3.0)
        self.assertAlmostEqual(decayed, 2.8)
        self.assertGreater(memories.apply_delta(decayed, "support"), 3.0)
        self.assertEqual(memories.decayed_score(3.0, now - timedelta(days=300), now), 0.0)


class MemoryConfidenceRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.storage = Storage(Path(self.temp.name) / "memory.sqlite3")
        self.storage.initialize()
        self.session = self.storage.create_session()
        self.turns = [self._begin_turn()]

    def tearDown(self):
        self.temp.cleanup()

    def _begin_turn(self):
        turn, _ = self.storage.begin_turn(self.session["id"], str(uuid4()), "我喜欢吉他", "listen")
        return turn["id"]

    def _complete_turn(self, turn_id):
        with self.storage.connect(write=True) as db:
            db.execute(
                """UPDATE turns SET status='completed', reply_text='好的', strategy='listen',
                   reply_kind='normal', updated_at=? WHERE id=?""",
                (timestamp(), turn_id),
            )

    def _register(self, *, relation="new", strength="implicit", target_id=None):
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "personal_fact", {"fact_value": "我喜欢吉他"},
                turn_id, [(turn_id, "我喜欢吉他")], timestamp(),
                relation=relation, strength=strength, target_id=target_id,
            )
            item_id = db.execute(
                """SELECT memory_id FROM memory_items WHERE status IN ('active','pending','conflict_pending')
                   ORDER BY created_at DESC LIMIT 1"""
            ).fetchone()["memory_id"]
            return created, item_id

    def test_same_turn_counts_once_and_turns_accumulate_to_threshold(self):
        created, item_id = self._register()
        self.assertTrue(created)
        with self.storage.connect() as db:
            self.assertEqual(memories.get_confidence(db, item_id), 1.0)
            events = memories.confidence_events(db, item_id)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["relation"], "new")
            self.assertEqual(events[0]["strength"], "implicit")

        # Repeated extraction in the same user turn must not add another point.
        self._register(relation="support")
        with self.storage.connect() as db:
            self.assertEqual(memories.get_confidence(db, item_id), 1.0)
            self.assertEqual(len(memories.confidence_events(db, item_id)), 1)

        for index, expected in enumerate((2.0, 3.0), start=1):
            self._complete_turn(self.turns[-1])
            self.turns.append(self._begin_turn())
            self._register(relation="support")
            with self.storage.connect() as db:
                self.assertAlmostEqual(memories.get_confidence(db, item_id), expected)
                self.assertEqual(len(memories.confidence_events(db, item_id)), index + 1)
        with self.storage.connect() as db:
            self.assertTrue(memories.threshold_reached(memories.get_confidence(db, item_id)))
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            self.assertEqual(row["status"], "active")

    def test_delete_clears_confidence_and_events(self):
        _, item_id = self._register()
        with self.storage.connect(write=True) as db:
            row = db.execute("SELECT * FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            self.assertEqual(memories.get_confidence(db, item_id), 1.0)
            memories.delete_item(db, row, timestamp())
            self.assertIsNone(
                db.execute("SELECT 1 FROM memory_confidence WHERE memory_id=?", (item_id,)).fetchone()
            )
            self.assertIsNone(
                db.execute("SELECT 1 FROM memory_evidence_events WHERE memory_id=?", (item_id,)).fetchone()
            )

    def _confirm(self, item_id):
        with self.storage.connect(write=True) as db:
            row = db.execute("SELECT * FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            memories.resolve_generic(db, row, json.loads(row["payload_json"]), timestamp())

    def test_target_relation_contradict_fades_active_and_queues_new_candidate(self):
        _, item_id = self._register()
        self._confirm(item_id)
        self._complete_turn(self.turns[-1])
        self.turns.append(self._begin_turn())
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "personal_fact", {"fact_value": "不喜欢吉他"}, turn_id,
                [(turn_id, "我不喜欢吉他了")], timestamp(),
                relation="contradict", strength="explicit", target_id=item_id,
            )
            self.assertTrue(created)
            old = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            # 3.0 - 3.0 = 0 < RETENTION_THRESHOLD(0.5)
            self.assertEqual(old["status"], "expired")
            candidate = db.execute(
                """SELECT memory_id FROM memory_items WHERE status IN ('pending','conflict_pending')
                   ORDER BY created_at DESC LIMIT 1"""
            ).fetchone()
            self.assertEqual(memories.get_confidence(db, candidate["memory_id"]), 1.0)

    def test_target_support_boosts_target_without_creating_duplicate(self):
        _, item_id = self._register()
        self._confirm(item_id)
        self._complete_turn(self.turns[-1])
        self.turns.append(self._begin_turn())
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "personal_fact", {"fact_value": "我真的很喜欢吉他"}, turn_id,
                [(turn_id, "我真的很喜欢吉他")], timestamp(),
                relation="support", target_id=item_id,
            )
            self.assertFalse(created)
            self.assertAlmostEqual(memories.get_confidence(db, item_id), 3.5)
            pending = db.execute(
                "SELECT COUNT(*) FROM memory_items WHERE status IN ('pending','conflict_pending')"
            ).fetchone()[0]
            self.assertEqual(pending, 0)

    def test_faded_active_memory_expires_on_recall(self):
        _, item_id = self._register()
        for _ in range(2):
            self._complete_turn(self.turns[-1])
            self.turns.append(self._begin_turn())
            self._register(relation="support")
        with self.storage.connect(write=True) as db:
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            self.assertEqual(row["status"], "active")
            old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
            db.execute("UPDATE memory_confidence SET updated_at=? WHERE memory_id=?", (old, item_id))
        self.storage.recall_snapshot(include_generic=True, scope=None)
        with self.storage.connect() as db:
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            self.assertEqual(row["status"], "expired")
            self.assertEqual(memories.active_generic(db), [])

    def test_closed_slot_recall_keeps_highest_confidence_value(self):
        now = timestamp()
        with self.storage.connect(write=True) as db:
            low = memories._record(db, "companionship_preference", {
                "preference_type": "companionship_style", "preference_value": "先倾听",
            }, now)
            high = memories._record(db, "companionship_preference", {
                "preference_type": "companionship_style", "preference_value": "先梳理",
            }, now)
            for item_id, score in ((low, 3.0), (high, 4.5)):
                db.execute(
                    "UPDATE memory_items SET retrieval_terms=? WHERE memory_id=?",
                    (json.dumps(["陪伴方式"]), item_id),
                )
                db.execute(
                    "INSERT INTO memory_confidence(memory_id, score, updated_at) VALUES (?, ?, ?)",
                    (item_id, score, now),
                )
        recalled = MemoryService(self.storage).recall_memories(self.session["id"], "聊聊陪伴方式", [])
        async_ids = [row.get("memory_id") for row in recalled]
        self.assertIn(high, async_ids)

    def test_parse_candidates_reads_relation_target_and_guards_strength(self):
        text = "请记住，我最近很少弹吉他了。"
        raw = json.dumps({"candidates": [{
            "kind": "personal_fact",
            "payload": {"fact_value": "最近很少弹吉他了"},
            "evidence": [
                {"turn_id": "cur", "text": text},
                {"turn_id": "M1", "text": "喜欢弹吉他"},
            ],
            "retrieval_terms": ["吉他"],
            "relation": "contradict",
            "strength": "explicit",
        }]}, ensure_ascii=False)
        existing = [{"ref": "M1", "memory_id": "id-1", "kind": "personal_fact", "value": "喜欢弹吉他"}]
        parsed = parse_candidates(raw, "cur", text, (), existing)
        self.assertEqual(len(parsed), 1)
        candidate = parsed[0]
        self.assertEqual(candidate.relation, "contradict")
        self.assertEqual(candidate.target_id, "id-1")
        self.assertEqual(candidate.strength, "implicit")
        self.assertEqual(candidate.citations, [("cur", text)])

    def test_extraction_memory_context_lists_live_items_with_refs(self):
        _, item_id = self._register()
        self._confirm(item_id)
        context = self.storage.extraction_memory_context()
        self.assertEqual(len(context), 1)
        self.assertEqual(context[0]["ref"], "M1")
        self.assertEqual(context[0]["memory_id"], item_id)
        self.assertEqual(context[0]["value"], "我喜欢吉他")

    def test_rule_writes_use_unified_confidence_and_rule_replacement_zeroes_old(self):
        now = timestamp()
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            first, created = memories.write_scoped_length(db, "global", "brief", now, turn_id=turn_id)
            self.assertTrue(created)
            old_id = first["memory_id"]
            self.assertEqual(memories.get_confidence(db, old_id), memories.ACTIVATION_THRESHOLD)
            self.assertEqual(memories.confidence_audit(db, old_id)[-1]["event_type"], "rule_write")
            second, created = memories.write_scoped_length(db, "global", "detailed", now, turn_id=turn_id)
            self.assertTrue(created)
            new_id = second["memory_id"]
            self.assertEqual(memories.get_confidence(db, new_id), memories.ACTIVATION_THRESHOLD)
            self.assertEqual(memories.get_confidence(db, old_id), 0.0)
            events = [entry["event_type"] for entry in memories.confidence_audit(db, old_id)]
            self.assertIn("rule_zero", events)
            listed = {item["id"]: item for item in memories.list_items(db)}
            self.assertEqual(listed[new_id]["confidence"], memories.ACTIVATION_THRESHOLD)
            timeline = memories.memory_timeline(db, old_id, now)
            self.assertEqual(timeline["confidence"], 0.0)
            self.assertTrue(any(event.get("event") == "rule_zero" for event in timeline["events"]))

    def test_semantic_rule_negation_sets_confidence_to_zero(self):
        now = timestamp()
        later = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        with self.storage.connect(write=True) as db:
            row, created = memories.write_fact(db, "exam", "注会", now, turn_id=self.turns[-1])
            self.assertTrue(created)
            item_id = row["memory_id"]
            self.assertEqual(memories.get_confidence(db, item_id, now), memories.ACTIVATION_THRESHOLD)
            self.assertTrue(memories.expire_fact(db, "exam", later))
            self.assertEqual(memories.get_confidence(db, item_id, later), 0.0)
            status = db.execute(
                "SELECT status FROM memory_items WHERE memory_id=?", (item_id,),
            ).fetchone()["status"]
            self.assertEqual(status, "expired")
            self.assertEqual(memories.confidence_audit(db, item_id)[-1]["event_type"], "rule_zero")

    def test_stale_pending_candidates_expire_without_shrinking_recent_range(self):
        _, stale_id = self._register()
        self._complete_turn(self.turns[-1])
        self.turns.append(self._begin_turn())
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "personal_fact", {"fact_value": "我喜欢摄影"},
                self.turns[-1], [(self.turns[-1], "我喜欢摄影")], timestamp(),
                relation="new", strength="implicit",
            )
            self.assertTrue(created)
            recent_id = db.execute(
                """SELECT memory_id FROM memory_items WHERE status='pending' AND memory_id<>?
                   ORDER BY created_at DESC LIMIT 1""", (stale_id,),
            ).fetchone()["memory_id"]
            old = (datetime.now(timezone.utc) - timedelta(days=memories.PENDING_TTL_DAYS + 5)).isoformat()
            db.execute("UPDATE memory_confidence SET updated_at=? WHERE memory_id=?", (old, stale_id))
            self.assertTrue(memories.expire_faded(db, timestamp()))
            statuses = {
                row["memory_id"]: row["status"]
                for row in db.execute(
                    "SELECT memory_id, status FROM memory_items WHERE memory_id IN (?, ?)",
                    (stale_id, recent_id),
                )
            }
            self.assertEqual(statuses[stale_id], "expired")
            self.assertEqual(statuses[recent_id], "pending")
            self.assertEqual(memories.confidence_audit(db, stale_id)[-1]["event_type"], "candidate_expired")

class UnifiedMemoryIngressTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.storage = Storage(Path(folder) / "memory.sqlite3")
        self.storage.initialize()
        self.session_id = self.storage.create_session()["id"]

    def test_preference_replacement_and_decay_use_memory_records(self):
        self.storage.update_preference("listen")
        old = self.storage.read_preference()
        current = self.storage.update_preference("reflect")
        self.assertEqual(current["id"], old["id"])
        active_id = self.storage.recall_snapshot(include_generic=True)[0][0]["memory_id"]
        self.assertNotEqual(active_id, old["id"])
        with self.storage.connect(write=True) as db:
            self.assertEqual(memories.get_confidence(db, old["id"]), 0.0)
            self.assertEqual(memories.get_confidence(db, active_id), memories.ACTIVATION_THRESHOLD)
            earlier = (datetime.now(timezone.utc) - timedelta(days=110)).isoformat()
            db.execute("UPDATE memory_confidence SET updated_at=? WHERE memory_id=?", (earlier, active_id))
        self.assertIsNone(self.storage.read_preference())
        self.assertEqual(self.storage.recall_snapshot()[0], [])

    def test_foreground_profile_needs_current_evidence_and_shares_turn_deduplication(self):
        payload = {"dimension": "interests", "value": "music"}
        label = ("interests", "music")

        def finish(text):
            turn, _ = self.storage.begin_turn(self.session_id, str(uuid4()), text, "listen")
            self.storage.finish_turn(turn["id"], reply_kind="normal", reply_text="我在听。",
                                     profile_candidates=(label,), extraction_mode="ordinary")
            return turn["id"]

        for text in ("你之前说我喜欢音乐。", "今天想聊聊。", "我不喜欢音乐。"):
            finish(text)
        self.assertEqual(self.storage.list_memory_items()[0]["confidence"], 0.0)
        for index in range(1, 4):
            text = "我一直很喜欢音乐。"
            turn_id = finish(text)
            self.storage.complete_memory_extraction(turn_id, [
                ("user_profile", payload, [(turn_id, text)], ()),
            ])
            item = next(row for row in self.storage.list_memory_items() if row["payload"] == payload)
            self.assertEqual(item["confidence"], float(index))
        self.assertEqual(item["status"], "active")

    def test_activation_of_first_background_candidate_keeps_rest_of_batch(self):
        for index in range(3):
            text = "我喜欢乐器，也在学画画。"
            turn, _ = self.storage.begin_turn(self.session_id, str(uuid4()), text, "listen")
            self.storage.finish_turn(turn["id"], reply_text="我在听。", reply_kind="normal", extraction_mode="ordinary")
            batch = [("personal_fact", {"fact_value": "我喜欢乐器"}, [(turn["id"], text)], ())]
            if index == 2:
                batch.append(("personal_fact", {"fact_value": "我在学画画"}, [(turn["id"], text)], ()))
            self.storage.complete_memory_extraction(turn["id"], batch)
        items = {row["payload"]["fact_value"]: row["status"] for row in self.storage.list_memory_items()}
        self.assertEqual(items, {"我喜欢乐器": "active", "我在学画画": "pending"})


class FactValueCompetitionTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.storage = Storage(Path(folder) / "memory.sqlite3")
        self.storage.initialize()
        self.session_id = self.storage.create_session()["id"]
        self.now = timestamp()
        self.enterContext(patch("app.storage.timestamp", return_value=self.now))

    def extract(self, text, kind, payload, *, relation="new", target=None, strength="implicit"):
        turn, _ = self.storage.begin_turn(self.session_id, str(uuid4()), text, "listen")
        turn_id = turn["id"]
        self.storage.finish_turn(turn_id, reply_kind="normal", reply_text="明白。", extraction_mode="ordinary")
        candidate = Candidate(kind, payload, [(turn_id, text)], (), relation, strength, target)
        self.storage.complete_memory_extraction(turn_id, [candidate])

    def exam(self, value, **kwargs):
        self.extract(f"我在备考{value}", "personal_fact", {"fact_value": value}, **kwargs)

    def exams(self):
        return {row["payload"]["fact_value"].removeprefix("我在备考"): row
                for row in self.storage.list_memory_items()
                if row["payload"].get("fact_value", "").startswith("我在备考")}

    def test_three_different_values_do_not_pool_evidence_or_follow_a_wrong_support_target(self):
        self.exam("考研")
        first_id = self.exams()["考研"]["id"]
        self.exam("注会", relation="support", target=first_id)
        self.exam("法考")
        self.assertEqual(self.storage.read_facts("exam"), [])
        self.assertEqual({value: row["confidence"] for value, row in self.exams().items()},
                         {"考研": 1.0, "注会": 1.0, "法考": 1.0})
        with self.storage.connect() as db:
            self.assertEqual([event["evidence_text"] for event in memories.confidence_events(db, first_id)],
                             ["我在备考考研"])

    def test_two_exams_qualify_independently_and_are_both_recalled(self):
        for value in ("考研", "考研", "考研", "注会", "注会", "注会", "注会"):
            self.exam(value)
        exams = self.exams()
        self.assertEqual({v: row["status"] for v, row in exams.items()},
                         {"考研": "active", "注会": "active"})
        self.assertEqual(self.storage.read_facts("exam"), ["注会", "考研"])
        recalled = self.storage.recall_snapshot(include_generic=True)[2]
        self.assertEqual({row["payload"]["fact_value"] for row in recalled},
                         {"我在备考注会", "我在备考考研"})
        self.assertTrue(all("semantic" not in row for row in recalled))
        with self.storage.connect() as db:
            for value, count in (("考研", 3), ("注会", 4)):
                events = memories.confidence_events(db, exams[value]["id"])
                self.assertEqual([e["evidence_text"] for e in events], [f"我在备考{value}"] * count)

    def test_nickname_still_elects_one_value(self):
        for name in ("小禾", "小禾", "小禾", "小岚", "小岚", "小岚", "小岚"):
            self.extract(f"我叫{name}", "personal_fact", {"fact_value": name})
        self.assertEqual(self.storage.read_facts("nickname"), ["小岚"])
        statuses = {row["payload"]["fact_value"]: row["status"] for row in self.storage.list_memory_items()}
        self.assertEqual(statuses, {"小禾": "conflict_pending", "小岚": "active"})

    def test_targeted_negative_evidence_only_fades_the_named_exam(self):
        for value in ("考研", "考研", "考研", "注会", "注会", "注会", "注会"):
            self.exam(value)
        old = self.exams()["注会"]
        self.extract("我不再备考注会了", "personal_fact", {"fact_value": "注会"},
                     relation="contradict", target=old["id"], strength="explicit")
        self.assertEqual(self.storage.read_facts("exam"), ["考研", "注会"])
        self.assertEqual(self.exams()["注会"]["confidence"], 1.0)

    def test_default_strategy_only_appears_in_the_dedicated_view(self):
        saved = self.storage.update_preference("listen")
        self.assertEqual(self.storage.read_preference()["id"], saved["id"])
        self.assertNotIn("semantic", saved)
        self.assertEqual(self.storage.list_memory_items(), [])
        strategies, _, generic = self.storage.recall_snapshot(include_generic=True)
        self.assertEqual([row["value"] for row in strategies], ["listen"])
        self.assertEqual(generic, [])

    def test_multi_value_interests_both_become_available(self):
        for label, topic in (("music", "音乐"), ("sports", "运动")):
            for _ in range(3):
                self.extract(f"我一直很喜欢{topic}", "user_profile", {"dimension": "interests", "value": label})
        profile = self.storage.recall_snapshot()[1]
        self.assertEqual({row["label"] for row in profile if row["dimension"] == "interests"},
                         {"music", "sports"})

if __name__ == "__main__":
    unittest.main()
