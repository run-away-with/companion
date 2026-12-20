import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from app import memory_repository as memories
from app.memory import MemoryService
from app.memory_extraction import Candidate, fit_existing_memories, parse_candidates, type_instruction
from app.storage import Storage, timestamp


class MemoryConfidenceScoringTests(unittest.TestCase):
    def test_relation_deltas_and_thresholds(self):
        # 默认 personal_fact 档位：+1.5 / 隐式 -1.5 / 显式 -2.5 / 替换 -3.0
        self.assertEqual(memories.evidence_delta("new"), 1.5)
        self.assertEqual(memories.evidence_delta("support"), 1.5)
        self.assertEqual(memories.evidence_delta("contradict", "implicit"), -1.5)
        self.assertEqual(memories.evidence_delta("contradict", "explicit"), -2.5)
        self.assertEqual(memories.evidence_delta("replace", "explicit"), -3.0)
        self.assertEqual(memories.apply_delta(0, "new"), 1.5)
        self.assertEqual(memories.apply_delta(1.5, "support"), 3.0)
        self.assertEqual(memories.apply_delta(3.0, "support"), 4.5)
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
        self.assertAlmostEqual(decayed, 2.79, places=2)
        self.assertGreater(memories.apply_delta(decayed, "support"), 3.0)
        # 自然衰减有 0.5 正数下限；已低于下限的分数不被人为抬高
        self.assertEqual(memories.decayed_score(3.0, now - timedelta(days=300), now), 0.5)
        self.assertEqual(memories.decayed_score(0.2, now - timedelta(days=10), now), 0.2)

    def test_type_policies_and_rule_initial_values(self):
        expected = {
            "personal_fact": (1.5, -1.5, -2.5, 95.0, 10.0, 3.13),
            "user_profile": (1.0, -1.0, -2.0, 158.4, 7.5, 2.86),
            "strategy_preference": (0.8, -1.0, -1.8, 245.7, 6.5, 2.73),
            "communication_style": (0.8, -1.0, -1.8, 245.7, 6.5, 2.73),
            "advice_style": (0.8, -1.0, -1.8, 245.7, 6.5, 2.73),
            "emotional_support": (0.8, -1.0, -1.8, 245.7, 6.5, 2.73),
            "interaction_boundary": (1.0, -1.5, -3.0, 633.6, 7.5, 2.59),
        }
        for kind, (support, implicit, explicit, half_life, cap, rule_initial) in expected.items():
            policy = memories._policy(kind)
            self.assertEqual(policy.decay_mode, "exponential")
            self.assertEqual(
                (policy.support, policy.implicit_contradict, policy.explicit_contradict,
                 policy.half_life_days, policy.cap, policy.rule_initial),
                (support, implicit, explicit, half_life, cap, rule_initial),
            )
        policy = memories._policy("personal_fact")
        self.assertEqual(memories.apply_delta(9.5, "support", policy=policy), 10.0)
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        self.assertAlmostEqual(
            memories.decayed_score(3.0, now - timedelta(days=10), now,
                                   policy=memories._policy("user_profile")),
            2.87,
            places=2,
        )


    def test_exponential_decay_keeps_rule_margin_and_curbs_stale_saturation(self):
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        cases = {
            "personal_fact": (3.0, 10, 60, 10.0, 300),
            "user_profile": (3.0, 20, 90, 7.5, 300),
            "strategy_preference": (3.2, 60, 160, 6.5, 480),
            "communication_style": (3.2, 60, 160, 6.5, 480),
            "advice_style": (3.2, 60, 160, 6.5, 480),
            "emotional_support": (3.2, 60, 160, 6.5, 480),
            "interaction_boundary": (3.0, 100, 300, 7.5, 1200),
        }
        for kind, (minimal, early, late, cap, stale_day) in cases.items():
            policy = memories._policy(kind)
            for days in (25, 40):
                rule_score = memories.decayed_score(
                    policy.rule_initial, now - timedelta(days=days), now, policy=policy,
                )
                if days == 25:
                    self.assertGreaterEqual(rule_score, 2.5, kind)
                else:
                    self.assertLess(rule_score, 2.5, kind)
            self.assertGreaterEqual(
                memories.decayed_score(minimal, now - timedelta(days=early), now, policy=policy),
                2.5, kind,
            )
            self.assertLess(
                memories.decayed_score(minimal, now - timedelta(days=late), now, policy=policy),
                2.5, kind,
            )
            self.assertLess(
                memories.decayed_score(cap, now - timedelta(days=stale_day), now, policy=policy),
                2.5, kind,
            )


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
                """SELECT memory_id FROM memory_items WHERE status IN ('active','pending')
                   ORDER BY created_at DESC LIMIT 1"""
            ).fetchone()["memory_id"]
            return created, item_id

    def test_same_turn_counts_once_and_turns_accumulate_to_threshold(self):
        created, item_id = self._register()
        self.assertTrue(created)
        with self.storage.connect() as db:
            self.assertEqual(memories.get_confidence(db, item_id), 1.5)
            events = memories.confidence_events(db, item_id)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["relation"], "new")
            self.assertEqual(events[0]["strength"], "implicit")

        # Repeated extraction in the same user turn must not add another point.
        self._register(relation="support", target_id=item_id)
        with self.storage.connect() as db:
            self.assertEqual(memories.get_confidence(db, item_id), 1.5)
            self.assertEqual(len(memories.confidence_events(db, item_id)), 1)

        for index, expected in enumerate((3.0, 4.5), start=1):
            self._complete_turn(self.turns[-1])
            self.turns.append(self._begin_turn())
            self._register(relation="support", target_id=item_id)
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
            self.assertEqual(memories.get_confidence(db, item_id), 1.5)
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
            # 规则初值 3.13 - 显式矛盾 2.5 = 0.63，仍在 [0.5, 2.5) 区间，回落 pending
            self.assertEqual(old["status"], "pending")
            self.assertAlmostEqual(memories.get_confidence(db, item_id), 0.63)
            candidate = db.execute(
                """SELECT memory_id FROM memory_items WHERE status IN ('pending','active')
                   AND memory_id<>? ORDER BY created_at DESC LIMIT 1""", (item_id,),
            ).fetchone()
            self.assertEqual(memories.get_confidence(db, candidate["memory_id"]), 1.5)

    def test_model_replace_expires_active_and_queues_replacement(self):
        _, item_id = self._register()
        self._confirm(item_id)
        self._complete_turn(self.turns[-1])
        self.turns.append(self._begin_turn())
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "personal_fact", {"fact_value": "改名阿明"}, turn_id,
                [(turn_id, "叫我阿明")], timestamp(),
                relation="replace", strength="explicit", target_id=item_id,
            )
            self.assertTrue(created)
            old = db.execute(
                "SELECT status FROM memory_items WHERE memory_id=?", (item_id,),
            ).fetchone()
            self.assertEqual(old["status"], "expired")
            new = db.execute(
                """SELECT * FROM memory_items WHERE memory_id<>? AND status='pending'
                   ORDER BY created_at DESC LIMIT 1""", (item_id,),
            ).fetchone()
            self.assertIsNotNone(new)
            self.assertEqual(json.loads(new["payload_json"])["fact_value"], "改名阿明")
            self.assertEqual(memories.get_confidence(db, new["memory_id"]), 1.5)
            self.assertIn(
                "replace",
                [event["relation"] for event in memories.confidence_events(db, item_id)],
            )
        self.assertNotIn(item_id, {row["id"] for row in self.storage.active_recall_snapshot()})

    def test_model_contradiction_below_pending_floor_expires_immediately(self):
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "interaction_boundary",
                {"boundary_type": "topic_restriction", "boundary_value": "不聊加班"},
                turn_id, [(turn_id, "不想聊加班")], timestamp(),
                relation="new", strength="implicit",
            )
            self.assertTrue(created)
            item_id = db.execute(
                "SELECT memory_id FROM memory_items WHERE status='pending' ORDER BY created_at DESC LIMIT 1",
            ).fetchone()["memory_id"]
            self.assertEqual(memories.get_confidence(db, item_id), 1.0)
            memories.resolve_generic(db, db.execute(
                "SELECT * FROM memory_items WHERE memory_id=?", (item_id,),
            ).fetchone(), {"boundary_type": "topic_restriction", "boundary_value": "不聊加班"}, timestamp())
            self.assertEqual(memories.get_confidence(db, item_id), 2.59)
            self.assertEqual(
                db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()["status"],
                "active",
            )
            # 规则初值 2.59；显式矛盾 -3.0 扣到 0 以下，不受 0.5 下限保护，立即过期
        self._complete_turn(turn_id)
        self.turns.append(self._begin_turn())
        next_turn = self.turns[-1]
        with self.storage.connect(write=True) as db:
            memories.register_pending(
                db, "interaction_boundary",
                {"boundary_type": "topic_restriction", "boundary_value": "不聊加班"},
                next_turn, [(next_turn, "可以聊加班")], timestamp(),
                relation="contradict", strength="explicit", target_id=item_id,
            )
            status = db.execute(
                "SELECT status FROM memory_items WHERE memory_id=?", (item_id,),
            ).fetchone()["status"]
            self.assertEqual(status, "expired")
            self.assertEqual(memories.get_confidence(db, item_id), 0.0)

    def test_target_support_boosts_target_without_creating_duplicate(self):
        _, item_id = self._register()
        self._confirm(item_id)
        self._complete_turn(self.turns[-1])
        self.turns.append(self._begin_turn())
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            created = memories.register_pending(
                db, "personal_fact", {"subtype": "general", "fact_value": "我真的很喜欢吉他"}, turn_id,
                [(turn_id, "我真的很喜欢吉他")], timestamp(),
                relation="support", target_id=item_id,
            )
            self.assertFalse(created)
            # 规则初值 3.13 + 单次支持 1.5 = 4.63
            self.assertAlmostEqual(memories.get_confidence(db, item_id), 4.63)
            pending = db.execute(
                "SELECT COUNT(*) FROM memory_items WHERE status IN ('pending')"
            ).fetchone()[0]
            self.assertEqual(pending, 0)

    def test_faded_active_memory_falls_back_to_pending_on_recall(self):
        _, item_id = self._register()
        for _ in range(2):
            self._complete_turn(self.turns[-1])
            self.turns.append(self._begin_turn())
            self._register(relation="support", target_id=item_id)
        with self.storage.connect(write=True) as db:
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            self.assertEqual(row["status"], "active")
            old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
            db.execute("UPDATE memory_confidence SET updated_at=? WHERE memory_id=?", (old, item_id))
        self.storage.recall_snapshot(include_generic=True, scope=None)
        with self.storage.connect() as db:
            row = db.execute("SELECT status FROM memory_items WHERE memory_id=?", (item_id,)).fetchone()
            # 3.0 经 200 天指数衰减到约 0.70，跌破激活阈值但未跌破 0.5，应回落 pending 而非 expired
            self.assertEqual(row["status"], "pending")
            self.assertEqual(memories.active_recall_items(db), [])
            self.assertEqual(memories.confidence_audit(db, item_id)[-1]["event_type"], "faded")

    def test_closed_slot_recall_keeps_highest_confidence_value(self):
        now = timestamp()
        with self.storage.connect(write=True) as db:
            low = memories._record(db, "communication_style", {
                "preference_value": "brief",
            }, now)
            high = memories._record(db, "communication_style", {
                "preference_value": "detailed",
            }, now)
            for item_id, score in ((low, 3.0), (high, 4.5)):
                db.execute(
                    "UPDATE memory_items SET retrieval_terms=? WHERE memory_id=?",
                    (json.dumps(["回复"]), item_id),
                )
                db.execute(
                    "INSERT INTO memory_confidence(memory_id, score, updated_at) VALUES (?, ?, ?)",
                    (item_id, score, now),
                )
        recalled = MemoryService(self.storage).recall_memories(self.session["id"], "聊聊回复", [])
        async_ids = [row.get("memory_id") for row in recalled]
        self.assertIn(high, async_ids)
        self.assertNotIn(low, async_ids)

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

    def test_model_cannot_turn_a_current_only_length_request_into_a_preference(self):
        text = "这次先简短说说。"
        candidate = {
            "kind": "communication_style",
            "payload": {"preference_value": "brief"},
            # The model may cite only the required value and omit the temporary marker.
            "evidence": [{"turn_id": "cur", "text": "简短说说"}],
        }
        self.assertEqual(parse_candidates(json.dumps({"candidates": [candidate]}), "cur", text), [])

    def test_parse_candidates_accepts_advice_and_emotional_preferences(self):
        text = "以后给建议直接说重点，我难过的时候先安慰我别讲道理。"
        candidates = [
            {
                "kind": "advice_style",
                "payload": {"preference_value": " 直接说重点 "},
                "evidence": [{"turn_id": "cur", "text": "以后给建议直接说重点"}],
                "retrieval_terms": ["建议"],
            },
            {
                "kind": "emotional_support",
                "payload": {"preference_value": "先安慰我，别讲道理"},
                "evidence": [{"turn_id": "cur", "text": "我难过的时候先安慰我别讲道理"}],
            },
        ]
        parsed = parse_candidates(
            json.dumps({"candidates": candidates}, ensure_ascii=False), "cur", text,
        )
        self.assertEqual(
            [(candidate.kind, candidate.payload) for candidate in parsed],
            [
                ("advice_style", {"preference_value": "直接说重点"}),
                ("emotional_support", {"preference_value": "先安慰我，别讲道理"}),
            ],
        )

    def test_parse_candidates_rejects_invalid_free_text_preferences(self):
        text = "以后给你建议直接说重点，我难过的时候先安慰我。"
        base = {
            "evidence": [{"turn_id": "cur", "text": text}],
        }
        invalid_payloads = [
            ("advice_style", {"preference_value": ""}),
            ("advice_style", {"preference_value": "说" * 81}),
            ("emotional_support", {"preference_value": "先安慰我\n别讲道理"}),
            ("emotional_support", {"preference_value": "我搬到幸福路12号"}),
            ("strategy_preference", {"preference_value": "direct"}),
        ]
        for kind, payload in invalid_payloads:
            candidate = {**base, "kind": kind, "payload": payload}
            raw = json.dumps({"candidates": [candidate]}, ensure_ascii=False)
            self.assertEqual(parse_candidates(raw, "cur", text), [], payload)

    def test_parse_candidates_repairs_evidence_gap_typo(self):
        text = "以后给我建议的时候还是先列选项再分析利弊。"
        raw = (
            '{"candidates":[{"kind":"advice_style","payload":{"preference_value":"先列选项再分析利弊"},'
            '{"evidence":[{"turn_id":"cur","text":"以后给我建议的时候还是先列选项再分析利弊"}],'
            '"relation":"support","strength":"explicit","target":"M1"}]}'
        )
        existing = [{
            "ref": "M1", "memory_id": "old-1", "kind": "advice_style",
            "value": "先列选项再分析利弊",
        }]
        parsed = parse_candidates(raw, "cur", text, (), existing)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].relation, "support")
        self.assertEqual(parsed[0].target_id, "old-1")

    def test_parse_candidates_rejects_three_evidence_items(self):
        text = "我现在还在学水彩。"
        candidate = {
            "kind": "personal_fact",
            "payload": {"subtype": "general", "fact_value": "在学水彩"},
            "evidence": [
                {"turn_id": "cur", "text": "我现在还在学水彩"},
                {"turn_id": "h1", "text": "我每天早上都在练水彩"},
                {"turn_id": "h2", "text": "最近画得还挺顺手"},
            ],
            "relation": "support",
            "strength": "explicit",
            "target": "M1",
        }
        context = [
            {"turn_id": "h1", "role": "user", "text": "我每天早上都在练水彩。"},
            {"turn_id": "h2", "role": "user", "text": "最近画得还挺顺手。"},
        ]
        existing = [{
            "ref": "M1", "memory_id": "old-2", "kind": "personal_fact",
            "value": "在学水彩",
        }]
        parsed = parse_candidates(
            json.dumps({"candidates": [candidate]}, ensure_ascii=False),
            "cur", text, context, existing,
        )
        self.assertEqual(parsed, [])

    def test_type_instruction_adds_target_fragment_only_with_existing(self):
        self.assertNotIn('"target":"M1"', type_instruction("personal_fact"))
        self.assertIn(
            '"target":"M1"',
            type_instruction("personal_fact", has_existing=True),
        )

    def test_invalid_model_target_cannot_become_a_new_candidate(self):
        text = "我已经不备考注会了"
        candidate = {
            "kind": "personal_fact", "payload": {"fact_value": text},
            "evidence": [{"turn_id": "cur", "text": text}],
            "relation": "contradict", "target": "unknown",
        }
        self.assertEqual(parse_candidates(json.dumps({"candidates": [candidate]}), "cur", text), [])
        candidate["evidence"][0]["turn_id"] = []
        self.assertEqual(parse_candidates(json.dumps({"candidates": [candidate]}), "cur", text), [])

    def test_extraction_memory_context_lists_live_items_with_refs(self):
        _, item_id = self._register()
        self._confirm(item_id)
        context = self.storage.extraction_memory_context()
        self.assertEqual(len(context), 1)
        self.assertEqual(context[0]["ref"], "M1")
        self.assertEqual(context[0]["memory_id"], item_id)
        self.assertEqual(context[0]["value"], "我喜欢吉他")

    def test_extraction_memory_context_prioritizes_relevant_items_when_over_limit(self):
        now = timestamp()
        old = datetime.now(timezone.utc).isoformat()
        later = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
        with self.storage.connect(write=True) as db:
            target_id = memories._record(
                db, "personal_fact", {"subtype": "general", "fact_value": "我每天早上去跑步"}, old,
            )
            for index, value in enumerate(("在准备考研", "喜欢弹吉他", "养了一只猫"), start=1):
                memories._record(
                    db, "personal_fact", {"subtype": "general", "fact_value": value},
                    (datetime.fromisoformat(later) + timedelta(minutes=index)).isoformat(),
                )
        recent = self.storage.extraction_memory_context(limit=2, type_id="personal_fact")
        self.assertNotIn(target_id, [item["memory_id"] for item in recent])
        ranked = self.storage.extraction_memory_context(
            limit=2, type_id="personal_fact", query="我早上还去跑步吗",
        )
        self.assertEqual(ranked[0]["memory_id"], target_id)
        self.assertEqual(ranked[0]["ref"], "M1")

    def test_extraction_memory_context_has_no_fixed_count_and_ranks_by_relevance(self):
        now = datetime.now(timezone.utc).isoformat()
        with self.storage.connect(write=True) as db:
            target_id = memories._record(
                db, "personal_fact", {"subtype": "general", "fact_value": "我每天早上去跑步"}, now,
            )
            for index in range(30):
                memories._record(
                    db, "personal_fact", {"subtype": "general", "fact_value": f"普通事实{index}"},
                    (datetime.fromisoformat(now) + timedelta(seconds=index + 1)).isoformat(),
                )
        context = self.storage.extraction_memory_context(type_id="personal_fact", query="我早上还去跑步吗")
        self.assertEqual(len(context), 31)
        self.assertEqual(context[0]["memory_id"], target_id)
        self.assertEqual(context[0]["ref"], "M1")

    def test_fit_existing_memories_stops_at_token_budget(self):
        items = [
            {"ref": f"M{index + 1}", "memory_id": f"id-{index}", "kind": "personal_fact",
             "value": f"第{index}条旧记忆"}
            for index in range(20)
        ]
        fitted = fit_existing_memories(items, len, budget=120)
        self.assertGreater(len(fitted), 0)
        self.assertLess(len(fitted), len(items))
        self.assertEqual(fitted, items[:len(fitted)])

    def test_rule_writes_use_unified_confidence_and_rule_replacement_zeroes_old(self):
        now = timestamp()
        turn_id = self.turns[-1]
        with self.storage.connect(write=True) as db:
            first, created = memories.write_scoped_length(db, "global", "brief", now, turn_id=turn_id)
            self.assertTrue(created)
            old_id = first["memory_id"]
            self.assertEqual(memories.get_confidence(db, old_id), 2.73)
            self.assertEqual(memories.confidence_audit(db, old_id)[-1]["event_type"], "rule_write")
            second, created = memories.write_scoped_length(db, "global", "detailed", now, turn_id=turn_id)
            self.assertTrue(created)
            new_id = second["memory_id"]
            self.assertEqual(memories.get_confidence(db, new_id), 2.73)
            self.assertEqual(memories.get_confidence(db, old_id), 0.0)
            events = [entry["event_type"] for entry in memories.confidence_audit(db, old_id)]
            self.assertIn("rule_zero", events)
            listed = {item["id"]: item for item in memories.list_items(db)}
            self.assertEqual(listed[new_id]["confidence"], 2.73)
            timeline = memories.memory_timeline(db, old_id, now)
            self.assertEqual(timeline["confidence"], 0.0)
            self.assertTrue(any(event.get("event") == "rule_zero" for event in timeline["events"]))

    def test_rule_delete_clears_general_fact(self):
        now = timestamp()
        later = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        with self.storage.connect(write=True) as db:
            row, created = memories.write_fact(db, "general", "我在备考注会", now, turn_id=self.turns[-1])
            self.assertTrue(created)
            item_id = row["memory_id"]
            self.assertEqual(memories.get_confidence(db, item_id, now), 3.13)
            self.assertTrue(memories.delete_facts(db, "general", later, value="我在备考注会"))
            status = db.execute(
                "SELECT status FROM memory_items WHERE memory_id=?", (item_id,),
            ).fetchone()["status"]
            self.assertEqual(status, "deleted")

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
        self.assertNotEqual(current["id"], old["id"])
        active_id = self.storage.recall_snapshot(include_generic=True)[0][0]["memory_id"]
        self.assertEqual(active_id, current["id"])
        with self.storage.connect(write=True) as db:
            self.assertEqual(memories.get_confidence(db, old["id"]), 0.0)
            self.assertEqual(memories.get_confidence(db, active_id), 2.73)
            earlier = (datetime.now(timezone.utc) - timedelta(days=110)).isoformat()
            db.execute("UPDATE memory_confidence SET updated_at=? WHERE memory_id=?", (earlier, active_id))
        self.assertIsNone(self.storage.read_preference())
        self.assertEqual(self.storage.recall_snapshot()[0], [])

    def test_background_profile_candidates_accumulate_and_share_turn_deduplication(self):
        payload = {"dimension": "interests", "value": "music"}
        text = "我一直很喜欢音乐。"

        def extract():
            turn, _ = self.storage.begin_turn(self.session_id, str(uuid4()), text, "listen")
            self.storage.finish_turn(turn["id"], reply_kind="normal", reply_text="我在听。",
                                     extraction_types=("user_profile",))
            self.storage.complete_memory_extraction(turn["id"], "user_profile", [
                ("user_profile", payload, [(turn["id"], text)], ()),
            ])
            return turn["id"]

        first_turn = extract()
        item = next(row for row in self.storage.list_memory_items() if row["payload"] == payload)
        self.assertEqual(item["confidence"], 1.0)
        # 同一轮重复提取不重复加分
        with self.storage.connect(write=True) as db:
            memories.register_pending(
                db, "user_profile", payload, first_turn, [(first_turn, text)], timestamp(),
            )
            self.assertEqual(memories.get_confidence(db, item["id"]), 1.0)
            self.assertEqual(len(memories.confidence_events(db, item["id"])), 1)
        for index in range(2, 4):
            extract()
            item = next(row for row in self.storage.list_memory_items() if row["payload"] == payload)
            self.assertEqual(item["confidence"], float(index))
        self.assertEqual(item["status"], "active")

    def test_activation_of_first_background_candidate_keeps_rest_of_batch(self):
        for index in range(3):
            text = "我喜欢乐器，也在学画画。"
            turn, _ = self.storage.begin_turn(self.session_id, str(uuid4()), text, "listen")
            self.storage.finish_turn(turn["id"], reply_text="我在听。", reply_kind="normal",
                                     extraction_types=("personal_fact",))
            batch = [("personal_fact", {"fact_value": "我喜欢乐器"}, [(turn["id"], text)], ())]
            if index == 2:
                batch.append(("personal_fact", {"fact_value": "我在学画画"}, [(turn["id"], text)], ()))
            self.storage.complete_memory_extraction(turn["id"], "personal_fact", batch)
        items = {row["payload"]["fact_value"]: row["status"] for row in self.storage.list_memory_items()}
        self.assertEqual(items, {"我喜欢乐器": "active", "我在学画画": "pending"})

    def test_first_type_activation_preserves_later_jobs_from_same_turn(self):
        fact = ("personal_fact", {"fact_value": "在学画画"})
        profile = ("user_profile", {"dimension": "interests", "value": "music"})
        for _ in range(2):
            text = "我在学画画，而且喜欢音乐。"
            turn, _ = self.storage.begin_turn(self.session_id, str(uuid4()), text, "listen")
            self.storage.finish_turn(turn["id"], reply_text="收到。", reply_kind="normal",
                                     extraction_types=("personal_fact", "user_profile"))
            for kind, payload in (fact, profile):
                self.storage.complete_memory_extraction(turn["id"], kind, [
                    Candidate(kind, payload, [(turn["id"], text)], ()),
                ])
        result = {row["kind"]: row["status"] for row in self.storage.list_memory_items()}
        self.assertEqual(result, {"personal_fact": "active", "user_profile": "pending"})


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
        self.storage.finish_turn(turn_id, reply_kind="normal", reply_text="明白。",
                                 extraction_types=(kind,))
        candidate = Candidate(kind, payload, [(turn_id, text)], (), relation, strength, target)
        self.storage.complete_memory_extraction(turn_id, kind, [candidate])

    def fact(self, value, **kwargs):
        text = f"我在备考{value}"
        self.extract(text, "personal_fact", {"subtype": "general", "fact_value": text}, **kwargs)

    def facts(self):
        return {row["payload"]["fact_value"].removeprefix("我在备考"): row
                for row in self.storage.list_memory_items()
                if row["payload"].get("fact_value", "").startswith("我在备考")}

    def test_three_different_values_do_not_pool_evidence_and_target_support_boosts_target(self):
        self.fact("考研")
        first_id = self.facts()["考研"]["id"]
        self.fact("注会", relation="support", target=first_id)
        self.fact("法考")
        self.assertEqual({value: row["confidence"] for value, row in self.facts().items()},
                         {"考研": 3.0, "法考": 1.5})
        self.assertNotIn("注会", self.facts())
        with self.storage.connect() as db:
            events = memories.confidence_events(db, first_id)
            self.assertEqual(len(events), 2)
            self.assertEqual([event["evidence_text"] for event in events],
                             ["我在备考考研", "我在备考注会"])

    def test_two_facts_qualify_independently_and_are_both_recalled(self):
        for value in ("考研", "考研", "考研", "注会", "注会", "注会", "注会"):
            self.fact(value)
        facts = self.facts()
        self.assertEqual({v: row["status"] for v, row in facts.items()},
                         {"考研": "active", "注会": "active"})
        self.assertEqual(set(self.storage.read_facts("general")), {"我在备考注会", "我在备考考研"})
        recalled = self.storage.recall_snapshot(include_generic=True)[2]
        self.assertEqual({row["payload"]["fact_value"] for row in recalled},
                         {"我在备考注会", "我在备考考研"})
        self.assertTrue(all("semantic" not in row for row in recalled))
        with self.storage.connect() as db:
            for value, count in (("考研", 3), ("注会", 4)):
                events = memories.confidence_events(db, facts[value]["id"])
                self.assertEqual([e["evidence_text"] for e in events], [f"我在备考{value}"] * count)

    def test_nickname_still_elects_one_value(self):
        for name in ("小禾", "小禾", "小禾", "小岚", "小岚", "小岚", "小岚"):
            self.extract(f"以后叫我{name}", "personal_fact", {"subtype": "nickname", "fact_value": name})
        # 新生命周期不再用 conflict_pending 裁决槽位：两条都 active，召回/读值时按单值取最高分
        self.assertEqual(self.storage.read_facts("nickname"), ["小岚"])
        statuses = {row["payload"]["fact_value"]: row["status"] for row in self.storage.list_memory_items()}
        self.assertEqual(statuses, {"小禾": "active", "小岚": "active"})

    def test_targeted_negative_evidence_only_fades_the_named_fact(self):
        for value in ("考研", "考研", "考研", "注会", "注会", "注会", "注会"):
            self.fact(value)
        old = self.facts()["注会"]
        self.extract("我不再备考注会了", "personal_fact",
                     {"subtype": "general", "fact_value": "我在备考注会"},
                     relation="contradict", target=old["id"], strength="explicit")
        self.assertEqual(set(self.storage.read_facts("general")), {"我在备考注会", "我在备考考研"})
        # 注会 6.0 - 显式矛盾 2.5 = 3.5，仍高于激活阈值
        self.assertEqual(self.facts()["注会"]["confidence"], 3.5)

    def test_strategy_preference_is_a_normal_memory_record(self):
        saved = self.storage.update_preference("listen")
        self.assertEqual(self.storage.read_preference()["id"], saved["id"])
        self.assertEqual(self.storage.read_preference()["kind"], "strategy_preference")
        items = self.storage.list_memory_items()
        self.assertEqual([(row["kind"], row["payload"]["preference_value"]) for row in items],
                         [("strategy_preference", "listen")])
        strategies, _, generic = self.storage.recall_snapshot(include_generic=True)
        self.assertEqual([row["value"] for row in strategies], ["listen"])
        self.assertIn(saved["id"], [row["id"] for row in generic])

    def test_multi_value_interests_both_become_available(self):
        for label, topic in (("music", "音乐"), ("sports_fitness", "运动")):
            for _ in range(3):
                self.extract(f"我一直很喜欢{topic}", "user_profile", {"dimension": "interests", "value": label})
        profile = self.storage.recall_snapshot()[1]
        self.assertEqual({row["label"] for row in profile if row["dimension"] == "interests"},
                         {"music", "sports_fitness"})

if __name__ == "__main__":
    unittest.main()
