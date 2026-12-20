import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.memory_extraction import type_instruction
from app.memory_rules import parse_lifecycle, parse_memory_rules
from app.providers.exp029 import Exp029Provider


class MemoryLifecycleTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "test.sqlite3"
        self.provider = Exp029Provider(memory_token_count=len)
        self.addCleanup(self.provider.close)
        self.provider.count_prompt_tokens = Mock(return_value=(300, 4096))
        self.provider.complete = Mock(return_value=(json.dumps({
            "response_text": "我在听。",
            "emotion_label": "neutral",
            "user_profile": {},
            "memory_refs": [],
        }), "stop", {}))
        self.settings = Settings(self.path, "exp029", memory_extraction_enabled=False)
        self.client = self.enterContext(TestClient(create_app(self.settings, self.provider)))
        self.session_id = self.client.post("/api/sessions", json={}).json()["data"]["session"]["id"]

    def send(self, text):
        response = self.client.post(
            f"/api/sessions/{self.session_id}/turns",
            json={"client_request_id": str(uuid4()), "user_text": text},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]["turn"]

    def items(self, kind=None):
        rows = self.storage().list_memory_items()
        return [row for row in rows if kind is None or row["kind"] == kind and row.get("status") != "deleted"]

    def all_items(self, kind=None):
        rows = self.storage().list_memory_items()
        return [row for row in rows if kind is None or row["kind"] == kind]

    def fact_texts(self, subtype=None):
        return {
            row["payload"]["fact_value"] for row in self.items("personal_fact")
            if subtype is None or row["payload"].get("subtype") == subtype
        }

    def scoped_lengths(self):
        return {
            row["scope_key"]: row["payload"]["preference_value"]
            for row in self.items("communication_style")
        }

    def strategy(self):
        return next((item["payload"] | {"value": item["payload"]["preference_value"]}
                     for item in self.items("strategy_preference")
                     if item["status"] == "active"), None)

    def prompt(self):
        return "\n".join(
            message["content"] for message in self.provider.complete.call_args.args[0]
        )

    def storage(self):
        return self.client.app.state.storage

    def test_explicit_save_privacy_wording_sets_only_an_operation_preference(self):
        self.send("请记住，我正在准备考研。")
        self.send("今后请别再保存我的考试信息。")
        preferences = self.items("memory_operation_preference")
        self.assertEqual([row["payload"] for row in preferences],
                         [{"operation": "avoid_recording", "target": "考试"}])
        self.assertEqual(self.fact_texts("general"), {"我正在准备考研"})
        self.assertFalse(parse_memory_rules("我并不是不让你保存考试信息。").operations)

    def test_parser_emits_typed_rule_operations(self):
        ops = parse_lifecycle("以后聊技术时，回答详细一点。")
        self.assertEqual(len(ops), 1)
        op = ops[0]
        self.assertEqual((op.type_id, op.operation, op.subtype, op.scope_key),
                         ("communication_style", "set", None, "technical"))
        self.assertEqual(op.payload, {"preference_value": "detailed"})
        ops = parse_lifecycle("以后不用先听我说了，改成先帮我梳理。")
        self.assertEqual([(op.operation, op.type_id) for op in ops],
                         [("delete", "strategy_preference"), ("set", "strategy_preference")])
        self.assertEqual(ops[-1].payload["preference_value"], "reflect")
        ops = parse_lifecycle("以后叫我小明，算了撤回。")
        self.assertEqual(ops, [])
        self.assertTrue(parse_memory_rules("以后叫我小明，算了撤回。").withdrawn)
        self.assertEqual(parse_lifecycle("以后回答简短一点吗？"), [])
        self.assertEqual(parse_lifecycle("今晚先简短一点，只限今晚。"), [])
        ops = parse_lifecycle("以后别主动问我工作进度。")
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0].type_id, "interaction_boundary")
        self.assertEqual(ops[0].payload["boundary_type"], "topic_restriction")
        self.assertEqual(ops[0].payload["topic_key"], "工作进度")

    def test_negated_cancel_does_not_write_positive_preference(self):
        saved = self.send("以后先听我说。")
        self.assertEqual(saved["reply_kind"], "normal")
        self.assertEqual(self.strategy()["value"], "listen")
        cancelled = self.send("以后别先听我说了。")
        self.assertEqual(cancelled["reply_kind"], "normal")
        self.assertIn("已清除", cancelled["memory_receipt"])
        self.assertIsNone(self.strategy())
        self.send("以后回答简短一点。")
        self.assertEqual(self.scoped_lengths(), {"global": "brief"})
        self.send("以后不用说得太详细了。")
        self.assertEqual(self.scoped_lengths(), {"global": "brief"})
        # 规则写入直接 active，不经过 pending
        rows = self.items("communication_style")
        self.assertTrue(all(row["status"] == "active" and row["confidence"] >= 2.5 for row in rows))

    def test_explicit_authorization_saves_ordinary_facts_about_current_plans(self):
        for statement in ("我在考勤", "我最近在考虑换工作"):
            with self.subTest(statement=statement):
                self.send(f"请记住，{statement}。")
        self.assertEqual(self.fact_texts("general"), {"我在考勤", "我最近在考虑换工作"})

    def test_conditional_boundary_and_incidental_chat_do_not_write_memories(self):
        self.send("如果以后别主动提工作就好了。")
        self.assertEqual(self.items("interaction_boundary"), [])
        self.send("以后你回得简短一点，我听着。")
        self.assertEqual(self.fact_texts("general"), set())
        self.assertEqual(self.scoped_lengths(), {"global": "brief"})

    def test_open_scene_is_saved_and_recalled_only_for_eligible_mentions(self):
        self.send("以后回答简短一点。")
        self.assertEqual(self.send("以后聊旅行时，回答详细一点。")["reply_kind"], "normal")
        self.assertEqual(self.scoped_lengths(), {"global": "brief", "旅行": "detailed"})
        self.send("旅行路线怎么安排？")
        self.assertIn("已确认的回复篇幅偏好：详细", self.prompt())
        self.send("这次别聊旅行，换个话题。")
        self.assertIn("已确认的回复篇幅偏好：简短", self.prompt())

    def test_scoped_length_round_trip_and_runtime_selection(self):
        self.send("以后回答简短一点。")
        self.send("以后聊技术时，回答详细一点。")
        self.send("以后跟我聊旅行时，回答详细一点。")
        self.send("以后写代码的时候，回答简短一点。")
        self.assertEqual(
            self.scoped_lengths(),
            {"global": "brief", "technical": "brief", "旅行": "detailed"},
        )
        self.send("旅行路线怎么安排？")
        self.assertIn("已确认的回复篇幅偏好：详细", self.prompt())
        self.provider.complete.reset_mock()
        self.send("帮我看看这段代码，为什么报错？")
        self.assertIn("已确认的回复篇幅偏好：简短", self.prompt())
        self.provider.complete.reset_mock()
        self.send("今天有点累。")
        self.assertIn("已确认的回复篇幅偏好：简短", self.prompt())
        self.provider.complete.reset_mock()
        self.send("以后回答简短一点。")
        self.send("以后聊技术时，回答详细一点。")
        self.assertEqual(self.scoped_lengths(), {"global": "brief", "technical": "detailed", "旅行": "detailed"})
        self.provider.complete.reset_mock()
        self.send("帮我看看这段代码，为什么报错？")
        self.assertIn("已确认的回复篇幅偏好：详细", self.prompt())
        self.provider.complete.reset_mock()
        self.send("今天有点累。")
        self.assertIn("已确认的回复篇幅偏好：简短", self.prompt())
        self.send("以后聊技术时不用详细了。")
        self.assertEqual(self.scoped_lengths(), {"global": "brief", "旅行": "detailed"})
        self.send("以后忘记我的回复篇幅偏好。")
        self.assertEqual(self.scoped_lengths(), {})

    def test_strategy_preferences_coexist_and_highest_confidence_wins(self):
        self.send("以后先听我说。")
        self.send("以后帮我梳理。")
        values = sorted(
            row["payload"]["preference_value"]
            for row in self.items("strategy_preference")
        )
        self.assertEqual(len(values), 2)
        self.assertEqual(set(values), {"listen", "reflect"})
        self.assertEqual(self.send("今天有点乱。")["strategy"], "reflect")
        self.send("以后别先听我说了。")
        remaining = [
            row["payload"]["preference_value"] for row in self.items("strategy_preference")
        ]
        self.assertEqual(remaining, ["reflect"])
        self.assertEqual(self.send("今天有点乱。")["strategy"], "reflect")

    def test_open_topic_and_behavior_boundaries(self):
        self.send("不要主动提起我的家庭。")
        self.send("以后别主动问我工作进度。")
        topics = {
            row["payload"]["topic_key"]: row["payload"]["boundary_value"]
            for row in self.items("interaction_boundary")
            if row["payload"]["boundary_type"] == "topic_restriction"
        }
        self.assertEqual(set(topics), {"家庭", "工作进度"})
        self.provider.complete.reset_mock()
        self.send("刚到家，终于能歇一会儿了。")
        self.assertIn("【互动边界】用户希望「家庭」话题由自己先提起", self.prompt())
        self.assertIn("【互动边界】用户希望「工作进度」话题由自己先提起", self.prompt())
        self.send("取消家庭话题边界。")
        self.send("以后可以聊工作进度的事了。")
        remaining = self.items("interaction_boundary")
        self.assertEqual(remaining, [])
        self.send("别总催我回复。")
        behavior = [row for row in self.items("interaction_boundary")
                    if row["payload"]["boundary_type"] == "behavior_restriction"]
        self.assertEqual(len(behavior), 1)
        self.assertIn("催", behavior[0]["payload"]["boundary_value"])
        self.send("忘记我的互动边界。")
        self.assertEqual(self.items("interaction_boundary"), [])

    def test_random_topic_is_stored_without_hardcoded_presets_and_no_post_filter(self):
        saved = self.send("以后别主动提起露营。")
        self.assertEqual(saved["reply_kind"], "normal")
        rows = self.items("interaction_boundary")
        self.assertEqual(rows[0]["payload"]["topic_key"], "露营")
        self.provider.complete = Mock(return_value=(json.dumps({
            "response_text": "我们可以聊聊露营装备。",
            "emotion_label": "neutral", "user_profile": {}, "memory_refs": [],
        }), "stop", {}))
        turn = self.send("今天心情一般。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertEqual(turn["reply_text"], "我们可以聊聊露营装备。")

    def test_fact_lifecycle_queries_and_withdrawal(self):
        self.send("以后叫我小竹。")
        self.assertEqual(self.fact_texts("nickname"), {"小竹"})
        self.provider.complete.reset_mock()
        reply = self.send("你还记得我叫什么吗？")
        self.assertEqual(reply["reply_kind"], "normal")
        self.assertEqual(self.provider.complete.call_count, 1)
        self.assertIn("小竹", self.prompt())
        self.send("以后叫我阿林。")
        self.assertEqual(self.fact_texts("nickname"), {"阿林"})
        self.send("请记住，我在准备考研，我的猫叫豆包。")
        self.assertEqual(self.fact_texts("general"), {"我在准备考研", "我的猫叫豆包"})
        self.send("别记我的猫叫豆包了。")
        self.assertEqual(self.fact_texts("general"), {"我在准备考研"})
        self.send("取消我的称呼。")
        self.assertEqual(self.fact_texts("nickname"), set())
        self.send("忘掉我保存的个人事实。")
        self.assertEqual(self.fact_texts(), set())
        withdrawn = self.send("以后叫我小明，算了撤回。")
        self.assertEqual(withdrawn["reply_kind"], "normal")
        self.assertEqual(self.fact_texts("nickname"), set())

    def test_ambiguous_delete_asks_for_detail(self):
        self.send("请记住，我在准备考研。")
        reply = self.send("把刚才记的删掉吧。")
        self.assertEqual(reply["reply_kind"], "normal")
        self.assertEqual(self.fact_texts("general"), {"我在准备考研"})

    def test_memory_operation_preference_is_soft_and_does_not_clear_existing_memory(self):
        self.send("以后叫我小竹。")
        saved = self.send("以后不要记住我的称呼。")
        self.assertEqual(saved["reply_kind"], "normal")
        self.assertEqual(self.fact_texts("nickname"), {"小竹"})
        prefs = self.storage().active_operation_preferences()
        self.assertEqual(prefs["avoid_recording"], ["称呼"])
        self.send("允许你重新记录我的称呼。")
        prefs = self.storage().active_operation_preferences()
        self.assertEqual(prefs["avoid_recording"], [])
        self.assertEqual(prefs["allow_recording"], ["称呼"])
        instruction = type_instruction("personal_fact", prefs)
        self.assertIn("用户允许记录：称呼", instruction)
        instruction = type_instruction("personal_fact", {"avoid_recording": ["家庭"]})
        self.assertIn("用户不希望记录：家庭", instruction)
        self.send("取消关于称呼的记忆操作偏好。")
        self.assertEqual(self.storage().active_operation_preferences()["allow_recording"], [])

    def test_operation_preference_normalization_conflict_and_delete_boundary(self):
        self.send("请记住，我的家人住在杭州。")
        self.assertEqual(self.fact_texts("general"), {"我的家人住在杭州"})
        self.send("以后不要记我家里的信息。")
        self.send("以后不要保存我的家庭信息。")
        rows = self.items("memory_operation_preference")
        self.assertEqual([row["payload"] for row in rows],
                         [{"operation": "avoid_recording", "target": "家庭"}])
        self.send("取消不要记录家人信息。")
        self.assertEqual(self.storage().active_operation_preferences()["avoid_recording"], [])
        self.assertEqual(self.fact_texts("general"), {"我的家人住在杭州"})
        self.send("不要记录我的家人信息。")
        self.send("可以记录我的家庭信息。")
        prefs = self.storage().active_operation_preferences()
        self.assertEqual(prefs["avoid_recording"], [])
        self.assertEqual(prefs["allow_recording"], ["家庭"])
        self.send("把我家人的信息删掉。")
        self.assertEqual(self.fact_texts("general"), set())
        self.assertEqual(self.storage().active_operation_preferences()["allow_recording"], ["家庭"])
        instruction = type_instruction("personal_fact", {"avoid_recording": ["家庭"]})
        self.assertIn("输出 {\"candidates\":[]}", instruction)

    def test_operation_conflict_read_time_uses_highest_confidence(self):
        from app.memory_repository import _resolve_operation_preferences

        rows = [
            {"memory_id": "avoid", "payload_json": json.dumps(
                {"operation": "avoid_recording", "target": "家人"}), "updated_at": "2026-01-02"},
            {"memory_id": "allow", "payload_json": json.dumps(
                {"operation": "allow_recording", "target": "家庭"}), "updated_at": "2026-01-01"},
        ]
        scores = {"avoid": 3.0, "allow": 4.0}
        resolved = _resolve_operation_preferences(rows, lambda row: scores[row["memory_id"]])
        self.assertEqual(resolved, {"avoid_recording": [], "allow_recording": ["家庭"]})

    def test_mixed_lifecycle_persists_rule_and_sends_chat_to_model(self):
        self.provider.complete.reset_mock()
        turn = self.send("以后叫我阿林，今天真的好累。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertEqual(self.fact_texts("nickname"), {"阿林"})
        self.assertIn("今天真的好累", self.prompt())
        self.assertIn("以后叫我阿林", self.prompt())
        self.assertEqual(self.provider.complete.call_count, 1)

    def test_mixed_operation_preference_keeps_chat_and_operation(self):
        self.provider.complete.reset_mock()
        turn = self.send("以后不要记我家里的信息，今天真的好累。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertEqual(self.provider.complete.call_count, 1)
        self.assertIn("今天真的好累", self.prompt())
        self.assertIn("以后不要记我家里的信息", self.prompt())
        self.assertEqual(self.storage().active_operation_preferences()["avoid_recording"], ["家庭"])

    def test_pending_rule_outputs_do_not_survive_failed_generation(self):
        self.send("以后叫我小竹。")
        from app.contracts import ModelFailure
        self.provider.complete = Mock(side_effect=ModelFailure("upstream", "answer"))
        response = self.client.post(
            f"/api/sessions/{self.session_id}/turns",
            json={"client_request_id": str(uuid4()), "user_text": "以后叫我阿林，今天好累。"},
        )
        self.assertGreaterEqual(response.status_code, 500)
        self.assertEqual(self.fact_texts("nickname"), {"小竹"})
