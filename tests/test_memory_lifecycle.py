import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.contracts import ModelFailure
from app.memory_rules import parse_lifecycle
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
        rows = self.client.get("/api/memory-items").json()["data"]["items"]
        return [row for row in rows if kind is None or row["kind"] == kind]

    def profile_labels(self):
        return {row["payload"]["value"] for row in self.items("user_profile")
                if row["payload"].get("dimension") == "style"}

    def fact_texts(self):
        return {row["payload"]["fact_value"] for row in self.items("personal_fact")}

    def scoped_lengths(self):
        return {
            row["scope_key"]: row["payload"]["preference_value"]
            for row in self.items("companionship_preference")
            if row["payload"].get("preference_type") == "communication_style"
        }

    def strategy(self):
        return self.client.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"]

    def test_parser_clause_scope_and_net_lifecycle(self):
        self.assertEqual(parse_lifecycle("以后聊技术时，回答详细一点。"), [
            {"op": "set", "type": "reply_length_scoped", "value": "detailed", "scope": "technical"},
        ])
        self.assertEqual(parse_lifecycle("以后不用先听我说了，改成先帮我梳理。"), [
            {"op": "set", "type": "preferred_strategy", "value": "reflect"},
        ])
        self.assertEqual(parse_lifecycle("忘记我的备考，但记住我在准备法考。"), [
            {"op": "delete", "type": "exam"},
            {"op": "set", "type": "exam", "value": "法考"},
        ])
        self.assertEqual(parse_lifecycle("以后叫我小明，算了撤回。"), [])
        self.assertEqual(parse_lifecycle("以后回答简短一点吗？"), [])
        self.assertEqual(parse_lifecycle("今晚先简短一点，只限今晚。"), [])

    def test_negated_cancel_does_not_write_positive_preference(self):
        saved = self.send("以后先听我说。")
        self.assertEqual(saved["reply_kind"], "memory")
        self.assertEqual(self.strategy()["value"], "listen")
        cancelled = self.send("以后别先听我说了。")
        self.assertEqual(cancelled["reply_kind"], "memory")
        self.assertIn("已清除", cancelled["reply_text"])
        self.assertIsNone(self.strategy())

        self.send("以后回答简短一点。")
        self.assertEqual(self.profile_labels(), {"brief"})
        self.send("以后不用说得太详细了。")
        self.assertEqual(self.profile_labels(), {"brief"})
        self.send("以后回答详细一点。")
        self.assertEqual(self.profile_labels(), {"detailed"})
        self.send("以后不用说得太详细了。")
        self.assertEqual(self.profile_labels(), set())

    def test_scoped_length_lifecycle_keeps_other_scopes(self):
        self.send("以后回答简短一点。")
        self.send("以后聊技术时，回答详细一点。")
        self.assertEqual(self.profile_labels(), {"brief"})
        self.assertEqual(self.scoped_lengths(), {"technical": "detailed"})
        self.send("以后聊技术时不用详细了。")
        self.assertEqual(self.scoped_lengths(), {})
        self.assertEqual(self.profile_labels(), {"brief"})

        self.send("以后我倾诉时回答简短一点。")
        self.assertEqual(self.scoped_lengths(), {"emotional_support": "brief"})
        deleted = self.send("忘记聊技术时的篇幅偏好。")
        self.assertEqual(deleted["reply_kind"], "memory")
        self.assertEqual(self.scoped_lengths(), {"emotional_support": "brief"})

    def test_boundary_cancel_and_fact_lifecycle(self):
        self.send("以后别主动问我工作进度。")
        self.send("不要主动提起我的家庭。")
        boundaries = [row for row in self.items("interaction_boundary")
                      if row["payload"].get("boundary_type") == "topic_restriction"]
        self.assertEqual(len(boundaries), 2)
        cancelled = self.send("取消工作话题边界。")
        self.assertEqual(cancelled["reply_kind"], "memory")
        lifted = self.send("以后可以聊家里的事了。")
        self.assertEqual(lifted["reply_kind"], "memory")
        self.assertEqual([row for row in self.items("interaction_boundary")
                          if row["payload"].get("boundary_type") == "topic_restriction"], [])

        self.send("把我的昵称改成木棉。")
        self.send("以后叫我阿林，我的狗叫麦粒。")
        self.assertEqual(self.fact_texts(), {"阿林", "我的狗叫麦粒"})
        self.send("以后别叫我阿林了。")
        self.assertNotIn("阿林", self.fact_texts())

        self.send("请记住，我在准备考研，我的猫叫豆包。")
        self.assertEqual({row["payload"]["fact_value"] for row in self.items("personal_fact")
                          if "叫" in row["payload"]["fact_value"]}, {"我的猫叫豆包", "我的狗叫麦粒"})
        unclear = self.send("取消我的宠物名字记录。")
        self.assertIn("哪一条", unclear["reply_text"])
        deleted = self.send("取消我所有宠物名字记录。")
        self.assertIn("已清除", deleted["reply_text"])
        self.assertEqual(self.fact_texts(), {"我在备考考研"})
        expired = self.send("我不考注会了。")
        self.assertEqual(expired["reply_kind"], "memory")
        self.assertEqual(self.fact_texts(), {"我在备考考研"})
        ended = self.send("我的备考结束了。")
        self.assertIn("结束", ended["reply_text"])
        self.assertEqual(self.fact_texts(), set())

    def test_multiple_exams_and_pets_are_saved_and_managed_independently(self):
        self.send("请记住，我在准备考研，我在备考注会，我的猫叫豆包，我的狗叫麦粒。")
        exams = self.send("我保存的备考信息是什么？")["reply_text"]
        pets = self.send("我保存的宠物名是什么？")["reply_text"]
        for value in ("考研", "注会"):
            self.assertIn(value, exams)
        for value in ("豆包", "麦粒"):
            self.assertIn(value, pets)
        self.assertIn("豆包", self.send("你记得我的猫叫什么吗？")["reply_text"])
        self.assertNotIn("麦粒", self.send("你记得我的猫叫什么吗？")["reply_text"])
        self.assertIn("哪一条", self.send("我的备考结束了。")["reply_text"])
        self.assertIn("哪一条", self.send("我的猫改叫团团了。")["reply_text"])
        self.send("我不考注会了。")
        self.send("删除豆包的宠物名记录。")
        self.assertEqual(self.fact_texts(), {"我在备考考研", "我的狗叫麦粒"})

    def test_clarify_withdraw_and_negated_delete_are_not_written(self):
        clarify = self.send("把之前记的删掉吧，我不想被记着。")
        self.assertIn("告诉我具体是哪一条", clarify["reply_text"])
        self.send("以后回答简短一点。")
        withdrawn = self.send("以后回答详细一点，算了撤回。")
        self.assertIn("没有写入", withdrawn["reply_text"])
        self.assertEqual(self.profile_labels(), {"brief"})
        self.send("记住我的备考是考研。")
        self.assertEqual(self.fact_texts(), {"我在备考考研"})
        untouched = self.send("别删我的备考。")
        self.assertNotEqual(untouched["reply_kind"], "memory")
        self.assertEqual(self.fact_texts(), {"我在备考考研"})

    def test_mixed_lifecycle_boundary_delete_and_chat(self):
        self.send("不要主动提起我的家庭。")
        boundaries = [row for row in self.items("interaction_boundary")
                      if row["payload"].get("boundary_type") == "topic_restriction"]
        self.assertEqual(len(boundaries), 1)

        turn = self.send("取消家庭话题边界，再陪我聊聊。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertIn("已取消家庭话题边界", turn["memory_receipt"])
        self.assertEqual([row for row in self.items("interaction_boundary")
                          if row["payload"].get("boundary_type") == "topic_restriction"], [])
        sent = self.provider.complete.call_args.args[0][1]["content"]
        self.assertIn("再陪我聊聊", sent)
        self.assertNotIn("取消家庭话题边界", sent)

    def test_mixed_lifecycle_exam_expire_and_chat(self):
        self.send("记住我的备考是考研。")
        self.assertEqual(self.fact_texts(), {"我在备考考研"})

        turn = self.send("我考完研了，咱们聊点别的。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertIn("结束", turn["memory_receipt"])
        self.assertEqual(self.fact_texts(), set())
        sent = self.provider.complete.call_args.args[0][1]["content"]
        self.assertIn("咱们聊点别的", sent)
        self.assertNotIn("考完研", sent)

    def test_mixed_lifecycle_rolls_back_on_generation_failure(self):
        self.send("不要主动提起我的家庭。")
        self.provider.complete.side_effect = ModelFailure("completion", "transport")
        response = self.client.post(
            f"/api/sessions/{self.session_id}/turns",
            json={"client_request_id": str(uuid4()), "user_text": "取消家庭话题边界，再陪我聊聊。"},
        )
        self.assertEqual(response.status_code, 502, response.text)
        boundaries = [row for row in self.items("interaction_boundary")
                      if row["payload"].get("boundary_type") == "topic_restriction"]
        self.assertEqual(len(boundaries), 1)
        history = self.client.get(f"/api/sessions/{self.session_id}").json()["data"]["turns"]
        self.assertNotIn("memory_receipt", history[-1])
