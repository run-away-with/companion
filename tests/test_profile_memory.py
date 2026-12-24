import json
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers.exp029 import Exp029Provider
from app.storage import Storage


class ProfileMemoryTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.settings = Settings(Path(directory) / "test.sqlite3", model_provider="exp029")
        self.provider = Exp029Provider(memory_token_count=len)
        self.addCleanup(self.provider.close)
        self.provider.count_prompt_tokens = Mock(return_value=(300, 4096))
        self.provider.complete = Mock()
        self.set_completion()
        self.provider.extract_candidates = Mock(return_value='{"candidates":[]}')
        self.client = self.enterContext(TestClient(create_app(self.settings, self.provider)))

    def set_completion(self, reply="我愿意听你多说一点。"):
        self.provider.complete.return_value = (json.dumps({
            "response_text": reply,
        }), "stop", {})

    def set_extraction(self, profile):
        def extract(instruction, turn_id, text, context, *, deadline):
            if "当前提取类型：user_profile" not in instruction:
                return json.dumps({"candidates": []}), context
            return json.dumps({"candidates": [
                {"kind": "user_profile", "payload": {"dimension": dimension, "value": value},
                 "evidence": [{"turn_id": turn_id, "text": quote}]}
                for dimension, value, quote in profile
            ]}, ensure_ascii=False), context

        self.provider.extract_candidates.side_effect = extract

    def await_extraction(self, client, turn_id):
        storage = client.app.state.orchestrator.storage
        deadline = monotonic() + 3
        while monotonic() < deadline:
            task = storage.memory_extraction_status(turn_id)
            if task is None or task["status"] not in ("waiting", "running"):
                return task
            sleep(0.01)
        self.fail("Background extraction did not finish")

    def new_session(self, client):
        response = client.post("/api/sessions", json={})
        self.assertEqual(response.status_code, 201)
        return response.json()["data"]["session"]["id"]

    def send(self, text, *, client=None, session=None, request_id=None):
        client = client or self.client
        path = f"/api/sessions/{session or self.new_session(client)}/turns"
        response = client.post(path, json={"client_request_id": request_id or str(uuid4()), "user_text": text})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]["turn"]

    def items(self, client=None, kind=None):
        rows = (client or self.client).app.state.storage.list_memory_items()
        return [
            {**row, "memory_id": row["id"], "type_id": row["kind"]}
            for row in rows if kind is None or row["kind"] == kind
        ]

    def strategy(self, client=None):
        return next((row for row in self.items(client, "strategy_preference")
                     if row["status"] == "active"), None)

    def profile(self, client=None):
        return {
            row["payload"]["value"]: {
                "label": row["payload"]["value"],
                "status": {"pending": "candidate", "active": "confirmed"}.get(row["status"], row["status"]),
                "source_turn_id": row["source_turn_id"], "memory_id": row["memory_id"],
                "revision": row["revision"], "payload": row["payload"],
            }
            for row in self.items(client, "user_profile")
        }

    def prompt(self):
        return self.provider.complete.call_args.args[0][0]["content"]

    def test_profile_lifecycle_uses_only_confirmed_relevant_labels(self):
        self.set_extraction([
            ("interests", "music", "我最近经常听歌"),
            ("style", "brief", "说话比较简洁"),
        ])
        original = self.send("我想请你记住，我最近经常听歌，说话比较简洁。")
        self.await_extraction(self.client, original["id"])
        profile = self.profile()
        self.assertEqual(set(profile), {"brief", "music"})
        self.assertEqual(profile["music"]["source_turn_id"], original["id"])
        self.assertEqual(profile["music"]["status"], "candidate")
        self.assertNotIn("profile_candidates", original)
        self.send("今天听歌。")
        self.assertNotIn("已确认的相关兴趣", self.prompt())
        self.assertNotIn("已确认的交流风格", self.prompt())

        for _ in range(2):
            repeat = self.send("我想请你记住，我最近经常听歌，说话比较简洁。")
            self.await_extraction(self.client, repeat["id"])
        profile = self.profile()
        self.assertEqual(profile["music"]["status"], "confirmed")
        self.assertEqual(profile["brief"]["status"], "confirmed")
        self.send("今天想聊工作压力。")
        self.assertNotIn("已确认的相关兴趣", self.prompt())
        self.assertIn("简洁", self.prompt())
        self.send("想聊聊钢琴。")
        self.assertIn("已确认的相关兴趣（按本轮语境酌情使用）：音乐", self.prompt())

        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.send("想聊聊钢琴。", client=restarted)
            self.assertIn("已确认的相关兴趣（按本轮语境酌情使用）：音乐", self.prompt())
            self.assertIn("简洁", self.prompt())
            self.assertEqual(set(self.profile(restarted)), {"brief", "music"})

    def test_safety_and_invalid_responses_do_not_create_candidates(self):
        self.set_completion("我已经帮你报警。")
        self.assertEqual(self.send("想聊聊。")["reply_kind"], "boundary")
        self.assertEqual(self.profile(), {})
        self.provider.complete.reset_mock()
        self.assertEqual(self.send("我现在要伤害自己。")["reply_kind"], "referral")
        self.provider.complete.assert_called_once()
        self.assertEqual(self.profile(), {})
        self.set_completion("")
        session = self.new_session(self.client)
        response = self.client.post(f"/api/sessions/{session}/turns", json={
            "client_request_id": str(uuid4()), "user_text": "今天听歌。",
        })
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.profile(), {})

    def test_extra_output_metadata_does_not_block_a_valid_reply(self):
        for label in ("boredom", ["boredom"], None, "neutral"):
            with self.subTest(label=label):
                self.provider.complete.return_value = (json.dumps({
                    "response_text": "可以聊聊最近喜欢的活动。",
                    "emotion_label": label,
                    "user_profile": {"interests": ["music"]},
                    "memory_refs": [],
                }), "stop", {})
                turn = self.send("有点无聊，你可以推荐一些东西吗？")
                self.assertEqual(turn["reply_kind"], "normal")
                self.assertEqual(turn["reply_text"], "可以聊聊最近喜欢的活动。")
                self.assertNotIn("emotion_label", turn)
                self.assertEqual(self.profile(), {})
        system = self.provider.complete.call_args.args[0][0]["content"]
        for field in ("response_text", "emotion_label", "user_profile", "memory_refs"):
            self.assertIn(field, system)

    def test_interest_followup_uses_recent_user_topic_in_same_session(self):
        self.set_extraction([("interests", "music", "我最近经常听歌")])
        evidence_session = self.new_session(self.client)
        for _ in range(3):
            origin = self.send("我想请你记住，我最近经常听歌。", session=evidence_session)
            self.await_extraction(self.client, origin["id"])
        self.assertEqual(self.profile()["music"]["status"], "confirmed")
        session = self.new_session(self.client)
        self.send("我想聊聊钢琴。", session=session)
        self.send("先换个话题吧。", session=session)
        self.send("那个呢？", session=session)
        self.assertNotIn("已确认的相关兴趣", self.prompt())
        self.set_completion("钢琴练习可以从一首喜欢的曲子开始。")
        self.send("想聊音乐。", session=session)
        self.send("那个呢？", session=session)
        self.assertIn("相关兴趣（按本轮语境酌情使用）：音乐", self.prompt())
        self.send("那个呢？")
        self.assertNotIn("已确认的相关兴趣", self.prompt())
        self.send("接着说，我今天想聊电影。", session=session)
        self.assertNotIn("已确认的相关兴趣", self.prompt())

    def length_items(self, client=None):
        return self.items(client, "communication_style")

    def test_explicit_length_preference_updates_and_deletes_across_restart(self):
        self.set_completion()
        self.send("今晚先简短一点，只限今晚。")
        self.send("我同事希望以后都简短一点。")
        self.send("以后请简短一点。算了，我撤回。")
        self.assertEqual(self.length_items(), [])
        self.provider.complete.reset_mock()
        saved = self.send("以后请一直简短一点。这是我的偏好，请长期记住。")
        self.assertEqual(saved["reply_kind"], "normal")
        rows = self.length_items()
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["scope_key"], rows[0]["payload"]["preference_value"]), ("global", "brief"))
        self.assertEqual(rows[0]["source_turn_id"], saved["id"])
        self.assertEqual(self.provider.complete.call_count, 1)
        self.send("请说说我刚才的烦恼。")
        self.assertIn("已确认的回复篇幅偏好：简短", self.prompt())
        self.send("以后请回复详细一点。")
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            rows = self.length_items(restarted)
            self.assertEqual([row["payload"]["preference_value"] for row in rows], ["detailed"])
            self.send("聊聊近况吧。", client=restarted)
            self.assertIn("已确认的回复篇幅偏好：详细", self.prompt())
            self.send("忘记我的回复篇幅偏好。", client=restarted)
            self.set_completion()
            self.send("继续。", client=restarted)
            self.assertEqual(self.length_items(restarted), [])

    def test_explicit_memory_query_uses_confirmed_records_across_sessions(self):
        length = "你记得我希望你用怎样的篇幅回复吗？"
        strategy = "我的长期陪伴偏好是什么？"
        self.set_completion("我已经记住了。")
        self.send("今晚先简短一点，只限今晚。我同事喜欢详细解释。")
        self.assertEqual(self.profile(), {})
        self.provider.complete.reset_mock()
        unknown = self.send(length)
        self.assertEqual(unknown["reply_kind"], "normal")
        self.assertNotIn("已确认的回复篇幅偏好", self.prompt())
        self.assertNotIn("已确认的陪伴偏好", self.prompt())
        self.assertEqual(self.profile(), {})

        self.send("以后请一直简短一点。这是我的偏好，请长期记住。")
        self.send(length)
        self.assertIn("已确认的回复篇幅偏好：简短", self.prompt())
        self.send("以后请回复详细一点。")
        self.send(length)
        self.assertIn("已确认的回复篇幅偏好：详细", self.prompt())
        self.send("以后帮我梳理。")
        self.send(strategy)
        self.assertIn("已确认的陪伴偏好：梳理感受", self.prompt())
        self.send("忘记我的回复篇幅偏好。")
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.send(length, client=restarted)
            self.assertNotIn("已确认的回复篇幅偏好", self.prompt())
            self.send(strategy, client=restarted)
            self.assertIn("已确认的陪伴偏好：梳理感受", self.prompt())
        self.assertEqual(self.provider.complete.call_count, 10)

    def test_ordinary_or_mixed_messages_do_not_short_circuit_as_memory_queries(self):
        self.set_completion()
        for text in ("我之前说过睡前想怎么聊吗？",
                     "你记得我希望你用怎样的篇幅回复吗？顺便推荐一部电影。"):
            with self.subTest(text=text):
                self.assertEqual(self.send(text)["reply_kind"], "normal")
        self.assertEqual(self.provider.complete.call_count, 2)

    def test_explicit_preference_commands_and_replay(self):
        self.set_completion()
        self.send("这次先听我说。")
        self.send("朋友跟我讲过，以后帮我梳理。")
        self.assertIsNone(self.strategy())

        self.provider.complete.reset_mock()
        session = self.new_session(self.client)
        request_id = str(uuid4())
        saved = self.send("以后先听我说。", session=session, request_id=request_id)
        self.assertEqual(saved["reply_kind"], "normal")
        self.assertEqual(self.provider.complete.call_count, 1)
        self.send("以后帮我梳理。")
        self.assertEqual(self.send("我心里有点乱。")["strategy"], "reflect")
        self.assertEqual(self.send("以后先听我说。", session=session, request_id=request_id)["id"], saved["id"])
        self.assertEqual(self.send("今天发生了一些事。")["strategy"], "reflect")
        unclear = self.send("把之前记的删掉吧，我不想被记着。")
        self.assertEqual(unclear["reply_kind"], "normal")
        self.assertEqual(
            self.strategy()["payload"]["preference_value"],
            "reflect",
        )
        self.assertEqual(self.send("忘记我的陪伴偏好。")["reply_kind"], "normal")
        self.assertIsNone(self.strategy())
        self.assertEqual(self.send("想聊聊天。")["strategy"], "listen")

    def test_user_authorized_facts_management_and_related_recall(self):
        self.set_completion()
        self.send("我之前在考注会。")
        self.send("同事说：记住我在考注会。")
        self.send("记住我在考注会。算了，撤回。")
        self.assertEqual(self.items(kind="personal_fact"), [])
        self.send("帮我记一下，我在考注会，我的猫叫豆包。")
        records = {row["payload"]["fact_value"]: row for row in self.items(kind="personal_fact")}
        self.assertEqual(set(records), {"我在考注会", "我的猫叫豆包"})
        self.assertTrue(all("semantic" not in row for row in records.values()))
        self.send("聊聊我的考试。")
        self.assertIn("我在考注会", self.prompt())
        self.assertNotIn("豆包", self.prompt())
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.send("聊聊我的考试。", client=restarted)
            self.assertIn("我在考注会", self.prompt())
            self.send("忘掉我保存的个人事实。", client=restarted)
            self.assertEqual(self.items(restarted, "personal_fact"), [])
            self.send("聊聊我的考试。", client=restarted)
            self.assertNotIn("注会", self.prompt())

    def test_multi_item_batch_and_latest_strategy_removal(self):
        self.send("记住我在考注会，我的猫叫豆包，别记这个了。")
        self.assertEqual([row["payload"]["fact_value"] for row in self.items(kind="personal_fact")], ["我在考注会"])
        self.send("以后叫我阿林。还有我吐槽的时候你记住，先陪我聊会儿。")
        self.assertEqual(self.send("把刚才记的删掉吧。")["reply_kind"], "normal")
        self.assertTrue(self.items(kind="emotional_support"))
        self.send("以后先听我说。")
        self.assertEqual(
            self.strategy()["payload"]["preference_value"], "listen",
        )
        self.send("以后帮我梳理。")
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.assertEqual(self.send("把刚才记的删掉吧。", client=restarted)["reply_kind"], "normal")
            self.assertIsNotNone(self.strategy(restarted))
            self.send("删除我的陪伴偏好。", client=restarted)
            self.assertIsNone(self.strategy(restarted))
            for preference_id in ("advice_style", "emotional_support"):
                self.assertFalse(any(
                    row["status"] == "active" for row in self.items(restarted, preference_id)
                ))
            self.assertEqual({row["payload"]["fact_value"] for row in self.items(restarted, "personal_fact")},
                             {"阿林", "我在考注会"})
            self.send("以后先听我说，以后请简短一点。", client=restarted)
            self.assertEqual(self.send("把刚才记的删掉。", client=restarted)["reply_kind"], "normal")
            self.send("删除我的陪伴偏好，也删除我的回复篇幅偏好。", client=restarted)
            self.assertIsNone(self.strategy(restarted))
            self.assertEqual(self.length_items(restarted), [])

    def test_work_boundary_is_rendered_as_open_topic_without_hard_filter(self):
        self.set_completion()
        saved = self.send("以后别主动问我工作进度。")
        self.assertEqual(saved["reply_kind"], "normal")
        self.send("刚到家，终于能歇一会儿了。")
        self.assertIn("【互动边界】用户希望「工作进度」话题由自己先提起", self.prompt())
        turn = self.send("今天工作很累，聊聊吧。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertIn("【互动边界】用户希望「工作进度」话题由自己先提起", self.prompt())
        self.assertNotIn("topic_open", self.prompt())

    def test_initialize_is_idempotent_and_keeps_configuration(self):
        with TemporaryDirectory() as temp:
            settings = Settings(Path(temp) / "old.sqlite3")
            storage = Storage(settings.database_path)
            storage.initialize()
            session = storage.create_session()
            saved = storage.update_preference("reflect")
            storage.initialize()
            storage.update_preference("reflect")
            with TestClient(create_app(settings, self.provider)) as restarted:
                turn = self.send("想聊聊。", client=restarted, session=session["id"])
                self.assertEqual(turn["strategy"], "reflect")
                self.assertEqual(
                    self.strategy(restarted)["memory_id"],
                    saved["id"],
                )
                self.assertEqual(self.profile(restarted), {})
