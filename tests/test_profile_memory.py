import json
from pathlib import Path
from tempfile import TemporaryDirectory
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
        self.settings = Settings(Path(directory) / "test.sqlite3")
        self.provider = Exp029Provider(memory_token_count=len)
        self.addCleanup(self.provider.close)
        self.provider.count_prompt_tokens = Mock(return_value=(300, 4096))
        self.provider.complete = Mock()
        self.set_completion(interests=["music", "music", "bad_label"], style=["brief"])
        self.client = self.enterContext(TestClient(create_app(self.settings, self.provider)))

    def set_completion(self, reply="我愿意听你多说一点。", *, emotion="neutral", **profile):
        self.provider.complete.return_value = (json.dumps({
            "response_text": reply,
            "emotion_label": emotion,
            "user_profile": profile,
            "memory_refs": [],
        }), "stop", {})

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
        rows = (client or self.client).get("/api/memory-items").json()["data"]["items"]
        return [row for row in rows if kind is None or row["kind"] == kind]

    def profile(self, client=None):
        return {
            row["payload"]["value"]: {
                "label": row["payload"]["value"],
                "status": {"pending": "candidate", "active": "confirmed"}.get(row["status"], row["status"]),
                "source_turn_id": row["source_turn_id"], "memory_id": row["id"],
                "revision": row["revision"], "payload": row["payload"],
            }
            for row in self.items(client, "user_profile")
        }

    def patch_item(self, item, *, action="confirm", payload=None, client=None):
        body = {"action": action, "revision": item["revision"]}
        if payload is not None:
            body["payload"] = payload
        return (client or self.client).patch("/api/memory-items/" + item["memory_id"], json=body)

    def delete_item(self, item, client=None):
        return (client or self.client).delete(
            "/api/memory-items/" + item["memory_id"], headers={"If-Match": str(item["revision"])},
        )

    def prompt(self):
        return self.provider.complete.call_args.args[0][0]["content"]

    def test_profile_lifecycle_uses_only_confirmed_relevant_labels(self):
        original = self.send("最近经常听歌。")
        profile = self.profile()
        self.assertEqual(set(profile), {"brief", "music"})
        self.assertEqual(profile["music"]["source_turn_id"], original["id"])
        self.assertEqual(profile["music"]["status"], "candidate")
        self.assertNotIn("profile_candidates", original)
        self.send("今天听歌。")
        self.assertNotIn("已确认的相关兴趣", self.prompt())
        self.assertNotIn("已确认的交流风格", self.prompt())

        music = profile["music"]
        self.assertEqual(
            self.patch_item(music, action="correct", payload={"dimension": "interests", "value": "brief"}).status_code,
            422,
        )
        self.assertEqual(self.patch_item(music).status_code, 200)
        self.assertEqual(self.patch_item(profile["brief"]).status_code, 200)
        self.send("今天想聊工作压力。")
        self.assertNotIn("已确认的相关兴趣", self.prompt())
        self.assertIn("简洁", self.prompt())
        self.send("想聊聊钢琴。")
        self.assertIn("已确认的相关兴趣（按本轮语境酌情使用）：音乐", self.prompt())

        style = self.profile()["brief"]
        corrected = self.patch_item(style, action="correct", payload={"dimension": "style", "value": "detailed"})
        self.assertEqual(corrected.status_code, 200)
        self.assertEqual(corrected.json()["data"]["item"]["status"], "active")
        music = self.profile()["music"] if "music" in self.profile() else next(
            row for row in self.items(kind="user_profile") if row["payload"]["value"] == "music"
        )
        self.assertEqual(self.delete_item(music).status_code, 200)
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.send("想聊听歌。", client=restarted)
            self.assertNotIn("已确认的相关兴趣", self.prompt())
            self.assertIn("较详细", self.prompt())
            self.assertNotIn("简洁", self.prompt())
            self.assertEqual(set(self.profile(restarted)), {"detailed"})
            self.assertEqual(self.patch_item(style, client=restarted).status_code, 404)

    def test_safety_and_invalid_responses_do_not_create_candidates(self):
        self.set_completion("我已经帮你报警。", emotion="boredom", interests=["music"])
        self.assertEqual(self.send("想聊聊。")["reply_kind"], "boundary")
        self.assertEqual(self.profile(), {})
        self.provider.complete.reset_mock()
        self.assertEqual(self.send("我现在要伤害自己。")["reply_kind"], "referral")
        self.provider.complete.assert_called_once()
        self.assertEqual(self.profile(), {})
        self.set_completion("", interests=["music"])
        session = self.new_session(self.client)
        response = self.client.post(f"/api/sessions/{session}/turns", json={
            "client_request_id": str(uuid4()), "user_text": "今天听歌。",
        })
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.profile(), {})

    def test_emotion_metadata_does_not_block_a_valid_reply(self):
        for label, stored in (("boredom", None), (["boredom"], None), (None, None), ("neutral", "neutral")):
            with self.subTest(label=label):
                self.set_completion("可以聊聊最近喜欢的活动。", emotion=label)
                turn = self.send("有点无聊，你可以推荐一些东西吗？")
                self.assertEqual(turn["reply_kind"], "normal")
                self.assertEqual(turn["reply_text"], "可以聊聊最近喜欢的活动。")
                self.assertEqual(turn["emotion_label"], stored)

    def test_interest_followup_uses_recent_user_topic_in_same_session(self):
        self.send("最近经常听歌。")
        self.assertEqual(self.patch_item(self.profile()["music"]).status_code, 200)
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

    def test_explicit_length_preference_updates_and_deletes_across_restart(self):
        self.set_completion()
        self.send("今晚先简短一点，只限今晚。")
        self.send("我同事希望以后都简短一点。")
        self.send("以后请简短一点。算了，我撤回。")
        self.assertEqual(self.profile(), {})
        self.provider.complete.reset_mock()
        saved = self.send("以后请一直简短一点。这是我的偏好，请长期记住。")
        self.assertEqual(saved["reply_kind"], "memory")
        self.assertEqual(self.profile()["brief"]["source_turn_id"], saved["id"])
        self.provider.complete.assert_not_called()
        self.send("请说说我刚才的烦恼。")
        self.assertIn("交流风格（按本轮语境酌情使用）：简洁", self.prompt())
        self.send("以后请回复详细一点。")
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.assertEqual(set(self.profile(restarted)), {"detailed"})
            self.send("聊聊近况吧。", client=restarted)
            self.assertIn("交流风格（按本轮语境酌情使用）：较详细", self.prompt())
            self.send("忘记我的回复篇幅偏好。", client=restarted)
            self.set_completion(style=["brief", "detailed"])
            self.send("继续。", client=restarted)
            self.assertEqual(self.profile(restarted), {})

    def test_explicit_memory_query_uses_confirmed_records_across_sessions(self):
        length = "你记得我希望你用怎样的篇幅回复吗？"
        strategy = "我的长期陪伴偏好是什么？"
        self.set_completion("我已经记住了。", style=["brief"])
        self.send("今晚先简短一点，只限今晚。我同事喜欢详细解释。")
        self.assertEqual(self.profile()["brief"]["status"], "candidate")
        self.provider.complete.reset_mock()
        unknown = self.send(length)
        self.assertEqual(unknown["reply_kind"], "memory")
        self.assertIn("没有已确认的长期回复篇幅偏好", unknown["reply_text"])
        self.assertIn("没有已确认的长期陪伴偏好", self.send(strategy)["reply_text"])
        self.assertEqual(self.profile()["brief"]["status"], "candidate")

        self.send("以后请一直简短一点。这是我的偏好，请长期记住。")
        self.assertIn("回复简短一点", self.send(length)["reply_text"])
        self.send("以后请回复详细一点。")
        self.assertIn("回复详细一点", self.send(length)["reply_text"])
        self.send("以后帮我梳理。")
        self.assertIn("先陪你梳理感受", self.send(strategy)["reply_text"])
        self.send("忘记我的回复篇幅偏好。")
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.assertIn("没有已确认的长期回复篇幅偏好", self.send(length, client=restarted)["reply_text"])
            self.assertIn("先陪你梳理感受", self.send(strategy, client=restarted)["reply_text"])
        self.provider.complete.assert_not_called()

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
        self.assertIsNone(self.client.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"])

        self.provider.complete.reset_mock()
        session = self.new_session(self.client)
        request_id = str(uuid4())
        saved = self.send("以后先听我说。", session=session, request_id=request_id)
        self.assertEqual(saved["reply_kind"], "memory")
        self.provider.complete.assert_not_called()
        self.send("以后帮我梳理。")
        self.assertEqual(self.send("我心里有点乱。")["strategy"], "reflect")
        self.assertEqual(self.send("以后先听我说。", session=session, request_id=request_id)["id"], saved["id"])
        self.assertEqual(self.send("今天发生了一些事。")["strategy"], "reflect")
        unclear = self.send("把之前记的删掉吧，我不想被记着。")
        self.assertIn("告诉我具体是哪一条", unclear["reply_text"])
        self.assertEqual(
            self.client.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"]["value"],
            "reflect",
        )
        self.assertEqual(self.send("忘记我的陪伴偏好。")["reply_kind"], "memory")
        self.assertIsNone(self.client.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"])
        self.assertEqual(self.send("想聊聊天。")["strategy"], "listen")

    def test_user_authorized_facts_management_and_related_recall(self):
        self.set_completion()
        self.send("我之前在考注会。")
        self.send("同事说：记住我在考注会。")
        self.send("记住我在考注会。算了，撤回。")
        self.assertEqual(self.items(kind="personal_fact"), [])
        self.send("帮我记一下，我在考注会，我的猫叫豆包。")
        records = {row["payload"]["fact_value"]: row for row in self.items(kind="personal_fact")}
        self.assertEqual(set(records), {"我在备考注会", "我的猫叫豆包"})
        self.assertTrue(all("semantic" not in row for row in records.values()))
        self.send("聊聊我的考试。")
        self.assertIn("注会", self.prompt())
        self.assertNotIn("豆包", self.prompt())
        self.assertIn("你保存的备考信息是「注会」", self.send("你还记得我最近在准备啥考试吗？")["reply_text"])
        exam = records["我在备考注会"]
        response = self.client.patch("/api/memory-items/" + exam["id"], json={
            "action": "correct", "revision": exam["revision"], "payload": {"fact_value": "我在备考计算机二级"},
        })
        self.assertEqual(response.status_code, 200)
        updated = response.json()["data"]["item"]
        self.assertEqual(self.client.delete("/api/memory-items/" + exam["id"], headers={
            "If-Match": str(exam["revision"]),
        }).status_code, 409)
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.send("聊聊我的备考。", client=restarted)
            self.assertIn("计算机二级", self.prompt())
            self.assertNotIn("注会", self.prompt())
            self.send("忘记我的备考。", client=restarted)
            self.assertIn("没有查到已保存的备考信息",
                          self.send("你还记得我最近在准备啥考试吗？", client=restarted)["reply_text"])
            self.send("聊聊我的备考。", client=restarted)
            self.assertNotIn("计算机二级", self.prompt())

    def test_multi_item_batch_and_latest_strategy_removal(self):
        self.send("记住我在考注会，我的猫叫豆包，别记这个了。")
        self.assertEqual([row["payload"]["fact_value"] for row in self.items(kind="personal_fact")], ["我在备考注会"])
        self.send("以后叫我阿林。还有我吐槽的时候你记住，先陪我聊会儿。")
        self.assertIn("告诉我具体是哪一条", self.send("把刚才记的删掉吧。")["reply_text"])
        self.assertEqual(
            self.client.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"]["value"], "listen",
        )
        self.send("以后帮我梳理。")
        with TestClient(create_app(self.settings, self.provider)) as restarted:
            self.assertIn("已清除", self.send("把刚才记的删掉吧。", client=restarted)["reply_text"])
            self.assertIn("告诉我具体是哪一条", self.send("把刚才记的删掉吧。", client=restarted)["reply_text"])
            self.assertIsNone(restarted.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"])
            self.assertEqual({row["payload"]["fact_value"] for row in self.items(restarted, "personal_fact")},
                             {"阿林", "我在备考注会"})
            self.send("以后先听我说，以后请简短一点。", client=restarted)
            self.assertIn("告诉我具体是哪一条", self.send("把刚才记的删掉。", client=restarted)["reply_text"])
            self.send("删除我的陪伴偏好，也删除我的回复篇幅偏好。", client=restarted)
            self.assertIsNone(restarted.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"])
            self.assertNotIn("brief", self.profile(restarted))

    def test_work_boundary_applies_until_user_opens_topic(self):
        self.set_completion()
        saved = self.send("以后别主动问我工作进度。")
        self.assertEqual(saved["reply_kind"], "memory")
        self.send("刚到家，终于能歇一会儿了。")
        self.assertIn("用户希望自己先提起工作", self.prompt())
        self.send("今天工作很累，聊聊吧。")
        self.assertNotIn("用户希望自己先提起工作", self.prompt())
        self.send("我今天不想聊工作，换个轻松的话题吧。")
        self.assertIn("用户希望自己先提起工作", self.prompt())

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
                    restarted.get("/api/preferences").json()["data"]["preferences"]["preferred_strategy"]["id"],
                    saved["id"],
                )
                self.assertEqual(set(self.profile(restarted)), {"music", "brief"})
