from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.memory_content import validate_payload
from app.memory_rules import parse_memory_rules
from app.providers.exp029 import Exp029Provider


class AssistantNameTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "companion.sqlite3"
        self.provider = Exp029Provider(memory_token_count=len)
        self.addCleanup(self.provider.close)
        self.provider.count_prompt_tokens = Mock(return_value=(800, 4096))
        self.provider.complete = Mock(return_value=(
            '{"response_text":"我在。","user_profile":{"interests":[]},"memory_refs":[]}',
            "stop", {},
        ))
        self.client = self.enterContext(TestClient(create_app(
            Settings(self.path, "exp029"), self.provider,
        )))

    def send(self, text, *, session=None):
        if session is None:
            session = self.client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
        result = self.client.post(f"/api/sessions/{session}/turns", json={
            "client_request_id": str(uuid4()), "user_text": text,
        })
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()["data"]["turn"]

    def test_rename_persists_and_renders_as_fixed_recall(self):
        turn = self.send("以后你就叫小星。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertEqual(turn["reply_text"], "我在。")
        self.assertEqual(turn["memory_receipt"], "已保存你的助手称呼。")
        self.assertEqual(self.client.app.state.storage.read_facts("assistant_name"), ["小星"])
        self.assertEqual(self.client.app.state.storage.read_facts("nickname"), [])

        self.send("今天有点累。")
        prompt = self.provider.complete.call_args.args[0][0]["content"]
        self.assertIn("用户希望称呼你为", prompt)
        self.assertIn("小星", prompt)
        self.assertIn("不改变你的身份", prompt)

    def test_rename_variants_replace_single_slot_and_keep_user_nickname(self):
        self.send("以后叫我小林。")
        self.send("我给你取名叫小星。")
        self.send("以后叫你小宇吧。")
        storage = self.client.app.state.storage
        self.assertEqual(storage.read_facts("assistant_name"), ["小宇"])
        self.assertEqual(storage.read_facts("nickname"), ["小林"])

    def test_nickname_permission_phrases_persist(self):
        storage = self.client.app.state.storage
        turn = self.send("你可以称呼我阿杰。")
        self.assertEqual(turn["reply_kind"], "normal")
        self.assertEqual(storage.read_facts("nickname"), ["阿杰"])
        self.send("你可以称呼我为阿明吗？")
        self.assertEqual(storage.read_facts("nickname"), ["阿明"])
        self.send("你可以称呼我阿强，今天好累。")
        self.assertEqual(storage.read_facts("nickname"), ["阿强"])
        self.send("称呼我为什么？")
        self.assertEqual(storage.read_facts("nickname"), ["阿强"])

    def test_assistant_name_is_not_saved_for_ordinary_call_phrases(self):
        for text in ("我叫你去吃饭。", "你叫我去吃饭。", "你叫什么名字？"):
            parsed = parse_memory_rules(text)
            self.assertFalse(any(
                op.subtype == "assistant_name" for op in parsed.operations
            ), text)

    def test_delete_assistant_name_does_not_delete_user_nickname(self):
        self.send("以后叫我小林。")
        self.send("以后你就叫小星。")
        deleted = self.send("别叫你小星了。")
        self.assertEqual(deleted["reply_kind"], "normal")
        self.assertEqual(deleted["memory_receipt"], "已清除你对助手的称呼。")
        storage = self.client.app.state.storage
        self.assertEqual(storage.read_facts("assistant_name"), [])
        self.assertEqual(storage.read_facts("nickname"), ["小林"])

        self.send("记住，以后叫你小宇。")
        self.assertEqual(storage.read_facts("assistant_name"), ["小宇"])
        forgotten = self.send("忘记你的名字。")
        self.assertEqual(forgotten["reply_kind"], "normal")
        self.assertEqual(forgotten["memory_receipt"], "已清除你对助手的称呼。")
        self.assertEqual(storage.read_facts("assistant_name"), [])
        self.assertEqual(storage.read_facts("nickname"), ["小林"])

    def test_assistant_name_validation_and_single_selection(self):
        with self.assertRaises(Exception):
            validate_payload("personal_fact", {"subtype": "assistant_name", "fact_value": "小" * 17})
        self.assertEqual(
            validate_payload("personal_fact", {"subtype": "assistant_name", "fact_value": " 小星 "}),
            {"subtype": "assistant_name", "fact_value": "小星"},
        )
