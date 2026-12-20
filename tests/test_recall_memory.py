from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.context.corrections import recalled_corrections, recent_corrections
from app.contracts import ModelRequest, ModelResult
from app.main import create_app
from app.persona import load_persona
from app.providers.exp029 import Exp029Provider
from app.providers.exp029_prompt import build_exp029_messages
from app.context.recall import (
    RecallService, conflicts_with_correction, looks_like_recall_query, recall_lines,
)
from app.storage import Storage


class RecordingProvider:
    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return ModelResult("测试回复。")


class FakeRecallService:
    def __init__(self, hits):
        self.hits = tuple(hits)
        self.calls = []

    def recall(self, session_id, query, *, before_seq, summary_entries=(), recent_corrections=None):
        self.calls.append((session_id, query, before_seq, tuple(summary_entries)))
        return self.hits


def make_turns(storage, texts):
    session_id = storage.create_session()["id"]
    for text in texts:
        pending, _ = storage.begin_turn(session_id, str(uuid4()), text, "auto")
        storage.finish_turn(
            pending["id"], reply_text="嗯，我在听。", strategy="listen", reply_kind="normal",
        )
    return session_id


class RecallMemoryTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.storage = Storage(Path(directory) / "recall.sqlite3")
        self.storage.initialize()

    def test_bm25_recalls_early_turn_and_respects_window_scope(self):
        session = make_turns(self.storage, [
            "我的项目代号是青鸟计划。", "我家的猫叫豆包。", "评审时间是周五下午三点。",
        ])
        service = RecallService(self.storage, strategy="bm25", gate=True, filter_conflicts=True)
        hits = service.recall(session, "我的项目代号是什么？", before_seq=4)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["seq"], 1)
        self.assertIn("青鸟计划", hits[0]["user_text"])
        self.assertEqual(service.recall(session, "我家的猫叫什么名字？", before_seq=2), ())

    def test_query_gate_skips_daily_chat_and_always_mode_recalls(self):
        session = make_turns(self.storage, ["今天整理桌面。", "中午吃了面。"])
        self.assertFalse(looks_like_recall_query("我今天有点累，想随便聊聊。"))
        self.assertTrue(looks_like_recall_query("我之前说的项目代号是什么？"))
        gated = RecallService(self.storage, strategy="bm25", gate=True, filter_conflicts=False)
        self.assertEqual(gated.recall(session, "我今天有点累，想随便聊聊。", before_seq=3), ())
        always = RecallService(self.storage, strategy="bm25", gate=False, filter_conflicts=False)
        self.assertNotEqual(always.recall(session, "我今天有点累，想随便聊聊。", before_seq=3), ())

    def test_conflict_filter_drops_stale_old_values_but_keeps_other_facts(self):
        session = make_turns(self.storage, [
            "我家的猫叫豆包。", "我更喜欢喝绿茶。", "我的项目代号是青鸟计划。",
        ])
        corrections = [
            {"kind": "correction", "source_seq": 4, "evidence": "我家的猫改叫米粒了",
             "text": "猫叫米粒"},
            {"kind": "correction", "source_seq": 5, "evidence": "更正一下我其实更喜欢喝乌龙茶",
             "text": "更喜欢喝乌龙茶"},
        ]
        stale_turn = {"turn_id": "t1", "seq": 1, "user_text": "我家的猫叫豆包。"}
        project_turn = {"turn_id": "t3", "seq": 3, "user_text": "我的项目代号是青鸟计划。"}
        self.assertTrue(conflicts_with_correction(stale_turn, corrections))
        self.assertFalse(conflicts_with_correction(project_turn, corrections))
        filtered = RecallService(self.storage, strategy="bm25", gate=False, filter_conflicts=True)
        self.assertEqual(filtered.recall(
            session, "我家的猫现在叫什么名字？", before_seq=4, summary_entries=corrections,
        ), ())
        project_hits = filtered.recall(
            session, "我的项目代号是什么？", before_seq=4, summary_entries=corrections,
        )
        self.assertEqual(len(project_hits), 1)
        self.assertIn("青鸟计划", project_hits[0]["user_text"])
        unfiltered = RecallService(self.storage, strategy="bm25", gate=False, filter_conflicts=False)
        hits = unfiltered.recall(session, "猫叫什么名字？", before_seq=4, summary_entries=corrections)
        self.assertTrue(any("豆包" in hit["user_text"] for hit in hits))

    def test_overlap_and_hybrid_strategies_recall_key_fact(self):
        session = make_turns(self.storage, ["我的储物柜编号是B204。", "今天天气不错。"])
        for strategy in ("overlap", "hybrid"):
            service = RecallService(self.storage, strategy=strategy, gate=True, filter_conflicts=True)
            hits = service.recall(session, "我的储物柜编号是多少？", before_seq=3)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["seq"], 1)
            self.assertIn("B204", hits[0]["user_text"])

    def test_raw_correction_filters_older_turn_even_without_summary_correction(self):
        session = make_turns(self.storage, [
            "我家的猫叫豆包。", "对了，我家的猫改叫米粒了。",
        ])
        service = RecallService(self.storage, strategy="bm25", gate=True, filter_conflicts=True)
        hits = service.recall(session, "我家的猫现在叫什么名字？", before_seq=3)
        self.assertEqual([hit["seq"] for hit in hits], [2])
        self.assertIn("米粒", hits[0]["user_text"])

    def test_recent_correction_keeps_unrelated_sentence_in_recalled_turn(self):
        session = make_turns(self.storage, [
            "我家的猫叫豆包。项目代号是青鸟。",
            "我家的猫改叫米粒了。",
        ])
        corrections = recent_corrections(
            ({"seq": 2},), ({"text": "我家的猫改叫米粒了。"}, {"text": "好。"}), "", current_seq=3,
        )
        service = RecallService(self.storage)
        hits = service.recall(
            session, "项目代号是什么？", before_seq=2, recent_corrections=corrections,
        )
        self.assertEqual([hit["user_text"] for hit in hits], ["项目代号是青鸟。"])
        old = service.recall(
            session, "我家的猫以前叫什么名字？", before_seq=3, recent_corrections=corrections,
        )
        self.assertTrue(any("豆包" in hit["user_text"] for hit in old))

    def test_unconfirmed_rename_does_not_become_a_correction(self):
        for text in (
            "我家的猫改叫米粒？", "朋友说我家的猫改叫米粒了。",
            "我想给我家的猫改叫米粒。", "“我家的猫改叫米粒了。”", "我家的猫改叫米粒吧。",
            "我家的猫改叫米粒比较好。",
        ):
            with self.subTest(text=text):
                self.assertEqual(recent_corrections((), (), text, current_seq=1), {})

    def test_explicit_restatement_identifies_the_new_value(self):
        for text in ("我刚才说错了，猫叫米粒。", "我家的猫不是豆包，是米粒。"):
            with self.subTest(text=text):
                corrections = recent_corrections((), (), text, current_seq=1)
                self.assertEqual(corrections["猫"].value, "米粒")

    def test_recalled_corrections_use_latest_complete_evidence_across_ranked_hits(self):
        hits = (
            {"seq": 5, "user_text": "我家的猫改叫米粒了。项目代号改成青", "truncated": True},
            {"seq": 3, "user_text": "我家的猫改叫团子了。"},
        )
        corrections = recalled_corrections(hits)
        self.assertEqual(set(corrections), {"猫"})
        self.assertEqual((corrections["猫"].seq, corrections["猫"].value), (5, "米粒"))

    def test_recent_correction_filters_prompt_without_overwriting_saved_memory(self):
        settings = Settings(self.storage.path, model_timeout_seconds=1)
        provider = RecordingProvider()
        with TestClient(create_app(settings, provider)) as client:
            storage = client.app.state.storage
            session = make_turns(storage, [
                "我家的猫叫豆包。", "项目代号是青鸟。",
                *["今天散步了。"] * 12,
            ])
            orchestrator = client.app.state.orchestrator
            orchestrator.recall_service = RecallService(storage)
            orchestrator.summary_service = Mock()
            orchestrator.summary_service.context_entries.return_value = (
                {"kind": "progress", "text": "猫叫豆包", "source_seq": 1},
                {"kind": "progress", "text": "项目代号是青鸟", "source_seq": 2},
            )

            def send(text):
                response = client.post(f"/api/sessions/{session}/turns", json={
                    "client_request_id": str(uuid4()), "user_text": text, "strategy_choice": "auto",
                })
                self.assertEqual(response.status_code, 200, response.text)
                return response.json()["data"]["turn"]

            self.assertEqual(send("请记住，我的猫叫豆包。")["reply_kind"], "normal")
            for query in (
                "我家的猫改叫米粒了。它现在叫什么名字？",
                "我家的猫现在叫什么名字？",
                "项目代号是什么？",
            ):
                with self.subTest(query=query):
                    send(query)
                    request = provider.requests[-1]
                    prompt = build_exp029_messages(request)
                    self.assertNotIn("豆包", str(prompt))
                    self.assertIn("米粒", str(prompt))
                    self.assertIn("青鸟", prompt[0]["content"])
                    if query == "项目代号是什么？":
                        self.assertTrue(any("青鸟" in hit["user_text"] for hit in request.conversation_recall))

            self.assertTrue(any("豆包" in value for value in storage.read_facts("general")))
            send("我家的猫以前叫什么名字？")
            request = provider.requests[-1]
            self.assertTrue(any("豆包" in hit["user_text"] for hit in request.conversation_recall))
            self.assertIn("用户问的是更早时的说法", build_exp029_messages(request)[0]["content"])

            orchestrator.summary_service = None
            orchestrator.recall_service = None
            send("我家的猫现在叫什么名字？")
            request = provider.requests[-1]
            self.assertNotIn("豆包", build_exp029_messages(request)[0]["content"])
            self.assertTrue(any("豆包" in value for value in storage.read_facts("general")))

    def test_early_recalled_correction_filters_prompt_and_keeps_historical_recall(self):
        settings = Settings(self.storage.path, model_timeout_seconds=1)
        provider = RecordingProvider()
        with TestClient(create_app(settings, provider)) as client:
            storage = client.app.state.storage
            session = make_turns(storage, ["我家的猫叫豆包。"])

            def send(text):
                response = client.post(f"/api/sessions/{session}/turns", json={
                    "client_request_id": str(uuid4()), "user_text": text, "strategy_choice": "auto",
                })
                self.assertEqual(response.status_code, 200, response.text)
                return response.json()["data"]["turn"]

            self.assertEqual(send("请记住，我的猫叫豆包。")["reply_kind"], "normal")
            correction = send("我家的猫不是豆包，是米粒。")
            for _ in range(12):
                turn, _ = storage.begin_turn(session, str(uuid4()), "今天散步了。", "auto")
                storage.finish_turn(turn["id"], reply_text="嗯，我在听。", strategy="listen", reply_kind="normal")
            orchestrator = client.app.state.orchestrator
            orchestrator.recall_service = RecallService(storage)
            orchestrator.summary_service = Mock()
            summary = (
                {"kind": "progress", "text": "猫叫豆包", "source_seq": 1},
                {"kind": "progress", "text": "项目代号是青鸟", "source_seq": 1},
            )
            orchestrator.summary_service.context_entries.return_value = summary

            send("我家的猫现在叫什么名字？")
            request = provider.requests[-1]
            self.assertGreater(request.history_turns[0]["seq"], correction["seq"])
            self.assertEqual([hit["seq"] for hit in request.conversation_recall], [correction["seq"]])
            self.assertNotIn("豆包", build_exp029_messages(request)[0]["content"].split("【早期对话原话】")[0])
            self.assertEqual(request.conversation_summary, summary[1:])
            self.assertFalse(any(row.get("fact_value") == "我的猫叫豆包" for row in request.memories))
            self.assertTrue(any("豆包" in value for value in storage.read_facts("general")))

            send("我家的猫改名前叫什么名字？")
            self.assertTrue(any(
                hit["seq"] == 1 and "豆包" in hit["user_text"]
                for hit in provider.requests[-1].conversation_recall
            ))

    def test_remembered_general_fact_survives_unrelated_chat(self):
        provider = RecordingProvider()
        settings = Settings(self.storage.path, model_timeout_seconds=1)
        with TestClient(create_app(settings, provider)) as client:
            session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
            for text in ("请记住，我的狗叫豆包。", "我家的猫改叫米粒了。"):
                response = client.post(f"/api/sessions/{session}/turns", json={
                    "client_request_id": str(uuid4()), "user_text": text, "strategy_choice": "auto",
                })
                self.assertEqual(response.status_code, 200, response.text)
            facts = client.app.state.storage.read_facts("general")
            self.assertIn("我的狗叫豆包", facts)
            self.assertFalse(any(
                row["kind"] == "personal_fact" and row.get("fact_value") == "我的狗叫豆包"
                for row in provider.requests[-1].memories
            ))

    def test_recall_renders_and_is_dropped_first_when_budget_is_full(self):
        persona = load_persona()
        recall = ({"turn_id": "turn-1", "seq": 1, "user_text": "我的项目代号是青鸟计划。", "score": 1.0},)
        request = ModelRequest(
            persona, "listen",
            [{"role": "user", "text": "旧问题"}, {"role": "assistant", "text": "旧回复"}] * 6,
            "现在怎么办？", [], "先倾听。", conversation_recall=recall,
        )
        messages = build_exp029_messages(request)
        self.assertIn("青鸟计划", messages[0]["content"])
        self.assertEqual(len(recall_lines(recall)), 2)
        provider = Exp029Provider("http://127.0.0.1:1/v1", timeout=1)
        provider.count_prompt_tokens = Mock(side_effect=[(4000, 4096), (3000, 4096)])
        fitted, budget, _ = provider._fit_prompt(request)
        self.assertNotIn("青鸟计划", fitted[0]["content"])
        self.assertEqual(fitted[1]["content"].count("旧问题"), 6)
        self.assertEqual(budget, 768)

    def test_orchestrator_injects_recall_context_on_next_turn(self):
        directory = self.enterContext(TemporaryDirectory())
        settings = Settings(Path(directory) / "app.sqlite3", model_timeout_seconds=0.1)
        provider = RecordingProvider()
        with TestClient(create_app(settings, provider)) as client:
            session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
            first = client.post(f"/api/sessions/{session}/turns", json={
                "client_request_id": str(uuid4()), "user_text": "我的项目代号是青鸟计划。",
                "strategy_choice": "auto",
            })
            self.assertEqual(first.status_code, 200)
            fake = FakeRecallService([{
                "turn_id": "turn-1", "seq": 1,
                "user_text": "我的项目代号是青鸟计划。", "score": 1.0,
            }])
            client.app.state.orchestrator.recall_service = fake
            second = client.post(f"/api/sessions/{session}/turns", json={
                "client_request_id": str(uuid4()), "user_text": "我的项目代号是什么？",
                "strategy_choice": "auto",
            })
            self.assertEqual(second.status_code, 200)
            self.assertEqual(len(provider.requests[-1].conversation_recall), 1)
            self.assertEqual(fake.calls[-1][1], "我的项目代号是什么？")
