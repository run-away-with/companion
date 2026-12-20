from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4
import json

from fastapi.testclient import TestClient

from app.config import Settings
from app.contracts import ModelRequest, ModelResult
from app.main import create_app
from app.persona import load_persona
from app.providers.exp029 import Exp029Provider
from app.providers.exp029_prompt import build_exp029_messages
from app.storage import Storage
from app.context.summary import (
    SummaryService, SummaryStore, _consolidate, parse_entries, parse_summary, summary_lines,
)
from app.context.assembler import omit_summary_visible_sources


class FakeCompleteProvider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, max_tokens=None):
        self.calls.append((messages, max_tokens))
        return self.replies.pop(0), "stop", {}


class FakeSummaryService:
    def __init__(self, entries):
        self.entries = tuple(entries)
        self.scheduled = []

    def schedule(self, session_id):
        self.scheduled.append(session_id)

    def context_entries(self, session_id, oldest_seq=None):
        return self.entries


class RecordingProvider:
    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return ModelResult("测试回复。")


def make_turns(storage, texts, session_id=None):
    session_id = session_id or storage.create_session()["id"]
    turns = []
    for text in texts:
        pending, _ = storage.begin_turn(session_id, str(uuid4()), text, "auto")
        completed = storage.finish_turn(
            pending["id"], reply_text="嗯，我在听。", strategy="listen", reply_kind="normal",
        )
        turns.append(completed)
    return session_id, turns


class SummaryMemoryTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.storage = Storage(Path(directory) / "summary.sqlite3")
        self.storage.initialize()

    def test_structured_rolling_validates_evidence_and_keeps_sources(self):
        texts = [
            "我的项目代号是青鸟计划。", "今天整理桌面。", "中午吃了面。", "下午开了会。",
            "晚上散步了。", "准备早点休息。", "明天继续处理事情。", "现在想确认之前的安排。",
        ]
        session, turns = make_turns(self.storage, texts)
        stable = turns[:4]
        reply = {"entries": [
            {
                "kind": "progress", "topic": "项目", "text": "项目代号是青鸟计划",
                "source_turn_id": stable[0]["id"], "evidence": "青鸟计划",
            },
            {
                "kind": "progress", "topic": "编造", "text": "用户很焦虑",
                "source_turn_id": stable[1]["id"], "evidence": "用户很焦虑",
            },
            {
                "kind": "pending", "topic": "会议", "text": "需要继续开会",
                "source_turn_id": "turn-not-exist", "evidence": "开了会",
            },
        ]}
        provider = FakeCompleteProvider([json.dumps(reply, ensure_ascii=False)])
        service = SummaryService(self.storage, provider, strategy="structured_rolling")
        record = service.update_session(session)
        self.assertIsNotNone(record)
        self.assertEqual(record.version, 1)
        self.assertEqual(record.covered_seq, 4)
        self.assertEqual(len(record.entries), 1)
        entry = record.entries[0]
        self.assertEqual(entry["source_turn_id"], stable[0]["id"])
        self.assertEqual(entry["source_seq"], 1)
        self.assertIn("青鸟计划", entry["evidence"])
        self.assertEqual(service.context_entries(session, oldest_seq=5), record.entries)
        self.assertEqual(service.context_entries(session, oldest_seq=4), record.entries)
        self.assertEqual(service.update_session(session), None)

    def test_structured_rolling_applies_correction_and_updates_same_topic(self):
        texts = [
            "我家的猫叫豆包。", "今天天气还行。", "中午吃了面。", "下午看了书。",
            "对了，我家的猫改叫米粒了。", "晚上准备休息。", "明天去散步。", "后天要买菜。",
            "周末想睡觉。", "下周要上班。", "最近在看剧。", "刚喝了水。",
        ]
        session, turns = make_turns(self.storage, texts)
        first_reply = {"entries": [{
            "kind": "progress", "topic": "猫名", "text": "猫叫豆包",
            "source_turn_id": turns[0]["id"], "evidence": "猫叫豆包",
        }]}
        second_reply = {"entries": [{
            "kind": "correction", "topic": "猫名", "text": "猫现在叫米粒",
            "source_turn_id": turns[4]["id"], "evidence": "改叫米粒",
        }]}
        provider = FakeCompleteProvider([
            json.dumps(first_reply, ensure_ascii=False),
            json.dumps(second_reply, ensure_ascii=False),
        ])
        service = SummaryService(
            self.storage, provider, strategy="structured_rolling",
            keep_recent=4, batch_turns=4,
        )
        records = service.compress_all(session)
        self.assertEqual(len(records), 2)
        entries = records[-1].entries
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["kind"], "correction")
        self.assertIn("米粒", entries[0]["text"])
        self.assertNotIn("豆包", entries[0]["text"])

    def test_correction_supersedes_replaces_old_entry_across_topic_names(self):
        texts = [
            "我更喜欢喝绿茶。", "今天天气不错。", "中午吃了面。", "下午看了书。",
            "更正一下，我其实更喜欢喝乌龙茶。", "晚上散步了。", "明天要早起。", "周末去书店。",
            "准备休息了。",
        ]
        session, turns = make_turns(self.storage, texts)
        first = {"entries": [{
            "kind": "progress", "topic": "饮品偏好", "text": "更喜欢喝绿茶",
            "source_turn_id": turns[0]["id"], "evidence": "我更喜欢喝绿茶",
        }]}
        second = {"entries": [{
            "kind": "correction", "topic": "茶饮", "text": "更喜欢喝乌龙茶",
            "source_turn_id": turns[4]["id"], "evidence": "更正一下，我其实更喜欢喝乌龙茶",
            "supersedes": "饮品偏好",
        }]}
        provider = FakeCompleteProvider([
            json.dumps(first, ensure_ascii=False),
            json.dumps(second, ensure_ascii=False),
        ])
        service = SummaryService(
            self.storage, provider, strategy="structured_rolling",
            keep_recent=1, batch_turns=4,
        )
        records = service.compress_all(session)
        self.assertEqual(len(records), 2)
        entries = records[-1].entries
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["kind"], "correction")
        self.assertEqual(entries[0]["supersedes"], "饮品偏好")
        self.assertIn("乌龙茶", entries[0]["text"])
        self.assertFalse(any("绿茶" in entry["text"] for entry in entries))

    def test_consolidate_keeps_distinct_facts_when_topic_label_collides(self):
        entries = [
            {"kind": "progress", "topic": "评审时间", "text": "评审时间是周五下午三点",
             "source_turn_id": "t1", "evidence": "评审时间是周五下午三点", "source_seq": 1},
            {"kind": "progress", "topic": "评审时间", "text": "储物柜编号是B204",
             "source_turn_id": "t2", "evidence": "储物柜编号是B204", "source_seq": 2},
        ]
        kept = _consolidate(entries)
        self.assertEqual(len(kept), 2)
        self.assertIn("周五下午三点", " ".join(entry["text"] for entry in kept))
        self.assertIn("B204", " ".join(entry["text"] for entry in kept))

    def test_consolidate_evicts_filler_before_key_facts(self):
        entries = [
            {"kind": "progress", "topic": "项目代号", "text": "项目代号是青鸟计划",
             "source_turn_id": "t1", "evidence": "青鸟", "source_seq": 1},
            {"kind": "progress", "topic": "桌面", "text": "今天整理桌面",
             "source_turn_id": "t2", "evidence": "整理", "source_seq": 2},
            {"kind": "progress", "topic": "午餐", "text": "中午吃了面",
             "source_turn_id": "t3", "evidence": "吃面", "source_seq": 3},
            {"kind": "progress", "topic": "会议", "text": "下午开了会",
             "source_turn_id": "t4", "evidence": "开会", "source_seq": 4},
            {"kind": "progress", "topic": "周末", "text": "周末打算去逛书店",
             "source_turn_id": "t5", "evidence": "逛书店", "source_seq": 5},
        ]
        kept = _consolidate(entries, max_entries=2)
        self.assertIn("青鸟计划", " ".join(entry["text"] for entry in kept))
        self.assertEqual(len(kept), 2)

    def test_hierarchical_structured_maps_chunks_then_merges(self):
        texts = ["我的项目代号是青鸟计划。", "今天整理桌面。", "中午吃了面。", "下午开了会。", "晚上散步了。", "准备休息。"]
        session, turns = make_turns(self.storage, texts)
        first = {"entries": [{
            "kind": "progress", "topic": "项目", "text": "项目代号是青鸟计划",
            "source_turn_id": turns[0]["id"], "evidence": "青鸟计划",
        }]}
        second = {"entries": [{
            "kind": "pending", "topic": "会议", "text": "下午开会",
            "source_turn_id": turns[3]["id"], "evidence": "开了会",
        }]}
        provider = FakeCompleteProvider([
            json.dumps(first, ensure_ascii=False),
            json.dumps(second, ensure_ascii=False),
        ])
        service = SummaryService(
            self.storage, provider, strategy="hierarchical_structured",
            keep_recent=2, batch_turns=4,
        )
        record = service.update_session(session)
        self.assertIsNotNone(record)
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual({entry["kind"] for entry in record.entries}, {"progress", "pending"})

    def test_structured_rolling_grounds_text_and_salvages_trailing_garbage(self):
        texts = ["更正一下，我其实更喜欢喝乌龙茶。", "今天整理桌面。", "中午吃了面。", "下午开了会。", "晚上散步了。"]
        session, turns = make_turns(self.storage, texts)
        reply = json.dumps({"entries": [{
            "kind": "correction", "topic": "饮茶偏好",
            "text": "今天出门时带了伞和适合早起饮用的乌龙茶",
            "source_turn_id": turns[0]["id"], "evidence": "更正一下，我其实更喜欢喝乌龙茶",
        }]}, ensure_ascii=False)
        provider = FakeCompleteProvider([reply[:-2] + '],"]}'])
        service = SummaryService(
            self.storage, provider, strategy="structured_rolling",
            keep_recent=1, batch_turns=4,
        )
        record = service.update_session(session)
        self.assertIsNotNone(record)
        self.assertEqual(record.entries[0]["text"], "更正一下，我其实更喜欢喝乌龙茶")
        parsed = parse_entries('{"entries":[],"]}')
        self.assertEqual(parsed, [])
        self.assertEqual(parse_summary('{"summary":"旧摘要。"}]'), "旧摘要。")

    def test_rolling_text_stores_overview_and_renders(self):
        texts = ["我的项目代号是青鸟计划。", "今天整理桌面。", "中午吃了面。", "下午开了会。", "晚上散步了。", "准备休息。"]
        session, _ = make_turns(self.storage, texts)
        provider = FakeCompleteProvider([json.dumps({"summary": "用户项目代号是青鸟计划，明天继续处理。"}, ensure_ascii=False)])
        service = SummaryService(self.storage, provider, strategy="rolling_text", keep_recent=2, batch_turns=4)
        record = service.update_session(session)
        self.assertIsNotNone(record)
        self.assertEqual(record.entries[0]["kind"], "overview")
        lines = summary_lines(record.entries)
        self.assertEqual(len(lines), 1)
        self.assertIn("青鸟计划", lines[0])

    def test_summary_overlap_only_drops_entries_with_visible_source_turn(self):
        entries = (
            {"kind": "progress", "topic": "可见", "text": "可见摘要",
             "source_turn_id": "t2", "source_seq": 2},
            {"kind": "progress", "topic": "旧条目", "text": "旧摘要",
             "source_turn_id": "t1", "source_seq": 1},
            {"kind": "progress", "topic": "编号不符", "text": "编号不符摘要",
             "source_turn_id": "t2", "source_seq": 9},
            {"kind": "overview", "topic": "会话摘要", "text": "总览摘要",
             "source_turn_id": "t2", "source_seq": 2},
            {"kind": "progress", "topic": "无来源", "text": "无来源摘要"},
        )
        kept = omit_summary_visible_sources(entries, ({"turn_id": "t2", "seq": 2},))
        texts = [entry["text"] for entry in kept]
        self.assertEqual(texts, ["旧摘要", "编号不符摘要", "总览摘要", "无来源摘要"])

    def test_summary_store_rejects_stale_version(self):
        session, _ = make_turns(self.storage, ["你好。"])
        store = SummaryStore(self.storage)
        first = store.save(session, "structured_rolling", 1, [], 0, "now")
        second = store.save(session, "structured_rolling", 2, [], 1, "now")
        stale = store.save(session, "structured_rolling", 3, [], 0, "now")
        self.assertEqual(first.version, 1)
        self.assertEqual(second.version, 2)
        self.assertIsNone(stale)

    def test_summary_renders_and_is_dropped_before_recent_four_turns(self):
        persona = load_persona()
        summary = ({"kind": "progress", "topic": "项目", "text": "项目代号是青鸟计划",
                    "source_turn_id": "turn-1", "evidence": "青鸟计划"},)
        request = ModelRequest(
            persona, "listen",
            [{"role": "user", "text": "旧问题"}, {"role": "assistant", "text": "旧回复"}] * 6,
            "现在怎么办？", [], "先倾听。", conversation_summary=summary,
        )
        messages = build_exp029_messages(request)
        self.assertIn("项目代号是青鸟计划", messages[0]["content"])
        provider = Exp029Provider("http://127.0.0.1:1/v1", timeout=1)
        provider.count_prompt_tokens = Mock(side_effect=[(4000, 4096), (3584, 4096)])
        fitted, budget, _ = provider._fit_prompt(request)
        content = fitted[0]["content"]
        self.assertIn("项目代号是青鸟计划", content)
        self.assertEqual(fitted[1]["content"].count("旧问题"), 5)
        self.assertEqual(budget, 512)

        short_request = ModelRequest(
            persona, "listen",
            [{"role": "user", "text": "旧问题"}, {"role": "assistant", "text": "旧回复"}] * 4,
            "现在怎么办？", [], "先倾听。", conversation_summary=summary,
        )
        provider.count_prompt_tokens = Mock(side_effect=[(4000, 4096), (3584, 4096)])
        fitted, budget, _ = provider._fit_prompt(short_request)
        self.assertNotIn("青鸟计划", fitted[0]["content"])
        self.assertEqual(budget, 512)

    def test_orchestrator_injects_summary_service_context(self):
        directory = self.enterContext(TemporaryDirectory())
        settings = Settings(Path(directory) / "app.sqlite3", model_timeout_seconds=0.1)
        provider = RecordingProvider()
        with TestClient(create_app(settings, provider)) as client:
            session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
            fake = FakeSummaryService([{
                "kind": "progress", "topic": "项目", "text": "项目代号是青鸟计划",
                "source_turn_id": "turn-1", "evidence": "青鸟计划",
            }])
            client.app.state.orchestrator.summary_service = fake
            response = client.post(f"/api/sessions/{session}/turns", json={
                "client_request_id": str(uuid4()), "user_text": "我之前说的项目代号是什么？",
                "strategy_choice": "auto",
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(provider.requests[-1].conversation_summary), 1)
            self.assertEqual(fake.scheduled, [session])
