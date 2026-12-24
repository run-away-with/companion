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
from app.memory_extraction import (
    BATCH_BASE_RULES, BATCH_RETRY_SUFFIX, EXTRACTION_MEMORIES, batch_type_instruction,
    parse_batch_candidates,
)
from app.providers.exp029 import BATCH_EXTRACTION_TOKENS, Exp029Provider


class MemorySweepTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "sweep.sqlite3"
        self.provider = Exp029Provider(memory_token_count=len)
        self.addCleanup(self.provider.close)
        self.provider.count_prompt_tokens = Mock(return_value=(300, 4096))
        self.provider.complete = Mock(return_value=(
            '{"response_text":"我在听。","memory_refs":[]}', "stop", {},
        ))
        self.provider.extract_candidates = Mock(return_value=(
            json.dumps({"candidates": []}), [],
        ))
        self.provider.extract_batch_candidates = Mock(return_value=(
            json.dumps({"candidates": []}), [],
        ))

    def client(self, **overrides):
        overrides.setdefault("memory_sweep_batch_turns", 3)
        overrides.setdefault("memory_sweep_batch_chars", 9999)
        settings = Settings(
            self.path, "exp029", memory_extraction_enabled=True, **overrides,
        )
        return self.enterContext(TestClient(create_app(settings, self.provider)))

    def session(self, client):
        return client.post("/api/sessions", json={}).json()["data"]["session"]["id"]

    def send(self, client, text, session):
        response = client.post(f"/api/sessions/{session}/turns", json={
            "client_request_id": str(uuid4()), "user_text": text,
        })
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]["turn"]

    def await_sweep(self, client, session_id):
        worker = client.app.state.orchestrator.memory_sweep
        deadline = monotonic() + 3
        while monotonic() < deadline:
            with worker.condition:
                busy = session_id in worker.pending or any(
                    queued == session_id for queued, _ in worker.queued
                )
            if not busy:
                return
            sleep(0.01)
        self.fail("Memory sweep did not finish")

    def memories(self, client, kind="personal_fact"):
        return [
            item for item in client.app.state.storage.list_memory_items()
            if item["kind"] == kind
        ]

    def test_turn_threshold_buffers_then_extracts_all_turns(self):
        client = self.client()
        session = self.session(client)
        self.provider.extract_batch_candidates = Mock()
        seen = {}

        def extract(instruction, turns, *, deadline):
            if "当前提取类型：personal_fact" not in instruction:
                return json.dumps({"candidates": []}), turns
            seen["instruction"] = instruction
            seen["turns"] = turns
            return json.dumps({"candidates": [{
                "kind": "personal_fact",
                "payload": {"fact_value": "在学吉他"},
                "evidence": [{"turn_id": turns[1]["turn_id"], "text": "我最近在学吉他"}],
            }]}, ensure_ascii=False), turns

        self.provider.extract_batch_candidates.side_effect = extract
        self.send(client, "我平时喜欢听音乐。", session)
        self.await_sweep(client, session)
        self.send(client, "我最近在学吉他。", session)
        self.await_sweep(client, session)
        self.assertEqual(self.memories(client), [])
        self.send(client, "我明年准备考研。", session)
        self.await_sweep(client, session)
        self.assertEqual(len(self.memories(client)), 1)
        self.assertIn(BATCH_BASE_RULES, seen["instruction"])
        self.assertEqual(
            [turn["user_text"] for turn in seen["turns"]],
            ["我平时喜欢听音乐。", "我最近在学吉他。", "我明年准备考研。"],
        )
        self.assertTrue(all(turn["assistant_text"] == "我在听。" for turn in seen["turns"]))

    def test_char_threshold_triggers_before_turn_threshold(self):
        client = self.client(memory_sweep_batch_turns=5, memory_sweep_batch_chars=5)
        session = self.session(client)

        # 单轮字符数达到阈值即触发，不等待回合数。
        def extract(instruction, turns, *, deadline):
            if "当前提取类型：personal_fact" not in instruction:
                return json.dumps({"candidates": []}), turns
            return json.dumps({"candidates": [{
                "kind": "personal_fact",
                "payload": {"fact_value": "在学水彩"},
                "evidence": [{"turn_id": turns[0]["turn_id"], "text": "我最近在学水彩"}],
            }]}, ensure_ascii=False), turns

        self.provider.extract_batch_candidates.side_effect = extract
        self.send(client, "我最近在学水彩。", session)
        self.await_sweep(client, session)
        self.assertEqual([item["payload"]["fact_value"] for item in self.memories(client)], ["在学水彩"])

    def test_mixed_rule_turn_buffers_only_remaining_text(self):
        client = self.client(memory_sweep_batch_turns=1, memory_sweep_batch_chars=1)
        session = self.session(client)
        seen = {}

        def extract(instruction, turns, *, deadline):
            if "当前提取类型：personal_fact" not in instruction:
                return json.dumps({"candidates": []}), turns
            seen["turns"] = turns
            return json.dumps({"candidates": [{
                "kind": "personal_fact",
                "payload": {"fact_value": "在学吉他"},
                "evidence": [{"turn_id": turns[0]["turn_id"], "text": "我最近在学吉他"}],
            }]}, ensure_ascii=False), turns

        self.provider.extract_batch_candidates.side_effect = extract
        turn = self.send(client, "以后叫我小竹，我最近在学吉他。", session)
        self.await_sweep(client, session)
        self.assertIn("已保存你的称呼", turn["memory_receipt"])
        self.assertEqual([item["user_text"] for item in seen["turns"]], ["我最近在学吉他"])
        facts = self.memories(client)
        nickname = [item for item in facts if item["payload"].get("subtype") == "nickname"]
        general = [item for item in facts if item["payload"].get("subtype") == "general"]
        self.assertEqual([item["payload"]["fact_value"] for item in nickname], ["小竹"])
        self.assertEqual([item["payload"]["fact_value"] for item in general], ["在学吉他"])

    def test_rule_only_and_explicit_turns_are_not_buffered(self):
        client = self.client(memory_sweep_batch_turns=1, memory_sweep_batch_chars=1)
        session = self.session(client)
        self.send(client, "以后叫我小竹。", session)
        self.await_sweep(client, session)
        self.send(client, "我想请你记住，我最近在准备考研。", session)
        self.await_sweep(client, session)
        storage = client.app.state.storage
        with storage.connect() as db:
            buffered = db.execute(
                "SELECT count(*) FROM memory_sweep_buffer WHERE session_id=?", (session,),
            ).fetchone()[0]
        self.assertEqual(buffered, 0)
        self.provider.extract_batch_candidates.assert_not_called()

    def test_batch_retry_uses_batch_retry_suffix(self):
        client = self.client(memory_sweep_batch_turns=1, memory_sweep_batch_chars=1)
        session = self.session(client)
        calls = []

        def extract(instruction, turns, *, deadline):
            if "当前提取类型：personal_fact" not in instruction:
                return json.dumps({"candidates": []}), turns
            calls.append(instruction)
            if len(calls) == 1:
                return "{bad json", turns
            return json.dumps({"candidates": [{
                "kind": "personal_fact",
                "payload": {"fact_value": "在学水彩"},
                "evidence": [{"turn_id": turns[0]["turn_id"], "text": "我最近在学水彩"}],
            }]}, ensure_ascii=False), turns

        self.provider.extract_batch_candidates.side_effect = extract
        self.send(client, "我最近在学水彩。", session)
        self.await_sweep(client, session)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], batch_type_instruction("personal_fact", {}, has_existing=False))
        self.assertIn(BATCH_RETRY_SUFFIX, calls[1])
        self.assertEqual(len(self.memories(client)), 1)


class BatchCandidateParsingTests(TestCase):
    def setUp(self):
        self.turns = [
            {"turn_id": "t1", "user_text": "我在做星图项目，最近在学吉他。",
             "assistant_text": "听起来很充实。"},
            {"turn_id": "t2", "user_text": "这个项目已经完成了，我改考法考了。",
             "assistant_text": "恭喜你。"},
        ]
        self.existing = [{
            "memory_id": "m1", "ref": "M1", "kind": "personal_fact",
            "value": "准备考研", "subtype": "general", "scope_key": "global",
        }]

    def parse(self, candidates, existing=()):
        raw = json.dumps({"candidates": candidates}, ensure_ascii=False)
        return parse_batch_candidates(raw, self.turns, existing, kind="personal_fact")

    def test_valid_candidates_accept_cross_turn_evidence_and_replace_target(self):
        parsed = self.parse([
            {
                "kind": "personal_fact", "payload": {"fact_value": "星图项目已经完成"},
                "evidence": [
                    {"turn_id": "t1", "text": "我在做星图项目"},
                    {"turn_id": "t2", "text": "这个项目已经完成了"},
                ],
                "relation": "new", "strength": "explicit",
            },
            {
                "kind": "personal_fact", "payload": {"fact_value": "在备考法考"},
                "evidence": [{"turn_id": "t2", "text": "我改考法考了"}],
                "relation": "replace", "strength": "explicit", "target": "M1",
            },
        ], self.existing)
        self.assertEqual(len(parsed), 2)
        first, second = parsed
        self.assertEqual(first.citations, [("t2", "这个项目已经完成了"), ("t1", "我在做星图项目")])
        self.assertEqual((second.relation, second.target_id), ("replace", "m1"))

    def test_rejects_unverifiable_or_assistant_citations(self):
        bad_cases = [
            [{"turn_id": "t3", "text": "我在做星图项目"}],
            [{"turn_id": "t1", "text": "听起来很充实"}],
            [{"turn_id": "t1", "text": "不存在的原文"}],
            [{"turn_id": "M1", "text": "准备考研"}],
            [{"turn_id": "t1", "text": "我在做星图项目"},
             {"turn_id": "t2", "text": "这个项目已经完成了"},
             {"turn_id": "t1", "text": "最近在学吉他"}],
        ]
        for evidence in bad_cases:
            with self.subTest(evidence=evidence):
                parsed = self.parse([{
                    "kind": "personal_fact", "payload": {"fact_value": "星图项目"},
                    "evidence": evidence, "relation": "new", "strength": "explicit",
                }], self.existing)
                self.assertEqual(parsed, [])

    def test_dedupes_same_fact_and_requires_existing_target_for_non_new(self):
        parsed = self.parse([
            {
                "kind": "personal_fact", "payload": {"fact_value": "在学吉他"},
                "evidence": [{"turn_id": "t1", "text": "最近在学吉他"}],
                "relation": "new", "strength": "implicit",
            },
            {
                "kind": "personal_fact", "payload": {"fact_value": "在学吉他"},
                "evidence": [{"turn_id": "t1", "text": "我在做星图项目"}],
                "relation": "new", "strength": "implicit",
            },
            {
                "kind": "personal_fact", "payload": {"fact_value": "准备考研"},
                "evidence": [{"turn_id": "t2", "text": "我改考法考了"}],
                "relation": "support", "strength": "explicit",
            },
        ], self.existing)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].relation, "new")

    def test_punctuation_variant_quote_maps_back_to_original_turn_text(self):
        turns = [{"turn_id": "t1", "user_text": "我最近每天跑步，周末还去健身房。"}]
        raw = json.dumps({"candidates": [{
            "kind": "personal_fact", "payload": {"fact_value": "每天跑步健身"},
            "evidence": [{"turn_id": "t1", "text": "我最近每天跑步，周末还去健身房."}],
            "relation": "new", "strength": "explicit",
        }]}, ensure_ascii=False)
        parsed = parse_batch_candidates(raw, turns, (), kind="personal_fact")
        self.assertEqual(len(parsed), 1)
        self.assertEqual(
            parsed[0].citations,
            [("t1", "我最近每天跑步，周末还去健身房。")],
        )

    def test_duplicate_same_turn_citations_are_reduced_to_one(self):
        parsed = self.parse([{
            "kind": "personal_fact", "payload": {"fact_value": "在学吉他"},
            "evidence": [
                {"turn_id": "t1", "text": "最近在学吉他"},
                {"turn_id": "t1", "text": "我在做星图项目"},
            ],
            "relation": "new", "strength": "explicit",
        }])
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].citations, [("t1", "最近在学吉他")])

    def test_non_new_without_existing_is_new_only_for_positive_fact(self):
        parsed = self.parse([
            {
                "kind": "personal_fact", "payload": {"fact_value": "星图项目已交付"},
                "evidence": [{"turn_id": "t2", "text": "这个项目已经完成了"}],
                "relation": "replace", "strength": "explicit",
            },
            {
                "kind": "personal_fact", "payload": {"fact_value": "不再弹钢琴了"},
                "evidence": [{"turn_id": "t1", "text": "我在做星图项目"}],
                "relation": "replace", "strength": "explicit",
            },
        ])
        self.assertEqual(len(parsed), 1)
        self.assertEqual((parsed[0].relation, parsed[0].target_id), ("new", None))


    def test_assistant_context_is_trimmed_when_over_budget(self):
        provider = Exp029Provider(memory_token_count=len)
        self.addCleanup(provider.close)
        provider.complete = Mock(return_value=(json.dumps({"candidates": []}), "stop", {}))
        counts = iter([(5000, 4096), (300, 4096)])
        provider.count_prompt_tokens = Mock(side_effect=lambda _: next(counts))
        token = EXTRACTION_MEMORIES.set(({ 
            "memory_id": "m1", "ref": "M1", "kind": "personal_fact",
            "value": "准备考研", "subtype": "general", "scope_key": "global",
        },))
        self.addCleanup(EXTRACTION_MEMORIES.reset, token)
        turns = [
            {"turn_id": "t1", "user_text": "我在学吉他", "assistant_text": "很好"},
        ]
        raw, used = provider.extract_batch_candidates(
            batch_type_instruction("personal_fact", has_existing=True), turns,
            deadline=monotonic() + 5,
        )
        self.assertEqual(raw, json.dumps({"candidates": []}))
        body = json.loads(provider.complete.call_args.args[0][1]["content"])
        self.assertEqual(body["turns"], [{"turn_id": "t1", "user_text": "我在学吉他"}])
        self.assertEqual(body["existing_memories"][0]["ref"], "M1")
        self.assertEqual(provider.complete.call_args.kwargs["max_tokens"], BATCH_EXTRACTION_TOKENS)
        self.assertEqual(used[0]["user_text"], "我在学吉他")
