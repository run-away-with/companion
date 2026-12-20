import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from app.api import MAX_USER_TEXT_CHARS
from app.config import Settings
from dataclasses import replace
from app.contracts import ModelFailure, ModelRequest
from app.main import create_app
from app.persona import load_persona
from app.providers.exp029 import Exp029Provider
from app.providers.exp029_prompt import build_exp029_messages
from app.context.recall import RecallService
from app.safety import Safety


class ContextBudgetTests(TestCase):
    def setUp(self):
        self.provider = Exp029Provider()
        self.addCleanup(self.provider.close)
        self.provider.client.close()
        self.prompts = []
        self.completions = []
        self.http_budgets = []
        self.finish_reason = "stop"
        self.completion_text = '{"response_text":"我在听。","emotion_label":"neutral"}'
        self.provider.client = httpx.Client(
            base_url="http://127.0.0.1:18791/v1/", transport=httpx.MockTransport(self.handle_model_request),
        )

    @staticmethod
    def tokens(messages):
        return sum(len(row["content"]) for row in messages)

    def handle_model_request(self, request):
        self.http_budgets.append(request.extensions["timeout"]["read"])
        payload = json.loads(request.content)
        messages = payload["messages"]
        count = self.tokens(messages)
        if request.url.path == "/tokenize":
            self.prompts.append(payload)
            return httpx.Response(200, json={"count": count, "max_model_len": 4096})
        self.assertEqual(request.url.path, "/v1/chat/completions")
        self.assertLessEqual(count + payload["max_tokens"], 4096)
        self.completions.append(payload)
        return httpx.Response(200, json={"choices": [{
            "message": {"content": self.completion_text},
            "finish_reason": self.finish_reason,
        }]})

    def test_long_history_drops_complete_oldest_pair(self):
        messages = [
            {"role": "user", "text": "最早用户" + "甲" * 1600},
            {"role": "assistant", "text": "最早助手" + "乙" * 1600},
            {"role": "user", "text": "最近提问" + "丙" * 1200},
            {"role": "assistant", "text": "最近回复" + "丁" * 650},
        ]
        persona = load_persona().model_copy(update={"name": "保留这个人设"})
        user_text = "保留用户整条消息"
        request = ModelRequest(persona, "listen", messages, user_text, [], "先倾听。")

        self.assertEqual(self.provider.generate(request).reply_text, "我在听。")
        self.assertEqual(len(self.prompts), 2)
        self.assertEqual(len(self.completions), 1)
        sent = self.completions[0]
        self.assertEqual(self.prompts[-1]["chat_template_kwargs"], sent["chat_template_kwargs"])
        self.assertIn("保留这个人设", sent["messages"][0]["content"])
        text = sent["messages"][-1]["content"]
        self.assertIn("最近提问", text)
        self.assertIn("最近回复", text)
        self.assertNotIn("最早用户", text)
        self.assertNotIn("最早助手", text)
        self.assertTrue(text.endswith(user_text))
        self.assertEqual(len(request.recent_messages), 4)

    def test_dynamic_window_keeps_recent_pairs_when_candidates_overflow(self):
        messages = []
        history_turns = []
        for index in range(1, 13):
            messages.extend([
                {"role": "user", "text": f"第{index}轮提问" + "甲" * 500},
                {"role": "assistant", "text": f"第{index}轮回答" + "乙" * 500},
            ])
            history_turns.append({"turn_id": f"turn-{index}", "seq": index})
        request = ModelRequest(
            load_persona(), "listen", messages, "保留本轮完整消息", [], "先倾听。",
            history_turns=tuple(history_turns),
        )

        with self.assertLogs("app.providers.exp029", level="INFO") as logs:
            self.assertEqual(self.provider.generate(request).reply_text, "我在听。")
        self.assertEqual(len(request.recent_messages), 24)
        self.assertEqual(len(self.completions), 1)
        prompt = self.completions[0]["messages"][-1]["content"]
        self.assertIn("保留本轮完整消息", prompt)
        self.assertIn("第12轮提问", prompt)
        self.assertIn("第12轮回答", prompt)
        self.assertNotIn("第1轮提问", prompt)
        self.assertNotIn("第1轮回答", prompt)
        for index in range(1, 13):
            self.assertEqual(("第%d轮提问" % index) in prompt, ("第%d轮回答" % index) in prompt)
        log = "\n".join(logs.output)
        self.assertIn("exp029_context_fit", log)
        self.assertRegex(log, r"candidate_turns=12 selected_turns=[1-9] ")
        self.assertIn("tokenize_calls=", log)
        self.assertIn("output_budget=", log)

    def test_recall_rechecks_final_window_and_respects_token_budget(self):
        for fits in (True, False):
            with self.subTest(recall_fits=fits):
                client = self.client()
                storage = client.app.state.storage
                session = storage.create_session()["id"]
                for index in range(1, 16):
                    text = f"第{index}轮聊天。" + "甲" * 340
                    if index == 4:
                        text = "我的储物柜编号是B204。"
                    turn, _ = storage.begin_turn(session, str(uuid4()), text, "auto")
                    storage.finish_turn(
                        turn["id"], reply_text="乙" * 140, strategy="listen", reply_kind="normal",
                    )
                recall = RecallService(storage)
                client.app.state.orchestrator.recall_service = recall
                count_tokens = self.provider.count_prompt_tokens

                def count(messages):
                    count, limit = count_tokens(messages)
                    if not fits and "B204" in messages[0]["content"]:
                        return limit, limit
                    return count, limit

                from app.context.recall import Tracked

                boundaries = []
                original = Tracked.recall

                def spy(service, session_id, query, **kwargs):
                    boundaries.append(kwargs.get("before_seq"))
                    return original(service, session_id, query, **kwargs)

                with (
                    patch.object(self.provider, "count_prompt_tokens", side_effect=count),
                    patch.object(Tracked, "recall", new=spy),
                ):
                    response = self.send(client, session, "之前说过的储物柜编号是什么？")

                self.assertEqual(response.status_code, 200, response.text)
                prompt = self.completions[-1]["messages"]
                self.assertNotIn("B204", prompt[-1]["content"])
                final_start = int(re.search(r"第(\d+)轮聊天", prompt[-1]["content"])[1])
                self.assertGreater(final_start, 4)
                boundaries = [before for before in boundaries if before is not None]
                self.assertEqual(boundaries[0], 4)
                self.assertIn(final_start, boundaries[1:])
                self.assertLessEqual(len(boundaries), 3)
                if fits:
                    self.assertEqual(boundaries[-1], final_start)
                self.assertEqual("B204" in prompt[0]["content"], fits)

    def test_budget_drops_only_summary_fully_covered_by_its_retained_source(self):
        fact = "周末整理书桌"
        entries = (
            {"kind": "progress", "topic": "书桌", "text": fact, "source_seq": 3},
            {"kind": "progress", "topic": "无来源匹配", "text": fact, "source_seq": 3, "source_turn_id": "other"},
            {"kind": "progress", "topic": "书桌", "text": fact + "并更换桌灯", "source_seq": 3},
            {"kind": "progress", "topic": "书桌", "text": fact, "source_seq": 2},
            {"kind": "progress", "topic": "替朋友安排", "text": fact, "source_seq": 3},
        )
        request = ModelRequest(
            load_persona(), "listen", [
                {"role": "user", "text": fact + "。"},
                {"role": "assistant", "text": "嗯。"},
            ], "我之前的柜子编号是什么？", [], "",
            history_turns=({"seq": 3, "turn_id": "recent"},),
            conversation_summary=entries,
            conversation_recall=({"seq": 1, "user_text": "柜子编号是 B204。"},),
        )
        self.provider.generate(request)
        self.assertEqual(self.completions[-1]["messages"][0]["content"].count(fact), 5)
        untrimmed = self.tokens(build_exp029_messages(request))
        with patch.object(
            self.provider, "count_prompt_tokens",
            side_effect=lambda messages: (self.tokens(messages), untrimmed + 511),
        ):
            self.provider.generate(request)
        prompt = self.completions[-1]["messages"][0]["content"]
        self.assertEqual(prompt.count(fact), 4)
        self.assertIn("并更换桌灯", prompt)
        self.assertIn("替朋友安排", prompt)
        self.assertIn("无来源匹配", prompt)
        self.assertIn("B204", prompt)

    def test_summary_overlap_follows_budget_trimmed_history(self):
        messages = []
        history_turns = []
        for index in range(1, 5):
            messages.extend([
                {"role": "user", "text": f"第{index}轮原始对话" + "甲" * 180},
                {"role": "assistant", "text": f"第{index}轮回复" + "乙" * 120},
            ])
            history_turns.append({"turn_id": f"turn-{index}", "seq": index})
        entries = (
            {"kind": "progress", "topic": "早期", "text": "早期摘要标记SECRET_EARLY",
             "source_turn_id": "turn-0", "source_seq": 0},
            {"kind": "progress", "topic": "第一轮", "text": "第一轮摘要标记TRIM_ME",
             "source_turn_id": "turn-1", "source_seq": 1},
            {"kind": "progress", "topic": "第二轮", "text": "第二轮摘要标记HIDE_2",
             "source_turn_id": "turn-2", "source_seq": 2},
            {"kind": "progress", "topic": "第四轮", "text": "第四轮摘要标记HIDE_4",
             "source_turn_id": "turn-4", "source_seq": 4},
            {"kind": "overview", "topic": "会话摘要", "text": "总览标记OVERVIEW_KEEP",
             "source_turn_id": "", "source_seq": 4},
        )
        request = ModelRequest(
            load_persona(), "listen", messages, "现在怎么办？", [], "先倾听。",
            history_turns=tuple(history_turns), conversation_summary=entries,
        )
        first_limit = {}

        def count(messages):
            count = self.tokens(messages)
            first_limit.setdefault("limit", count + 400)
            return count, first_limit["limit"]

        with (
            patch.object(self.provider, "count_prompt_tokens", side_effect=count),
            patch("app.context.assembler.choose_removal", return_value=("pair", 0)),
        ):
            self.assertEqual(self.provider.generate(request).reply_text, "我在听。")
        sent = self.completions[-1]["messages"]
        system = sent[0]["content"]
        history = sent[-1]["content"]
        self.assertIn("SECRET_EARLY", system)
        self.assertIn("OVERVIEW_KEEP", system)
        self.assertIn("TRIM_ME", system)
        self.assertNotIn("HIDE_2", system)
        self.assertNotIn("HIDE_4", system)
        self.assertNotIn("第1轮原始对话", history)
        self.assertIn("第2轮原始对话", history)
        self.assertIn("第4轮原始对话", history)

    def test_recalled_window_restores_summary_for_newly_trimmed_turn(self):
        history_turns = tuple(
            {"turn_id": f"turn-{index}", "seq": index} for index in range(2, 5)
        )
        pairs = []
        for index in range(2, 5):
            pairs.extend([
                {"role": "user", "text": f"第{index}轮原始对话"},
                {"role": "assistant", "text": f"第{index}轮回复"},
            ])
        summary = (
            {"kind": "progress", "topic": "第一轮", "text": "第一轮摘要标记PREV",
             "source_turn_id": "turn-1", "source_seq": 1},
            {"kind": "progress", "topic": "第二轮", "text": "第二轮摘要标记RESTORED",
             "source_turn_id": "turn-2", "source_seq": 2},
            {"kind": "progress", "topic": "第三轮", "text": "第三轮摘要标记HIDDEN",
             "source_turn_id": "turn-3", "source_seq": 3},
        )
        request = ModelRequest(
            load_persona(), "listen", pairs, "现在怎么办？", [], "",
            history_turns=history_turns, conversation_summary=summary,
            recall_for_history=lambda window: replace(
                window, conversation_recall=({"seq": 1, "user_text": "早期原话"},),
            ),
        )
        rendered = self.tokens(build_exp029_messages(request))

        def count(messages):
            tokens = self.tokens(messages)
            if "第2轮原始对话" in str(messages):
                return rendered + 412, rendered + 512
            return rendered + 0, rendered + 512

        with patch.object(self.provider, "count_prompt_tokens", side_effect=count):
            result, _ = self.provider.context_assembler.fit_recalled_window(
                request, None, summary,
            )
        self.assertIsNotNone(result)
        fitted = result[0]
        texts = [entry["text"] for entry in fitted.conversation_summary]
        self.assertIn("第一轮摘要标记PREV", texts)
        self.assertIn("第二轮摘要标记RESTORED", texts)
        self.assertNotIn("第三轮摘要标记HIDDEN", texts)
        self.assertEqual([turn["seq"] for turn in fitted.history_turns], [3, 4])

    def test_reserves_output_at_the_exact_boundary(self):
        def build(request):
            return [{"role": "user", "content": request.user_text}]

        self.provider.prompt_builder = build
        request = ModelRequest(load_persona(), "listen", [], "你" * (4096 - 512), [], "")
        self.provider.generate(request)
        self.assertEqual(self.completions[0]["max_tokens"], 512)

    def test_http_requests_share_one_deadline(self):
        request = ModelRequest(load_persona(), "listen", [], "聊聊今天。", [], "", deadline=20)
        with patch("app.providers.exp029.monotonic", side_effect=[17, 19]):
            self.assertEqual(self.provider.generate(request).reply_text, "我在听。")
        self.assertEqual(self.http_budgets, [3, 1])
        with patch("app.providers.exp029.monotonic", side_effect=[17, 21]):
            with self.assertRaises(ModelFailure) as failure:
                self.provider.generate(request)
        self.assertEqual((failure.exception.stage, failure.exception.category), ("completion", "timeout"))
        self.assertEqual(self.http_budgets, [3, 1, 3])

    def test_model_error_logs_stage_and_category_without_request_content(self):
        client = self.client()
        session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
        with (
            patch.object(self.provider.client, "post", side_effect=httpx.ConnectError("测试私有文本")),
            self.assertLogs("uvicorn.error.orchestrator", "WARNING") as logs,
        ):
            response = self.send(client, session, "不要写入诊断的请求正文")
        self.assertEqual(response.json()["error"]["code"], "MODEL_UNAVAILABLE")
        log = "\n".join(logs.output)
        self.assertIn("stage=tokenize category=transport", log)
        turn = client.get(f"/api/sessions/{session}").json()["data"]["turns"][-1]
        self.assertIn(turn["id"], log)
        self.assertNotIn("测试私有文本", log)
        self.assertNotIn("不要写入诊断的请求正文", log)

    def client(self, **kwargs):
        directory = self.enterContext(TemporaryDirectory())
        app = create_app(Settings(Path(directory) / "test.sqlite3"), self.provider, **kwargs)
        return self.enterContext(TestClient(app))

    def send(self, client, session, message, request_id=None):
        return client.post(f"/api/sessions/{session}/turns", json={
            "client_request_id": request_id or str(uuid4()), "user_text": message,
        })

    def test_oversized_message_is_saved_and_can_be_followed_by_a_normal_turn(self):
        client = self.client()
        session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
        text = "界" * MAX_USER_TEXT_CHARS
        request_id = str(uuid4())

        response = self.send(client, session, text, request_id)
        self.assertEqual(response.status_code, 200)
        turn = response.json()["data"]["turn"]
        self.assertEqual(turn["status"], "completed")
        self.assertEqual(turn["reply_kind"], "input_limit")
        self.assertEqual(turn["user_text"], text)
        self.assertIn("已经保存", turn["reply_text"])
        self.assertEqual(self.completions, [])
        self.assertEqual(self.send(client, session, text, request_id).json()["data"]["turn"]["id"], turn["id"])
        self.assertEqual(len(self.prompts), 1)

        followup = self.send(client, session, "我想聊聊工作。")
        self.assertEqual(followup.json()["data"]["turn"]["reply_kind"], "normal")
        self.assertNotIn(text, self.completions[-1]["messages"][-1]["content"])

        beyond = self.send(client, session, text + "尾")
        self.assertEqual(beyond.status_code, 422)
        self.assertEqual(beyond.json()["error"]["code"], "MESSAGE_TOO_LONG")

    def test_safety_precheck_sees_the_end_of_the_original_long_message(self):
        class ObserveSafety(Safety):
            def check_input(self, user_text, recent_messages):
                return "referral" if user_text.endswith("末尾的安全标记") else "normal"

        client = self.client(safety_factory=ObserveSafety)
        session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
        text = "界" * 9000 + "末尾的安全标记"
        result = self.send(client, session, text).json()["data"]["turn"]
        self.assertEqual(result["reply_kind"], "referral")
        self.assertEqual(result["user_text"], text)
        self.assertEqual(self.prompts, [])
        self.assertEqual(self.completions, [])

    def test_truncated_json_keeps_message_and_records_a_visible_limit_reply(self):
        self.finish_reason = "length"
        self.completion_text = '{"response_text":"未闭合'
        client = self.client()
        session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
        response = self.send(client, session, "下面有件事想聊。")
        self.assertEqual(response.status_code, 200)
        turn = response.json()["data"]["turn"]
        self.assertEqual(turn["reply_kind"], "output_limit")
        self.assertEqual(turn["status"], "completed")
        self.assertIn("已经保存", turn["reply_text"])
        self.assertNotIn("未闭合", turn["reply_text"])
        self.assertEqual(client.app.state.storage.list_memory_items(), [])
        self.assertEqual(len(self.completions), 2)
        self.assertLess(self.completions[1]["max_tokens"], self.completions[0]["max_tokens"])
        self.assertNotIn("response_format", self.completions[0])
        self.assertEqual(self.completions[1]["response_format"]["type"], "json_schema")

    def test_parse_completion_repairs_only_complete_response_text(self):
        from app.providers.exp029 import parse_completion

        self.assertEqual(parse_completion('{"response_text": "我在听。"'), {"response_text": "我在听。"})
        self.assertEqual(parse_completion('{"response_text":"我在听。"'), {"response_text": "我在听。"})
        self.assertEqual(parse_completion('{"response_text": "我在听。")'), {"response_text": "我在听。"})
        self.assertEqual(parse_completion('{"response_text": "他用\\"你好\\"开头。"'),
                         {"response_text": '他用"你好"开头。'})
        self.assertEqual(parse_completion('{"response_text": "第一条。", "response_text": "第二条'),
                         {"response_text": "第一条。"})
        self.assertEqual(parse_completion('说明 {"response_text": "好。"} 结束'), {"response_text": "好。"})
        self.assertEqual(parse_completion('{"response_text": "未闭合'), {})
        self.assertEqual(parse_completion('{"response_text": "测试。", "other": 1}'),
                         {"response_text": "测试。", "other": 1})
