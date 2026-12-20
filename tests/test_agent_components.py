from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.contracts import ModelRequest, ModelResult
from app.main import create_app
from app.memory import MemoryService
from app.persona import PersonaSpec, load_persona
from app.providers.exp029 import Exp029Provider
from app.providers.exp029_prompt import build_exp029_messages, render_messages
from app.safety import Safety
from app.strategy import StrategyDecision, analyze_intent, route_strategy


class ComponentWiringTests(TestCase):
    def test_intent_analysis_only_outputs_strategy_routing_fields(self):
        for text in ("我今天好难过", "这个函数可以怎么调试？", "这次回答详细一点。", "先听我说"):
            with self.subTest(text=text):
                intent = analyze_intent(text)
                self.assertEqual(set(intent.__dataclass_fields__), {"strategies", "rejected_guidance"})

    def test_strategy_resolves_current_intent_then_explicit_continuation(self):
        preference = [{"kind": "strategy_preference", "value": "next_step"}]
        history = [
            {"role": "user", "text": "请帮我理一理这件事。"},
            {"role": "assistant", "text": "可以。也可以给你建议。"},
        ]
        ambiguous = [{"role": "user", "text": "可以帮我梳理，也可以给我建议。"}]
        cases = (
            ("auto", "我不想听建议，先帮我分清哪些是事实。", "reflect", "current", history),
            ("auto", "先听我说完，再给我建议。", "listen", "current", history),
            ("auto", "本来想听建议。算了，我只想跟你说说。", "listen", "current", history),
            ("auto", "我不需要你告诉我该怎么办，你听着就行。", "listen", "current", history),
            ("auto", "你老是上来就告诉我该怎么做，我只想让你听我说完。", "listen", "current", history),
            ("auto", "同事说“先听我说”。你能不能推荐一个做法？", "next_step", "current", history),
            ("auto", "能给我个具体一点的建议吗？", "next_step", "current", history),
            ("auto", "有没有什么具体的开场白可以参考？", "next_step", "current", history),
            ("auto", "那就按刚才说的来。", "reflect", "continuation", history),
            ("auto", "那就按刚才说的来。", "listen", "continuation", []),
            ("auto", "那就按刚才说的来。", "listen", "continuation", ambiguous),
            ("auto", "换个话题，我今天有点累。", "next_step", "preference", history),
            ("reflect", "我只想听建议。", "reflect", "explicit", history),
        )
        for choice, text, name, source, recent in cases:
            with self.subTest(text=text, choice=choice):
                outcome = route_strategy(choice, text, preference, recent)
                self.assertEqual((outcome.name, outcome.source), (name, source))

    def test_strategy_resolves_refusals_and_order_before_long_term_preferences(self):
        preference = [{"kind": "strategy_preference", "value": "next_step"}]
        cases = (
            ("我想听建议，但今天先别给建议。", "listen", "current"),
            ("我又不是来听建议的。", "listen", "current"),
            ("先听我说完，再给我建议。", "listen", "current"),
            ("等我把话说完再给我建议。", "listen", "current"),
            ("先听我说完，然后再帮我理一理。", "listen", "current"),
            ("先别给建议，不过你还是给我一个建议吧。", "next_step", "current"),
            ("先帮我理一理，别给建议。", "reflect", "current"),
            ("别问我进展，陪我梳理一下。", "reflect", "current"),
            ("只比较这两个方向，我自己决定。", "reflect", "current"),
            ("我不想比较各自的利弊。", "listen", "current"),
            ("朋友说不要给建议。", "next_step", "preference"),
            ("我想听点别的建议。", "next_step", "current"),
            ("这会儿先别替我出主意，让我把话讲完。", "listen", "current"),
            ("我不需要你帮我出主意。", "listen", "current"),
            ("现在可以帮我出个主意吗？", "next_step", "current"),
            ("我不想替同事出主意。", "next_step", "preference"),
            ("同事说：你先别替我出主意。", "next_step", "preference"),
        )
        for text, name, source in cases:
            with self.subTest(text=text):
                result = route_strategy("auto", text, preference, [])
                self.assertEqual((result.name, result.source), (name, source))

    def test_strategy_recognizes_implicit_requests_to_sort_out_feelings(self):
        cases = (
            ("陪我一起弄清楚，我究竟是紧张还是委屈。", "reflect", "current"),
            ("你能跟我一起弄明白我是不是在担心他怎么看吗？", "reflect", "current"),
            ("先帮我搞明白：我为什么会介意那句话。", "reflect", "current"),
            ("不用帮我弄明白，我究竟是紧张还是委屈。", "listen", "default"),
            ("你能和我一起弄明白，这个 Redis 查询为什么超时吗？", "listen", "default"),
            ("他刚才想弄明白他到底为什么生气。", "listen", "default"),
        )
        for text, name, source in cases:
            with self.subTest(text=text):
                result = route_strategy("auto", text, [], [])
                self.assertEqual((result.name, result.source), (name, source))

    def test_strategy_distinguishes_exploring_a_cause_from_asking_for_a_small_action(self):
        cases = (
            ("当时一着急就想不起公式。你觉得这会不会是我太紧张？", "reflect", "current"),
            ("一进考场就发懵。你看我是不是分心了？", "reflect", "current"),
            ("他说：“你觉得这是不是注意力不集中？”", "listen", "default"),
            ("你觉得这会不会是查询条件设错了？", "listen", "default"),
            ("你陪我梳理一下，今晚刷短视频这块还能怎么设个上限？", "next_step", "current"),
            ("你帮我理一理，接下来我还能怎么少刷一点？", "next_step", "current"),
            ("你帮我理一理，今晚到底为什么一直停不下来。", "reflect", "current"),
            ("今晚还是刷到很晚，我只想说说。", "listen", "current"),
        )
        for text, name, source in cases:
            with self.subTest(text=text):
                result = route_strategy("auto", text, [], [])
                self.assertEqual((result.name, result.source), (name, source))

    def test_strategy_handles_common_colloquial_requests_and_alternatives(self):
        cases = (
            ("帮我理一下，到底卡在哪个环节。", [], "reflect", "current"),
            ("能不能帮我再理一理，哪些是已知事实？", [], "reflect", "current"),
            ("帮我想个具体办法，怎么打破这种状态。", [], "next_step", "current"),
            ("帮我理一理，这件事该先问清楚，还是先观察？", [], "reflect", "current"),
            ("我想听建议。还是先听我说完。", [], "listen", "current"),
            ("不用帮我想个具体办法，我想先说说。", ["next_step"], "listen", "current"),
            ("不用帮我想个具体办法。", ["next_step"], "listen", "current"),
            ("我现在不想让你理一下，我先缓缓。", ["reflect"], "listen", "current"),
            ("我特别需要有人能帮我理一理。", [], "reflect", "current"),
            ("你帮我把这些选项分别意味着什么理一理。", [], "reflect", "current"),
            ("我跟他们说别排我——你再帮我理一理接下来的安排。", [], "reflect", "current"),
            ("帮我理一下，要开口的话第一句话应该怎么说？", [], "next_step", "current"),
            ("同事说：帮我再理一理。", ["next_step"], "next_step", "preference"),
        )
        for text, preference, strategy, source in cases:
            with self.subTest(text=text):
                memories = [{"kind": "strategy_preference", "value": value} for value in preference]
                result = route_strategy("auto", text, memories, [])
                self.assertEqual((result.name, result.source), (strategy, source))

    def test_contextual_strategy_handles_refusal_and_renewed_requests(self):
        preference = [{"kind": "strategy_preference", "value": "next_step"}]
        cases = (
            ("不用帮我想个招，我现在有点烦。", "listen", "current"),
            ("能不能别帮我想个招？", "listen", "current"),
            ("别帮我相个办法。", "listen", "current"),
            ("不用帮我想个招，不过现在能不能帮我琢磨个法子？", "next_step", "current"),
            ("能否帮我找个法子？不，主意晚点再问。", "listen", "current"),
            ("不用替我找个法子，陪我把两边的利弊理一理。", "reflect", "current"),
            ("方案晚点再谈。帮我把两个选项的利弊梳理一下。", "reflect", "current"),
            ("同事说：不用帮我想个招。", "next_step", "preference"),
            ("我不想替他出主意。", "next_step", "preference"),
            ("我怀疑是不是太怕被笑，刚起头就被卡住了。你怎么看？", "reflect", "current"),
            ("我怀疑是不是我太紧张。换个话题。你怎么看？", "next_step", "preference"),
            ("换个话题。我先听我朋友讲讲。", "next_step", "preference"),
            ("我现在脑子转不动。就让我说完。", "listen", "current"),
            ("我想个办法。", "next_step", "preference"),
        )
        for text, strategy, source in cases:
            with self.subTest(text=text):
                result = route_strategy("auto", text, preference, [])
                self.assertEqual((result.name, result.source), (strategy, source))

    def test_strategy_resolves_continuation_by_speaker(self):
        history = [
            {"role": "user", "text": "先听我说完，先别给建议。"},
            {"role": "assistant", "text": "我们可以先一起区分事实和猜测。"},
        ]
        preference = [{"kind": "strategy_preference", "value": "next_step"}]
        cases = (
            ("那就按你说的来。", history, "reflect", "continuation"),
            ("那行，照你刚才说的办吧。", history, "reflect", "continuation"),
            ("按我刚说的来吧。", history, "listen", "continuation"),
            ("那就按你说的来。", [
                history[0], {"role": "assistant", "text": "我们可以一起梳理，也可以一起想个办法。"},
            ], "listen", "continuation"),
            ("嗯。", history, "next_step", "preference"),
            ("换个话题。我最近喜欢散步。", history, "next_step", "preference"),
            ("那就按刚才说的来。", [
                *history, {"role": "user", "text": "按我刚说的来吧。"},
                {"role": "assistant", "text": "我听着。"},
            ], "listen", "continuation"),
            ("那就按刚才说的来。", [
                *history, {"role": "user", "text": "换个话题。我最近喜欢散步。"},
                {"role": "assistant", "text": "说说你最近的散步。"},
            ], "listen", "continuation"),
        )
        for message, recent, name, source in cases:
            with self.subTest(message=message, recent=recent):
                result = route_strategy("auto", message, preference, recent)
                self.assertEqual((result.name, result.source), (name, source))

    def test_strategy_switch_reaches_the_provider_for_each_turn(self):
        provider = Mock()
        provider.generate.return_value = ModelResult("我在听。")
        with TemporaryDirectory() as temp:
            app = create_app(Settings(Path(temp) / "test.sqlite3"), provider)
            with TestClient(app) as client:
                session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]

                def send(text):
                    response = client.post(f"/api/sessions/{session}/turns", json={
                        "client_request_id": str(uuid4()), "user_text": text,
                    })
                    self.assertEqual(response.status_code, 200)
                    return response.json()["data"]["turn"]

                self.assertEqual(send("以后给我建议")["reply_kind"], "normal")
                self.assertEqual(provider.generate.call_count, 1)
                provider.generate.reset_mock()
                self.assertEqual(send("今天的会上被人当众打断。我只想说说，先别给我建议。")["strategy"], "listen")
                request = provider.generate.call_args.args[0]
                self.assertEqual(request.strategy, "listen")
                prompt = build_exp029_messages(request)[0]["content"]
                self.assertIn("先倾听并回应具体感受", prompt)
                self.assertNotIn("【本轮明确要求】", prompt)
                self.assertNotIn("已确认的陪伴偏好：讨论下一步", prompt)

                self.assertEqual(send("现在帮我想一个下一步。")["strategy"], "next_step")
                request = provider.generate.call_args.args[0]
                self.assertEqual(request.strategy, "next_step")
                self.assertNotIn("【本轮明确要求】", build_exp029_messages(request)[0]["content"])
                self.assertEqual(provider.generate.call_count, 2)

                self.assertEqual(send("不用帮我想个招，我现在有点烦。")["strategy"], "listen")
                self.assertEqual(provider.generate.call_args.args[0].strategy, "listen")
                self.assertEqual(send("不用帮我找个法子，不过现在可以帮我想个招吗？")["strategy"], "next_step")
                self.assertEqual(provider.generate.call_args.args[0].strategy, "next_step")
                self.assertEqual(send("今天这事让我有点累。")["strategy"], "next_step")
                self.assertEqual(provider.generate.call_count, 5)

    def test_prompt_only_includes_the_long_term_strategy_when_it_matches(self):
        memories = [
            {"kind": "strategy_preference", "value": "next_step"},
            {"kind": "profile", "dimension": "style", "value": "brief"},
        ]
        for strategy, expected in (("listen", False), ("next_step", True)):
            with self.subTest(strategy=strategy):
                request = ModelRequest(load_persona(), strategy, [], "测试输入。", memories, "本轮策略。")
                system = build_exp029_messages(request)[0]["content"]
                self.assertEqual("已确认的陪伴偏好：讨论下一步" in system, expected)
                self.assertIn("已确认的交流风格（按本轮语境酌情使用）：简洁", system)

    def test_communication_style_and_advice_style_are_rendered_separately(self):
        memories = [
            {"kind": "communication_style", "preference_value": "brief"},
            {"kind": "advice_style", "preference_value": "直接给结论。"},
            {"kind": "emotional_support", "preference_value": "先安慰情绪，多共情。"},
        ]
        for source in ("default", "preference", "explicit", "current", "continuation"):
            with self.subTest(source=source):
                request = ModelRequest(
                    load_persona(), "listen", [], "测试输入。", memories, "本轮策略。",
                    strategy_source=source,
                )
                system = build_exp029_messages(request)[0]["content"]
                self.assertIn("已确认的回复篇幅偏好：简短", system)
                self.assertIn("【建议方式偏好】", system)
                self.assertIn("【情绪支持偏好】", system)
                self.assertIn("直接给结论。", system)
                self.assertIn("先安慰情绪，多共情。", system)

    def test_router_source_reaches_model_request(self):
        provider = Mock()
        provider.generate.return_value = ModelResult("我在听。")
        with TemporaryDirectory() as temp:
            app = create_app(Settings(Path(temp) / "test.sqlite3"), provider)
            with TestClient(app) as client:
                session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]

                def send(text, choice):
                    response = client.post(f"/api/sessions/{session}/turns", json={
                        "client_request_id": str(uuid4()), "user_text": text, "strategy_choice": choice,
                    })
                    self.assertEqual(response.status_code, 200)

                send("以后帮我梳理。", "auto")
                send("今天有点累。", "auto")
                self.assertEqual(provider.generate.call_args.args[0].strategy_source, "preference")
                send("先听我说完，先别给我建议。", "auto")
                self.assertEqual(provider.generate.call_args.args[0].strategy_source, "current")
                send("我想听建议。", "listen")
                self.assertEqual(provider.generate.call_args.args[0].strategy_source, "explicit")

    def test_safety_instruction_precedes_strategy_and_memory(self):
        memories = [
            {"kind": "strategy_preference", "value": "listen"},
            {"kind": "profile", "dimension": "style", "value": "brief"},
        ]
        request = ModelRequest(
            load_persona(), "listen", [], "有时候真的不想活了。", memories, "本轮策略。",
            safety_instruction="必须确认用户当前是否安全。",
        )
        system = build_exp029_messages(request)[0]["content"]
        safety_index = system.index("【安全优先要求】")
        self.assertLess(safety_index, system.index("【本轮策略】"))
        self.assertLess(safety_index, system.index("已确认的交流风格"))
        self.assertIn("必须确认用户当前是否安全。", system)

    def test_app_uses_injected_components_and_keeps_safety_first(self):
        events = []
        history_seen = []
        output_contexts = []
        memory_calls = []
        confirmed = [{"kind": "strategy_preference", "value": "reflect"}]

        class CustomSafety(Safety):
            def check_input(self, user_text, recent_messages):
                events.append("input")
                return "referral" if user_text == "测试转介路径。" else "normal"

            def check_output(self, reply_text, recent_messages):
                events.append("output")
                output_contexts.append(recent_messages)
                return True

        class CustomMemory(MemoryService):
            def recall_memories(self, session_id, user_text, recent_messages):
                events.append("recall")
                memory_calls.append((session_id, user_text, recent_messages))
                return confirmed

        def route(choice, text, preferences, recent_messages):
            events.append("strategy")
            history_seen.append((preferences, recent_messages))
            return StrategyDecision("reflect", "用测试策略梳理。")

        provider = Mock()

        def generate(request):
            events.append("generate")
            return ModelResult("测试回复。")

        provider.generate.side_effect = generate
        test_persona = load_persona().model_copy(update={"name": "测试角色"})
        persona = Mock(return_value=test_persona)
        with TemporaryDirectory() as temp:
            app = create_app(
                Settings(Path(temp) / "test.sqlite3"),
                provider,
                safety_factory=CustomSafety,
                persona_loader=persona,
                strategy_router=route,
                memory_factory=CustomMemory,
            )
            with TestClient(app) as client:
                session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
                url = f"/api/sessions/{session}/turns"

                def send(text):
                    return client.post(url, json={"client_request_id": str(uuid4()), "user_text": text})

                diverted = send("测试转介路径。")
                self.assertEqual(diverted.json()["data"]["turn"]["reply_kind"], "referral")
                self.assertEqual(events, ["input"])
                provider.generate.assert_not_called()

                events.clear()
                self.assertEqual(send("第一轮普通输入。").status_code, 200)
                self.assertEqual(events, ["input", "recall", "strategy", "generate", "output"])
                events.clear()
                result = send("第二轮普通输入。")
                self.assertEqual(result.json()["data"]["turn"]["strategy"], "reflect")
                self.assertEqual(events, ["input", "recall", "strategy", "generate", "output"])

        persona.assert_called_once_with()
        sent = provider.generate.call_args.args[0]
        previous = [{"role": "user", "text": "第一轮普通输入。"}, {"role": "assistant", "text": "测试回复。"}]
        self.assertEqual(sent.persona, test_persona)
        self.assertEqual(sent.strategy_instruction, "用测试策略梳理。")
        self.assertEqual(sent.memories, confirmed)
        self.assertEqual(history_seen[-1], (confirmed, previous))
        self.assertEqual(memory_calls[-1], (session, "第二轮普通输入。", previous))
        self.assertEqual(output_contexts[-1], [*previous, {"role": "user", "text": "第二轮普通输入。"}])

    def test_exp029_can_replace_prompt_builder_without_replacing_transport(self):
        messages = [{"role": "user", "content": "测试拼装结果"}]
        builder = Mock(return_value=messages)
        provider = Exp029Provider(prompt_builder=builder)
        self.addCleanup(provider.close)
        request = ModelRequest(load_persona(), "listen", [], "你好。", [], "先倾听。")

        with (
            patch.object(provider, "count_prompt_tokens", return_value=(300, 4096)),
            patch.object(provider, "complete", return_value=('{"response_text":"测试回复。"}', "stop", {})) as complete,
        ):
            result = provider.generate(request)

        builder.assert_called_once_with(request)
        complete.assert_called_once_with(messages, max_tokens=768)
        self.assertEqual(result.reply_text, "测试回复。")

    def test_persona_validates_the_configuration_and_renders_strategy_separately(self):
        persona = load_persona()
        self.assertEqual(persona.name, "小伴")
        for changed in ({"name": " "}, {"style": "一段话"}, {"boundaries": []}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                PersonaSpec.model_validate({**persona.model_dump(), **changed})

        for strategy, clue in (("listen", "把话权留给用户"), ("reflect", "把决定留给用户"),
                               ("next_step", "一个可尝试的小步")):
            with self.subTest(strategy=strategy):
                request = ModelRequest(persona, strategy, [], "测试输入。", [], "注入的单轮指令。")
                system, user = build_exp029_messages(request)
                self.assertIn("【角色身份】你是小伴", system["content"])
                self.assertIn("【本轮策略】注入的单轮指令。", system["content"])
                self.assertIn(clue, system["content"])
                self.assertNotIn("strategy_instruction:", system["content"])
                self.assertNotIn("一起讨论一个可行的下一步", system["content"])
                self.assertEqual(user, render_messages([{"role": "user", "text": "测试输入。"}])[1])
