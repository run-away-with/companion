from unittest import TestCase

from app.memory_extraction import EXTRACTION_TYPES, sweep_eligible, triggered_extraction_types
from app.memory_rules import explicit_scene_scope, parse_memory_rules
from app.memory_types import get_type


def shape(result):
    return [
        (op.type_id, op.operation, op.subtype, op.scope_key, op.target, op.all_values, op.payload)
        for op in result.operations
    ]


class MemoryRulePrecisionTests(TestCase):
    """逐类型规则精度金标：正例、负例、条件/引述、临时与混聊。"""

    def check_cases(self, cases, *, mixed=False):
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(shape(parse_memory_rules(text, mixed=mixed)), expected)

    def test_personal_fact_rules(self):
        nickname = ("personal_fact", "set", "nickname", "global", None, False,
                    {"subtype": "nickname", "fact_value": "小林"})
        self.check_cases([
            ("以后叫我小林。", [nickname]),
            ("请记住，我的导师是王老师。", [(
                "personal_fact", "set", "general", "global", None, False,
                {"subtype": "general", "fact_value": "我的导师是王老师"},
            )]),
            ("请记住，我最近在准备考研。", [(
                "personal_fact", "set", "general", "global", None, False,
                {"subtype": "general", "fact_value": "我最近在准备考研"},
            )]),
            ("请记住，我的猫叫豆包。", [(
                "personal_fact", "set", "general", "global", None, False,
                {"subtype": "general", "fact_value": "我的猫叫豆包"},
            )]),
            ("忘掉我保存的个人事实。", [(
                "personal_fact", "delete", "general", "global", None, True, None,
            )]),
            ("把我家人的信息删掉。", [(
                "personal_fact", "delete", "general", "global", "家人", False, None,
            )]),
            ("取消我的称呼。", [(
                "personal_fact", "delete", "nickname", "global", None, False, None,
            )]),
        ])
        self.check_cases([
            ("我家养了一只猫。", []),
            ("如果以后叫我小林就好了。", []),
            ("他说以后叫你小林。", []),
            ("以后叫小林？", []),
        ])

    def test_companionship_preference_rules(self):
        def pref(type_id, value, scope="global"):
            return (type_id, "set", None, scope, None, False, {
                "preference_value": value,
            })

        self.check_cases([
            ("以后先听我说。", [pref("strategy_preference", "listen")]),
            ("以后先帮我梳理。", [pref("strategy_preference", "reflect")]),
            ("以后给我下一步建议。", [pref("strategy_preference", "next_step")]),
            ("以后回答简短一点。", [pref("communication_style", "brief")]),
            ("以后回答详细一点。", [pref("communication_style", "detailed")]),
            ("以后聊技术时，回答详细一点。", [pref("communication_style", "detailed", "technical")]),
            ("以后聊旅行时，回答详细一点。", [pref("communication_style", "detailed", "旅行")]),
            ("以后聊技术时，不用详细了。", [(
                "communication_style", "delete", None, "technical",
                "detailed", False, None,
            )]),
            ("以后别先听我说了。", [(
                "strategy_preference", "delete", None, "global",
                "listen", False, None,
            )]),
            ("以后不用说得太详细了。", [(
                "communication_style", "delete", None, "global",
                "detailed", False, None,
            )]),
            ("以后给建议直接说结论就行。", [pref("advice_style", "直接说结论")]),
            ("以后给建议先说结论再展开。", [pref("advice_style", "先说结论再展开")]),
            ("提意见时先讲清楚优缺点。", [pref("advice_style", "先讲清楚优缺点")]),
            ("别绕弯子，直接告诉我怎么办。", [pref("advice_style", "别绕弯子，直接告诉我怎么办")]),
            ("我压力大的时候先安慰情绪再给建议。", [pref("emotional_support", "先安慰情绪再给建议")]),
            ("我难过的时候先安慰我。", [pref("emotional_support", "先安慰我")]),
            ("以后我吐槽的时候先共情，别急着分析。", [pref("emotional_support", "先共情，别急着分析")]),
            ("我心情不好时先抱抱我，别讲道理。", [pref("emotional_support", "先抱抱我，别讲道理")]),
            ("删除我的建议方式偏好。", [(
                "advice_style", "delete", None, "global",
                None, True, None,
            )]),
            ("忘掉我的情绪支持偏好。", [(
                "emotional_support", "delete", None, "global",
                None, True, None,
            )]),
        ])
        self.check_cases([
            ("今晚先简短一点，只限今晚。", []),
            ("以后回答简短一点吗？", []),
            ("如果以后先听我说就好了。", []),
            ("他让你以后先听我说。", []),
            ("给我点建议吧。", []),
            ("帮我分析下利弊。", []),
            ("我难过的时候喜欢听音乐。", []),
            ("我哭的时候喜欢一个人待着。", []),
            ("以后我难过的时候再告诉你。", []),
            ("以后我吐槽的时候你别记仇。", []),
            ("如果以后我难过你就先安慰我。", []),
            ("朋友说给建议要直接说结论。", []),
            ("给建议时一定要客观吗？", []),
            ("今天先这样吧，这次别分析太多。", []),
            ("以后别急着给建议。", []),
            ("以后给我建议时简短一点。", [pref("communication_style", "brief")]),
        ])

    def test_interaction_boundary_rules(self):
        def topic(topic_key):
            return ("interaction_boundary", "set", "topic_restriction", "global", None, False, {
                "boundary_type": "topic_restriction",
                "topic_key": topic_key,
                "boundary_value": f"未经用户主动提及，不要主动讨论{topic_key}。",
            })

        def behavior(action):
            return ("interaction_boundary", "set", "behavior_restriction", "global", None, False, {
                "boundary_type": "behavior_restriction", "boundary_value": action,
            })

        self.check_cases([
            ("以后别主动问我工作进度。", [topic("工作进度")]),
            ("以后别主动提起露营。", [topic("露营")]),
            ("不要主动提起我的家庭。", [topic("家庭")]),
            ("以后别主动提工作。", [topic("工作")]),
            ("别总催我回复。", [behavior("不要催我回复。")]),
            ("以后别评价我的选择。", [behavior("不要评价我的选择。")]),
            ("以后别对我讲道理。", [behavior("不要对我讲道理。")]),
            ("取消家庭话题边界。", [(
                "interaction_boundary", "delete", "topic_restriction", "global",
                "家庭", False, None,
            )]),
            ("以后可以聊工作进度的事了。", [(
                "interaction_boundary", "delete", "topic_restriction", "global",
                "工作进度", False, None,
            )]),
            ("忘记我的互动边界。", [(
                "interaction_boundary", "delete", None, "global", None, True, None,
            )]),
        ])
        self.check_cases([
            ("如果以后别主动提工作就好了。", []),
            ("今天别跟我提工作。", []),
        ])

    def test_memory_operation_preference_rules(self):
        def operation(operation_value, target):
            return ("memory_operation_preference", "set", None, "global", None, False, {
                "operation": operation_value, "target": target,
            })

        self.check_cases([
            ("以后不要记住我的称呼。", [operation("avoid_recording", "称呼")]),
            ("今后请别再保存我的考试信息。", [operation("avoid_recording", "考试")]),
            ("以后不要记我家里的信息。", [operation("avoid_recording", "家里")]),
            ("以后不要保存我的家庭信息。", [operation("avoid_recording", "家庭")]),
            ("允许你重新记录我的称呼。", [operation("allow_recording", "称呼")]),
            ("可以记录我的爱好。", [operation("allow_recording", "爱好")]),
            ("只记我的学习。", [operation("allow_recording", "学习")]),
            ("取消关于称呼的记忆操作偏好。", [(
                "memory_operation_preference", "delete", None, "global", "称呼", False, None,
            )]),
            ("取消不要记录家人信息。", [(
                "memory_operation_preference", "delete", None, "global", "家人", False, None,
            )]),
            ("忘掉我的记忆操作偏好。", [(
                "memory_operation_preference", "delete", None, "global", None, True, None,
            )]),
            ("别记我的猫叫豆包了。", [(
                "personal_fact", "delete", "general", "global", "我的猫叫豆包", False, None,
            )]),
        ])
        self.check_cases([
            ("我并不是不让你保存考试信息。", []),
        ])

    def test_clarify_and_withdrawal(self):
        for text in ("把刚才记的删掉吧。", "忘记我的猫叫豆包。"):
            with self.subTest(text=text):
                result = parse_memory_rules(text)
                self.assertEqual([(op.type_id, op.operation, op.target) for op in result.operations],
                                 [("", "clarify", "delete")])
        for text in ("以后叫我小明，算了撤回。", "以后先听我说，算了撤回。"):
            with self.subTest(text=text):
                result = parse_memory_rules(text)
                self.assertEqual(result.operations, ())
                self.assertTrue(result.withdrawn)

    def test_mixed_sentences_preserve_rule_and_chat_remainder(self):
        cases = [
            ("以后叫我阿林，今天真的好累。", "personal_fact", "今天真的好累"),
            ("你可以称呼我阿杰，今天好累。", "personal_fact", "今天好累"),
            ("以后不要记我家里的信息，今天真的好累。", "memory_operation_preference", "今天真的好累"),
            ("别主动提工作，今天好累。", "interaction_boundary", "今天好累"),
            ("别记我的猫叫豆包了，今天好累。", "personal_fact", "今天好累"),
            ("允许你重新记录我的称呼，今天好累。", "memory_operation_preference", "今天好累"),
        ]
        for text, type_id, remainder in cases:
            with self.subTest(text=text):
                result = parse_memory_rules(text, mixed=True)
                self.assertTrue(result.operations)
                self.assertEqual(result.operations[0].type_id, type_id)
                self.assertEqual(result.remaining, remainder)

    def test_rule_reliability_tightening(self):
        def fact(subtype, value):
            return ("personal_fact", "set", subtype, "global", None, False, {
                "subtype": subtype, "fact_value": value,
            })

        def pref(type_id, value, scope="global"):
            return (type_id, "set", None, scope, None, False, {
                "preference_value": value,
            })

        def pref_del(type_id, target, scope="global"):
            return (type_id, "delete", None, scope, target, False, None)

        def topic(topic_key):
            return ("interaction_boundary", "set", "topic_restriction", "global", None, False, {
                "boundary_type": "topic_restriction",
                "topic_key": topic_key,
                "boundary_value": f"未经用户主动提及，不要主动讨论{topic_key}。",
            })

        def op_pref(kind, target):
            return ("memory_operation_preference", "set", None, "global", None, False, {
                "operation": kind, "target": target,
            })

        self.check_cases([
            ("你可以直接称呼我小北。", [fact("nickname", "小北")]),
            ("你可以称呼我为阿杰。", [fact("nickname", "阿杰")]),
            ("你可以称呼我阿杰吗？", [fact("nickname", "阿杰")]),
            ("把我的昵称设成豆豆。", [fact("nickname", "豆豆")]),
            ("请帮我记住，我不吃香菜。", [fact("general", "我不吃香菜")]),
            ("忘掉我之前保存的事实记录。", [(
                "personal_fact", "delete", "general", "global", None, True, None,
            )]),
            ("以后不需要给我建议了。", [
                pref_del("strategy_preference", "next_step"),
            ]),
            ("以后不需要先听我讲了。", [pref_del("strategy_preference", "listen")]),
            ("以后别写太长。", [pref("communication_style", "brief")]),
            ("长期回复我别太简短。", [pref("communication_style", "detailed")]),
            ("以后先别急着给建议，先帮我梳理。", [pref("strategy_preference", "reflect")]),
            ("以后我想先让你听我说。", [pref("strategy_preference", "listen")]),
            ("以后不用回复得太啰嗦了。", [pref_del("communication_style", "brief")]),
            ("以后聊技术时，不用太详细了。", [
                pref_del("communication_style", "detailed", "technical"),
            ]),
            ("关于前任的事，以后别主动提。", [topic("前任")]),
            ("以后工作上的事都由我先提。", [topic("工作")]),
            ("以后聊不聊加班都由我决定。", [topic("加班")]),
            ("今后别主动碰我的感情问题。", [topic("感情")]),
            ("以后考试的事都让我先开口。", [topic("考试")]),
            ("以后不能再提工作了。", [topic("工作")]),
            ("以后不可以再提工作了。", [topic("工作")]),
            ("以后别记录我的病史。", [op_pref("avoid_recording", "病史")]),
            ("以后别再记录我车牌号了。", [op_pref("avoid_recording", "车牌号")]),
            ("以后不要再记录我家里的事了。", [op_pref("avoid_recording", "家里")]),
            ("允许你保存我的健身信息。", [op_pref("allow_recording", "健身")]),
            ("你以后就喊我小七吧。", [fact("nickname", "小七")]),
        ])
        result = parse_memory_rules("记住刚才说的。")
        self.assertEqual([(op.type_id, op.operation, op.target) for op in result.operations],
                         [("", "clarify", "save")])
        self.check_cases([
            ("以后叫我起床吧。", []),
            ("别叫我起床。", []),
            ("你可以叫我起床吗？", []),
            ("你可以称呼我什么？", []),
            ("别否定我的评价。", []),
            ("别叫外卖了。", []),
            ("我没让你别叫我的名字。", []),
            ("以后我说话详细一点。", []),
            ("回答简短一点。", []),
            ("我不想聊工作。", []),
            ("以后别提先听我说的事了。", []),
            ("别主动提那件事。", []),
            ("以后别主动提那件事。", []),
            ("你说过以后别主动提工作。", []),
            ("别催我。", []),
            ("以后不要记仇。", []),
            ("以后不要忘记我的称呼。", []),
            ("以后别叫我妈操心。", []),
            ("记住我说的话。", []),
            ("记住我的名字。", []),
            ("以后我聊工作的时候会详细一点。", []),
            ("以后聊工作不用太啰嗦了。", []),
            ("以后别再说我啰嗦了。", []),
            ("以后遇到感情问题别写太长，简练点。", []),
            ("就让我说完。", []),
            ("我撤回了发给老板的消息。", []),
        ])

    def test_withdrawal_and_clarify_boundaries(self):
        result = parse_memory_rules("记住我上面说的。")
        self.assertEqual([(op.type_id, op.operation, op.target) for op in result.operations],
                         [("", "clarify", "save")])
        for text in ("别记我刚才说的了。", "撤回刚才记住的。"):
            with self.subTest(text=text):
                result = parse_memory_rules(text)
                self.assertEqual(result.operations, ())
                self.assertTrue(result.withdrawn)
        result = parse_memory_rules("算了。")
        self.assertEqual(result.operations, ())
        self.assertFalse(result.withdrawn)
        result = parse_memory_rules("算了，以后别主动提工作了。")
        self.assertFalse(result.withdrawn)
        self.assertEqual([(op.type_id, op.payload["topic_key"]) for op in result.operations],
                         [("interaction_boundary", "工作")])

    def test_type_modules_own_recall_and_extraction_declarations(self):
        for type_id in EXTRACTION_TYPES:
            memory_type = get_type(type_id)
            self.assertTrue(memory_type.extraction_prompt)
            self.assertTrue(memory_type.extraction_fields)
            self.assertIsInstance(memory_type.extraction_example, dict)
            self.assertGreaterEqual(memory_type.extraction_max_candidates, 1)
            self.assertTrue(callable(memory_type.normalize_model))
            self.assertTrue(callable(memory_type.should_extract))
        for type_id in (
            "user_profile", "personal_fact", "strategy_preference", "communication_style",
            "advice_style", "emotional_support", "interaction_boundary",
        ):
            memory_type = get_type(type_id)
            self.assertTrue(callable(memory_type.select_for_recall))
            self.assertTrue(callable(memory_type.render_recall))
            self.assertTrue(callable(memory_type.is_fixed_recall))
            self.assertIsInstance(memory_type.recall_priority, int)

    def test_model_boundary_candidate_drops_empty_optional_topic_key(self):
        from app.memory_extraction import parse_candidates

        raw = (
            '{"candidates":[{"kind":"interaction_boundary","payload":'
            '{"boundary_type":"behavior_restriction","boundary_value":"打断我说话","topic_key":""},'
            '"evidence":[{"turn_id":"t1","text":"以后别打断我说话。"}],'
            '"relation":"new","strength":"strong"}]}'
        )
        candidates = parse_candidates(
            raw, "t1", "以后别打断我说话。", [], [], kind="interaction_boundary",
        )
        self.assertIsNotNone(candidates)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].kind, "interaction_boundary")
        self.assertEqual(
            candidates[0].payload,
            {"boundary_type": "behavior_restriction", "boundary_value": "打断我说话"},
        )

    def test_four_preference_types_own_independent_extraction_prompts(self):
        preference_ids = (
            "strategy_preference", "communication_style", "advice_style", "emotional_support",
        )
        for type_id in preference_ids:
            memory_type = get_type(type_id)
            prompt = memory_type.extraction_prompt
            self.assertIn(type_id, prompt)
            self.assertEqual(set(memory_type.extraction_fields["payload"]), {"preference_value"})
            for other in preference_ids:
                if other != type_id:
                    self.assertNotIn(other, prompt)
        self.assertIn("listen", get_type("strategy_preference").extraction_prompt)
        self.assertIn("brief", get_type("communication_style").extraction_prompt)
        self.assertIn("1至80字", get_type("advice_style").extraction_prompt)
        self.assertIn("1至80字", get_type("emotional_support").extraction_prompt)


class MemoryExtractionTriggerTests(TestCase):
    """无轮级门控后，公共负向守卫与逐类型触发是唯一来源。"""

    def test_type_triggers_without_turn_gate(self):
        cases = [
            ("以后先听我把话说完。", ("strategy_preference",)),
            ("以后先听我说。", ("strategy_preference",)),
            ("以后先帮我梳理。", ("strategy_preference",)),
            ("以后给我下一步建议。", ("strategy_preference",)),
            ("以后聊完请帮我一起想接下来做什么。", ("strategy_preference",)),
            ("以后我说完你再回应，别抢着说。", ("strategy_preference",)),
            ("以后聊旅行时，希望你回复详细一点。", ("communication_style",)),
            ("以后回复简短一点。", ("communication_style",)),
            ("以后给建议时简短一点。", ("communication_style",)),
            ("以后给建议直接说结论就行。", ("advice_style",)),
            ("以后给建议直接说结论。", ("advice_style",)),
            ("我难过的时候先安慰我。", ("emotional_support",)),
            ("以后我难过的时候先听我说。", ("emotional_support",)),
            ("以后我吐槽的时候先共情，别急着分析。", ("emotional_support",)),
            ("以后别打断我说话。", ("interaction_boundary",)),
            ("以后别讲道理。", ("interaction_boundary",)),
            ("以后别拿我的口音开玩笑。", ("interaction_boundary",)),
            ("以后不要记录我的家庭信息。", ("memory_operation_preference",)),
            ("只记我的学习。", ("memory_operation_preference",)),
            ("这些别往记忆里放。", ("memory_operation_preference",)),
            ("不用特意留着我家人信息。", ("memory_operation_preference",)),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(triggered_extraction_types(text), expected)

    def test_broad_types_use_batch_buffer_instead_of_rule_triggers(self):
        cases = [
            "我性格比较内向。",
            "我平时很喜欢听音乐。",
            "我每个周末都去健身房。",
            "我最近迷上了摄影和修图。",
            "我对编程和技术很感兴趣。",
            "我最近一直在学吉他。",
            "我挺喜欢小动物的，家里养了猫。",
            "我容易体谅别人。",
            "我参加了一个长期摄影项目。",
            "你可以叫我阿明。",
            "你可以称呼我阿杰。",
            "称呼我为阿杰就行。",
            "喊我阿杰就好。",
            "你可以称呼我阿杰，今天好累。",
            "我下个月要搬家了。",
            "我明年准备考研。",
            "我最近换了工作。",
            "我以后想当一名建筑师。",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(triggered_extraction_types(text, has_history=True), ())
                self.assertTrue(sweep_eligible(text))

    def test_explicit_remember_still_triggers_broad_types_immediately(self):
        triggered = triggered_extraction_types("我想请你记住，我最近在准备考研。", explicit=True)
        self.assertIn("user_profile", triggered)
        self.assertIn("personal_fact", triggered)

    def test_support_and_stop_phrases_enter_batch_buffer_without_rule_gate(self):
        cases = [
            "我确实在准备考研，最近压力挺大的。",
            "我还是挺喜欢弹吉他的。",
            "我现在还在学水彩。",
            "我最近很少弹吉他了。",
            "我最近搬到杭州了。",
            "我最近确实在准备日语能力考试。",
            "对，我一直都很喜欢弹吉他。",
            "我确实挺内向的，平时也不爱凑热闹。",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(triggered_extraction_types(text, has_history=True), ())
                self.assertTrue(sweep_eligible(text))

    def test_shared_guard_blocks_negative_turns(self):
        cases = [
            "这次先简短说说吧。",
            "我今天不想聊工作。",
            "我朋友说以后别记录我的家庭信息。",
            "如果以后你回复简短一点就好了。",
            "你觉不觉得我性格很内向？",
            "假如我以后不记录家庭信息会怎样？",
            "“以后别主动聊工作”这句话是什么意思？",
            "我昨天看了一部电影，很好看。",
            "我最近很累。",
            "我难过的时候喜欢听音乐。",
            "我平时难过都自己扛。",
            "这道菜怎么做。",
            "以后别急着给建议。",
            "以后别安慰我了。",
            "别人觉得我说话很直接。",
            "我今天有点累，什么都不想做。",
            "我偶尔会去唱歌。",
            "我以前喜欢画画，现在不画了。",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(triggered_extraction_types(text), ())

    def test_open_scene_label_strips_connectors_and_generic_suffix(self):
        self.assertEqual(explicit_scene_scope("以后聊到工作时，回复简洁一点。"), "工作")
        self.assertEqual(explicit_scene_scope("以后讨论技术问题时，请简短一点。"), "technical")
        self.assertEqual(explicit_scene_scope("以后聊旅行时，希望你回复详细一点。"), "旅行")

    def test_context_update_enters_batch_buffer_instead_of_rule_trigger(self):
        self.assertEqual(triggered_extraction_types("那个考试已经结束了。"), ())
        self.assertEqual(
            triggered_extraction_types("那个考试已经结束了。", has_history=True), (),
        )
        self.assertTrue(sweep_eligible("那个考试已经结束了。"))

    def test_clause_scope_keeps_mixed_broad_statements_for_batch(self):
        cases = [
            "我朋友说以后别记录我的家庭信息，但我自己在准备日语能力考试。",
            "如果以后你回复简短一点就好了，不过我现在在学吉他。",
            "这次先简短说说吧，不过我平时喜欢详细解释。",
            "“以后别主动聊工作”这句话是什么意思？其实我最近在学编程。",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(triggered_extraction_types(text), ())
                self.assertTrue(sweep_eligible(text))
        for text in (
            "我最近总是失眠，好难过。",
            "关于我性格内向这件事，你怎么看？",
            "我喜欢你。",
            "据说以后不要主动提工作。",
            "算了，以后别主动提工作了。",
        ):
            with self.subTest(text=text):
                self.assertEqual(triggered_extraction_types(text), ())
