"""建议方式偏好：给建议、出主意或分析问题时的格式与顺序要求。"""

import re

from app.memory_types.base import hashed_identity_key
from app.memory_types.preference_base import PreferenceTypeBase
from app.memory_types.preference_cues import is_advice_style_cue

ADVICE_CUE = re.compile(
    r"建议|意见|方案|方法|指导|该不该|要不要|选哪个|怎么选|利弊|你觉得我|怎么处理|如何解决|该选"
    r"|分析一下|怎么办|拿主意|拿个主意|出主意|出个主意|给我点主意|帮我决定|帮我拿|纠结|犹豫"
    r"|值得吗|值不值得|划算吗|靠谱吗|你怎么看|有什么看法|帮我分析|帮我参谋|参谋一下|怎么决定|从哪开始"
)


class AdviceStyleType(PreferenceTypeBase):
    type_id = "advice_style"
    display_name = "建议方式偏好"
    extraction_prompt = (
        "任务：只提取 advice_style（用户规定以后给建议、出主意、给方案、做决定或分析问题时的格式、顺序、"
        "选项、利弊、例子、结论或重点）。\n"
        "输出约束：\n"
        "- kind 必须为 \"advice_style\"；payload 只包含 preference_value。\n"
        "- preference_value 为 1至80字中文行为短语，不要换行；最多一项。\n"
        "提取条件：\n"
        "- 用户要求给建议、出主意、给方案时的格式、顺序、选项、利弊、例子、结论、重点或直接程度。\n"
        "- 没有明确出现建议、方案字样，但要求分析问题或回答时不要绕弯子、少铺垫、直接一点、先说重点，"
        "也用 advice_style。\n"
        "preference_value 规则：\n"
        "- 尽量逐字摘录用户原话中对助手的行为要求，保持第一人称“我”，不得改写成“你”。\n"
        "- 不得压缩、合并或省略用户说出的并列动作与条件。\n"
        "- 只去掉“以后、记住、……的时候/时”等前缀、“给建议/分析问题/帮我出主意”等场景词和句尾语气词。\n"
        "- 只保留用户实际说出的回应动作，不保留重复的场景前缀，不添加用户没说过的理由或评价。\n"
        "- 用户没说结论、选项、例子、分析等动作时绝不补进结果，不套用常见模板。\n"
        "- 不得用概括词替换，不得照抄提示词或示例中的短语。\n"
        "不要提取：\n"
        "- 单纯禁止某类行为且没有说明希望怎样给建议。\n"
        "- 只规定回复篇幅简短或详细。\n"
        "- 情绪场景下要求安慰、陪伴或倾听方式。\n"
        "- 疑问句、条件假设、第三方转述、单轮请求或单纯情绪表达。\n"
    )
    extraction_fields = {"payload": {"preference_value": "1至80字中文行为短语"}}
    extraction_example = {"preference_value": "示例用户原话中的具体行为短语，必须替换"}

    def should_extract(self, text, *, explicit=False, has_history=False):
        return is_advice_style_cue(text)

    def validate_payload(self, payload):
        return self._validate_text(payload)

    def normalize_model(self, payload):
        return self.normalize_free_text_model(payload)

    def identity_key(self, payload, scope="global"):
        return hashed_identity_key(self.type_id, "", payload["preference_value"], scope)

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        if operation.operation == "set":
            _, changed = self._write_rule(db, payload["preference_value"], now, turn_id=turn_id)
            return changed, self.type_id if changed else None, "记下了你的建议方式偏好。", None
        if operation.operation == "delete":
            if self._delete_rule(db, now, scope=None, value=None, all_values=True):
                return True, self.type_id, "已清除你的建议方式偏好。", None
            return False, None, None, None
        return False, None, None, None

    def select_for_recall(self, rows, context):
        winners = {}
        for row in rows:
            if row.get("kind") != self.type_id:
                continue
            value = (row.get("payload") or {}).get(self.value_field)
            if not value:
                continue
            slot = row.get("scope_key") or "global"
            current_best = winners.get(slot)
            if current_best is None or row.get("confidence", 0.0) > current_best.get("confidence", 0.0):
                winners[slot] = row
        selected = []
        for row in winners.values():
            value = str((row.get("payload") or {}).get(self.value_field, ""))
            cue = ADVICE_CUE.search(context.current)
            score, features = self.recall_score(row, context, cue=bool(cue))
            lexical = (
                features["keywords"] or features["context"]
                or features["shared_bigrams"] >= 1
                or (features["char_coverage"] >= 0.5 and features["char_match"] >= 0.15)
            )
            if not (cue or lexical):
                continue
            selected.append((self.recall_entry(row), score))
        return selected

    def render_recall(self, rows, *, strategy=None):
        return self.render_records(rows, "建议方式偏好")
