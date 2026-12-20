"""情绪支持偏好：情绪或吐槽场景下希望得到的回应方式。"""

import re

from app.memory_types.base import hashed_identity_key
from app.memory_types.preference_base import PreferenceTypeBase
from app.memory_types.preference_cues import EMOTION_STATE, is_emotional_support_cue

EMOTION_RECALL_CUE = re.compile(
    EMOTION_STATE + r"|安慰|共情|理解我|倾听|陪我|心事|吐苦水|想找人说"
)


class EmotionalSupportType(PreferenceTypeBase):
    type_id = "emotional_support"
    display_name = "情绪支持偏好"
    extraction_prompt = (
        "任务：只提取 emotional_support（用户在难过、焦虑、委屈、崩溃、心情不好等情绪场景或吐槽场景下，"
        "希望对方如何回应的长期偏好）。\n"
        "输出约束：\n"
        "- kind 必须为 \"emotional_support\"；payload 只包含 preference_value。\n"
        "- preference_value 为 1至80字中文行为短语，不要换行；最多一项。\n"
        "提取条件：\n"
        "- 用户说明在情绪或吐槽场景下，希望先安慰、陪伴、倾听、共情、理解、缓一缓、别急着分析或讲道理。\n"
        "- 未提情绪词，但明确要求先理解感受、先陪着。\n"
        "preference_value 规则：\n"
        "- 尽量逐字摘录用户原话中对助手的行为要求，保持第一人称“我”，不得改写成“你”。\n"
        "- 不得压缩、合并或省略用户说出的并列动作与条件。\n"
        "- 只去掉“以后、记住、……的时候/时”等前缀、“我+情绪/场景”背景分句和句尾语气词。\n"
        "- 只保留用户实际说出的回应动作，不保留背景分句，不添加用户没说过的理由或评价。\n"
        "- 用户没说安慰、陪伴、分析、讲道理等动作时绝不补进结果，不套用常见安慰模板。\n"
        "- 不得用概括词替换，不得照抄提示词或示例中的短语。\n"
        "不要提取：\n"
        "- 单纯禁止某类空泛行为且没有说明希望怎样回应。\n"
        "- 只规定回复篇幅简短或详细。\n"
        "- 用户规定给建议的格式、顺序、选项或结论。\n"
        "- 泛泛长期倾听、梳理感受或讨论下一步。\n"
        "- 疑问句、条件假设、第三方转述、单轮请求或单纯情绪表达。\n"
    )
    extraction_fields = {"payload": {"preference_value": "1至80字中文行为短语"}}
    extraction_example = {"preference_value": "示例用户原话中的具体行为短语，必须替换"}

    def should_extract(self, text, *, explicit=False, has_history=False):
        return is_emotional_support_cue(text)

    def validate_payload(self, payload):
        return self._validate_text(payload)

    def normalize_model(self, payload):
        return self.normalize_free_text_model(payload)

    def identity_key(self, payload, scope="global"):
        return hashed_identity_key(self.type_id, "", payload["preference_value"], scope)

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        if operation.operation == "set":
            _, changed = self._write_rule(db, payload["preference_value"], now, turn_id=turn_id)
            return changed, self.type_id if changed else None, "记下了你的情绪支持偏好。", None
        if operation.operation == "delete":
            if self._delete_rule(db, now, scope=None, value=None, all_values=True):
                return True, self.type_id, "已清除你的情绪支持偏好。", None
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
            cue = EMOTION_RECALL_CUE.search(context.current)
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
        return self.render_records(rows, "情绪支持偏好")
