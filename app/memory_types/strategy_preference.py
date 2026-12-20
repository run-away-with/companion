"""陪伴策略偏好：长期倾听、梳理感受或讨论下一步的单一策略。"""

from app.memory_types.base import Consumers, hashed_identity_key
from app.memory_types.preference_base import PreferenceTypeBase
from app.memory_types.preference_cues import (
    DURABLE_PREFERENCE_CUE,
    is_strategy_preference_cue,
)

STRATEGY_LABELS = {"listen": "先倾听", "reflect": "梳理感受", "next_step": "讨论下一步"}
STRATEGY_VALUES = frozenset(STRATEGY_LABELS)


class StrategyPreferenceType(PreferenceTypeBase):
    type_id = "strategy_preference"
    display_name = "陪伴策略偏好"
    consumers = Consumers(main_chat=True, strategy_route=True)
    extraction_prompt = (
        "任务：只提取 strategy_preference（用户长期希望采用的泛泛陪伴策略）。\n"
        "输出约束：\n"
        "- kind 必须为 \"strategy_preference\"；payload 只包含 preference_value。\n"
        "- preference_value 只能是 listen（先倾听、先听我说、先让我说完）、"
        "reflect（先梳理感受、理一理感受）、next_step（给我建议、一起想下一步）之一。\n"
        "- 枚举必须逐字复制英文值；只能写一个英文枚举值，禁止用竖线、逗号或斜杠拼接多个值；最多一项。\n"
        "提取条件：\n"
        "- 只有整句完全没有情绪场景、没有安慰或共情要求、没有给建议的格式要求、也没有回复篇幅要求时，"
        "才提取泛泛的长期陪伴策略。\n"
        "不要提取：\n"
        "- 出现难过、焦虑、委屈、失眠等情绪或状态线索，或要求安慰、抱抱、共情、别讲道理。\n"
        "- 用户规定给建议的格式、顺序、选项、重点或直接程度。\n"
        "- 只规定回复简短或详细。\n"
        "- 单纯禁止某类行为且没有说明希望怎样陪伴。\n"
        "- 疑问句、条件假设、第三方转述、单轮请求或临时要求。\n"
        "多值关系规则：\n"
        "- 不同枚举值可以共存：例如已有 listen，用户又说“以后也想聊聊下一步”属于补充另一种策略，"
        "使用 relation=new 并省略 target。\n"
        "- 补充新策略时只写新策略的枚举值，不要带上已有枚举值。\n"
        "- 只有明确说“不用先听了、改成先梳理感受”等否定或替换某条已有策略时，"
        "才用 contradict 或 replace，并填写对应 target。\n"
    )
    extraction_fields = {
        "payload": {"preference_value": "listen|reflect|next_step"},
        "enum": ["listen", "reflect", "next_step"],
    }
    extraction_example = {"preference_value": "listen"}
    replace_same_slot = False

    def should_extract(self, text, *, explicit=False, has_history=False):
        if not is_strategy_preference_cue(text):
            return False
        return explicit or bool(DURABLE_PREFERENCE_CUE.search(text))

    def validate_payload(self, payload):
        from app.contracts import AppError

        cleaned = self._validate_text(payload)
        if cleaned["preference_value"] not in STRATEGY_VALUES:
            raise AppError(422, "INVALID_INPUT", "请选择有效的陪伴偏好。")
        return cleaned

    def identity_key(self, payload, scope="global"):
        return hashed_identity_key(self.type_id, "", payload["preference_value"], scope)

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        if operation.operation == "set":
            value = payload["preference_value"]
            _, changed = self._write_rule(db, value, now, turn_id=turn_id)
            reply = {
                "listen": "记下了。以后我会先听你说，这一轮想换个方式也可以直接告诉我。",
                "reflect": "记下了。以后我会先陪你梳理感受，你也可以随时换个方式。",
                "next_step": "记下了。以后我会和你一起想下一步，你也可以随时换个方式。",
            }[value]
            return changed, self.type_id if changed else None, reply, None
        if operation.operation == "delete":
            value = operation.target if operation.target in STRATEGY_VALUES else None
            if self._delete_rule(db, now, scope="global", value=value, all_values=operation.all_values):
                return True, self.type_id, "已清除你的陪伴偏好。", None
            return False, None, None, None
        return False, None, None, None

    def is_fixed_recall(self, row):
        return True

    def select_for_recall(self, rows, context):
        candidates = []
        for row in rows:
            if row.get("kind") != self.type_id:
                continue
            if (row.get("scope_key") or "global") != "global":
                continue
            value = (row.get("payload") or {}).get(self.value_field)
            if value not in STRATEGY_VALUES:
                continue
            candidates.append((row.get("confidence", 0.0), row.get("updated_at") or "", row, value))
        if not candidates:
            return []
        _, _, chosen, value = max(candidates, key=lambda item: item[:2])
        entry = self.recall_entry(chosen)
        entry["value"] = value
        return [(entry, 0.35)]

    def render_recall(self, rows, *, strategy=None):
        values = [
            STRATEGY_LABELS[row["value"]] for row in rows
            if row.get("kind") == self.type_id and row.get("value") == strategy
            and row.get("value") in STRATEGY_LABELS
        ]
        if values:
            return ["已确认的陪伴偏好：" + "、".join(dict.fromkeys(values))]
        return []
