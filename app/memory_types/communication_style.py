"""回复篇幅偏好：整体或特定场景下希望回复简短或详细。"""

from app.memory_types.base import hashed_identity_key
from app.memory_types.preference_base import PreferenceTypeBase
from app.memory_types.preference_cues import (
    DURABLE_PREFERENCE_CUE,
    is_communication_style_cue,
)

LENGTH_LABELS = {"brief": "简短", "detailed": "详细"}
LENGTH_VALUES = frozenset(LENGTH_LABELS)


def _scene_label(scope):
    return {"technical": "讨论技术时", "emotional_support": "你在倾诉时"}.get(scope, f"聊到{scope}时")


class CommunicationStyleType(PreferenceTypeBase):
    type_id = "communication_style"
    display_name = "回复篇幅偏好"
    write_detail = "rule_scoped_length_write"
    extraction_prompt = (
        "任务：只提取 communication_style（用户长期希望的整体或特定场景回复篇幅）。\n"
        "输出约束：\n"
        "- kind 必须为 \"communication_style\"；payload 只包含 preference_value。\n"
        "- preference_value 只能是 brief（简短、简洁、少说）或 detailed（详细、展开、多解释）。\n"
        "- 枚举必须逐字复制英文值；最多一项。\n"
        "提取条件：\n"
        "- 只表示整体或特定场景下的回复篇幅要求。\n"
        "不要提取：\n"
        "- 用户规定给建议的格式、顺序、选项、结论、重点或例子。\n"
        "- 情绪场景下要求安慰、陪伴或倾听方式。\n"
        "- 泛泛长期倾听、梳理感受或讨论下一步。\n"
        "- 只限今晚、这次等单轮要求或临时要求。\n"
        "- 疑问句、条件假设、第三方转述、单轮请求。\n"
    )
    extraction_fields = {
        "payload": {"preference_value": "brief|detailed"},
        "enum": ["brief", "detailed"],
    }
    extraction_example = {"preference_value": "brief"}

    def should_extract(self, text, *, explicit=False, has_history=False):
        if not is_communication_style_cue(text):
            return False
        return explicit or bool(DURABLE_PREFERENCE_CUE.search(text))

    def validate_payload(self, payload):
        from app.contracts import AppError

        cleaned = self._validate_text(payload)
        if cleaned["preference_value"] not in LENGTH_VALUES:
            raise AppError(422, "INVALID_INPUT", "请选择有效的回复篇幅。")
        return cleaned

    def validate_scope(self, payload, scope_key):
        if scope_key == "global":
            return
        from app.contracts import AppError
        from app.memory_rules import SCOPE_CUES
        from app.memory_scope import is_scope_label

        if scope_key not in SCOPE_CUES and not is_scope_label(scope_key):
            raise AppError(422, "INVALID_INPUT", "目前还无法识别这个回复场景。")

    def identity_key(self, payload, scope="global"):
        return hashed_identity_key(self.type_id, "", payload["preference_value"], scope)

    def candidate_scope(self, payload, text, citations, *, target_id=None, existing_scopes=None):
        from app.memory_rules import explicit_scene_scope

        existing_scopes = existing_scopes or {}
        recognized = explicit_scene_scope(citations[0][1])
        if recognized and target_id is not None and recognized != existing_scopes.get(target_id, "global"):
            return None
        return recognized or existing_scopes.get(target_id, "global")

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        if operation.operation == "set":
            value = payload["preference_value"]
            scope = operation.scope_key or "global"
            _, changed = self._write_rule(db, value, now, scope=scope, turn_id=turn_id)
            if scope == "global":
                reply = ("记下了。以后我会尽量说得简短一点。" if value == "brief"
                         else "记下了。以后我会尽量说得详细一点。")
            else:
                length = "详细" if value == "detailed" else "简短"
                reply = f"记下了，{_scene_label(scope)}我会回答得{length}一些。"
            return changed, self.type_id if changed else None, reply, None
        if operation.operation == "delete":
            scope = operation.scope_key
            value = operation.target if operation.target in LENGTH_VALUES else None
            if self._delete_rule(db, now, scope=scope, value=value, all_values=True):
                if scope in (None, "global"):
                    reply = "已清除你的回复篇幅偏好。"
                else:
                    reply = f"已清除你{_scene_label(scope)}的回复篇幅偏好。"
                return True, self.type_id, reply, None
            return False, None, None, None
        return False, None, None, None

    def is_fixed_recall(self, row):
        return True

    def select_for_recall(self, rows, context):
        if context.current_length:
            return []
        length_global = None
        length_scoped = None
        for row in rows:
            if row.get("kind") != self.type_id:
                continue
            value = (row.get("payload") or {}).get(self.value_field)
            if value not in LENGTH_VALUES:
                continue
            row_scope = row.get("scope_key") or "global"
            if row_scope == "global":
                if length_global is None or row.get("confidence", 0.0) > length_global.get("confidence", 0.0):
                    length_global = row
            elif row_scope == context.scope:
                if length_scoped is None or row.get("confidence", 0.0) > length_scoped.get("confidence", 0.0):
                    length_scoped = row
        chosen = length_scoped if length_scoped is not None else length_global
        if chosen is None:
            return []
        score, _ = self.recall_score(chosen, context)
        return [(self.recall_entry(chosen), score)]

    def render_recall(self, rows, *, strategy=None):
        lengths = [
            LENGTH_LABELS[row["preference_value"]] for row in rows
            if row.get("kind") == self.type_id
            and row.get("preference_value") in LENGTH_LABELS
        ]
        if not lengths:
            return []
        return [
            "已确认的回复篇幅偏好：" + "、".join(dict.fromkeys(lengths)),
            "按已确认的交流风格调整默认详略。本轮明确要求优先。有人问起已确认的篇幅偏好时，可以直接说明。",
        ]
