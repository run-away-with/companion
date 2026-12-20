"""记忆操作偏好：用户对是否记录某类信息的软偏好，多值共存。"""

import re

from app.memory_content import canonical_operation_target
from app.memory_types.base import (
    CardinalityPolicy, ConfidencePolicy, Consumers, MemoryTypeDefaults, hashed_identity_key,
)

OPERATIONS = ("avoid_recording", "allow_recording")
DEICTIC_TARGET = re.compile(
    r"^(?:这个|这条|这件事|这些|那个|那条|那件事|那些|东西|它|刚才说的|刚才的|上面说的|任何内容)$"
)
EXTRACTION_CUE = re.compile(
    r"(?:以后|今后|之后|请)?(?:不要|别|不用|不必|不需要)(?:再|特意|专门|刻意)?"
    r"(?:记|记录|保存|记住|往记忆里(?:放|存)|留着)"
    r"|(?:可以|允许|同意|能)(?:记|记录|保存)(?:我|关于)"
    r"|(?:只|仅)(?:记|记录|保存)(?!得)"
)


class MemoryOperationPreferenceType(MemoryTypeDefaults):
    type_id = "memory_operation_preference"
    display_name = "记忆操作偏好"
    value_field = "target"
    requires_durable_command = True
    cardinality = CardinalityPolicy(storage="multi", selection="multi")
    confidence = ConfidencePolicy(
        support=0.8,
        implicit_contradict=-1.0,
        explicit_contradict=-1.8,
        replace=-3.0,
        decay_mode="exponential",
        half_life_days=245.7,
        cap=6.5,
    )
    consumers = Consumers(main_chat=False, background_extraction=True)
    extraction_prompt = (
        "任务：只提取 memory_operation_preference（用户长期希望记录或不记录某类内容的偏好）。\n"
        "输出约束：\n"
        "- kind 必须为 \"memory_operation_preference\"；payload 只包含 operation 和 target；最多一项。\n"
        "- operation 只能是 avoid_recording 或 allow_recording。\n"
        "- target 为 1 到 40 字中文对象或范围短语。\n"
        "字段规则：\n"
        "- 用户不希望记录某类内容时，operation 用 avoid_recording。\n"
        "- 用户允许或希望记录某类内容时，operation 用 allow_recording。\n"
        "不要提取：\n"
        "- 一次性“忘掉/删除某条记忆”不是此类型，不要输出。\n"
    )
    extraction_fields = {
        "payload": {"operation": "avoid_recording|allow_recording", "target": "1-40 字中文对象"},
    }
    extraction_example = {"operation": "avoid_recording", "target": "家庭信息"}
    extraction_max_candidates = 1

    def should_extract(self, text, *, explicit=False, has_history=False):
        return explicit or bool(EXTRACTION_CUE.search(text))

    def normalize_model(self, payload):
        return self.validate_payload(payload)

    def validate_scope(self, payload, scope_key):
        if scope_key != "global":
            from app.contracts import AppError

            raise AppError(422, "INVALID_INPUT", "只有回复篇幅偏好支持场景。")

    def identity_key(self, payload, scope="global"):
        return hashed_identity_key(self.type_id, payload["operation"], payload["target"])

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        from app import memory_repository as memories

        if operation.operation == "set":
            _, changed = memories.write_operation_preference(
                db, payload["operation"], payload["target"], now, turn_id,
            )
            if payload["operation"] == "avoid_recording":
                reply = (
                    f"记下了，你希望我以后不要主动记录你的{payload['target']}。"
                    "之前已保存的内容不会自动删除；如需删除可以直接告诉我。"
                )
            else:
                reply = f"记下了，以后可以记录你的{payload['target']}。"
            return changed, self.type_id if changed else None, reply, None
        if operation.operation == "delete":
            if memories.delete_operation_preference(db, now, target=operation.target):
                return True, self.type_id, "已取消这条记忆记录偏好。", None
            return False, None, "目前没有对应的记忆记录偏好。", None
        return False, None, None, None
    recall_priority = 4

    def is_fixed_recall(self, row):
        return False

    def select_for_recall(self, rows, context):
        return []

    def render_recall(self, rows, *, strategy=None):
        return []

    def validate_payload(self, payload):
        from app.contracts import AppError
        from app.memory_content import content_permitted

        if not isinstance(payload, dict):
            raise AppError(422, "INVALID_INPUT", "记忆内容格式不正确。")
        operation, target = payload.get("operation"), payload.get("target")
        if operation not in OPERATIONS or not isinstance(target, str):
            raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
        text = target.strip()
        canonical = canonical_operation_target(text) if text else ""
        if canonical:
            text = canonical
        if not 0 < len(text) <= 40 or "\n" in text or DEICTIC_TARGET.fullmatch(text):
            raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
        if not content_permitted(text):
            raise AppError(422, "MEMORY_UNSUPPORTED", "这类个人信息暂时无法保存。")
        return {"operation": operation, "target": text}

    def selection_for(self, payload):
        return self.cardinality.selection
