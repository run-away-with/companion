"""互动边界：主题限制与行为限制，多值共存。"""

import re
from unicodedata import normalize

from app.memory_types.base import (
    CardinalityPolicy, ConfidencePolicy, Consumers, MemoryTypeDefaults, bigram_overlap,
    hashed_identity_key,
)

# 可选的常见主题别名，只用于已有 topic_key 的召回匹配，不构成封闭主题枚举；
# 未收录的主题回退到字面/bigram 匹配。
TOPIC_ALIASES = {
    "工作": ("上班", "加班", "老板", "领导", "同事", "公司", "职场", "打工", "实习", "开会", "裁员", "面试"),
    "家庭": ("家里", "家人", "父母", "爸妈", "催婚", "相亲", "结婚", "亲戚", "婆媳", "老家", "我妈", "我爸", "母亲", "父亲"),
    "前任": ("前男友", "前女友", "前夫", "前妻", "初恋", "旧爱"),
    "体检": ("复查", "化验", "检查结果", "体检报告", "看病", "医院"),
    "宠物": ("猫", "狗", "猫咪", "狗狗", "小猫", "小狗", "养猫", "养狗", "猫粮", "狗粮", "猫砂", "毛孩子", "撸猫", "遛狗"),
}

EXTRACTION_CUE = re.compile(
    r"(?:以后|今后|平时|聊天时)?(?:请)?(?:别|不要|不用|不想)(?:再|主动|总|老)?"
    r"(?:提|问|说|聊|管|评价|催|干涉|打断|开玩笑|讲(?:大)?道理"
    r"|拿[^，,。！？!?]{1,12}开玩笑|在[^，,。！？!?]{1,12}(?:哭|难过|生气|伤心)[^，,。！？!?]{0,8}讲(?:大)?道理)"
    r"|不想(?:聊|提|说|听)|别管我|别评价我|别催我"
)


class InteractionBoundaryType(MemoryTypeDefaults):
    type_id = "interaction_boundary"
    display_name = "互动边界"
    value_field = "boundary_value"
    requires_durable_command = True
    cardinality = CardinalityPolicy(storage="multi", selection="multi")
    confidence = ConfidencePolicy(
        support=1.0,
        implicit_contradict=-1.5,
        explicit_contradict=-3.0,
        replace=-3.0,
        decay_mode="exponential",
        half_life_days=633.6,
        cap=7.5,
    )
    consumers = Consumers(main_chat=True)
    extraction_prompt = (
        "任务：只提取 interaction_boundary（用户明确要求对方不要做的行为或不要主动提起的话题）。\n"
        "输出约束：\n"
        "- kind 必须为 \"interaction_boundary\"；payload 只包含 boundary_type、boundary_value，"
        "话题限制时另加 topic_key；最多两项。\n"
        "- boundary_type 只能是 topic_restriction 或 behavior_restriction。\n"
        "- boundary_value 用中文短语；topic_restriction 的 topic_key 为 1 到 16 字的主题词。\n"
        "提取条件：\n"
        "- 只提取长期限制。\n"
        "不要提取：\n"
        "- 本轮临时要求或情绪化拒绝。\n"
    )
    extraction_fields = {
        "payload": {
            "boundary_type": "topic_restriction|behavior_restriction",
            "boundary_value": "中文短语",
            "topic_key": "话题限制时的 1-16 字主题词，其他情况省略",
        },
    }
    extraction_example = {
        "boundary_type": "topic_restriction", "topic_key": "工作", "boundary_value": "工作",
    }
    extraction_max_candidates = 2

    def should_extract(self, text, *, explicit=False, has_history=False):
        return explicit or bool(EXTRACTION_CUE.search(text))

    def normalize_model(self, payload):
        if isinstance(payload, dict):
            payload = dict(payload)
            if payload.get("boundary_type") != "topic_restriction":
                payload.pop("topic_key", None)
            else:
                topic = payload.get("topic_key")
                if isinstance(topic, str):
                    topic = topic.strip()
                    if topic:
                        payload["topic_key"] = topic
                    else:
                        payload.pop("topic_key", None)
        return self.validate_payload(payload)

    def validate_scope(self, payload, scope_key):
        if scope_key != "global":
            from app.contracts import AppError

            raise AppError(422, "INVALID_INPUT", "只有回复篇幅偏好支持场景。")

    def identity_key(self, payload, scope="global"):
        return hashed_identity_key(
            self.type_id, payload["boundary_type"], payload["boundary_value"], scope,
        )

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        from app import memory_repository as memories

        if operation.operation == "set":
            _, changed = memories.write_boundary(db, payload, now, turn_id)
            target = f"interaction_boundary:{payload['boundary_type']}" if changed else None
            if payload["boundary_type"] == "topic_restriction":
                topic = payload.get("topic_key") or "相关"
                reply = f"记下了，{topic}话题由你先提起。"
            else:
                reply = "记下了，我会注意这条互动边界。"
            return changed, target, reply, None
        if operation.operation == "delete":
            if memories.delete_boundaries(
                db, now, subtype=operation.subtype, target=operation.target,
                all_values=operation.all_values,
            ):
                return True, "interaction_boundary", "已取消这条互动边界。", None
            return False, None, "目前没有对应的互动边界。", None
        return False, None, None, None
    recall_priority = 3
    recall_max_items = 5

    def is_fixed_recall(self, row):
        return False

    def topic_mentioned(self, topic, text):
        topic_key = normalize("NFKC", topic).strip()
        normalized = normalize("NFKC", text).casefold()
        if not topic_key:
            return False
        if normalize("NFKC", topic_key).casefold() in normalized:
            return True
        return any(
            normalize("NFKC", alias).casefold() in normalized
            for alias in TOPIC_ALIASES.get(topic_key, ())
        )

    def select_for_recall(self, rows, context):
        scored = []
        for row in rows:
            if row["kind"] != "interaction_boundary":
                continue
            entry = {
                "kind": "interaction_boundary", **row["payload"], "memory_id": row["id"],
                "confidence": row["confidence"], "updated_at": row["updated_at"],
            }
            payload = row["payload"]
            topic = payload.get("topic_key") or payload.get("boundary_value") or ""
            if payload.get("boundary_type") == "topic_restriction":
                mentioned = self.topic_mentioned(topic, context.contextual)
                score = 1.0 if mentioned else 0.30 + 0.20 * bigram_overlap(context.current, topic)
            else:
                score = 0.35 + 0.25 * bigram_overlap(context.current, topic)
            scored.append((entry, score, row))
        scored.sort(
            key=lambda item: (
                item[1], item[2].get("confidence", 0.0), item[2].get("updated_at") or "",
            ),
            reverse=True,
        )
        return [
            (entry, score)
            for entry, score, _ in scored[:self.recall_max_items]
        ]

    def render_recall(self, rows, *, strategy=None):
        lines = []
        for row in rows:
            if row["kind"] != "interaction_boundary":
                continue
            if row.get("boundary_type") == "topic_restriction":
                topic = row.get("topic_key") or row.get("boundary_value") or "该"
                lines.append(f"【互动边界】用户希望「{topic}」话题由自己先提起，作为陪伴参考。")
            else:
                lines.append("【互动边界】" + str(row.get("boundary_value") or "用户有明确的行为边界。"))
        return lines

    def validate_payload(self, payload):
        from app.contracts import AppError
        from app.memory_content import content_permitted

        if not isinstance(payload, dict):
            raise AppError(422, "INVALID_INPUT", "记忆内容格式不正确。")
        subtype = payload.get("boundary_type")
        value = payload.get("boundary_value")
        if subtype not in ("topic_restriction", "behavior_restriction") or not isinstance(value, str):
            raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
        text = value.strip()
        if not 0 < len(text) <= 80 or "\n" in text:
            raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
        if not content_permitted(text):
            raise AppError(422, "MEMORY_UNSUPPORTED", "这类个人信息暂时无法保存。")
        normalized = {"boundary_type": subtype, "boundary_value": text}
        if payload.get("topic_key") is not None:
            topic_key = payload.get("topic_key")
            if not isinstance(topic_key, str) or not 0 < len(topic_key.strip()) <= 20:
                raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
            if subtype == "topic_restriction":
                normalized["topic_key"] = topic_key.strip()
        return normalized

    def selection_for(self, payload):
        return self.cardinality.selection
