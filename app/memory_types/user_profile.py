"""用户画像：性格 / 兴趣 / 风格三维度，多值存储与多值选取。"""

import re

from app.memory_types.base import (
    CardinalityPolicy, ConfidencePolicy, Consumers, MemoryTypeDefaults, bigram_overlap,
)
from app.profile import PROFILE_LABELS, known_profile_label

PROFILE_HEADINGS = {"personality_traits": "性格倾向", "interests": "相关兴趣", "style": "交流风格"}

EXTRACTION_CUE = re.compile(
    r"我(?:自己)?(?:的性格|性格|做事|平时做事|为人|待人|是|属于|比较|平时|通常|容易)"
    r"|我(?:确实|其实|也|还|还是|一直|一向|本来|平时)?(?:很|挺|蛮|比较|偏|有点|非常|特别|很容易|很能|比较能)?"
    r"(?:内向|外向|理性|感性|敏感|慢热|随性|保守|幽默|直接|委婉|体谅|乐观|细心|随和|直率|谨慎|独立|情绪较稳定|情绪稳定)"
    r"|我(?:很|挺|蛮|比较|特别|非常|容易|很能|比较能).{0,6}(?:体谅|理解|共情)"
    r"|我(?:很|挺|蛮|特别|非常|比较)?(?:喜欢(?!你)|不喜欢|热爱|爱(?!你)|痴迷|着迷)"
    r"|我(?:平时|一直|一向|向来|每天|每周|每周末|每个周末|经常|常常|通常|最近一直|最近经常|最近常常)"
    r".{0,16}(?:喜欢(?!你)|不喜欢|热爱|爱(?!你)|痴迷|着迷|迷上|感兴趣|学|练|跑|去|看|听|写|画|玩|养|打|做|追)"
    r"|我(?:最近|最近一阵子|这段时间)?(?:很|挺|比较)?(?:迷上|着迷于?|痴迷于?)"
    r"|我对[^，,。！？!?\n]{1,24}(?:感兴趣|有兴趣|着迷|热爱)"
    r"|我的?爱好(?:是|为|有|包括)"
    r"|说话.{0,4}(?:简洁|简短|详细|直接|委婉|幽默|正式|口语)"
)


def _prompt_labels():
    labels = {key: sorted(values) for key, values in PROFILE_LABELS.items()}
    labels["style"] = sorted(set(labels.get("style", [])) - {"brief", "detailed"})
    return labels


class UserProfileType(MemoryTypeDefaults):
    value_field = "value"
    type_id = "user_profile"
    display_name = "用户画像"
    cardinality = CardinalityPolicy(storage="multi", selection="multi")
    confidence = ConfidencePolicy(
        support=1.0,
        implicit_contradict=-1.0,
        explicit_contradict=-2.0,
        replace=-3.0,
        decay_mode="exponential",
        half_life_days=158.4,
        cap=7.5,
    )
    consumers = Consumers(main_chat=True)
    extraction_prompt = (
        "任务：只提取 user_profile（用户明确自述的稳定性格倾向、长期兴趣、交流风格）。\n"
        "输出约束：\n"
        "- kind 必须为 \"user_profile\"；payload 只包含 dimension 和 value；最多两项。\n"
        "- dimension 只能是 personality_traits、interests、style。\n"
        "- value 必须逐字复制给定英文枚举。\n"
        "维度映射：\n"
        "- personality_traits：内向、外向、敏感、慢热、随性、保守、注重计划、容易体谅等稳定性格。\n"
        "- style：偏理性、说话直接、委婉、幽默、口语化、正式、常用表情（emoji_user）、情感表达丰富或克制。\n"
        "- interests：固定爱好和长期习惯（音乐、健身、跑步、摄影手账、动漫、宠物、编程等）。\n"
        "- 不要把理性、幽默、直接、委婉等表达风格错标成 personality_traits。\n"
        "提取条件：\n"
        "- 只有当用户明确、持续地描述自己时提取。\n"
        "- 固定习惯如每天跑步、每周末健身可视为长期兴趣。\n"
        "不要提取：\n"
        "- 单次活动、今天或最近的情绪、他人评价、假设、已经结束的过去兴趣、偶尔一次的行为。\n"
        "- 没有合适枚举时输出空候选，不要硬套相近标签。\n"
    )
    extraction_fields = {
        "payload": {"dimension": "personality_traits|interests|style", "value": "受控英文枚举"},
        "dimension_enum": _prompt_labels(),
    }
    extraction_example = {"dimension": "personality_traits", "value": "introverted"}
    extraction_max_candidates = 2

    def should_extract(self, text, *, explicit=False, has_history=False):
        return explicit or bool(EXTRACTION_CUE.search(text))

    def normalize_model(self, payload):
        return self.validate_payload(payload)

    def validate_scope(self, payload, scope_key):
        if scope_key != "global":
            from app.contracts import AppError

            raise AppError(422, "INVALID_INPUT", "只有回复篇幅偏好支持场景。")

    def identity_key(self, payload, scope="global"):
        return f"user_profile|{payload['dimension']}|{payload['value']}"


    recall_priority = 2

    def evidence_allowed(self, citations):
        return not any(re.search(r"不喜欢|没兴趣|不感兴趣", quote) for _, quote in citations)

    def is_fixed_recall(self, row):
        return False

    recall_per_dimension = 2

    def select_for_recall(self, profiles, context):
        by_dimension = {}
        for row in profiles:
            dimension, label = row["dimension"], row["label"]
            if dimension == "interests":
                if label not in context.topics:
                    continue
                score = 0.45 + 0.05 * bigram_overlap(context.current, label)
            else:
                display = PROFILE_LABELS.get(dimension, {}).get(label, label)
                in_query = display.casefold() in context.contextual
                score = (
                    0.18 + (0.35 if in_query else 0.0)
                    + 0.10 * bigram_overlap(context.current, display)
                    + 0.02 * min(row.get("confidence", 0.0), 5.0) / 5.0
                )
            entry = {**row, "kind": "profile", "value": label}
            by_dimension.setdefault(dimension, []).append((score, row, entry))
        selected = []
        for dimension in ("personality_traits", "interests", "style"):
            candidates = sorted(
                by_dimension.get(dimension, []),
                key=lambda item: (
                    item[0], item[1].get("confidence", 0.0), item[1].get("updated_at") or "",
                ),
                reverse=True,
            )
            selected.extend(
                (entry, score)
                for score, _, entry in candidates[:self.recall_per_dimension]
            )
        return selected

    def render_recall(self, rows, *, strategy=None):
        lines = []
        for dimension, heading in PROFILE_HEADINGS.items():
            labels = [
                PROFILE_LABELS[dimension][row["value"]]
                for row in rows
                if row["kind"] == "profile" and row["dimension"] == dimension
                and row["value"] in PROFILE_LABELS.get(dimension, {})
            ]
            if labels:
                lines.append(f"已确认的{heading}（按本轮语境酌情使用）：{'、'.join(labels)}")
        if any(row["kind"] == "profile" for row in rows):
            lines.append("画像仅供陪伴参考。以用户本轮的表达为准，避免直接给用户下人格结论。")
        return lines

    def validate_payload(self, payload):
        from app.contracts import AppError

        if not isinstance(payload, dict):
            raise AppError(422, "INVALID_INPUT", "记忆内容格式不正确。")
        if all(isinstance(payload.get(key), str) for key in ("dimension", "value")):
            dimension, value = payload["dimension"], payload["value"]
            if known_profile_label(dimension, value):
                return {"dimension": dimension, "value": value}
        raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")

    def selection_for(self, payload):
        return self.cardinality.selection
