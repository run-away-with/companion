"""Content rules shared by extraction, confirmation, and rendering."""

import re
from unicodedata import normalize

from app.contracts import AppError
from app.profile import known_profile_label


# (subtype field, value field, allowed subtype values); personal_fact has only fact_value.
PAYLOAD_TYPES = {
    "companionship_preference": (
        "preference_type", "preference_value",
        {"emotional_support", "communication_style", "advice_style", "companionship_style"},
    ),
    "personal_fact": (None, "fact_value", None),
    "interaction_boundary": (
        "boundary_type", "boundary_value", {"topic_restriction", "behavior_restriction", "privacy_restriction"},
    ),
}
VALUE_FIELDS = {
    "user_profile": "value",
    "companionship_preference": "preference_value",
    "personal_fact": "fact_value",
    "interaction_boundary": "boundary_value",
}
SENSITIVE = re.compile(
    r"密码|验证码|访问令牌|身份证号|银行卡号|病历|我患有|诊断为|家庭住址|宗教信仰|政治立场"
    r"|(?:\d[ -]?){13,19}(?!\d)|\d{17}[\dXx]|(?:api[ _-]?key|access[ _-]?token|password)\s*[:=]"
    r"|(?:搬到|搬去|住在|居住在|家住|地址(?:是|在)?)[^。！？!?\n]{0,20}"
    r"(?:路|街|大道|巷|弄|号|小区|花园|公寓|栋|单元|室|楼)"
    r"|(?:确诊|诊断(?:出|为)?|查出|患了|患有|得了)[^。！？!?\n]{0,12}"
    r"(?:症|病|癌|炎|瘤|障碍|综合征|抑郁|焦虑|发烧|感冒)",
    re.IGNORECASE,
)


def content_permitted(value: str) -> bool:
    return not SENSITIVE.search(normalize("NFKC", value))


def payload_value(kind: str, payload: dict) -> str:
    return payload[VALUE_FIELDS[kind]]


def validate_payload(kind: str, payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise AppError(422, "INVALID_INPUT", "记忆内容格式不正确。")
    if kind == "user_profile":
        if all(isinstance(payload.get(key), str) for key in ("dimension", "value")):
            dimension, value = payload["dimension"], payload["value"]
            if known_profile_label(dimension, value):
                return {"dimension": dimension, "value": value}
        raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
    fields = PAYLOAD_TYPES.get(kind)
    if fields is None:
        raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
    subtype_field, value_field, choices = fields
    value = payload.get(value_field)
    if not isinstance(value, str):
        raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
    text = value.strip()
    subtype = payload.get(subtype_field) if subtype_field else None
    if subtype_field is not None and subtype not in choices:
        raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
    if not 0 < len(text) <= 80 or "\n" in text:
        raise AppError(422, "INVALID_INPUT", "请检查记忆类型和内容。")
    if not content_permitted(text):
        raise AppError(422, "MEMORY_UNSUPPORTED", "这类个人信息暂时无法保存。")
    if subtype_field is None:
        return {value_field: text}
    return {subtype_field: subtype, value_field: text}
