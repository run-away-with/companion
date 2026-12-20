"""提取、确认与渲染共用的记忆内容规则。"""

import re
from unicodedata import normalize

FACT_SUBTYPES = {"nickname", "assistant_name", "general"}
PREFERENCE_SUBTYPES = {
    "strategy_preference", "communication_style", "advice_style", "emotional_support",
}
STRATEGY_VALUES = {"listen", "reflect", "next_step"}
LENGTH_VALUES = {"brief", "detailed"}
BOUNDARY_TYPES = {"topic_restriction", "behavior_restriction"}
OPERATION_VALUES = {"avoid_recording", "allow_recording"}
OPERATION_TARGET_ALIASES = {
    "家人": "家庭", "家庭": "家庭", "家里": "家庭", "我家": "家庭", "家庭成员": "家庭",
    "健康": "健康", "身体": "健康", "身体状况": "健康", "身体情况": "健康",
    "工作": "工作", "职业": "工作", "工作情况": "工作", "工作状况": "工作",
    "爱好": "爱好", "兴趣": "爱好", "兴趣爱好": "爱好", "喜好": "爱好",
    "学习": "学习", "学业": "学习", "学习情况": "学习",
    "称呼": "称呼", "昵称": "称呼", "名字": "称呼",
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


def canonical_operation_target(value: str) -> str:
    text = normalize("NFKC", str(value)).strip().strip("。.!！?？，,；;：:").strip()
    text = re.sub(r"^(?:我的|我)", "", text)
    text = re.sub(r"的?(?:信息|资料|记忆|记录|内容|数据|情况|状况|事情|事)$", "", text).strip()
    text = re.sub(r"^(?:我的|我)", "", text).strip()
    return OPERATION_TARGET_ALIASES.get(text, text)


def payload_value(kind: str, payload: dict) -> str:
    from app.memory_types import get_type

    return payload[get_type(kind).value_field]


def validate_payload(kind: str, payload: dict) -> dict:
    from app.memory_types import get_type

    return get_type(kind).validate_payload(payload)
