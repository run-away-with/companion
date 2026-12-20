"""记忆类型的协议、策略与注册表（阶段 1）。

类型模块只声明差异：置信度参数、基数策略、消费方、内容校验与选取方式；
公共内核（memory_repository）负责存储、生命周期、置信度计算与审计。
"""

import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, Protocol
from unicodedata import normalize

# 全局统一的可用阈值与 pending 衰减下限（设计文档 6.1，不按类型覆盖）
ACTIVATION_THRESHOLD = 2.5
PENDING_FLOOR = 0.5
# 规则通道正向写入预留的自然天数余量
RULE_MARGIN_DAYS = 31


@dataclass(frozen=True)
class ConfidencePolicy:
    """单个规范类型的置信度参数。"""

    support: float
    implicit_contradict: float
    explicit_contradict: float
    replace: float = -3.0
    decay_mode: Literal["linear", "exponential"] = "linear"
    decay_per_day: float = 0.0
    half_life_days: float = 0.0
    cap: float = 0.0
    pending_floor: float = PENDING_FLOOR

    @property
    def rule_initial(self):
        """规则通道正向写入初值：约 31 天后自然衰减到激活阈值。"""
        if self.decay_mode == "exponential":
            return round(ACTIVATION_THRESHOLD * (2 ** (RULE_MARGIN_DAYS / self.half_life_days)), 2)
        return round(ACTIVATION_THRESHOLD + RULE_MARGIN_DAYS * self.decay_per_day, 2)


@dataclass(frozen=True)
class CardinalityPolicy:
    """两个独立维度：存储允许多少值 / 召回使用时选几个值。"""

    storage: Literal["single", "multi"] = "multi"
    selection: Literal["single", "multi"] = "multi"
    slot_scope: Literal["global", "scoped"] = "global"
    tie_break: tuple[str, ...] = ("confidence", "updated_at", "created_at")


@dataclass(frozen=True)
class Consumers:
    main_chat: bool = True
    strategy_route: bool = False
    background_extraction: bool = False


@dataclass(frozen=True)
class MemoryProposal:
    """模型/手工通道提交给内核的统一提案（阶段 1 定义，阶段 4 全面启用）。"""

    type_id: str
    subtype: str | None
    payload: dict
    evidence: list[tuple[str, str]]
    channel: Literal["rule", "model", "manual"]
    relation: Literal["new", "support", "contradict", "replace", "delete"]
    strength: Literal["implicit", "explicit"] = "implicit"
    scope_key: str | None = None
    target_ref: str | None = None
    turn_id: str | None = None


@dataclass(frozen=True)
class RuleOperation:
    """规则通道统一输出：类型、操作与结构化内容；参数只由内核和类型模块解释。"""

    type_id: str
    operation: Literal["set", "delete", "expire", "clarify"]
    payload: dict | None = None
    subtype: str | None = None
    scope_key: str | None = "global"
    target: str | None = None
    all_values: bool = False
    replace_current: bool = False


@dataclass(frozen=True)
class RecallContext:
    """主对话召回的统一上下文；各类型用同一份输入做筛选、评分与渲染。"""

    session_id: str
    scope: str | None
    topics: frozenset[str]
    current: str
    contextual: str
    current_length: bool = False


def normalize_identity_value(value):
    return " ".join(re.sub(r"[A-Z]", lambda letter: letter[0].lower(),
                           normalize("NFKC", value)).strip().strip("。.!！?？，,；;：:").split())


def hashed_identity_key(type_id, subtype, value, scope="global"):
    digest = sha256(normalize_identity_value(value).encode()).hexdigest()
    return f"{type_id}|{subtype}|{scope}|{digest}"


CURRENT_TURN_ONLY = re.compile(r"^(?:我)?(?:这次|这轮|本轮|就今天|今天|今晚|暂时)")
DURABLE_COMMAND = re.compile(r"以后|今后|往后|长期|从现在起")


def durable_command_ok(text, citations):
    current_quote = citations[0][1]
    temporary = (CURRENT_TURN_ONLY.match(current_quote.strip())
                 or CURRENT_TURN_ONLY.match(text.strip()))
    durable = DURABLE_COMMAND.search(current_quote) or DURABLE_COMMAND.search(text)
    return not (temporary and not durable)


class MemoryTypeDefaults:
    requires_durable_command = False

    def normalize_model(self, payload):
        return self.validate_payload(payload)

    def validate_scope(self, payload, scope_key):
        if scope_key != "global":
            from app.contracts import AppError

            raise AppError(422, "INVALID_INPUT", "只有回复篇幅偏好支持场景。")

    def evidence_allowed(self, citations):
        return True

    def candidate_scope(self, payload, text, citations, *, target_id=None, existing_scopes=None):
        return "global"

    def apply_rule_action(self, db, operation, now, turn_id, *, payload=None):
        return False, None, None, None


RECALL_STOP_CHARS = set("我的你他她它在是有和了吗呢吧啊就都也很还要说聊想这那个")

# 高频通用词不应单独构成“相关”：例如“准备研究生复试”与“准备日语考试”只有通用词“准备”重合。
# 顺序按长度优先，避免短词先替换破坏长词。
RECALL_GENERIC_WORDS = tuple(sorted({
    "准备", "喜欢", "最近", "今天", "明天", "觉得", "知道", "想要", "希望", "可以",
    "一个", "一下", "什么", "怎么", "时候", "现在", "已经", "还是", "然后", "因为",
    "所以", "但是", "如果", "真的", "告诉", "不是", "没有", "就是", "有点", "比较",
    "感觉", "东西", "事情", "帮忙", "帮我", "看看", "适合", "应该", "需要", "打算",
    "正在", "开始", "继续", "一直", "平时", "经常", "周末", "每天", "以后",
    "之前", "以前", "刚才", "前面", "提到", "提过", "说过", "我说", "还记得", "记得",
    "多少", "哪个", "哪里", "我们", "你们", "他们", "我的", "你的", "他的", "项目",
}, key=len, reverse=True))


def bigram_overlap(left, right):
    left, right = (re.sub(r"[\W_]+", "", normalize("NFKC", text).casefold()) for text in (left, right))
    a = set(zip(left, left[1:]))
    b = set(zip(right, right[1:]))
    return len(a & b) / len(a | b) if a and b else 0.0


def recall_content(text):
    """去掉停用字、通用词与标点后的检索内容，避免通用词制造单 bigram 误召回。"""
    value = normalize("NFKC", text or "").casefold()
    for word in RECALL_GENERIC_WORDS:
        value = value.replace(word, " ")
    return "".join(
        char for char in value if char.isalnum() and char not in RECALL_STOP_CHARS
    )


def recall_relevance(value, terms, context):
    """按词项命中、字符覆盖率与 bigram 覆盖计算统一相关性特征。"""
    terms = {term.casefold() for term in terms if len(term) > 1}
    terms.add(normalize("NFKC", value).casefold())
    matched = [term for term in terms if term in context.contextual]
    keywords = any(term in context.current for term in matched)
    context_match = bool(matched) and not keywords and context.contextual != context.current
    value_text = recall_content(value)
    query_text = recall_content(context.contextual)
    value_chars = set(value_text)
    query_chars = set(query_text)
    shared_chars = value_chars & query_chars
    char_match = (
        len(shared_chars) / len(value_chars | query_chars)
        if value_chars and query_chars else 0.0
    )
    char_coverage = len(shared_chars) / len(query_chars) if query_chars else 0.0
    value_bg = set(zip(value_text, value_text[1:]))
    query_bg = set(zip(query_text, query_text[1:]))
    shared_bg = value_bg & query_bg
    bigram = len(shared_bg) / len(value_bg | query_bg) if value_bg and query_bg else 0.0
    bigram_coverage = (
        len(shared_bg) / min(len(value_bg), len(query_bg))
        if value_bg and query_bg else 0.0
    )
    return {
        "matched": matched,
        "keywords": keywords,
        "context": context_match,
        "char_match": char_match,
        "char_coverage": char_coverage,
        "bigram": bigram,
        "bigram_coverage": bigram_coverage,
        "shared_bigrams": len(shared_bg),
    }


class MemoryType(Protocol):
    type_id: str
    display_name: str
    value_field: str
    requires_durable_command: bool
    cardinality: CardinalityPolicy
    confidence: ConfidencePolicy
    consumers: Consumers

    def validate_payload(self, payload: dict) -> dict: ...

    def validate_scope(self, payload: dict, scope_key: str) -> None: ...

    def evidence_allowed(self, citations) -> bool: ...

    def candidate_scope(self, payload: dict, text: str, citations, *, target_id=None, existing_scopes=None) -> str | None: ...

    def identity_key(self, payload: dict, scope: str = "global") -> str: ...

    def apply_rule_action(self, db, operation, now, turn_id, *, payload: dict | None = None): ...

    def selection_for(self, payload: dict) -> Literal["single", "multi"]: ...

    def select_for_recall(self, *args, **kwargs): ...


MEMORY_TYPES: dict[str, MemoryType] = {}


def register_type(memory_type: MemoryType) -> None:
    if memory_type.type_id in MEMORY_TYPES:
        raise ValueError(f"duplicate memory type: {memory_type.type_id}")
    MEMORY_TYPES[memory_type.type_id] = memory_type


def get_type(type_id: str) -> MemoryType:
    try:
        return MEMORY_TYPES[type_id]
    except KeyError as exc:
        raise ValueError(f"unknown memory type: {type_id}") from exc


def registered_type_ids():
    return tuple(MEMORY_TYPES)
