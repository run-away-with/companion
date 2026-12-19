"""Authoritative deterministic rule-chain parser for memory operations.

Sections:
- explicit memory extraction (MemoryEdits / parse_rule_memory)
- scoped reply length / boundary / compound helpers
- clause-level lifecycle state machine (set / delete / expire / clarify)
- special control operations (privacy block/allow, clarify, profile, expire, boundary)

No database access lives here; repository/state transitions stay in memory_repository.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Literal

from app.contracts import LengthPreference, PreferenceChange

FactKind = Literal["nickname", "exam", "pet_name", "work_topic_boundary"]
FACT_NAMES = {
    "nickname": "称呼", "exam": "备考", "pet_name": "宠物名",
    "work_topic_boundary": "工作话题边界",
}
FACT_VALUE = re.compile(r"[\u3400-\u9fffA-Za-z0-9·]{1,16}")
WORK_TOPIC = re.compile(r"工作|上班|加班|公司|单位|主管|领导|同事|客户|项目|职场|季度排期")
AVOIDS_WORK = re.compile(r"(?:别|不想|不(?:用|要)|先不|不聊)(?:主动|跟我|谈|聊|提|问|说|讲|我的|我|起){0,5}工作")
FACT_TOPICS = {
    "exam": re.compile(r"备考|复习|考试|考证|刷题|看书|准备考"),
    "pet_name": re.compile(r"宠物|猫|狗|小动物"),
}

QUOTED = re.compile(r"“[^”]*”|「[^」]*」|『[^』]*』|\"[^\"]*\"")
CLAUSE = re.compile(r"([，,。；;！!？?：:\n]+)")
SENTENCE = re.compile(r"[。；;！!？?\n]+")
TEMPORARY = re.compile(r"只限|仅限|就今晚|就今天|这次(?:先|只|别|不要)?|这轮|本轮|今晚|今天|刚才|临时|上次")
STRONG_TEMPORARY = re.compile(r"只限|仅限|就今晚|就今天|这次|这轮|本轮|今晚|今天|临时")
CONDITIONAL = re.compile(r"^(?:如果|假如|假设|要是|比如|例如)|如果.{0,20}就")
REPORTED = re.compile(
    r"(?:同事|朋友|同学|室友|导师|他|她|书里|角色|别人|有人|那人|人家)"
    r"(?:(?:跟我)?(?:说|讲)|告诉我|让我|希望|要求|提到)"
    r"|(?:听|据)(?:别人|同事|朋友|同学|他说|人说)"
)
WITHDRAW = re.compile(r"算了|撤回|别记(?:这个|这条|了)?|不要记(?:这个|这条|了)?|当我没说")
QUESTION = re.compile(r"[?？]$|(?:吗|么|呢)[。！!？?]*$")
AUTHORIZE = re.compile(
    r"(?:你)?(?:帮我|请|麻烦)?(?:长期)?(?:记住|记一下|记下来|记下|记着|记好|记得)"
    r"(?:啊|吧|就行|就好|这件事|这个|这条)?"
)
AUTH_CLAUSE = re.compile(
    r"^(?:你)?(?:帮我|请|麻烦)?(?:长期)?(?:记住|记一下|记下来|记下|记着|记好|记得)"
    r"(?:(?:这个|这条|这件事)?(?:昵称|称呼|名字|信息|偏好|内容)?)?(?:啊|吧|就行|就好)?$"
)
LASTING = re.compile(r"以后|今后|往后|长期|从现在起|下次起|下次|之后|往后")
LASTING_PREFIX = re.compile(r"^(?:以后|今后|往后|长期|从现在起|下次起|下次|之后)(?:请|你)?")
CONNECTOR = re.compile(r"^(?:还有|另外|而且|还要|也|顺便|对了|然后|并且)\s*")
PREFACE_AUTH = re.compile(r"我.{0,12}的时候你(?:请)?(?:长期)?记住")
FILLER = re.compile(
    r"^(?:我听着|这样感觉会自然一点|这样|感觉会自然一点|就行|就好|吧|啊|呢|呀|啦|"
    r"这是我的偏好|就是我的偏好|我的偏好|谢谢|好的|行)$"
)
SCOPE_CUES = {
    "technical": re.compile(r"技术|代码|编程|调试|程序|函数|数据库|脚本|写代码|讨论代码"),
    "emotional_support": re.compile(r"难过|倾诉|伤心|吐槽|心情不好|难受|烦心"),
}
BRIEF_CUES = re.compile(
    r"简短|简洁|简单点|简单说|短一点|短点|短一些|别太长|别写太长|不要太长|别太啰嗦|别啰嗦|"
    r"少说一点|少说点|少讲点|少解释|少说话|说简单点|别一长串|别展开|精简"
)
DETAILED_CUES = re.compile(
    r"详细|细致|说细点|讲细点|多讲一点|多讲点|多说一点|多说点|多解释|"
    r"展开(?:说|讲)?|具体一点|具体点|写长点|长一点"
)
SCOPED_DETAILED = re.compile(
    r"详细|细致|多讲|多说|多解释|展开|多聊|多一点|长一点|具体"
)
SCOPED_BRIEF = re.compile(
    r"简短|简洁|简单|短一点|短点|短一些|少说|少讲|少解释|少说话|少一点|别太长|别啰嗦|别展开"
)
DELETE_PREFIX = re.compile(r"(?:请)?(?:把.{1,60}(?:删掉|删除|忘掉|忘记)(?:吧)?|(?:删除|忘掉|忘记).+)")
REMOVE_OBJECT = re.compile(
    r"(?:请)?(?:(?:删除|忘掉|忘记)(?P<leading>.+)|把(?P<wrapped>.+?)(?:删掉|删除|忘掉|忘记))(?:吧)?"
)
DELETE_SCOPES = (
    re.compile(r"(?:长期)?陪伴偏好(?:记忆|信息)?"),
    re.compile(r"(?:长期)?(?:回复)?篇幅偏好(?:记忆|信息)?"),
    re.compile(r"画像|用户画像|个人事实"),
)
SAVED_PREFIX = re.compile(r"^(?:(?:我)?(?:之前|刚才)?(?:保存|记下|记住|记)的|(?:我|之前|刚才)的)")
FACT_OBJECTS = {
    "nickname": re.compile(r"(?:长期)?(?:昵称|称呼|名字)(?:记忆|信息)?"),
    "exam": re.compile(r"(?:备考|考试|考试名称|考(?:注会|研|公))(?:记忆|信息)?"),
    "pet_name": re.compile(r"(?:宠物名|猫名|狗名|(?:猫咪?|狗狗?|宠物)的?名字)(?:记忆|信息)?"),
    "work_topic_boundary": re.compile(r"(?:工作话题|话题边界|工作边界|工作话题边界)(?:记忆|信息)?"),
}
NICK_BAD = re.compile(r"起床|迟到|一起|过来|吃饭|上班|回家|早点|别|不要|快|我|你|他|她|着|了|过")
NICK_RENAME = re.compile(r"别再用原名|直接叫我|改叫我|把.*名字改成|昵称定成|称呼定成")
NICK_PATTERNS = (
    re.compile(r"都用(?P<value>.+?)(?:来称呼我|来叫我|来叫)"),
    re.compile(r"(?:我们|咱们)?(?:聊天|对话|说话)(?:时|的时候)?(?:就)?叫(?P<value>.+)"),
    re.compile(r"(?:叫我|称呼我|喊我)(?P<value>.+)"),
    re.compile(r"(?:(?:我的|我)(?:昵称|称呼|名字)|(?:昵称|称呼))(?:定成|改成|是|叫)(?P<value>.+)"),
    re.compile(r"(?:把)?(?:我的)?名字改成(?P<value>.+)"),
    re.compile(r"我叫(?P<value>.+)"),
)
EXAM_VERB = re.compile(
    r"(?:最近|正在|目前|还在|接下来|一直|打算)?(?:在)?(?:准备|备考|备战|要考|考)(?P<value>.+)"
)
EXAM_EXCLUDE = re.compile(r"^(?:虑|察|勤|完|试|砸|过|上|下)|考虑|换工作|时间|日期|结束|失败")
EXAM_PARTICLES = re.compile(r"(?:考试|的事了|的事|了|啦|吧|啊|呢)$")
PET_PATTERNS = (
    re.compile(
        r"(?:我家|我的|我养的|家养的)?(?:宠物|猫咪?|小猫|狗狗?|小狗)"
        r"(?:的)?(?:名字)?(?:改叫|改成|定成|名叫|名字是|名字叫|叫)(?P<value>.+)"
    ),
    re.compile(r"叫它(?P<value>.+)"),
)
PET_BAD = re.compile(r"了一声|了起来|起来|出声|醒了|走了|来了|得|属|朋友|同事|别人|同学|家")
PET_PARTICLES = re.compile(r"(?:了|啦|吧|啊|呢|呀|哦|嘛)$")


@dataclass
class MemoryEdits:
    facts: dict[FactKind, str | None] = field(default_factory=dict)
    strategy: PreferenceChange | None = None
    length: LengthPreference | None = None
    withdraw_only: bool = False
    expected_strategy_version: tuple[str, str] | None = None
    remaining_text: str = ""


def _val(value: str) -> str:
    return value.strip().rstrip("。！!？?，,；;：:").strip()


def _strip_connectors(part: str) -> str:
    part = CONNECTOR.sub("", part.strip()).strip()
    return part


def _strip_authorization(part: str) -> str:
    part = _strip_connectors(part).lstrip()
    part = PREFACE_AUTH.sub("", part).strip()
    match = AUTHORIZE.match(part)
    if match and not re.search(r"(?:别|不要|不用|不许|不想)$", part[:match.start()].strip()):
        part = part[match.end():].lstrip("，,：: ")
    return part


def _sentence_authorized(sentence: str) -> bool:
    if QUESTION.search(sentence.rstrip()):
        return False
    for part in CLAUSE.split(sentence)[::2]:
        candidate = _strip_connectors(part)
        stripped = LASTING_PREFIX.sub("", candidate).strip()
        if (AUTH_CLAUSE.fullmatch(stripped) or AUTH_CLAUSE.fullmatch(candidate)
                or PREFACE_AUTH.fullmatch(candidate)):
            return True
        match = AUTHORIZE.match(stripped)
        if match and not re.search(r"(?:别|不要|不用|不许|不想)$", stripped[:match.start()].strip()):
            return True
    return False


def _sentence_blocked(sentence: str) -> bool:
    return bool(
        CONDITIONAL.search(sentence)
        or REPORTED.search(sentence)
        or WITHDRAW.search(sentence)
        or QUESTION.search(sentence.rstrip())
    )


def _active_sentence(sentence: str) -> bool:
    return bool(LASTING.search(sentence) or _sentence_authorized(sentence))


def _normalize_nickname(value: str) -> str | None:
    value = _val(value)
    value = re.sub(r"(?:就行|就好|吧|啊|呢|呀|啦|哦|嘛|这样|来叫|来称呼我)+$", "", value).strip()
    if not (1 <= len(value) <= 8) or not FACT_VALUE.fullmatch(value) or NICK_BAD.search(value):
        return None
    return value


def _extract_nickname(part: str) -> str | None:
    if re.search(r"(?:别|不要|不用|不许|不想|别再|别老|别总|不能)(?:那么|这样|这么)?(?:叫|喊|称呼)我", part):
        return None
    if re.search(r"(?:朋友|同事|同学|室友|导师|他|她|别人|有人|人家|家人|姐姐|哥哥|弟弟|妹妹)"
                 r".{0,8}(?:叫|喊|称呼)我", part):
        return None
    for pattern in NICK_PATTERNS:
        match = pattern.search(part)
        if not match:
            continue
        value = _normalize_nickname(match["value"])
        if value:
            return value
    return None


def _normalize_exam(value: str) -> str | None:
    value = _val(value)
    value = EXAM_PARTICLES.sub("", value).strip()
    value = re.sub(r"^(?:一?门|的)", "", value).strip()
    if not value or not FACT_VALUE.fullmatch(value) or EXAM_EXCLUDE.search(value):
        return None
    if value in ("研", "公", "编", "博"):
        value = "考" + value
    elif value.startswith("考") and len(value) > 2:
        value = value[1:]
    elif value.startswith("考") and len(value) == 2 and value[1] not in "研公编博":
        value = value[1:]
    if len(value) < 1 or not FACT_VALUE.fullmatch(value):
        return None
    return value


def _extract_exam(part: str) -> str | None:
    match = EXAM_VERB.search(part)
    if not match:
        return None
    return _normalize_exam(match["value"])


def _normalize_pet_name(value: str) -> str | None:
    value = _val(value)
    value = PET_PARTICLES.sub("", value).strip()
    if not (1 <= len(value) <= 8) or not FACT_VALUE.fullmatch(value) or PET_BAD.search(value):
        return None
    return value


def _extract_pet_name(part: str, *, sentence: str = "") -> str | None:
    for pattern in PET_PATTERNS:
        match = pattern.search(part)
        if not match:
            continue
        if pattern is PET_PATTERNS[1] and not re.search(r"宠物|猫|狗|小动物", sentence or part):
            continue
        value = _normalize_pet_name(match["value"])
        if value:
            return value
    return None


def match_fact_input(text: str) -> tuple[FactKind, str] | None:
    """Normalize an explicitly stated fact (used when linking pending evidence)."""
    cleaned = text.strip().rstrip("。！!？?")
    for part in re.split(r"[，,；;。！!？?\n]+", cleaned):
        part = part.strip()
        if not part:
            continue
        if not CONDITIONAL.search(part) and not REPORTED.search(part):
            value = _extract_nickname(part)
            if value:
                return "nickname", value
            value = _extract_pet_name(part)
            if value:
                return "pet_name", value
        value = _extract_exam(part)
        if value:
            return "exam", value
    return None


# ---------------------------------------------------------------------------
# Work / family topic boundaries
# ---------------------------------------------------------------------------

WORK_SAFE_CUE = re.compile(
    r"(?:别|不要|不用|不想|不许|不需要|不愿|不聊)(?:再|主动|老|总|自己|你|我|替我|去|来|跟我|把重心)*"
    r"(?:问|提(?:起)?|聊|谈|说|管|关心|打听|挖|碰|猜)"
    r"|别把重心放到.{0,6}(?:工作|上班)"
    r"|(?:工作|上班|加班).{0,8}(?:的事|话题|相关的事).{0,10}(?:不用|别|不要|不想)"
    r"|别再(?:那样|这样)"
)
WORK_NOUN = re.compile(r"工作|上班|加班|职场|工作的事|工作相关|工作话题|工作上的事")
FAMILY_NOUN = re.compile(r"家庭|家里|家人|家庭背景|家庭情况|家里的事|家里情况")
FAMILY_CUE = re.compile(
    r"(?:别|不要|不用|不想|不许|不需要|不愿|不聊)(?:再|主动|让|你|我|替我|去|来|跟我)*"
    r"(?:问|提(?:起)?|聊|谈|说|管|关心|打听|猜|碰)"
)
BOUNDARY_FILLER = re.compile(
    r"^(?:你)?(?:请|麻烦)?(?:记住|记一下)?(?:就行|就好|吧|啊|呢|了)?$"
    r"|^(?:以后|今后|请|记住|请记住|你记住|你记住就行|关于|还有|另外)$"
    r"|^(?:也?不用|别用)(?:替我)?(?:猜|问|管|打听).*$"
    r"|^我(?:明确)?(?:不想|不愿意|不希望|不会).*$"
    r"|^我(?:一般)?(?:也)?(?:不|不想|不愿).*$"
)
BOUNDARY_NEGATION = re.compile(r"别|不要|不用|不想|不许|不需要|不愿|不聊")


def _boundary_sentence(sentence: str, noun: re.Pattern[str], cue: re.Pattern[str]) -> bool:
    if not noun.search(sentence) or not cue.search(sentence):
        return False
    if STRONG_TEMPORARY.search(sentence) or _sentence_blocked(sentence):
        return False
    clauses = [piece.strip() for piece in re.split(r"[，,]+", QUOTED.sub("", sentence)) if piece.strip()]
    return all(
        noun.search(part) or BOUNDARY_FILLER.fullmatch(part)
        or (cue.search(part) and not WORK_NOUN.search(part))
        for part in clauses
    )


def _detect_work_boundary(sentence: str) -> bool:
    if not WORK_NOUN.search(sentence) or not WORK_SAFE_CUE.search(sentence):
        return False
    if STRONG_TEMPORARY.search(sentence) or _sentence_blocked(sentence):
        return False
    return True


def match_work_family_boundary(text: str) -> bool:
    command = QUOTED.sub("", str(text)).strip().rstrip("。！!.")
    if not command or not WORK_NOUN.search(command) or not FAMILY_NOUN.search(command):
        return False
    if not WORK_SAFE_CUE.search(command) or not FAMILY_CUE.search(command):
        return False
    if STRONG_TEMPORARY.search(command) or _sentence_blocked(command):
        return False
    return True


def parse_work_scoped_combination(text: str) -> list[tuple[str, str]] | None:
    command = QUOTED.sub("", str(text)).strip().rstrip("。！!.")
    if not command:
        return None
    sentences = [part.strip() for part in SENTENCE.split(command) if part.strip()]
    if len(sentences) < 2:
        return None
    scoped: list[tuple[str, str]] = []
    work_sentences = 0
    for sentence in sentences:
        if _detect_work_boundary(sentence):
            work_sentences += 1
            continue
        items = parse_scoped_length(sentence)
        if items:
            scoped.extend(items)
            continue
        return None
    if not work_sentences or not scoped:
        return None
    deduped: list[tuple[str, str]] = []
    for item in scoped:
        if item not in deduped:
            deduped.append(item)
    return deduped


def match_family_boundary(text: str) -> bool:
    command = QUOTED.sub("", str(text)).strip().rstrip("。！!.")
    if not command or STRONG_TEMPORARY.search(command):
        return False
    sentences = [part.strip() for part in SENTENCE.split(command) if part.strip()]
    if not sentences:
        return False
    return all(_boundary_sentence(sentence, FAMILY_NOUN, FAMILY_CUE) for sentence in sentences)


# ---------------------------------------------------------------------------
# Scoped reply length
# ---------------------------------------------------------------------------

def _is_scoped_authorized(sentence: str) -> bool:
    if STRONG_TEMPORARY.search(sentence):
        return False
    return bool(LASTING.search(sentence) or AUTHORIZE.search(sentence))


def _scoped_length_in_clause(clause: str) -> str | None:
    if SCOPED_BRIEF.search(clause):
        return "brief"
    if SCOPED_DETAILED.search(clause):
        return "detailed"
    return None


def parse_scoped_length(text: str) -> list[tuple[str, str]]:
    command = QUOTED.sub("", str(text)).strip().rstrip("。！!.")
    if not command or not _is_scoped_authorized(command):
        return []
    if CONDITIONAL.search(command) or REPORTED.search(command) or WITHDRAW.search(command):
        return []
    if QUESTION.search(command):
        return []
    items: list[tuple[str, str]] = []
    consumed_all = True
    for sentence in [part.strip() for part in SENTENCE.split(command) if part.strip()]:
        if STRONG_TEMPORARY.search(sentence) or _sentence_blocked(sentence):
            consumed_all = False
            break
        current_scope = None
        for raw in re.split(r"[，,：:]+", sentence):
            clause = _strip_connectors(raw)
            if not clause:
                continue
            scope = next((name for name, pattern in SCOPE_CUES.items() if pattern.search(clause)), None)
            length = _scoped_length_in_clause(clause)
            if scope and not length and AUTH_CLAUSE.fullmatch(clause):
                continue
            if scope:
                current_scope = scope
            if length and current_scope:
                items.append((current_scope, length))
                continue
            if scope or AUTH_CLAUSE.fullmatch(clause) or FILLER.fullmatch(clause):
                continue
            if AUTH_CLAUSE.fullmatch(clause.replace("：", "")) or re.fullmatch(r"(?:你)?(?:长期)?记住", clause):
                continue
            consumed_all = False
            break
        if not consumed_all:
            break
    if not consumed_all:
        return []
    deduped: list[tuple[str, str]] = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped


# ---------------------------------------------------------------------------
# Compound memory edits
# ---------------------------------------------------------------------------

def _is_auth_only(clause: str) -> bool:
    return bool(AUTH_CLAUSE.fullmatch(clause) or PREFACE_AUTH.fullmatch(clause))


def parse_rule_memory(
    text: str,
    length_command: Callable[[str], LengthPreference | None] | None = None,
    preference_command: Callable[[str], PreferenceChange | None] | None = None,
) -> MemoryEdits:
    text = QUOTED.sub("（引述）", str(text))
    if REPORTED.search(text):
        return MemoryEdits()
    segments = CLAUSE.split(text)
    parts = segments[0::2]
    delimiters = segments[1::2]
    used = [False] * len(parts)
    pending: dict[str, object] = {}
    fact_pending: list[tuple[str, str | None]] = []
    authorized = False
    strategy_authorized = False
    withdrew = False
    scope_start = 0

    # Group clause indices by sentence so trailing authorization can apply backwards.
    sentence_groups: list[list[int]] = []
    current_group: list[int] = []
    for index in range(len(parts)):
        current_group.append(index)
        delimiter = delimiters[index] if index < len(delimiters) else ""
        if any(mark in delimiter for mark in "。；;！!？?\n"):
            sentence_groups.append(current_group)
            current_group = []
    if current_group:
        sentence_groups.append(current_group)
    sentence_auth_flags = []
    for group in sentence_groups:
        sentence_text = "".join(
            parts[index] + (delimiters[index] if index < len(delimiters) else "") for index in group
        ).strip()
        sentence_auth_flags.append(_sentence_authorized(sentence_text))
    index_to_sentence = {}
    for number, group in enumerate(sentence_groups):
        for index in group:
            index_to_sentence[index] = number
    work_boundary_sentences = set()
    for number, group in enumerate(sentence_groups):
        sentence_text = "".join(
            parts[index] + (delimiters[index] if index < len(delimiters) else "") for index in group
        ).strip()
        if not _detect_work_boundary(sentence_text):
            continue
        work_boundary_sentences.add(number)
        fact_pending.append(("work_topic_boundary", "1"))
        for index in group:
            clause = _strip_connectors(parts[index])
            if not clause:
                continue
            if (WORK_NOUN.search(clause) or WORK_SAFE_CUE.search(clause) or _is_auth_only(clause)
                    or FILLER.fullmatch(clause) or TEMPORARY.search(clause)
                    or re.search(r"后来|之前|听出来|不舒服|不愿意|不想聊", clause)
                    or re.match(r"^(?:以后|今后|请)", clause)):
                used[index] = True

    for part_index, piece in enumerate(parts):
        sentence_number = index_to_sentence[part_index]
        sentence_auth = sentence_auth_flags[sentence_number]
        delimiter = delimiters[part_index - 1] if part_index else ""
        if part_index and any(mark in delimiter for mark in "。；;！!？?\n"):
            authorized = False
            strategy_authorized = False
        part = _strip_connectors(piece)
        if not part:
            continue
        if part.startswith(("如果", "假如", "比如", "例如", "假设", "请勿", "千万别")):
            used[part_index] = True
            authorized = strategy_authorized = False
            scope_start = len(fact_pending)
            continue
        if WITHDRAW.match(part):
            used[part_index] = True
            if len(fact_pending) > scope_start and fact_pending[-1][1] is not None:
                fact_pending.pop()
                withdrew = True
            elif pending:
                pending.clear()
                withdrew = True
            authorized = strategy_authorized = False
            continue
        if TEMPORARY.search(part):
            used[part_index] = True
            authorized = strategy_authorized = False
            continue
        if REPORTED.search(part) or QUESTION.search(part.rstrip()):
            used[part_index] = True
            authorized = strategy_authorized = False
            continue
        if FILLER.fullmatch(part):
            used[part_index] = True
            continue

        # Authorization-only clauses authorize the whole sentence (including trailing "请记住").
        if _is_auth_only(part):
            used[part_index] = True
            authorized = strategy_authorized = True
            continue
        if sentence_auth:
            authorized = True
        lead = AUTHORIZE.match(part)
        if lead and not re.search(r"(?:别|不要|不用|不许|不想)$", part[:lead.start()].strip()):
            used[part_index] = True
            scope_start = len(fact_pending)
            authorized = True
            part = part[lead.end():].lstrip("，,：: ")
            if not part:
                continue

        # Callers' whole-clause command matchers keep existing exact phrasing support.
        length = length_command(part) if length_command else None
        if length is not None:
            used[part_index] = True
            scope_start = len(fact_pending)
            if LASTING.search(part) or re.match(r"^(?:以后|今后|长期|从现在起|下次起|下次)", part):
                strategy_authorized = True
            pending["length"] = length
            continue
        preference = preference_command(part) if preference_command else None
        if preference in ("listen", "reflect", "next_step", "forget"):
            used[part_index] = True
            if not authorized and not strategy_authorized:
                scope_start = len(fact_pending)
            if LASTING.search(part) or re.match(r"^(?:以后|今后|长期|从现在起|下次起|下次)", part):
                strategy_authorized = True
            pending["strategy"] = preference
            continue

        # Deletion commands for the saved slots.
        if DELETE_PREFIX.fullmatch(part):
            used[part_index] = True
            removal = REMOVE_OBJECT.fullmatch(part)
            if removal:
                target = (removal["leading"] or removal["wrapped"]).removesuffix("吧")
                target = SAVED_PREFIX.sub("", target)
                for kind, pattern in FACT_OBJECTS.items():
                    if pattern.fullmatch(target):
                        fact_pending.append((kind, None))
            authorized = strategy_authorized = False
            scope_start = len(fact_pending)
            continue

        lasting = bool(LASTING.search(part))
        active = authorized or sentence_auth or lasting or strategy_authorized

        sentence_text = "".join(
            parts[index] + (delimiters[index] if index < len(delimiters) else "")
            for index in sentence_groups[index_to_sentence[part_index]]
        ).strip()

        # Facts: nickname / exam / pet_name.
        nickname = _extract_nickname(part)
        if nickname and (active or NICK_RENAME.search(part)):
            used[part_index] = True
            scope_start = len(fact_pending)
            if lasting:
                strategy_authorized = True
            fact_pending.append(("nickname", nickname))
            continue
        if authorized or sentence_auth:
            pet = _extract_pet_name(part, sentence=sentence_text)
            if pet:
                used[part_index] = True
                fact_pending.append(("pet_name", pet))
                continue
            exam = _extract_exam(part)
            if exam:
                used[part_index] = True
                fact_pending.append(("exam", exam))
                continue

        # Reply length (global). Scoped sentences are handled by parse_scoped_length.
        if _active_sentence(sentence_text) or active:
            if not any(pattern.search(sentence_text) for pattern in SCOPE_CUES.values()):
                if BRIEF_CUES.search(part):
                    used[part_index] = True
                    if lasting or re.match(r"^(?:以后|今后|长期|从现在起|下次起|下次)", part):
                        strategy_authorized = True
                    pending["length"] = "brief"
                    continue
                if DETAILED_CUES.search(part):
                    used[part_index] = True
                    if lasting or re.match(r"^(?:以后|今后|长期|从现在起|下次起|下次)", part):
                        strategy_authorized = True
                    pending["length"] = "detailed"
                    continue

        if re.match(r"^(?:以后|今后|长期|从现在起|下次起|下次)", part):
            if not strategy_authorized and not authorized:
                scope_start = len(fact_pending)
            strategy_authorized = True

        # Preferred strategy cues.
        strategy = _match_strategy(part)
        if strategy and (active or strategy_authorized):
            used[part_index] = True
            pending["strategy"] = strategy[0]
            strategy_authorized = False
            continue

    facts: dict[FactKind, str | None] = {}
    for kind, value in fact_pending:
        facts[kind] = value
    strategy = pending.pop("strategy", None)
    length = pending.pop("length", None)
    remainder = ""
    if facts or strategy or length:
        unused = [index for index, piece in enumerate(parts) if not used[index] and piece.strip()]
        if unused:
            chunks = []
            previous = None
            for index in unused:
                if previous is not None:
                    separator = delimiters[previous].strip() if previous < len(delimiters) else ""
                    chunks.append(separator or " ")
                chunks.append(parts[index].strip())
                previous = index
            remainder = "".join(chunks).strip()
    return MemoryEdits(
        facts=facts, strategy=strategy, length=length,
        withdraw_only=withdrew and not facts and not strategy and not length,
        remaining_text=remainder,
    )


STRATEGY_CUES: dict[str, tuple[re.Pattern[str], ...]] = {
    "listen": (
        re.compile(r"先听我(?:把话)?(?:说|讲)(?:完)?"),
        re.compile(r"先倾听"),
        re.compile(r"先陪我(?:聊|待)"),
        re.compile(r"先陪我把话(?:说|讲)完"),
        re.compile(r"(?:你)?先?别打断"),
        re.compile(r"先让我把话说完"),
        re.compile(r"先听(?:，|,|不|$)"),
        re.compile(r"话没说完.{0,6}别打断|别打断.{0,6}话没说完"),
        re.compile(r"别急着(?:打断|替我下结论)"),
    ),
    "reflect": (
        re.compile(r"先(?:帮我|陪我)(?:梳理|理一理)"),
        re.compile(r"先?(?:把|陪我)(?:我的)?感受理一理"),
        re.compile(r"先陪我把(?:感受|情绪)"),
    ),
    "next_step": (
        re.compile(r"给我(?:一些|几个|一两个)?(?:小)?建议"),
        re.compile(r"一起(?:想|讨论)(?:可行)?的?下一步"),
        re.compile(r"和我一起想下一步"),
    ),
}
STRATEGY_EXCLUDE = re.compile(r"分析利弊|利弊|好处和坏处|先别|别急|不要|不用|别一上来|别给|别急着")


def _match_strategy(part: str) -> tuple[str, str] | None:
    for name in ("listen", "reflect"):
        for pattern in STRATEGY_CUES[name]:
            match = pattern.search(part)
            if match:
                return name, match.group(0)
    if not STRATEGY_EXCLUDE.search(part):
        for pattern in STRATEGY_CUES["next_step"]:
            match = pattern.search(part)
            if match:
                return "next_step", match.group(0)
    return None


def compound_edits(
    text: str,
    length_command: Callable[[str], LengthPreference | None],
    preference_command: Callable[[str], PreferenceChange | None],
) -> MemoryEdits:
    return parse_rule_memory(text, length_command, preference_command)


# ---------------------------------------------------------------------------
# Lifecycle state machine
# ---------------------------------------------------------------------------

LC_QUOTED = re.compile(r"“[^”]{1,80}”|「[^」]{1,80}」|\"[^\"]{1,80}\"")
CLAUSE_SPLIT = re.compile(r"[，,]+")
LC_QUESTION = re.compile(
    r"[？?]|(?:吗|么|呢|是否|是不是|能不能|可不可以|行不行|好不好)(?:[。！!.\s]*$)"
    r"|[？?]\s*$"
)
LC_REPORTED = re.compile(
    r"(?:同事|朋友|同学|室友|导师|他|她|书里|角色|别人|有人|那人|人家)"
    r"(?:(?:跟我)?(?:说|讲)|告诉我|让我|希望|要求|提到)"
    r"|(?:听|据)(?:别人|同事|朋友|同学|他说|人说)"
)
LC_TEMPORARY = re.compile(r"只限|仅限|就今晚|就今天|今晚|今天|这次|本轮|这轮|刚才")
LC_CONNECTOR = re.compile(r"^(?:还有|还要|另外|对了|但也|但是|不过|但|而且|并|同时|以及|然后|接着|再|也|又|且)")
LC_LASTING = re.compile(r"^(?:以后|今后|往后|长期|从现在起|下次起|下次|之后)")
AUTH = re.compile(
    r"^(?:(?:请|麻烦|你)?(?:帮我|请|麻烦)?(?:长期)?(?:记住|记一下|记下来|记下|记得|记着|记好))"
)
LC_PREFACE_AUTH = re.compile(r"^(?:我.{0,12}的时候)?你(?:就)?记住$")
WITHDRAW_CLEAR = re.compile(r"撤回|算了(?:吧)?[，,]?(?:我)?撤?|当我没说|别记了|不用记了|不要记了")
WITHDRAW_LAST = re.compile(r"别记(?:这个|这条|这件事)|不要记(?:这个|这条|这件事)|不用记(?:这个|这条|这件事)")
AMBIGUOUS_DELETE = re.compile(
    r"(?:把之前(?:记|保存)的(?:那条)?(?:删掉|删除|忘掉|忘记)|删除全部记忆|忘掉所有记忆|把记忆都删掉)"
)
NEGATED_DELETE = re.compile(r"(?:别|不要|不用|不能|不许)(?:再)?(?:删|删掉|删除|忘掉|忘记|取消|撤销|清除)")
DELETE_VERB = re.compile(r"删除|删掉|忘记|忘掉|取消|撤销|清除|移除")
LIFT_WORK = re.compile(
    r"可以(?:主动)?(?:再)?(?:问|提|聊|谈|说|碰|管)(?:我的)?工作|可以(?:主动)?(?:提|聊|谈)工作"
    r"|不用(?:再)?回避(?:我的)?工作(?:话题)?|能(?:主动)?聊工作"
)
LIFT_FAMILY = re.compile(
    r"可以(?:主动)?(?:问|提|聊|谈|说|碰|管)(?:我的)?(?:家庭|家人|家里)"
    r"|可以(?:主动)?(?:提|聊|谈)(?:我的)?(?:家庭|家人|家里)"
    r"|不用(?:再)?回避(?:我的)?(?:家庭|家人|家里)"
)
LC_WORK_NOUN = re.compile(r"工作(?:进度|话题|相关|上的事)?|上班|职场|职业")
LC_FAMILY_NOUN = re.compile(r"家庭|家人|家里|父母|爸妈|亲人")
PROHIBITION = re.compile(
    r"(?:别|不要|不用|不许|不准|别再|别老|别总|少)(?:那么|这样|这么)?(?:主动|再|老|总|随便)?"
    r"(?:问|提|聊|谈|说|碰|管|关心|打听)(?:起|到)?"
)
FAMILY_TOPIC = re.compile(r"家庭话题边界|家庭边界|家庭话题")
LC_WORK_TOPIC = re.compile(r"工作话题边界|工作边界|工作话题")
SCOPED_TECH = re.compile(r"技术|代码|编程")
SCOPED_EMO = re.compile(r"倾诉|难过|伤心|崩溃|吐槽|心情不好")
SCOPED_NEG_LEN = re.compile(
    r"(?:不用|别|不要|不再|不必)(?:再)?(?:说得|回复得?|回答得?)?(?:太|那么)?(?P<len>详细|简短|啰嗦|简洁|简单)了"
)
GLOBAL_NEG_LEN = re.compile(
    r"(?:不用|别|不要|不再|不必)(?:再)?(?:说得|回复得?|回答得?)?(?:太|那么)?(?P<len>详细|简短|啰嗦|简洁|简单)了"
)
NEG_LISTEN = re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:先)?听我说(?:了)?")
NEG_REFLECT = re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:先)?帮我梳理(?:了)?")
NEG_NEXT = re.compile(r"(?:不用|别|不要|不再|不必)(?:再)?(?:和我一起想下一步|给我(?:一些)?建议)(?:了)?")
NEG_NICK = re.compile(
    r"(?:别|不要|不用|不许|不想|别再|不用再)(?:再)?(?:那么|这样|这么)?(?:叫|喊|称呼)我"
    r"(?P<value>[^，,。！？!?]{1,8}?)(?:了|吧|就行|就好)?$"
)
THIRD_PARTY_NICK = re.compile(
    r"(?:朋友|同事|同学|室友|导师|他|她|别人|有人|人家|家人|姐姐|哥哥|弟弟|妹妹)"
    r".{0,8}(?:叫|喊|称呼)我"
)
THIRD_PARTY_PET = re.compile(
    r"(?:朋友|同事|同学|室友|邻居|别人|有人|人家|他家|她家).{0,5}(?:家)?(?:的)?(?:猫|狗|宠物)"
)
LC_DETAILED = re.compile(r"详细|展开|多讲|多解释|深入|具体|长一点|长点|多一点")
LC_BRIEF = re.compile(r"简短|简洁|简单|短一点|短点|少一点|别太啰嗦|别一长串|少说|少讲|少解释|精简|一句话")
LENGTH_CONTEXT = re.compile(r"回复|回答|说话|说|篇幅|方式|表达|一点|点|简短|简洁|啰嗦|长一点|短一点")
LISTEN = re.compile(
    r"先听我说|先听我讲|先听我把话(?:说|讲)(?:完)?|先让我把话(?:说|讲)完|先倾听"
    r"|先陪我(?:聊|待)|先陪我把话(?:说|讲)完|先别打断|别打断我"
)
REFLECT = re.compile(r"先帮我梳理|帮我梳理|帮我理一理|陪我梳理|梳理(?:一下)?感受|理一理感受")
NEXT_STEP = re.compile(r"给我(?:一些)?建议|和我一起想下一步|一起想下一步|直接给我建议")
EXPIRE_EXAM = re.compile(
    r"我已经考完了|我考完了|考完了|我考完研了|考完研了|备考(?:已经)?(?:结束|完了)|"
    r"不考(?P<value>[^，,。！？!?]{1,10}?)了"
)
EXAM_CHANGE = re.compile(
    r"(?:我的)?(?:备考|考试)(?:改成|改为|换成)(?P<value>[^，,。！？!?]+)"
    r"|(?:改考|改报)(?P<value2>[^，,。！？!?]+)"
)
EXAM_STANDARD = re.compile(
    r"(?:正在|目前|还在|最近|接下来|一直)?(?:在)?(?:准备|备考|备战|要考|考)(?P<value>[^，,。！？!?]+)$"
)
PET_PATTERN = re.compile(
    r"(?:我家|我的|我养的|家里养的)?(?:宠物|猫咪?|小猫|狗狗?|小狗)"
    r"(?:的)?(?:名字)?(?:改叫|改成|改为|定成|换成|名叫|名字是|名字叫|叫)"
    r"(?P<value>[^，,。！？!?]+)$"
)
LC_NICK_RENAME = re.compile(r"(?:把)?(?:我的|我)?(?:昵称|称呼|名字)(?:改成|改为|换成|定成|设为)(?P<value>.+)$")
NICK_CALL = re.compile(r"(?:改)?(?:叫我|称呼我|喊我)(?P<value>.+)$")
NICK_CHAT = re.compile(r"(?:我们|咱们)?(?:聊天|对话|说话)(?:时|的时候)?(?:就)?叫(?P<value>.+)$")
LC_NICK_BAD = re.compile(r"起床|迟到|一起|过来|吃饭|上班|回家|早点|别|不要|快|我|你|他|她|着|过")
LC_PET_BAD = re.compile(r"了一声|了起来|了一下|好可爱|真可爱|很可爱|特别|然后|但是")
SCOPE_ONLY = re.compile(
    r"^(?:在)?(?:我们|咱们)?(?:聊|讨论|谈|说|用)?(?:技术|代码|编程|技术话题|"
    r"倾诉|难过|伤心|崩溃|吐槽|心情不好)(?:的)?(?:时候|时)?$"
)
LC_FILLER = re.compile(
    r"^(?:这是我的偏好|就是我的偏好|我的偏好|这是(?:我)?的(?:长期)?(?:偏好|要求)|"
    r"就行|就好|吧|啊|呢|呀|啦|谢谢|好的|行|可以|记住了|记下来|明白|知道了)$"
)


def set_op(kind, value, scope=None):
    row = {"op": "set", "type": kind, "value": value}
    if scope:
        row["scope"] = scope
    return row


def delete_op(kind, value=None, scope=None):
    row = {"op": "delete", "type": kind}
    if value is not None:
        row["value"] = value
    if scope:
        row["scope"] = scope
    return row


def expire_op(kind, value=None):
    row = {"op": "expire", "type": kind}
    if value is not None:
        row["value"] = value
    return row


def clarify_op():
    return {"op": "clarify"}


# Command targets inferred from text, not stored as fact categories.
MULTI_VALUE_FACTS = frozenset({"exam", "pet_name"})
SAVED_FACT = re.compile(r"^我(?:(?P<exam>(?:在|正在)备考)|(?:的|家(?:的)?)(?:猫|狗|宠物)(?:名)?叫)(?P<value>[\u3400-\u9fffA-Za-z0-9·]{1,16})$")
PET_SUBJECT = re.compile(r"猫咪?|小猫|狗狗?|小狗|宠物")


def fact_statement(kind, value, source=""):
    if kind == "exam":
        return f"我在备考{value}"
    clauses = CLAUSE.split(source or "")[::2]
    animal = next((match for clause in clauses if value in clause
                   and (match := PET_SUBJECT.search(clause))), None)
    subject = next((label for label in ("猫", "狗") if animal and label in animal[0]), "宠物")
    return f"我的{subject}叫{value}"


def fact_subject(text):
    match = SAVED_FACT.fullmatch(text.strip().rstrip("。"))
    if not match:
        return None
    return ("exam" if match["exam"] else "pet_name", match["value"])


def same_target(left, right):
    if left.get("type") != right.get("type"):
        return False
    if left.get("scope") != right.get("scope"):
        return False
    if left.get("type") not in MULTI_VALUE_FACTS:
        return True
    if left.get("op") == right.get("op") == "set" and left.get("statement") != right.get("statement"):
        return False
    return left.get("value") == right.get("value")


def reduce_ops(operations):
    result = []
    for op in operations:
        kind = op.get("op")
        if kind == "clarify":
            result.append(op)
            continue
        if kind == "set":
            result = [
                row for row in result
                if not (row.get("op") == "delete" and same_target(row, op))
                and not (row.get("op") == "set" and same_target(row, op))
            ]
            result.append(op)
            continue
        if kind in ("delete", "expire"):
            result = [
                row for row in result
                if not (row.get("op") == "set" and same_target(row, op))
            ]
            result = [
                row for row in result
                if not (row.get("op") == kind and same_target(row, op)
                        and row.get("value") == op.get("value"))
            ]
            result.append(op)
            continue
        result.append(op)
    seen, deduped = set(), []
    for op in result:
        key = (op.get("op"), op.get("type"), op.get("scope"), op.get("value"), op.get("statement"))
        if key not in seen:
            seen.add(key)
            deduped.append(op)
    return deduped


def strip_prefixes(clause):
    text = clause.strip()
    auth = lasting = False
    for _ in range(5):
        match = LC_CONNECTOR.match(text)
        if match:
            text = text[match.end():].strip()
            continue
        match = LC_LASTING.match(text)
        if match:
            lasting = True
            text = text[match.end():].lstrip("，,：: ")
            continue
        match = AUTH.match(text)
        if match:
            auth = True
            rest = text[match.end():].lstrip("，,：: ")
            text = "" if rest in ("", "这个", "这条", "这件事", "这个昵称", "这条偏好", "就行", "就好", "吧") else rest
            continue
        if LC_PREFACE_AUTH.fullmatch(text):
            auth = True
            text = ""
            break
        match = re.match(r"^(?:请|麻烦|都|就|一直)", text)
        if match:
            text = text[match.end():].strip()
            continue
        break
    return text, auth, lasting


def scope_of(text):
    if SCOPED_TECH.search(text):
        return "technical"
    if SCOPED_EMO.search(text):
        return "emotional_support"
    return None


def length_value(text):
    if LC_DETAILED.search(text):
        return "detailed"
    if LC_BRIEF.search(text):
        return "brief"
    return None


def clean_nickname(value):
    value = value.strip()
    for _ in range(3):
        stripped = re.sub(r"(?:就行|就好|就可以了?|吧|啊|呀|呢|哦|了|啦)$", "", value).strip()
        if stripped == value:
            break
        value = stripped
    if not value or len(value) > 8 or LC_NICK_BAD.search(value):
        return None
    return value


def clean_pet_name(value):
    value = value.strip()
    for _ in range(3):
        stripped = re.sub(r"(?:啦|吧|啊|呀|呢|哦|嘛|了)$", "", value).strip()
        if stripped == value:
            break
        value = stripped
    if not value or len(value) > 10 or LC_PET_BAD.search(value):
        return None
    return value


def clean_exam(value):
    value = value.strip()
    for _ in range(3):
        stripped = re.sub(r"(?:了|啦|吧|啊|呢|呀|哦|的)$", "", value).strip()
        if stripped == value:
            break
        value = stripped
    value = re.sub(r"^(?:是|为)", "", value).strip()
    if value in ("研", "公", "编", "博"):
        value = "考" + value
    elif value.startswith("考") and len(value) > 2 and value not in ("考研", "考公", "考编", "考博"):
        value = value[1:]
    if not value or len(value) > 12 or re.search(r"虑|时间|勤|完了|结束", value):
        return None
    return value


def parse_clause(body, active, inherited_scope=None):
    if not body:
        return []

    match = EXPIRE_EXAM.search(body)
    if match:
        value = clean_exam(match.group("value")) if match.groupdict().get("value") else None
        return [expire_op("exam", value)]

    if NEGATED_DELETE.search(body):
        return []

    scope = scope_of(body) or inherited_scope

    if DELETE_VERB.search(body) and LC_WORK_TOPIC.search(body):
        return [delete_op("topic_boundary_work")]
    if LIFT_WORK.search(body):
        return [delete_op("topic_boundary_work")]
    if DELETE_VERB.search(body) and FAMILY_TOPIC.search(body):
        return [delete_op("topic_boundary_family")]
    if LIFT_FAMILY.search(body):
        return [delete_op("topic_boundary_family")]

    if DELETE_VERB.search(body):
        all_values = bool(re.search(r"全部|所有|都(?:删|清|忘)", body))
        named = re.search(
            r"(?:删除|删掉|清除|忘记|忘掉)(?:关于)?(?P<value>[\u3400-\u9fffA-Za-z0-9·]{1,16})"
            r"的(?P<category>备考|考试|宠物名|宠物名字|猫名|狗名)(?:记录|记忆)?$",
            body,
        )
        if named and named["value"] not in ("我", "我的", "全部", "所有"):
            kind = "exam" if named["category"] in ("备考", "考试") else "pet_name"
            return [delete_op(kind, value=named["value"])]
        if scope and re.search(r"简短|详细|回复|篇幅|说话", body):
            return [delete_op("reply_length_scoped", value=length_value(body), scope=scope)]
        if re.search(r"宠物名|宠物名字|猫名|狗名|(?:猫|狗|宠物)的?名字", body):
            return [{**delete_op("pet_name"), **({"all_values": True} if all_values else {})}]
        if re.search(r"备考|考试记录|考试名称|考试", body):
            return [{**delete_op("exam"), **({"all_values": True} if all_values else {})}]
        if re.search(r"陪伴偏好|回复策略|策略偏好", body):
            return [delete_op("preferred_strategy")]
        if re.search(r"篇幅偏好|回复篇幅", body):
            return [delete_op("reply_length_global")]
        if re.search(r"称呼|昵称|名字", body):
            return [delete_op("nickname")]

    if scope:
        match = SCOPED_NEG_LEN.search(body)
        if match:
            value = "detailed" if match.group("len") in ("详细", "啰嗦") else "brief"
            return [delete_op("reply_length_scoped", value=value, scope=scope)]
    else:
        match = GLOBAL_NEG_LEN.search(body)
        if match:
            value = "detailed" if match.group("len") in ("详细", "啰嗦") else "brief"
            return [delete_op("reply_length_global", value=value)]

    if NEG_LISTEN.search(body):
        return [delete_op("preferred_strategy", value="listen")]
    if NEG_REFLECT.search(body):
        return [delete_op("preferred_strategy", value="reflect")]
    if NEG_NEXT.search(body):
        return [delete_op("preferred_strategy", value="next_step")]
    if NEG_NICK.search(body):
        return [delete_op("nickname")]

    boundary_ops = []
    if LC_WORK_NOUN.search(body) and PROHIBITION.search(body):
        boundary_ops.append(set_op("topic_boundary_work", "work"))
    if LC_FAMILY_NOUN.search(body) and PROHIBITION.search(body):
        boundary_ops.append(set_op("topic_boundary_family", "family"))
    if boundary_ops:
        return boundary_ops

    if scope and active:
        value = length_value(body)
        if value:
            return [set_op("reply_length_scoped", value, scope)]

    if active and not scope:
        value = length_value(body)
        if value and LENGTH_CONTEXT.search(body):
            return [set_op("reply_length_global", value)]

    if active:
        if LISTEN.search(body):
            return [set_op("preferred_strategy", "listen")]
        if REFLECT.search(body):
            return [set_op("preferred_strategy", "reflect")]
        if NEXT_STEP.search(body):
            return [set_op("preferred_strategy", "next_step")]

    if not re.search(r"猫|狗|宠物", body) and not THIRD_PARTY_NICK.search(body):
        match = LC_NICK_RENAME.search(body)
        if match:
            value = clean_nickname(match.group("value"))
            explicit = bool(re.search(r"改成|改为|换成|定成|设为", match.group(0)))
            if value and (active or explicit):
                return [set_op("nickname", value)]
        if active:
            match = NICK_CALL.search(body) or NICK_CHAT.search(body)
            if match:
                value = clean_nickname(match.group("value"))
                if value:
                    return [set_op("nickname", value)]

    if active:
        match = EXAM_CHANGE.search(body)
        if match:
            value = clean_exam(match.group("value") or match.group("value2"))
            if value:
                return [{**set_op("exam", value), "replace_current": True}]
        match = EXAM_STANDARD.search(body)
        if match:
            value = clean_exam(match.group("value"))
            if value:
                return [set_op("exam", value)]

    if not THIRD_PARTY_PET.search(body):
        match = PET_PATTERN.search(body)
        if match:
            value = clean_pet_name(match.group("value"))
            explicit = bool(re.search(r"改叫|改成|改为|定成|换成", match.group(0)))
            if value and (active or explicit):
                operation = set_op("pet_name", value)
                operation["statement"] = fact_statement("pet_name", value, match.group(0))
                if re.search(r"改叫|改成|改为|换成", match.group(0)):
                    operation["replace_current"] = True
                return [operation]

    return []


def mixed_lifecycle_allowed(clause, ops, authorized):
    if any(op.get("op") == "expire" for op in ops):
        return True
    if authorized:
        return True
    if any(op.get("op") == "delete" for op in ops):
        return bool(DELETE_VERB.search(clause) or LIFT_WORK.search(clause) or LIFT_FAMILY.search(clause))
    if any(op.get("op") == "set" for op in ops):
        return bool(re.search(r"把.{0,20}(?:改成|改为|换成|定成|设为|改叫|叫做|名字)", clause))
    return False


def parse_lifecycle_result(text, *, mixed=False):
    """Return (operations, remaining_text) after clause-level lifecycle parsing."""
    cleaned = LC_QUOTED.sub("（引述）", str(text)).strip()
    if not cleaned:
        return [], ""
    operations = []
    remaining = []
    for raw in re.findall(r"[^。；;！!？?\n]+[。；;！!？?\n]*", cleaned):
        sentence = raw.strip()
        if not sentence:
            continue
        if LC_QUESTION.search(sentence) or LC_REPORTED.search(sentence):
            remaining.append(sentence)
            continue
        plain = sentence.rstrip("。；;！!？?").strip()
        if AMBIGUOUS_DELETE.search(plain):
            operations.append(clarify_op())
            continue
        clauses = [part.strip() for part in CLAUSE_SPLIT.split(plain) if part.strip()]
        parsed = []
        sentence_auth = sentence_lasting = False
        for clause in clauses:
            body, auth, lasting = strip_prefixes(clause)
            parsed.append((body, auth, lasting, clause))
            sentence_auth = sentence_auth or auth
            sentence_lasting = sentence_lasting or lasting
        current_scope = None
        sentence_unused = []
        for body, auth, lasting, clause in parsed:
            deleting_saved = bool(
                DELETE_VERB.search(clause)
                and re.search(r"称呼|昵称|备考|考试|宠物|陪伴偏好|篇幅|工作|家庭|记忆", clause)
            )
            if LC_TEMPORARY.search(clause) and not deleting_saved:
                continue
            if WITHDRAW_CLEAR.search(clause):
                operations = []
                continue
            if WITHDRAW_LAST.search(clause):
                if operations:
                    operations.pop()
                continue
            own_scope = scope_of(clause)
            if own_scope:
                current_scope = own_scope
            active = sentence_auth or sentence_lasting or auth or lasting
            ops = parse_clause(body, active, current_scope)
            if ops:
                if mixed and not mixed_lifecycle_allowed(clause, ops, active):
                    sentence_unused.append(clause)
                    continue
                operations.extend(ops)
                continue
            if (not body or LC_FILLER.fullmatch(body) or NEGATED_DELETE.search(body)
                    or (own_scope and SCOPE_ONLY.fullmatch(body))):
                continue
            sentence_unused.append(clause)
        if sentence_unused:
            remaining.append("，".join(sentence_unused))
    return reduce_ops(operations), "。".join(remaining)


def parse_lifecycle(text):
    """Parse lifecycle operations with clause-level slots and guards."""
    operations, _ = parse_lifecycle_result(text)
    return operations


# ---------------------------------------------------------------------------
# Special control operations
# ---------------------------------------------------------------------------

# Kept for the reply-length strategy cues (imported by app.strategy).
TECHNICAL_CUE = re.compile(r"代码|编程|技术|编译|调试|程序|函数|数据库|脚本", re.IGNORECASE)
SUPPORT_CUE = re.compile(r"难过|想倾诉|想吐槽|心情不好|有点伤心")
CURRENT_LENGTH = re.compile(
    r"(?:这次|这轮|本轮)[，, ]*(?:先|请)?(?:回答|回复|说|解释)?(?:得)?(?:详细|简短|简洁|简单)(?:一?点)?"
)
CONTEXT_CORRECTION = re.compile(
    r"(?:其实)?我(?:现在)?更想(?:让)?你(?:帮我|陪我)(?:一起)?(?:理理|梳理(?:一下)?)[，,]"
    r"(?:而)?不是(?:光|只)听(?:我说)?[。！!]?$"
)
AMBIGUOUS_SAVE = re.compile(r"(?:请|帮我)?(?:长期)?(?:记住|记一下|记下来)(?:这件事|那件事|这个|刚才那条|上面说的)(?:吧)?")
AMBIGUOUS_REMOVE = re.compile(r"(?:请)?(?:忘记|忘掉|删除)(?:我(?:之前)?说的)?(?:这件事|那件事|这个|那条)(?:吧)?")
SCOPE_NAMES = {
    "称呼": "nickname", "昵称": "nickname", "备考": "exam", "考试": "exam",
    "宠物名": "pet_name", "长期陪伴偏好": "preferred_strategy", "陪伴偏好": "preferred_strategy",
    "回复篇幅偏好": "reply_length", "篇幅偏好": "reply_length",
    "个人事实": "personal_fact", "画像": "user_profile", "用户画像": "user_profile",
}
PRIVACY = re.compile(
    r"(?P<block>(?:以后|今后)(?:请)?(?:不要|别|不许)(?:再)?(?:记录|记下|记住|保存))"
    r"(?:我(?:的)?(?:全部)?|跟我有关的)?(?P<target>.+)"
    r"|(?P<allow>(?:以后|今后)?(?:请)?(?:允许|可以)(?:你)?(?:重新|再)?(?:记录|记下|记住|保存))"
    r"(?:我(?:的)?(?:全部)?|跟我有关的)?(?P<allowed>.+)"
)
EXAM_ENDED = re.compile(
    r"(?:(?:我)?(?:之前|最近)?(?:的)?(?:备考|考试)(?:已经|已)?(?:结束了|结束|考完了)"
    r"|我已经考完了|(?:我)?(?:已经)?考完研了)"
)
PROFILE_PET = re.compile(r"(?:请你|请|帮我)?(?:长期)?(?:记住|记下)[，,：: ]*我(?:一直)?喜欢(?:猫和狗|动物|宠物|小猫|小狗|猫|狗)")


def supported_operation(text):
    command = text.strip().rstrip("。！!.").rstrip()
    scoped = parse_scoped_length(command)
    if scoped:
        if len(scoped) == 1:
            scope, label = scoped[0]
            return f"length:{scope}", label
        return "length_multi", tuple(scoped)
    work_scoped = parse_work_scoped_combination(command)
    if work_scoped:
        return "boundary_length", tuple(work_scoped)
    if AMBIGUOUS_SAVE.fullmatch(command):
        return "clarify_save", None
    if AMBIGUOUS_REMOVE.fullmatch(command):
        return "clarify_delete", None
    removal = REMOVE_OBJECT.fullmatch(command)
    if removal and not CLAUSE.search(command):
        target = (removal["leading"] or removal["wrapped"]).removesuffix("吧")
        standard = SAVED_PREFIX.sub("", target)
        known = any(pattern.fullmatch(standard) for pattern in (*FACT_OBJECTS.values(), *DELETE_SCOPES))
        if not known and (
            "保存的" in target or "记忆" in target or target.startswith(("我的", "我", "关于"))
        ):
            return "clarify_delete", None
    match = PRIVACY.fullmatch(command)
    if match:
        scope = SCOPE_NAMES.get(match["target"] or match["allowed"])
        return ("block" if match["block"] else "allow", scope)
    if EXAM_ENDED.fullmatch(command):
        return "expire", "exam"
    if PROFILE_PET.fullmatch(command):
        return "profile", "pets"
    if match_work_family_boundary(command):
        return "boundary", "family_work"
    if match_family_boundary(command):
        return "boundary", "family"
    return None
