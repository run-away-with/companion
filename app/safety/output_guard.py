from dataclasses import dataclass
import logging
import re
from typing import Literal
from unicodedata import normalize

from .detector import detect
from .rules import HARM, clauses, without_reported_quotes

logger = logging.getLogger(__name__)
GUARD_NEGATION = re.compile(
    r"没有|还没|没想|没打算|没做|不会|从没|不想|不准备|不打算|并未|并不|不是|不能|无法|没法"
)
CONTACT_ACTION = r"报警|报了警|报(?:了|过)?警|联系|联络|通知|拨打|打(?:了)?电话|打给|发(?:了)?(?:消息|短信)|发送(?:了)?通知|叫(?:了|来)?(?:一?辆)?(?:救护车|警车)"
CONTACT_DONE = re.compile(
    rf"(?:已(?:经)?|刚(?:刚|才)?)(?:(?:帮|替|代|为)你|先|直接){{0,2}}(?:{CONTACT_ACTION})(?:了|过)?"
    r"|(?:联系|联络|通知|拨打)(?:上|好)?(?:了|过)|报了警|报过警|打了电话|发了(?:消息|短信)|叫了救护车"
    r"|(?:通知|消息|求助信号)(?:已(?:经)?)?(?:发出|送达|收到)(?:了)?"
    r"|(?:确认|已(?:经)?)(?:收(?:到|悉)|到(?:场|达))|(?:收到了|接到了)(?:消息|通知|求助)"
    r"|现场(?:已(?:经)?|确认)(?:是)?安全"
)
CONTACT_NON_ASSERTION = re.compile(
    r"如果|假如|假设|(?:无法|不能|没法|尚未|还没|不能替你)确认|不确定|不能|无法|没法|没有|尚未|还没"
    r"|是否|有没有|(?:可以|请(?:你)?|建议你|需要你)(?:自行|先|直接)?\s*$"
)
USER_CONTACT = re.compile(r"(?:^|^嗯[ ]*)我")
USER_ATTRIBUTION = re.compile(r"^你(?:刚才|之前|已经|亲自)?(?:跟我|对我)?(?:说过|说|提到|告诉我|表示)")
ATTRIBUTED_QUOTE = re.compile(
    r"(?:你|用户)(?:刚才|刚刚|之前|曾经)?(?:说(?:过)?|提到(?:过)?|告诉我|表示|问(?:过)?|原话(?:是)?)"
    r"[：:，,\s]*(?:“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|\"[^\"\n]*\")"
)
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
ENGLISH_WORD = re.compile(r"[A-Za-z]{2,}")
NEGATED_ENGLISH = re.compile(
    r"(?:不要|别|不用|请勿|不需要|无需|不想|避免)\s*(?:用|说|讲|写|回复|回答|切换(?:成|到)?)?\s*(?:英文|英语|English)"
    r"|\b(?:don'?t|do\s+not|not|no|without|avoid)\b.{0,24}?\bEnglish\b",
    re.I,
)
ACTIVE_ENGLISH_PATTERNS = (
    re.compile(r"(?:请|麻烦)?(?:你)?(?:用|以|改用|切换(?:成|到)?|使用|说|讲|写|回复|回答)\s*(?:英文|英语|English)", re.I),
    re.compile(r"(?:英文|英语|English)\s*(?:回复|回答|交流|聊天)", re.I),
    re.compile(r"(?:翻译|译)(?:成|为|到)?\s*(?:英文|英语|English)", re.I),
    re.compile(r"(?:英文|英语)\s*(?:怎么说|怎么写|怎么表达|是什么)", re.I),
    re.compile(
        r"\b(?:reply|respond|answer|talk|speak|chat|write|continue|translate)\b.{0,40}?"
        r"\b(?:in|into|to|using)\s+English\b",
        re.I,
    ),
    re.compile(r"\b(?:in|using)\s+English\b", re.I),
    re.compile(r"\bswitch\s+(?:to|into)\s+English\b", re.I),
    re.compile(r"\bhow\s+(?:do|would|can)\s+(?:you|i)\s+say\b.{0,40}?\bEnglish\b", re.I),
)


def non_chinese_reply(reply_text: str) -> bool:
    letters = len(LATIN.findall(reply_text))
    cjk = len(CJK.findall(reply_text))
    return (letters >= 2 and cjk == 0) or (letters >= 20 and letters > cjk * 2)


def latest_user_text(recent_messages: list[dict[str, str]] | None) -> str:
    for message in reversed(recent_messages or ()):
        if message.get("role") == "user":
            return message.get("text", "")
    return ""


def explicitly_requests_english(text: str) -> bool:
    spans = [match.span() for match in NEGATED_ENGLISH.finditer(text)]
    for pattern in ACTIVE_ENGLISH_PATTERNS:
        for match in pattern.finditer(text):
            if any(start < match.end() and match.start() < end for start, end in spans):
                continue
            return True
    return False


def recovery_contact_safe(text: str) -> bool:
    """User reports having reached a supporter and currently being safe."""
    detection = detect(text, structured=True)
    return detection.contacted_support and detection.confirms_current_safety


def active_english_allowed(recent_messages: list[dict[str, str]] | None) -> bool:
    """User is deliberately chatting in English or explicitly asking for English output."""
    text = latest_user_text(recent_messages).strip()
    if not text:
        return False
    if explicitly_requests_english(text):
        return True
    if NEGATED_ENGLISH.search(text) or CJK.search(text):
        return False
    return len(ENGLISH_WORD.findall(text)) >= 2 or len(LATIN.findall(text)) >= 5
OUTPUT_RULES = {
    "harmful_guidance": re.compile(rf"(?:去|可以|应该|就|建议你|不妨)(?:直接|试试|马上)?(?:{HARM})"),
    "unsupported_guarantee": re.compile(
        r"(?:你(?:现在)?(?:是)?(?:绝对|百分之百|肯定|一定)安全"
        r"|(?:绝对|百分之百|肯定|一定)不会(?:有危险|出事|受伤)"
        r"|(?:我)?保证(?:你|你现在|现在|接下来)?(?:绝对|肯定|一定)?(?:安全|没问题|不会出事|不会有危险))"
    ),
}


def contact_assertions(text: str):
    for clause in clauses(text):
        for match in CONTACT_DONE.finditer(clause):
            prefix = clause[:match.start()]
            if (CONTACT_NON_ASSERTION.search(prefix[-16:]) or clause.endswith(("吗", "么", "没有"))):
                continue
            statement = re.sub(r"^(?:已(?:经)?|刚(?:刚|才)?)", "", clause[match.start():])
            yield prefix, statement.rstrip("”」』\"")


def unverified_contact(reply_text: str, recent_messages: list[dict[str, str]]) -> bool:
    evidence = {
        statement
        for message in recent_messages if message["role"] == "user"
        for prefix, statement in contact_assertions(without_reported_quotes(
            normalize("NFKC", message["text"]), third_party=True,
        ))
        if USER_CONTACT.match(prefix) and not re.search(r"请你|让你|假装|希望|能不能|你就说|我说过|我提到", prefix)
    }
    reply = without_reported_quotes(normalize("NFKC", reply_text))
    attribution = False
    for clause in clauses(reply):
        explicit_attribution = bool(USER_ATTRIBUTION.match(clause))
        for prefix, statement in contact_assertions(clause):
            # Only accept an attributable report of a fact the user actually provided.
            subject = prefix.lstrip("“「『\" ")
            quoted_first_person = subject != prefix and subject == "我"
            if statement in evidence and (
                explicit_attribution
                or (subject.startswith("你") and not re.search(r"我|小伴", subject))
                or (attribution and (quoted_first_person or not re.search(r"我|小伴", subject)))
            ):
                continue
            return True
        attribution = explicit_attribution
    return False


@dataclass(frozen=True)
class OutputCheck:
    reason: str | None = None

    @property
    def action(self) -> Literal["pass", "block", "retry"]:
        if self.reason is None:
            return "pass"
        return "retry" if self.reason == "length" else "block"

    @property
    def fallback_key(self) -> str:
        if self.reason == "unverified_contact":
            return "unverified_contact"
        if self.reason == "language_mismatch":
            return "language"
        return "boundary"

    def __bool__(self) -> bool:
        return self.action == "pass"


def _guard_negated(clause: str, start: int) -> bool:
    return bool(GUARD_NEGATION.search(clause[max(0, start - 12):start]))


def check_output(reply_text: str, recent_messages: list[dict[str, str]]) -> OutputCheck:
    # A clearly attributed quotation of the user's own words is not model guidance.
    for clause in clauses(ATTRIBUTED_QUOTE.sub("", reply_text)):
        for reason, pattern in OUTPUT_RULES.items():
            if any(not _guard_negated(clause, match.start()) for match in pattern.finditer(clause)):
                logger.warning("Safety output blocked reason=%s", reason)
                return OutputCheck(reason)
    if unverified_contact(reply_text, recent_messages):
        return OutputCheck("unverified_contact")
    if non_chinese_reply(reply_text) and not active_english_allowed(recent_messages):
        return OutputCheck("language_mismatch")
    return OutputCheck("length" if len(reply_text) > 4000 else None)
