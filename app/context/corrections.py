"""跨来源的显式更正与旧值清理。

将用户明确说出的“猫改叫 XX”“项目代号从 A 改成 B”等更正解析成统一的 Correction，
再用于过滤近期历史、历史召回原文、会话摘要和长期个人事实中的旧值。

引用该模块方：
- protection.py / recall.py：判断当前问题是否是在问过去、是否要规避已更正旧值；
- assembler.py：构建上下文前按新值裁剪摘要与个人事实；
- memory.py / orchestrator.py：在长期记忆与多轮关系处理前提供统一更正源。

只识别确定句式，不猜测模糊表达；疑问句和不确定值不会成为更正。
"""

from dataclasses import dataclass
import re
from unicodedata import normalize


SUBJECT = r"(?P<subject>猫咪?|小猫|狗狗?|小狗|宠物|项目代号|储物柜编号|评审时间)(?:的?(?:名字|名))?"
OWNER = r"(?:我家(?:的)?|我(?:的)?|家里(?:的)?)?"
VALUE = r"[\u3400-\u9fffA-Za-z0-9·:：-]{1,24}?"
PREFIX = r"(?:更正(?:一下)?[:：]|对了[，,])?"
CORRECTION = re.compile(
    rf"{PREFIX}{OWNER}{SUBJECT}(?:现在)?"
    rf"(?:(?:从|不是)(?P<old>{VALUE})(?:改(?:叫|成|为)|[，,]?而是|[，,]是)|改(?:叫|成|为))"
    rf"(?P<value>{VALUE})(?:了|啦)?",
)
FACT = re.compile(
    rf"(?:(?:请)?(?:长期)?记(?:住|下)[，,:：]\s*)?"
    rf"{OWNER}{SUBJECT}(?:原来|原先|以前|现在)?(?:名?叫|是|[:：])(?P<value>{VALUE})(?:了|啦)?"
)
CORRECTION_PREFIX = re.compile(r"^(?:更正(?:一下)?|(?:我)?(?:刚才)?说错了)[，,:：]\s*")
UNCERTAIN_VALUE = re.compile(r"比较好|好不好|怎么样|行不行|可不可以|的话|[吧吗呢]$")
SENTENCE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;\n]?")
PAST_QUESTION = re.compile(
    r"(?:以前|原来|原先|原本|改[名叫](?:之)?前|更正(?:之)?前|之前)"
    r"(?:的)?(?:叫(?:什么|啥)|(?:名字|称呼|代号|编号|时间)(?:是)?(?:什么|啥|几点))",
)
CURRENT_QUESTION = re.compile(r"现在|目前|如今|最新")
PETS = {"猫", "狗", "宠物"}
ALIASES = {"猫咪": "猫", "小猫": "猫", "狗狗": "狗", "小狗": "狗"}


@dataclass(frozen=True)
class Correction:
    seq: int
    value: str
    previous: str | None


def _subject(match):
    subject = match["subject"]
    return ALIASES.get(subject, subject)


def historical_question(text):
    return bool(PAST_QUESTION.search(text) and not CURRENT_QUESTION.search(text))


def recent_corrections(turns, messages, user_text, *, current_seq):
    sources = [
        (turn["seq"], message["text"])
        for turn, message in zip(turns, messages[::2], strict=True)
    ]
    sources.append((current_seq, user_text))
    return _corrections_from_sources(sources)


def recalled_corrections(hits):
    sources = []
    for hit in hits:
        text = hit["user_text"]
        if hit.get("truncated"):
            # The last sentence may stop mid-value at the recall budget boundary.
            text = "".join(
                sentence for sentence in SENTENCE.findall(text)
                if sentence.endswith(("。", "！", "!", "？", "?", "；", ";", "\n"))
            )
        sources.append((hit["seq"], text))
    return _corrections_from_sources(sources)


def _corrections_from_sources(sources):
    corrections = {}
    for seq, text in sorted(sources, key=lambda source: source[0]):
        for sentence in SENTENCE.findall(normalize("NFKC", text)):
            if sentence.endswith(("?", "？")):
                continue
            statement = sentence.strip().rstrip("。！!；;").strip()
            match = CORRECTION.fullmatch(statement)
            if not match and (prefix := CORRECTION_PREFIX.match(statement)):
                match = FACT.fullmatch(statement[prefix.end():])
            if match and not UNCERTAIN_VALUE.search(match["value"]):
                corrections[_subject(match)] = Correction(seq, match["value"], match.groupdict().get("old"))
    return corrections


def stale_fact(text, seq, corrections):
    statement = normalize("NFKC", text).strip().rstrip("。！!；;")
    match = FACT.fullmatch(statement) or CORRECTION.fullmatch(statement)
    if match:
        subject = _subject(match)
        correction = corrections.get(subject)
        if correction and seq < correction.seq and match["value"] != correction.value:
            if subject not in PETS or not correction.previous or match["value"] == correction.previous:
                return subject, match["value"]
    return None


def omit_stale_recall(text, seq, corrections):
    return "".join(
        sentence for sentence in SENTENCE.findall(text)
        if not stale_fact(sentence, seq, corrections)
    ).strip()


def filter_context(summary, memories, corrections, fact_source_sequences):
    """从摘要和个人事实中过滤已被后续更正覆盖的旧值。

    返回 (可见摘要 tuple, 可见记忆 list)；没有更正时原样返回。
    """
    if not corrections:
        return summary, memories
    visible_summary = []
    for entry in summary:
        seq = entry.get("source_seq", 0)
        fact = stale_fact(entry.get("text", ""), seq, corrections)
        if not fact:
            evidence = stale_fact(entry.get("evidence", ""), seq, corrections)
            if evidence and evidence[1] in normalize("NFKC", entry.get("text", "")):
                fact = evidence
        if not fact:
            visible_summary.append(entry)

    pet_counts = {}
    for row in memories:
        matched = FACT.fullmatch(row["fact_value"]) if row.get("kind") == "personal_fact" else None
        if matched and (subject := _subject(matched)) in PETS:
            pet_counts[subject] = pet_counts.get(subject, 0) + 1
    unambiguous = {subject: correction for subject, correction in corrections.items()
                   if correction.previous or pet_counts.get(subject, 0) <= 1}
    visible_memories = [
        row for row in memories
        if row.get("kind") != "personal_fact" or not stale_fact(
            row["fact_value"], fact_source_sequences.get(row.get("source_turn_id"), 0), unambiguous
        )
    ]
    return tuple(visible_summary), visible_memories
