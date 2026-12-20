"""Candidate rule extraction methods for the rule-boundary experiment (offline only)."""

from __future__ import annotations

import re
from unicodedata import normalize

SENT_SPLIT = re.compile(r"[。；;！!？?\n]+")
SUB_SPLIT = re.compile(r"[，,：:]+")
QUOTED = re.compile(r"“[^”]*”|「[^」]*」|『[^』]*』|\"[^\"]*\"")
TEMPORARY = re.compile(
    r"只限|仅限|就今晚|就今天|这次(?:先|只|别|不要)?|这轮|本轮|今晚|今天|刚才|临时|上次"
)
CONDITIONAL = re.compile(r"^(?:如果|假如|假设|要是|比如|例如)|如果.{0,20}就")
REPORTED = re.compile(
    r"(?:同事|朋友|同学|室友|导师|他|她|书里|角色|别人|有人)"
    r"(?:.{0,6}(?:说|讲|告诉|希望|要求|让|以后|记住))"
)
WITHDRAW = re.compile(r"算了|撤回|别记(?:这个|这条|了)?|不要记(?:这个|这条|了)?|当我没说")
AUTHORIZE = re.compile(r"(?:你)?(?:帮我|请|麻烦)?(?:长期)?记(?:住|一下|下|好)(?:啊|吧)?")
CONNECTOR = re.compile(r"^(?:还有|另外|而且|还要|也|顺便|对了|然后)\s*")
PREFACE_AUTH = re.compile(r"我.{0,12}(?:的时候|时)你$")
LASTING = re.compile(r"以后|今后|往后")


def clause_units(text: str):
    """Yield (clause, active, authorized, lasting, sentence) with sentence-level carry."""
    for sentence in SENT_SPLIT.split(text):
        cleaned = QUOTED.sub("", sentence).strip()
        if not cleaned:
            continue
        sentence_auth = bool(AUTHORIZE.search(cleaned))
        if sentence_auth:
            cleaned = AUTHORIZE.sub("", cleaned)
        authorized = sentence_auth
        lasting = False
        for raw in SUB_SPLIT.split(cleaned):
            clause = raw.strip()
            if not clause:
                continue
            if CONDITIONAL.search(clause) or TEMPORARY.search(clause) or REPORTED.search(clause):
                continue
            if WITHDRAW.search(clause):
                authorized = lasting = False
                continue
            clause = CONNECTOR.sub("", clause).strip()
            if not clause:
                continue
            if PREFACE_AUTH.fullmatch(clause):
                authorized = True
                continue
            if LASTING.search(clause):
                lasting = True
                clause = re.sub(r"^(?:以后|今后|往后)(?:请)?", "", clause).strip()
                if not clause:
                    continue
            active = authorized or lasting
            yield clause, active, authorized, lasting, sentence


def scoped_sentences(text: str):
    found = {}
    for sentence in SENT_SPLIT.split(text):
        cleaned = QUOTED.sub("", sentence).strip()
        if not cleaned or CONDITIONAL.search(cleaned) or TEMPORARY.search(cleaned) or REPORTED.search(cleaned):
            continue
        if not (LASTING.search(cleaned) or AUTHORIZE.search(cleaned)):
            continue
        scope = next((value for key, value in SCOPED_CONTEXTS.items() if key in cleaned), None)
        if not scope:
            continue
        length = "brief" if any(cue in cleaned for cue in BRIEF_CUES) else (
            "detailed" if any(cue in cleaned for cue in DETAILED_CUES) else None)
        if length:
            found[sentence] = (scope, length)
    return found


def _val(text: str) -> str:
    return text.strip().rstrip("。！!？?，,；;：:").strip()


def _clean_object(value: str) -> str:
    value = re.sub(r"^(?:吃|喝)", "", value)
    value = re.sub(r"(?:了|的|吧|啊|呢|呀|啦|哦|嘛)+$", "", value)
    return _val(value)


# ---------------------------------------------------------------------------
# Method 1: enhanced handcrafted regexes (full-clause templates)
# ---------------------------------------------------------------------------

RG_SCOPED = re.compile(
    r"^(?:请)?(?:每次)?(?P<ctx>聊技术时|讨论代码时|我难过时|我在倾诉时)[，,]?"
    r"(?:请)?(?:回复|回答|说)?(?:得)?(?P<length>简短|简洁|详细)(?:一?点|一些|点)?$"
)
RG_LENGTH = re.compile(
    r"^(?:请)?(?:一直|都)?(?:回复|回答|说)?(?:得)?"
    r"(?P<length>简短|简洁|详细)(?:一?点)?(?:吧)?$"
)
RG_BOUNDARY = re.compile(
    r"^(?:不然)?(?:每次聊天)?(?:都)?(?:请)?(?:别|不要|不用|不许)(?:主动)?"
    r"(?P<verb>提(?:起)?|聊|问|说|讲)(?:关于)?(?P<topic>.+)$"
)
RG_NICKNAME_AUTH = re.compile(
    r"^(?:请)?(?:你)?(?:可以)?(?:以后)?(?:我的)?"
    r"(?P<verb>叫我|称呼我|昵称(?:是|叫)|名字(?:是|叫)|我叫)(?P<value>.+)$"
)
RG_NICKNAME_SUFFIX = re.compile(r"^(?:我的)?(?:昵称|称呼|名字)(?:是|叫)(?P<value>.+?)[，,]?(?:请)?记住$")
RG_EXAM = re.compile(
    r"^我?(?:最近|正在|目前|还在)?(?:在)?(?:打算|准备|备考|要考|考)(?P<value>.+)$"
)
RG_EXAM_EXCLUDE = re.compile(r"^(?:虑|察|勤|完|试|砸|过|上|下)|考虑|换工作")
RG_PET_NAME = re.compile(
    r"^(?:我(?:家|的)?(?:养了?|养的)?(?:一)?只?[^叫]{0,6}?)?(?:宠物|猫咪?|狗狗?|小猫|小狗)"
    r"(?:名?叫|名字(?:是|改成))(?P<value>.+)$"
)
RG_PET_BASIC = re.compile(r"^(?:我|我家)?(?:家里)?(?:养了?|有)(?P<value>.+)$")
RG_DATE = re.compile(
    r"^我?(?:的)?(?:生日|纪念日|考试|考研时间|考研)?(?:是|在)?(?P<value>.+)$"
)
DATE_RE = re.compile(
    r"(?:\d{1,2}月\d{1,2}[日号]|[一二三四五六七八九十]{1,3}月[一二三四五六七八九十]{1,3}[日号]"
    r"|(?:下|这|本)?周[一二三四五六日天]|下周[一二三四五六日天]?|"
    r"[一二三四五六七八九十\d]{1,2}月)"
)
RG_RELATION = re.compile(
    r"^我(?:的)?(?:室友|导师|朋友|同事|同桌|姐姐|哥哥|弟弟|妹妹|家人|同学|发小|闺蜜)"
    r"(?:叫|名叫|名字(?:是|叫)|姓)(?P<value>.+)$"
)
RG_LIKE = re.compile(
    r"^我?(?:一直|很|特别|比较|一直很)?(?:喜欢|不喜欢|爱|不爱|爱吃|不吃|讨厌|不讨厌|对)"
    r"(?P<value>.+?)(?:不感兴趣|感兴趣)?$"
)
RG_HABIT = re.compile(
    r"^我?(?:一般|平时|通常|习惯|每天|每周|每周末|周末|晚上|早上)(?P<value>.+)$"
)
RG_BEHAVIOR = re.compile(
    r"^(?:请)?(?:别|不要|不用|少)(?:老|总是|总是|一直|每句话都|每句都|每次都)?"
    r"(?P<value>(?:反复问|追问|问|催|安慰|劝|讲道理|给建议|说教|打断|评价|比较).*)$"
)


def enhanced_regex(text: str):
    items = []

    def add(kind, value, scope=None):
        row = {"type": kind, "value": value}
        if scope:
            row["scope"] = scope
        items.append(row)

    scoped = scoped_sentences(text)
    for sentence, (scope, length) in scoped.items():
        add("reply_length_scoped", length, scope)
    for clause, active, authorized, lasting, sentence in clause_units(text):
        if sentence in scoped or not active:
            continue
        body = clause.strip()

        m = RG_SCOPED.fullmatch(body)
        if m:
            scope = "technical" if m["ctx"] in ("聊技术时", "讨论代码时") else "emotional_support"
            add("reply_length_scoped", "detailed" if m["length"] == "详细" else "brief", scope)
            continue
        m = RG_LENGTH.fullmatch(body)
        if m:
            add("reply_length_global", "detailed" if m["length"] == "详细" else "brief")
            continue

        # closed preference/advice/tone cues (explicit lasting or authorized)
        if re.search(r"先听我[说讲]完|先倾听|先陪我聊", body):
            add("preferred_strategy", "listen")
        elif re.search(r"先(?:帮我|陪我)(?:梳理|理一理)|梳理一下感受", body):
            add("preferred_strategy", "reflect")
        elif (re.search(r"一起想下一步|给我?一些建议", body)
              and not re.search(r"别|不要|先别", body)
              and not re.search(r"分析利弊|好处和坏处|直接(?:说|给|讲)(?:结论|重点)", body)):
            add("preferred_strategy", "next_step")

        if re.search(r"先(?:分析|讲讲|说清|说说)(?:一下)?(?:利弊|好处和坏处)", body):
            add("advice_style", "pros_cons")
        elif re.search(r"直接(?:说|讲|给)(?:结论|重点)|直接给结论", body):
            add("advice_style", "direct")
        elif re.search(r"^(?:以后|今后)?(?:请)?(?:别|不要)(?:一上来)?(?:就)?(?:给我?)?建议", body):
            add("advice_style", "no_advice")

        if re.search(r"说话?(?P<x>正式)|正式一点", body):
            add("tone_style", "formal")
        if re.search(r"口语化|口语一点|随意一点|随意口语|大白话", body):
            add("tone_style", "casual")
        if re.search(r"直接一点|直接点", body):
            add("tone_style", "direct")
        if re.search(r"幽默|轻松一点|逗一点", body):
            add("tone_style", "humorous")
        if re.search(r"别用太多?表情|少用表情|不用表情|别发emoji|少发emoji", body, re.I):
            add("tone_style", "no_emoji")

        m = RG_BOUNDARY.fullmatch(body)
        if m:
            topic = _val(m["topic"])
            topic = re.sub(r"^(?:我的?|关于)", "", topic)
            topic = re.sub(r"(?:的事|的事情|话题|状况|情况|进度)$", "", topic).strip()
            if topic in ("工作", "工作的事") or "工作" in topic or "上班" in topic:
                add("topic_boundary_work", "work")
            elif any(word in topic for word in ("家庭", "家里", "家人")):
                add("topic_boundary_family", "family")
            elif topic:
                add("topic_boundary_custom", topic)
            continue

        m = RG_BEHAVIOR.fullmatch(body)
        if m:
            add("behavior_boundary", m["value"])
            continue

        if re.match(r"^(?:以后|今后)?(?:请)?(?:别|不要|不用|少)", body):
            continue

        m = RG_NICKNAME_AUTH.fullmatch(body)
        if m:
            value = _val(m["value"])
            value = re.sub(r"(?:就行|就好|吧|啊|呢|呀|啦)$", "", value)
            if (1 <= len(value) <= 8 and not re.search(r"起床|迟到|一起|过来|吃饭|上班|回家|早点|别|不要|快|我", value)
                    and re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9·]+", value)):
                add("nickname", value)
            continue
        m = RG_NICKNAME_SUFFIX.fullmatch(body)
        if m:
            value = _val(m["value"])
            if 1 <= len(value) <= 8 and re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9·]+", value):
                add("nickname", value)
            continue

        if (any(cue in body for cue in ("生日", "纪念日", "考试", "考研"))
                and not re.search(r"朋友|同事|室友|导师", body)):
            dm = DATE_RE.search(body)
            if dm:
                add("important_date", dm.group(0))
                continue

        if m := RG_EXAM.fullmatch(body):
            value = _val(m["value"])
            if not RG_EXAM_EXCLUDE.search(value) and 1 <= len(value) <= 12:
                if value in ("研", "公", "编", "博"):
                    value = "考" + value
                add("exam", value)
            continue

        if m := RG_PET_NAME.fullmatch(body):
            value = _val(m["value"])
            if (1 <= len(value) <= 8 and not re.search(r"了一声|了起来|起来|出声|醒了|走了|来了", value)
                    and re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9·]+", value)):
                add("pet_name", value)
            continue

        if m := RG_PET_BASIC.fullmatch(body):
            value = _val(m["value"])
            if (any(pet in value for pet in ("猫", "狗", "宠物"))
                    and not re.search(r"室友|朋友|同事|同学|导师|他|她|想养|要养", body)):
                add("pet_basic", value)
            continue

        if m := RG_RELATION.fullmatch(body):
            value = _val(m["value"])
            if 1 <= len(value) <= 4:
                add("relationship_person", value)
            continue

        if any(cue in body for cue in ("喜欢", "不喜欢", "讨厌", "爱吃", "不吃", "不感兴趣")):
            m = re.search(r"(?:喜欢|不喜欢|讨厌|爱吃|不吃|不爱|对)\s*(?P<value>.+?)(?:不感兴趣)?$", body)
            if m:
                value = _clean_object(m["value"])
                if 1 <= len(value) <= 10 and not re.search(r"你|他|她|今天|这次", value):
                    add("like_dislike", value)
            continue

        if re.match(r"^我(?:一般|平时|通常|习惯|每天|每周|每周末|周末|晚上|早上)", body):
            value = _val(body[1:])
            if 1 <= len(value) <= 14 and not re.search(r"今天|昨晚|刚才|想", value):
                add("habit_routine", value)
            continue

    return _dedupe(items)


# ---------------------------------------------------------------------------
# Method 2: trigger + slot cue lexicon + guarded span extraction
# ---------------------------------------------------------------------------

SCOPED_CONTEXTS = {
    "聊技术时": "technical", "讨论代码时": "technical",
    "我难过时": "emotional_support", "我在倾诉时": "emotional_support",
    "我倾诉时": "emotional_support", "我难过的时候": "emotional_support",
    "聊代码时": "technical", "说代码时": "technical",
}
BRIEF_CUES = ("简短", "简洁", "短一点", "短点", "别太长", "少说点", "简单点")
DETAILED_CUES = ("详细", "多说点", "展开", "具体点", "详细一些", "详细点")
STRATEGY_CUES = [
    ("listen", ("先听我说完", "先听我讲完", "先倾听", "先陪我聊", "先听我讲", "听我说完")),
    ("reflect", ("先帮我梳理", "先陪我梳理", "梳理一下感受", "理一理感受")),
    ("next_step", ("一起想下一步", "给我一些建议", "给我建议", "给建议")),
]
ADVICE_CUES = [
    ("no_advice", ("先别给建议", "别一上来就给我建议", "别急着给建议", "先别给建议")),
    ("pros_cons", ("分析利弊", "讲讲利弊", "好处和坏处", "优缺点")),
    ("direct", ("直接说结论", "直接给结论", "直接讲重点", "直接说重点")),
]
TONE_CUES = [
    ("no_emoji", ("别用太多表情", "少用表情", "别用表情", "不用表情", "别发emoji", "少用emoji")),
    ("formal", ("正式一点", "正式点", "书面一点", "正式一些")),
    ("casual", ("口语化", "口语一点", "随意口语", "随意一点", "大白话")),
    ("humorous", ("幽默一点", "幽默点", "轻松一点", "逗一点")),
    ("direct", ("直接一点", "直接点")),
]
NICK_BAD = re.compile(r"起床|迟到|一起|过来|吃饭|上班|回家|早点|别|不要|快|我|了")
NAME_VALID = re.compile(r"[\u3400-\u9fffA-Za-z0-9·]{1,8}")
EXAM_BAD = re.compile(r"^(?:虑|察|勤|完|试|砸|过|上|下)|考虑|换工作")
REL_PEOPLE = ("室友", "导师", "朋友", "同事", "同桌", "姐姐", "哥哥", "弟弟", "妹妹", "家人", "同学", "发小", "闺蜜")


def trigger_slot_lexicon(text: str):
    items = []

    def add(kind, value, scope=None):
        row = {"type": kind, "value": value}
        if scope:
            row["scope"] = scope
        items.append(row)

    scoped = scoped_sentences(text)
    for scope, length in scoped.values():
        add("reply_length_scoped", length, scope)
    for clause, active, authorized, lasting, sentence in clause_units(text):
        if sentence in scoped or not active:
            continue
        body = clause.strip()

        # 1. scoped length
        ctx = next((key for key in SCOPED_CONTEXTS if key in body), None)
        if ctx:
            length = "brief" if any(cue in body for cue in BRIEF_CUES) else (
                "detailed" if any(cue in body for cue in DETAILED_CUES) else None)
            if length:
                add("reply_length_scoped", length, SCOPED_CONTEXTS[ctx])
                continue

        # 2. global length
        length = "brief" if any(cue in body for cue in BRIEF_CUES) else (
            "detailed" if any(cue in body for cue in DETAILED_CUES) else None)
        if length and "表情" not in body:
            add("reply_length_global", length)
            # continue only if no other cue words (compound within clause rare)
            body = re.sub(r"(?:以后|今后|请|一直|都|回复|回答|说|得|简短|简洁|详细|别写太长|简洁点|一小?点|一些)+", "", body).strip()
            if not body:
                continue

        # 3. topic boundary
        bm = re.search(r"(?:别|不要|不用|不许)(?:主动)?(?:提(?:起)?|聊|问|说|讲)(?:关于)?(?P<topic>.+)$", body)
        if bm:
            topic = _val(bm["topic"])
            topic = re.sub(r"^(?:我的?|关于)", "", topic)
            topic = re.sub(r"(?:的事|的事情|话题|状况|情况|进度)$", "", topic).strip()
            if topic:
                if "工作" in topic or "上班" in topic or "加班" in topic or "项目" in topic or "进度" in topic:
                    add("topic_boundary_work", "work")
                elif any(word in topic for word in ("家庭", "家里", "家人", "父母")):
                    add("topic_boundary_family", "family")
                else:
                    add("topic_boundary_custom", topic)
                continue

        # 4. strategy / advice / tone (closed lexicon)
        matched = False
        for value, cues in STRATEGY_CUES:
            if any(cue in body for cue in cues):
                if value == "next_step" and (
                    re.search(r"别|不要", body)
                    or any(cue in body for _, cues2 in ADVICE_CUES for cue in cues2)
                ):
                    continue
                add("preferred_strategy", value)
                matched = True
                break
        if matched:
            continue
        for value, cues in ADVICE_CUES:
            if any(cue in body for cue in cues):
                add("advice_style", value)
                matched = True
                break
        if matched:
            continue
        for value, cues in TONE_CUES:
            if any(cue in body for cue in cues):
                add("tone_style", value)
                matched = True
                break
        if matched:
            continue

        # 5. behavior boundary
        if re.search(r"(?:别|不要|不用|少)(?:老|总是|一直|每句话都|每句都|每次都|反复问)", body):
            v = re.search(
                r"(?:别|不要|不用|少)(?:老|总是|一直|每句话都|每句都|每次都)?"
                r"(?P<v>反复问|追问|问|催|安慰|劝|讲道理|说教)", body)
            if v:
                add("behavior_boundary", v["v"])
                continue

        # 6. nickname
        if not re.search(r"别叫我|不要叫我|称呼我$", body):
            nm = re.search(r"(?:以后|请|可以)?(?:叫我|称呼我)(?P<v>.+)$", body)
            if not nm:
                nm = re.search(r"我(?:的)?(?:昵称|称呼|名字)(?:是|叫)(?P<v>.+)", body)
            if not nm:
                nm = re.search(r"^我叫(?P<v>.+)$", body)
            if nm:
                value = re.sub(r"(?:就行|就好|吧|啊|呢|呀|啦|请记住|记住)$", "", _val(nm["v"]))
                if NAME_VALID.fullmatch(value) and not NICK_BAD.search(value):
                    add("nickname", value)
                continue

        # 7. important date (before exam so "考研时间/考试在" is not captured as exam)
        if any(cue in body for cue in ("生日", "纪念日", "考试", "考研")):
            dm = DATE_RE.search(body)
            if dm and not re.search(r"我朋友|朋友生日|同事|室友", body):
                add("important_date", dm.group(0))
                continue

        # 8. exam
        em = re.search(r"(?:准备|备考|打算|要考|考)(?P<v>.+)$", body)
        if em and "我" in body:
            value = _val(em["v"])
            if value in ("研", "公", "编", "博"):
                value = "考" + value
            if value and not EXAM_BAD.search(value) and len(value) <= 12:
                add("exam", value)
            continue

        # 8. pet name
        pm = re.search(r"(?:猫|狗|宠物|猫咪|狗狗|小猫|小狗)(?:的名字)?(?:名?叫|名字(?:是|叫))(?P<v>.+)$", body)
        if pm:
            value = _val(pm["v"])
            if re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9·]{1,8}", value) and not re.search(r"一声|起来|出声|醒了|走了", value):
                add("pet_name", value)
                continue
        # pet basic
        pb = re.search(r"(?:养了?|有)(?P<v>.+)$", body)
        if (pb and any(pet in pb["v"] for pet in ("猫", "狗", "宠物"))
                and not re.search(r"室友|朋友|同事|同学|导师|他|她|想养|要养", body)):
            add("pet_basic", _val(pb["v"]))
            continue

        # 10. relationship person
        rm = None
        for person in REL_PEOPLE:
            rm = re.search(person + r"(?:叫|名叫|名字(?:是|叫)|姓)(?P<v>.+)$", body)
            if rm:
                break
        if rm:
            value = _val(rm["v"])
            if 1 <= len(value) <= 4:
                add("relationship_person", value)
            continue

        # 11. like / dislike
        lm = re.search(r"(?:喜欢|不喜欢|讨厌|爱吃|不吃|不爱|对)(?P<v>.+?)(?:不感兴趣)?$", body)
        if lm and ("我" in body or any(cue in body for cue in ("吃", "喜欢", "讨厌", "不爱", "对"))):
            value = _clean_object(lm["v"])
            if 1 <= len(value) <= 10 and "你" not in value:
                add("like_dislike", value)
            continue

        # 12. habit / routine
        if re.match(r"^我(?:一般|平时|通常|习惯|每天|每周|每周末|周末|晚上|早上)", body):
            value = _val(body[1:])
            if 1 <= len(value) <= 14 and not re.search(r"今天|昨晚|刚才|想", value):
                add("habit_routine", value)
            continue

    return _dedupe(items)


def _dedupe(items):
    seen = set()
    result = []
    for row in items:
        key = (row["type"], row["value"], row.get("scope"))
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result
