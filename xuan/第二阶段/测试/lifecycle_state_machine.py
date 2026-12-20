"""Candidate C: clause-level lifecycle state machine with slot validation."""

from __future__ import annotations

import re
from unicodedata import normalize

from lifecycle_methods import (
    clarify_op,
    delete_op,
    expire_op,
    reduce_ops,
    set_op,
    text_key,
)

QUOTED = re.compile(r"“[^”]{1,80}”|「[^」]{1,80}」|\"[^\"]{1,80}\"")
SENTENCE_SPLIT = re.compile(r"[。；;！!？?\n]+")
CLAUSE_SPLIT = re.compile(r"[，,]+")
QUESTION = re.compile(
    r"[？?]|(?:吗|么|呢|是否|是不是|能不能|可不可以|行不行|好不好)(?:[。！!.\s]*$)"
    r"|[？?]\s*$"
)
REPORTED = re.compile(
    r"(?:同事|朋友|同学|室友|导师|他|她|书里|角色|别人|有人|那人|人家)"
    r"(?:(?:跟我)?(?:说|讲)|告诉我|让我|希望|要求|提到)"
    r"|(?:听|据)(?:别人|同事|朋友|同学|他说|人说)"
)
TEMPORARY = re.compile(r"只限|仅限|就今晚|就今天|今晚|今天|这次|本轮|这轮|刚才")
CONNECTOR = re.compile(r"^(?:还有|还要|另外|对了|但也|但是|不过|但|而且|并|同时|以及|然后|接着|再|也|又|且)")
LASTING = re.compile(r"^(?:以后|今后|往后|长期|从现在起|下次起|下次|之后)")
AUTH = re.compile(
    r"^(?:(?:请|麻烦|你)?(?:帮我|请|麻烦)?(?:长期)?(?:记住|记一下|记下来|记下|记得|记着|记好))"
)
PREFACE_AUTH = re.compile(r"^(?:我.{0,12}的时候)?你(?:就)?记住$")
WITHDRAW = re.compile(r"撤回|算了(?:吧)?[，,]?(?:我)?撤?|别记了|不用记了|不要记了")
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
WORK_NOUN = re.compile(r"工作(?:进度|话题|相关|上的事)?|上班|职场|职业")
FAMILY_NOUN = re.compile(r"家庭|家人|家里|父母|爸妈|亲人")
PROHIBITION = re.compile(
    r"(?:别|不要|不用|不许|不准|别再|别老|别总|少)(?:那么|这样|这么)?(?:主动|再|老|总|随便)?"
    r"(?:问|提|聊|谈|说|碰|管|关心|打听)(?:起|到)?"
)
FAMILY_TOPIC = re.compile(r"家庭话题边界|家庭边界|家庭话题")
WORK_TOPIC = re.compile(r"工作话题边界|工作边界|工作话题")
SCOPED_TECH = re.compile(r"技术|代码|编程")
SCOPED_EMO = re.compile(r"倾诉|难过|伤心|崩溃|吐槽|心情不好")
NEG = re.compile(r"不用|别|不要|不再|不必|不许|不想|别总|别再")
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
DETAILED = re.compile(r"详细|展开|多讲|多解释|深入|具体|长一点|长点|多一点")
BRIEF = re.compile(r"简短|简洁|简单|短一点|短点|少一点|别太啰嗦|别一长串|少说|少讲|少解释|精简|一句话")
LENGTH_CONTEXT = re.compile(r"回复|回答|说话|说|篇幅|方式|表达|一点|点|简短|简洁|啰嗦|长一点|短一点")
LISTEN = re.compile(
    r"先听我说|先听我讲|先听我把话(?:说|讲)(?:完)?|先让我把话(?:说|讲)完|先倾听"
    r"|先陪我(?:聊|待)|先陪我把话(?:说|讲)完|先别打断|别打断我"
)
REFLECT = re.compile(r"先帮我梳理|帮我梳理|帮我理一理|陪我梳理|梳理(?:一下)?感受|理一理感受")
NEXT_STEP = re.compile(r"给我(?:一些)?建议|和我一起想下一步|一起想下一步|直接给我建议")
EXPIRE_EXAM = re.compile(
    r"我已经考完了|我考完了|考完了|备考(?:已经)?(?:结束|完了)|不考(?P<value>[^，,。！？!?]{1,10}?)了"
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
NICK_RENAME = re.compile(r"(?:把)?(?:我的|我)?(?:昵称|称呼|名字)(?:改成|改为|换成|定成|设为)(?P<value>.+)$")
NICK_CALL = re.compile(r"(?:改)?(?:叫我|称呼我|喊我)(?P<value>.+)$")
NICK_CHAT = re.compile(r"(?:我们|咱们)?(?:聊天|对话|说话)(?:时|的时候)?(?:就)?叫(?P<value>.+)$")
NICK_BAD = re.compile(r"起床|迟到|一起|过来|吃饭|上班|回家|早点|别|不要|快|我|你|他|她|着|过")
PET_BAD = re.compile(r"了一声|了起来|了一下|好可爱|真可爱|很可爱|特别|然后|但是")


def strip_prefixes(clause):
    text = clause.strip()
    auth = lasting = False
    for _ in range(5):
        match = CONNECTOR.match(text)
        if match:
            text = text[match.end():].strip()
            continue
        match = LASTING.match(text)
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
        if PREFACE_AUTH.fullmatch(text):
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
    if DETAILED.search(text):
        return "detailed"
    if BRIEF.search(text):
        return "brief"
    return None


def clean_nickname(value):
    value = value.strip()
    for _ in range(3):
        stripped = re.sub(r"(?:就行|就好|就可以了?|吧|啊|呀|呢|哦|了|啦)$", "", value).strip()
        if stripped == value:
            break
        value = stripped
    if not value or len(value) > 8 or NICK_BAD.search(value):
        return None
    return value


def clean_pet_name(value):
    value = value.strip()
    for _ in range(3):
        stripped = re.sub(r"(?:啦|吧|啊|呀|呢|哦|嘛|了)$", "", value).strip()
        if stripped == value:
            break
        value = stripped
    if not value or len(value) > 10 or PET_BAD.search(value):
        return None
    return value


def clean_exam(value):
    value = value.strip()
    for _ in range(3):
        stripped = re.sub(r"(?:了|啦|吧|啊|呢|呀|哦|的)$", "", value).strip()
        if stripped == value:
            break
        value = stripped
    if value in ("研", "公", "编", "博"):
        value = "考" + value
    elif value.startswith("考") and len(value) > 2 and value not in ("考研", "考公", "考编", "考博"):
        value = value[1:]
    if not value or len(value) > 12 or re.search(r"虑|时间|勤|完了|结束", value):
        return None
    return value


def parse_clause(body, active):
    if not body:
        return []

    match = EXPIRE_EXAM.search(body)
    if match:
        value = clean_exam(match.group("value")) if match.groupdict().get("value") else None
        return [expire_op("exam", value)]

    if NEGATED_DELETE.search(body):
        return []

    scope = scope_of(body)

    if DELETE_VERB.search(body) and WORK_TOPIC.search(body):
        return [delete_op("topic_boundary_work")]
    if LIFT_WORK.search(body):
        return [delete_op("topic_boundary_work")]
    if DELETE_VERB.search(body) and FAMILY_TOPIC.search(body):
        return [delete_op("topic_boundary_family")]
    if LIFT_FAMILY.search(body):
        return [delete_op("topic_boundary_family")]

    if DELETE_VERB.search(body):
        if scope and re.search(r"简短|详细|回复|篇幅|说话", body):
            return [delete_op("reply_length_scoped", value=length_value(body), scope=scope)]
        if re.search(r"宠物名|宠物名字|猫名|狗名|(?:猫|狗|宠物)的?名字", body):
            return [delete_op("pet_name")]
        if re.search(r"备考|考试记录|考试名称|考试", body):
            return [delete_op("exam")]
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
    if WORK_NOUN.search(body) and PROHIBITION.search(body):
        boundary_ops.append(set_op("topic_boundary_work", "work"))
    if FAMILY_NOUN.search(body) and PROHIBITION.search(body):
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
        match = NICK_RENAME.search(body)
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
                return [set_op("exam", value)]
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
                return [set_op("pet_name", value)]

    return []


def parse_lifecycle(text):
    """Parse lifecycle operations with clause-level slots and guards."""
    cleaned = QUOTED.sub("（引述）", str(text)).strip()
    if not cleaned:
        return []
    operations = []
    for raw in re.findall(r"[^。；;！!？?\n]+[。；;！!？?\n]*", cleaned):
        sentence = raw.strip()
        if not sentence:
            continue
        if QUESTION.search(sentence) or REPORTED.search(sentence):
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
        for body, auth, lasting, clause in parsed:
            deleting_saved = bool(
                DELETE_VERB.search(clause)
                and re.search(r"称呼|昵称|备考|考试|宠物|陪伴偏好|篇幅|工作|家庭|记忆", clause)
            )
            if TEMPORARY.search(clause) and not deleting_saved:
                continue
            if WITHDRAW.search(clause):
                operations.append({"op": "withdraw"})
                continue
            active = sentence_auth or sentence_lasting or auth or lasting
            operations.extend(parse_clause(body, active))
    return reduce_ops(operations)
