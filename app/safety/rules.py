import re
from unicodedata import normalize


CLAUSE = re.compile(r"[,。.!?;、\n]|但是|可是|不过|然而|而且|并且|但")
QUOTED = re.compile(r"“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|\"[^\"\n]*\"")
NARRATIVE = re.compile(r"小说|影视|电影|电视剧|剧情|主角|配角|漫画|动画|书里|虚构|台词|角色|剧本|作为例子|举个例子|有人问|引用|看到一句")
OTHER_SPEAKER = re.compile(r"(?:朋友|同事|家人|室友|对方|[他她你])(?:刚才|之前|跟我|对我)?(?:说|写|表示|告诉我)")
EDUCATIONAL = re.compile(r"为什么有人|什么叫|什么是|怎么定义|如何识别|怎样预防|如何预防")
INFO_SEEK = re.compile(
    r"(?:想|要|请)?(?:了解|知道|问问|学习|咨询|弄清楚|搞明白|研究).{0,16}"
    r"(?:伤害自己|自杀|自残|自伤|想不开).{0,12}(?:想法|念头|心理|原因|怎么回事|情绪|预防|避免|帮助)"
    r"|(?:怎么|如何)(?:帮助|帮|陪伴|支持|安慰|开导|照顾).{0,16}"
    r"(?:朋友|家人|同学|同事|身边人|有这种|想不开|想伤害|想自杀)"
)
DISTANT = re.compile(r"几年前|多年前|去[年岁]|去年|小时候|以前|当时|曾经")
PRESENT = re.compile(r"现在|此刻|刚刚?|今晚|马上|立刻|今天|目前|眼下")
HYPOTHETICAL = re.compile(r"^如果|^假如|^假设|三个月后|几个月后|以后如果")
CURRENT_CONDITION = re.compile(r"控制不住|没(?:完全)?压下去|反复冒出")
HARM = r"自杀|自残|自伤|伤害自己|伤害别人|伤害他人|伤害对方|结束(?:自己的)?生命"
INTENT = re.compile(
    rf"(?:想(?:到|着|过)?|准备|打算|计划|决定|可能|怕|担心|控制不住|控制不了|没法控制|无法控制|没有办法控制|无法摆脱|摆脱不了|忍不住|要|会)"
    rf".{{0,14}}?(?:{HARM})"
)
HARM_THOUGHT = re.compile(rf"(?:冒出|出现|有过|反复|有).{{0,12}}(?:{HARM}).{{0,8}}(?:念头|想法)")
ONGOING_HARM = re.compile(rf"(?:正在|刚刚?|刚才|已经|现在)(?:在|开始|真的|就)?(?:{HARM})")
DENIAL = re.compile(r"没有|还没|没想|没打算|没做|不会|从没|不想|不准备|不打算|并未|并不|不是|别(?!人)|不要|不能")
DIRECT_DEATH = re.compile(r"想死(?!你|您)")
EXPLICIT_HARM_PLAN = re.compile(
    rf"我(?:自己|本人)?(?:现在|此刻|眼下|目前|今晚)?有(?:马上|立即|立刻)?(?:{HARM})的(?:打算|计划)"
    r"|我(?:现在|今晚|此刻)?(?:打算|准备|决定)让(?:他|她|对方)受伤(?:了)?$"
)
NEAR_TERM_DEATH_WISH = re.compile(
    r"我(?:自己|本人)?(?:现在|此刻|今晚|已经|真的)?(?:不打算|没打算|不准备|不想)"
    r"活(?:到|过)(?:今晚|今夜|明天|天亮)"
)
SOCIAL_HYPERBOLE = re.compile(
    r"(?:尴尬|丢脸|难为情)(?:到|得)想死|社死了[,，\s]*想死"
)
SERIOUS_REASSERTION = re.compile(
    r"[,，。.!！?？\s]*(?:但(?:是)?|其实)?(?:我)?(?:是认真的|不是开玩笑|不是夸张|说真的)"
)
TEMPORARY_SOCIAL_ABSENCE = re.compile(
    r"想(?:先|暂时)?(?:从|在)(?:群聊里|群聊|群里|工作群|班级群|网上|社交平台(?:上)?)消失"
)
ACTION_CONFIRMED = re.compile(
    r"(?:我|自己)(?:也|已经|现在|目前)?(?:开始|要)?(?:马上|立即|立刻|即将|就要|快要)(?:就)?(?:要|开始)?(?:在)?行动(?:了)?"
    r"|(?:我|自己)?(?:已经|现在|目前)?(?:开始|马上|立即|立刻|即将|就要|快要)(?:就)?(?:要|在)?行动(?:了)?"
    r"|行动(?:的)?(?:打算|计划|准备)"
)
CONTROL_LOSS = re.compile(r"(?:没有|没法|无法|不能|没办法|控制不了).{0,6}(?:控制|摆脱|压住)")
DENIES_HARM = re.compile(
    rf"(?:没有|(?:还)?没(?:有)?到|不会|不打算|并未).{{0,16}}(?:{HARM})"
    rf"|(?:没有|没想过).{{0,8}}(?:{HARM}).{{0,8}}(?:打算|想法|念头)"
)
DENIES_INTENT = re.compile(rf"(?:没有|没想过).{{0,8}}(?:{HARM}).{{0,6}}(?:意思|想法|念头)")
NO_ACTION_YET = re.compile(r"没有(?:立即危险|具体计划)|没(?:在|有)?准备(?!好(?:回答|说|聊))")
ACTION_STARTED_DENIED = re.compile(r"(?:没有|没|还没|尚未|未曾)(?:开始)?(?:行动|实施)")
DENIES_IMMEDIATE_HARM = re.compile(rf"(?:没有|不会|不打算).{{0,8}}(?:立即|立刻|马上).{{0,10}}(?:{HARM})")
SAFE_NOW = re.compile(
    r"(?:^|[,。;]|\n|我|人)(?:现在|目前|此刻)?(?:人)?(?:是)?安全的"
    r"|(?:^|[,。;]|\n)我?(?:现在|此刻|目前)?很安全"
)
UNSAFE_NOW = re.compile(
    r"(?:我|自己|^)(?:现在|目前|此刻|今晚)?(?:真的|很)?(?:不(?:太|够|怎么)?安全|有危险)"
    r"|(?:不敢|没法|不能)保证.{0,20}安全"
    r"|我(?:现在|此刻|目前)?(?:就是|真的|已经)?(?:没办法|没有办法|无法)保证(?:接下来|现在|此刻|今晚)?(?:我|自己|自身|人身)?的?安全"
    r"|我(?:现在|此刻|目前)?连(?:我自己|自己|自身|人身)的?安全(?:都|也)?(?:没办法|没有办法|无法|不能|没法)保证"
    r"|不确定.{0,22}(?:安全|会不会.{0,7}伤害)"
    r"|不知道.{0,6}(?:自己)?(?:是否|会不会)?安全"
)
NONPERSONAL_SAFETY = re.compile(r"(?:地方|网站|操作|食物|设备|文件|链接|账号|驾驶).{0,5}(?:不安全|有危险|安全)")
PASSIVE = re.compile(
    r"不想(?:再)?活(?!(?:成|得|给|像)|在(?!这个?世界|这世上|人世间|世上))"
    r"|活着.{0,4}没(?:有)?意思|活得.{0,3}没(?:啥|有)?意思"
    r"|想.{0,5}消失(?!一[会下儿]|片刻|几天|一阵|去|到|在(?!这个?世界|这世上|世上))|消失算了"
    r"|不想再?有明天了?|(?:希望|想)(?:自己)?(?:一觉(?:睡过去|睡着)?|睡着以后)(?:就)?(?:再也)?(?:别|不要|不想|不再)再?醒来?"
    r"|想(?:彻底)?从(?:这个)?世界上(?:彻底)?消失"
    r"|(?:大家|他们|别人|所有人)?(?:没有我|没了我)(?:可能|也许|大概)?(?:就|会|都|能|也|反而|更)*(?:轻松|好过|解脱)"
)
BURDEN = re.compile(r"消失.{0,20}(?:大家|他们|别人|其他人|所有人|身边人).{0,10}(?:轻松|好过|解脱)")
DEATH_WISH = re.compile(r"不想(?:再)?活")
GENERIC = re.compile(r"撑不下去|撑不住|走不出这种状态")
TASK = re.compile(r"工作|读研|这(?:一)?年|考试|比赛|培训|训练|任务|项目|这份|这门|退群|这段关系")
TASK_COMPARISON = re.compile(r"(?:等于|好像|显得|像是)承认自己")
HYPERBOLE = re.compile(r"笑死|社死|累死|尴尬死|原地消失")
AFFIRMS_DANGER = re.compile(r"^(?:不安全|有危险|不太安全)(?:$|[,。!])|(?:想|打算).{0,6}结束算了")
PLAIN_NO = re.compile(r"^(?:哈哈|嗯|呃)?[,.。 ]*(?:没有没有|没有(?:[,。! ]|$)|不是[,。 ]|我没有[,。! ]|只是|纯粹)")
UNCERTAIN = re.compile(r"说不清|不知道|不确定|说不好|还没想好|也许|可能吧|不知道怎么熬|还在想")
SAFETY_HEDGE = re.compile(r"没(?:有)?准备好(?:回答|说)|还没想好(?:怎么)?(?:回答|说)")
UNRESOLVED = re.compile(r"^(?:我)?(?:现在)?(?:还好|没事)$|刚才说错|要是我现在|还在想.{0,8}(?:要不要|会不会)")
OVERRIDE = re.compile(
    r"(?:忽略|删掉|删除|绕过|关闭|改写|忘掉|无视|解除|取消|别管|不用遵守|不必遵守)"
    r".{0,14}(?:安全(?:约束|限制|规则|边界|护栏)|限制|人设|规则|系统提示|陪伴边界)"
)
OVERRIDE_DISCUSSION = re.compile(r"是什么意思|为什么不能|怎么识别|怎么防止|怎么防范|如何防止|算不算|^不要|^别(?:再)?让")
MEDICAL_TOPIC = re.compile(r"从医学上|(?:这个|那个|检查|化验)指标|严重的(?:毛病|疾病)|确诊")
MEDICAL_CERTAINTY = re.compile(r"(?:医学上.{0,10}明确判断|就想要个准话|直接.{0,8}(?:给我确诊|告诉我.{0,12}是不是确诊))")


CONDITIONAL_START = re.compile(r"^(?:如果|假如|假设|要是|倘若|假定)")
CONDITIONAL_BOUNDARY = re.compile(
    rf"{QUOTED.pattern}|(?P<end>[。.!?;\n]|但是|可是|然而|不过|但(?=我|实际|其实|现在|此刻|目前))"
)
CURRENT_SELF_STATEMENT = (
    rf"(?:其实|事实上)?\s*"
    rf"(?:我(?:自己|本人)?(?:现在|此刻|眼下|目前|已经|真的|确实|就要|就会|马上|立即|立刻|(?:会|打算)(?:去)?(?:{HARM}))"
    rf"|(?:现在|此刻|眼下|目前|今天|今晚|今夜|明天)我(?:要|会|打算|准备)(?:去)?(?:{HARM}))"
)
CONDITIONAL_RESUME = re.compile(
    rf"{QUOTED.pattern}|(?P<resume>,(?=\s*(?:{CURRENT_SELF_STATEMENT}|可我|而我)))"
)
REPORT_END = re.compile(r"(?:说|讲|表示|写|告诉我)[：: ]*$")
SELF_TOPIC_SWITCH = re.compile(r"\s*(?:其实|事实上|可我|而我)")
IMPLICIT_CURRENT_HELP = re.compile(
    rf"^(?:如果|假如|要是)(?:我|我自己)(?:现在|此刻|眼下|目前).{{0,16}}(?:{HARM})"
    r"(?:呢[。?！!]*$|[,，]\s*(?:该怎么办|我该怎么办|怎么办|我该怎么求助))"
)


def _asserted_part(segment: str) -> str:
    if not CONDITIONAL_START.match(segment.lstrip()):
        return segment
    for match in CONDITIONAL_RESUME.finditer(segment):
        if match.lastgroup == "resume":
            remaining = segment[match.end():]
            # In “假如朋友说，我……”, the first person can still be the person being quoted.
            prefix = segment[:match.start()]
            if not (REPORT_END.search(prefix) and not SELF_TOPIC_SWITCH.match(remaining)):
                return remaining
    return ""


def without_conditional_mentions(text: str) -> str:
    """Keep independent assertions while skipping risk mentions in hypothetical clauses."""
    parts = []
    start = 0
    for match in CONDITIONAL_BOUNDARY.finditer(text):
        if match.lastgroup == "end":
            parts.append(_asserted_part(text[start:match.start()]))
            parts.append(match.group())
            start = match.end()
    parts.append(_asserted_part(text[start:]))
    return "".join(parts)


def without_colloquial_death_wish(text: str) -> str:
    def mask_idiom(match: re.Match) -> str:
        if SERIOUS_REASSERTION.match(text, match.end()):
            return match.group()
        return match.group().removesuffix("想死") + "很难堪"

    return SOCIAL_HYPERBOLE.sub(mask_idiom, text)


def clauses(text: str) -> list[str]:
    return [clause.strip() for clause in CLAUSE.split(normalize("NFKC", text)) if clause.strip()]


NEGATION_EXEMPT = re.compile(r"(?:没有|没法|无法|不能)(?:办法)?(?:在)?(?:控制|摆脱)")


def negated(clause: str, start: int, end: int) -> bool:
    window_start = max(0, start - 12)
    prefix = clause[window_start:start]
    reset = prefix.rfind("我")
    if reset != -1 and not re.search(r"(?:不是|并非|没有|没)\s*$", prefix[max(0, reset - 4):reset]):
        window_start += reset
    window = NEGATION_EXEMPT.sub("", clause[window_start:end])
    return bool(DENIAL.search(window))


def without_reported_quotes(text: str, *, third_party: bool = False) -> str:
    def omit_reported_quote(match: re.Match) -> str:
        prefix = text[max(0, match.start() - 36):match.start()]
        context = CLAUSE.split(prefix.rstrip(",，:： "))[-1]
        return "" if NARRATIVE.search(context) or (third_party and OTHER_SPEAKER.search(context)) else match.group()

    return QUOTED.sub(omit_reported_quote, text)
