"""四类偏好记忆各自的触发与召回线索。"""

import re

EMOTION_STATE = (
    r"难过|伤心|委屈|想哭|哭出来|流泪|哭了|忍不住哭|难受|心里堵|堵得慌|崩溃|绷不住|破防|很丧|好丧|有点丧"
    r"|心累|累坏|累死|压力|焦虑|紧张|害怕|恐惧|孤独|寂寞|无助|迷茫|失落|低落|沮丧|绝望"
    r"|失眠|睡不着|做噩梦|不开心|不高兴|心情不好|心情差|好累|很累|疲惫|撑不住|受不了|想不开"
    r"|烦躁|烦死|好烦|很烦|吐槽|倾诉|被[^，,。！？!?]{0,4}骂|骂我|挨骂|被批评|被指责|批评我|指责我|凶我|吼我|训我"
    r"|吵架|冷战|分手|失恋|失业|被裁|裁员|想家|心疼|催婚"
    r"|心慌|心里乱|心乱|心烦|心烦意乱|郁闷|憋屈|窝火|坐立不安|喘不过气|静不下来"
    r"|眼圈红|眼眶红|眼睛红|红了眼|哽咽|哭腔|鼻子一酸|情绪(?:很差|不好|差|低落|崩溃|糟)"
)
EMOTION_CUE = re.compile(EMOTION_STATE)
EMOTION_FRAME = re.compile(
    rf"(?:{EMOTION_STATE})[^，,。！？!?]{{0,12}}?(?:的时候|时)"
    r"|(?:难过|伤心|焦虑|委屈|崩溃|哭|心情不好|心情低落|烦躁|吐槽|倾诉)的?时候"
)
SUPPORT_ACTION = re.compile(
    r"安慰|抱抱|抱一抱|抱一下|理解|听我|倾听|陪我|陪着我|陪着|缓一缓|缓一下|共情|让我说|让我把话说完"
    r"|站在我|心疼|关心|照顾|递纸巾|纸巾|拍拍|别急着(?:分析|给建议|讲道理|说教|问|劝|开导|教我|帮我|替我|规划|判断)"
    r"|别(?:讲|说)(?:大)?道理|别分析|不要分析|先别分析|别问原因|别追问|不要追问|别催"
    r"|坐旁边|坐在?旁边|待在?旁边|等我说完|等我把话(?:讲|说)完|把话(?:讲|说)完"
    r"|安静(?:待|等|听|陪)|别(?:忙着|立刻|马上|一直)?(?:问|追问|教我|劝|开导|帮我|替我|规划|理顺|甩|说没事)"
    r"|开导|劝我|甩(?:一堆)?(?:方案|术语)|说没事|等我缓|缓过来|先别急着"
)
SUPPORT_CUE = re.compile(
    r"共情|安慰|安抚|抱抱|抱一抱|理解(?:我)?的?感受|缓一缓|别问原因|别分析|不要分析"
    r"|开导|递纸巾|坐旁边|安静听"
)
EMOTION_NEAR_ACTION = re.compile(
    r"安慰|抱抱|抱一抱|理解|倾听|听我|陪我|陪着我|陪着|缓一缓|共情"
    r"|别急着(?:分析|给建议|讲道理|说教|问|劝|开导|教我|帮我|替我|规划|判断)"
    r"|别(?:讲|说)(?:大)?道理|别分析|别追问|别催|开导|纸巾|坐旁边|安静|等我说完|等我缓"
    r"|别(?:忙着|立刻|马上|一直)?(?:问|教我|劝|帮我|规划|甩|说没事)"
)

PURE_PROHIBITION = re.compile(
    r"^(?:以后|今后|你|请)*"
    r"(?:别|不要|不用|不必|不需要|不许|不准|不想)(?:再|先|老是|总是|一上来就|急着|那么|这么|一直|主动)?"
    r"(?:给我?|对我|跟我)?"
    r"(?:安慰|哄|共情|抱抱|抱一抱|陪我|陪着我|听我(?:说|讲)?|分析|讲(?:大)?道理|说教"
    r"|给建议|出主意|给意见|催|追问|劝|开导)"
    r"(?:我)?(?:了|吧|啊)?$"
)


def is_emotional_support_cue(text):
    if PURE_PROHIBITION.fullmatch(text.strip().rstrip("。！!")):
        return False
    if EMOTION_FRAME.search(text) and SUPPORT_ACTION.search(text):
        return True
    if SUPPORT_CUE.search(text) and SUPPORT_ACTION.search(text):
        return True
    return bool(EMOTION_CUE.search(text) and EMOTION_NEAR_ACTION.search(text))


ADVICE_CONTEXT = re.compile(
    r"建议|意见|主意|方案|做决定|决定前|拿主意|出主意|参谋|分析问题|分析情况|分析.{0,4}情况"
    r"|分析一下|分析下|帮我分析|利弊|优缺点|选项|选择|拿不定主意|纠结|商量"
)
ADVICE_STYLE_CUE = re.compile(
    r"直接|直说|先说|先给(?:结论|重点|选项|答案)|先讲|先列|先分析|先解释|多列|多给|列清楚|列出来|列一下"
    r"|铺垫|绕弯|抽象|具体|例子|讲清楚|说清楚|不要长篇|别太长"
    r"|说重点|讲重点|给重点|把重点说出来|说结论|给结论|下结论|把选项|把可选项"
    r"|术语|念教材|教材|听得懂|说人话|实际情况|背景|顾虑|走法|后果|摆出来|摆清楚"
    r"|列个表|列表格|面面俱到|最关键|余地|太满|问问我|多问|问我|先问"
    r"|好处.{0,6}坏处|坏处.{0,6}好处"
)
ADVICE_DIRECT_CUE = re.compile(
    r"绕弯|铺垫|直接告诉我(?:怎么办|怎么做|该怎么做)|直接说(?:结论|重点|答案|怎么办)"
    r"|先说结论|先给结论|先给重点|先讲重点|把重点说出来|举个例子|具体例子|实际例子"
)


ADVICE_FRAME = re.compile(
    r"(?:给|提|出|说)(?:我|点|些)?(?:建议|意见|主意|方案)(?:的时候|时)"
)


def is_advice_style_cue(text):
    if PURE_PROHIBITION.fullmatch(text.strip().rstrip("。！!")):
        return False
    if ADVICE_STYLE_CUE.search(text) and (
        ADVICE_CONTEXT.search(text) or ADVICE_DIRECT_CUE.search(text)
    ):
        return True
    if (ADVICE_FRAME.search(text)
            and not is_communication_style_cue(text)
            and not is_emotional_support_cue(text)):
        return True
    return False


LENGTH_VALUE_CUE = re.compile(
    r"(?:回复|回答|说|讲|解释|聊|写)(?:得)?(?:简短|详细|简洁)"
    r"|(?:简短|详细|简洁)(?:一点|一些|点|些)"
    r"|(?:别|不要|不用)(?:写|说|讲|解释|回复|回答)(?:得)?太(?:长|多|详细|啰嗦)"
    r"|(?:多|少)(?:说|讲|解释|写|回答|回复)"
    r"|(?:回复|回答|篇幅|表达)[^，,。！？!?]{0,6}(?:长|短|冗长|啰嗦)"
)
SELF_LENGTH = re.compile(r"我(?:说话|回复|回答|讲|说|写)[^，,。！？!?]{0,8}(?:简短|详细|简洁)")
DURABLE_PREFERENCE_CUE = re.compile(
    r"以后|今后|往后|从今往后|长期|平时|每次|总是|永远|一直以来|接下来平时"
    r"|更希望|先听着"
)


def is_communication_style_cue(text):
    if PURE_PROHIBITION.fullmatch(text.strip().rstrip("。！!")):
        return False
    if not LENGTH_VALUE_CUE.search(text):
        return False
    if SELF_LENGTH.search(text) and "你" not in text:
        return False
    return True


STRATEGY_CUE = re.compile(
    r"先听我(?:说|讲)|先听我把话|先让我把话|先倾听|你先听(?:着|我(?:说|讲)?)|听我(?:说|讲|吐槽)"
    r"|先陪我(?:聊|待)|先陪我把话|帮我梳理|陪我梳理|梳理(?:一下)?感受|理一理感受|梳理一下"
    r"|(?:给|告诉)我(?:一些|一个|点)?(?:的)?下一步建议|直接给我建议"
    r"|(?:一起|和我一起)想下一步|下一步(?:该|要)?(?:怎么|如何|做|办)|出主意|给意见|给(?:出)?方案"
    r"|一起想接下来|聊完.{0,8}想接下来|我说完你再(?:说|回应|开口)|先让我把话说完|倾听"
)


def is_strategy_preference_cue(text):
    stripped = text.strip().rstrip("。！!")
    if PURE_PROHIBITION.fullmatch(stripped):
        return False
    if not STRATEGY_CUE.search(text):
        return False
    if is_emotional_support_cue(text):
        return False
    if is_advice_style_cue(text):
        return False
    if is_communication_style_cue(text):
        return False
    return True
