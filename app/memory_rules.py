"""确定性记忆操作规则链解析器。

规则层只负责把用户原句解析成统一的 RuleOperation；关键词仅用于理解原句，
不把工作/家庭、备考、宠物等预设写入存储或读取逻辑。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.memory_scope import (
    CONDITIONAL_SCENE_PREFIX,
    IN_SCENE_PREFIX,
    SCENE_PREFIX,
    is_scope_label,
    normalize_scope_label,
)
from app.memory_types import RuleOperation

FactKind = str
FACT_NAMES = {"nickname": "称呼", "assistant_name": "助手称呼", "general": "个人事实"}
FACT_VALUE = re.compile(r"[\u3400-\u9fffA-Za-z0-9·]{1,16}")

QUOTED = re.compile(r"“[^”]*”|「[^」]*」|『[^』]*』|\"[^\"]*\"")
CLAUSE_SPLIT = re.compile(r"[，,]+")
SENTENCE_SPLIT = re.compile(r"[^。；;！!？?\n]+[。；;！!？?\n]*")
TEMPORARY = re.compile(r"只限|仅限|就今晚|就今天|这次(?:先|只|别|不要)?|这轮|本轮|今晚|今天|刚才|临时|上次")
STRONG_TEMPORARY = re.compile(r"只限|仅限|就今晚|就今天|这次|这轮|本轮|今晚|今天|临时")
CONDITIONAL = re.compile(r"^(?:如果|假如|假设|要是|比如|例如)|如果.{0,20}就")
REPORTED = re.compile(
    r"(?:同事|朋友|同学|室友|导师|他|她|书里|角色|别人|有人|那人|人家)"
    r"(?:(?:跟我)?(?:说|讲|觉得|认为|感觉|评价)|告诉我|让我|希望|要求|提到)"
    r"|(?:听|据)(?:别人|同事|朋友|同学|他说|人说)"
    r"|据说|听说|听别人说|传言|网上说"
)
LC_QUOTED = QUOTED
LC_REPORTED = REPORTED
LC_TEMPORARY = TEMPORARY
TECHNICAL_CUE = re.compile(r"代码|编程|技术|编译|调试|程序|函数|数据库|脚本", re.IGNORECASE)
CURRENT_LENGTH = re.compile(
    r"(?:这次|这轮|本轮)[，, ]*(?:先|请)?(?:回答|回复|说|解释)?(?:得)?(?:详细|简短|简洁|简单)(?:一?点)?"
)
WITHDRAW = re.compile(
    r"算了|撤回|别记(?!录|住|忆|下)(?:这个|这条|了)?|不要记(?!录|住|忆|下)(?:这个|这条|了)?|当我没说"
)
WITHDRAW_CLEAR = re.compile(
    r"(?:^|[，,\s])(?:算了[，,\s]*)?(?:我|让我)?撤回(?:吧|了|一下)?(?:$|[，,。！!？?\s])"
    r"|(?:^|[，,\s])撤回(?:刚才|前面|上面|之前)(?:说的|说的那句|记住的?|记的|的话|那句|那句话|内容|那条|这条|记忆|记录)?(?:$|[，,。！!？?\s])"
    r"|(?:^|[，,\s])撤回(?:这条|这个|那句|那句话|记忆|记录|要求|偏好)(?:$|[，,。！!？?\s])"
    r"|当我没说|别记了|不用记了|不要记了"
)
BARE_CALM = re.compile(r"算了(?:吧)?")
WITHDRAW_LAST = re.compile(r"别记(?:这个|这条|这件事)|不要记(?:这个|这条|这件事)|不用记(?:这个|这条|这件事)")
QUESTION = re.compile(
    r"[?？]$|(?:吗|呢)[。！!？?]*$|(?<![什怎这那多要])么[。！!？?]*$"
)
LC_QUESTION = QUESTION
AUTHORIZE = re.compile(
    r"(?:(?:请你|请|麻烦)?(?:你)?(?:帮我|帮忙)?)?(?:长期)?"
    r"(?:记住|记一下|记下来|记下|记着|记好|记得)"
    r"(?:啊|吧|就行|就好|这件事|这个|这条)?"
)
AUTH_CLAUSE = re.compile(
    r"^(?:(?:请你|请|麻烦)?(?:你)?(?:帮我|帮忙)?)?(?:长期)?"
    r"(?:记住|记一下|记下来|记下|记着|记好|记得)"
    r"(?:(?:这个|这条|这件事)?(?:昵称|称呼|名字|信息|偏好|内容)?)?(?:啊|吧|就行|就好)?$"
)
LASTING = re.compile(r"以后|今后|往后|长期|从现在起|下次起|下次|之后|往后")
LASTING_PREFIX = re.compile(r"^(?:你)?(?:以后|今后|往后|长期|从现在起|下次起|下次|之后)(?:请|你)?")
CONNECTOR = re.compile(r"^(?:还有|另外|而且|还要|也|顺便|对了|然后|并且|但|但是|不过)\s*")
PREFACE_AUTH = re.compile(r"我.{0,12}的时候(?:你)?(?:请)?(?:长期)?记住")
FILLER = re.compile(
    r"^(?:我听着|这样感觉会自然一点|这样|感觉会自然一点|就行|就好|吧|啊|呢|呀|啦|"
    r"这是我的偏好|就是我的偏好|我的偏好|谢谢|好的|行|可以|'?记住了|记下来|明白|知道了)$"
)
LC_FILLER = re.compile(
    r"^(?:这是我的偏好|就是我的偏好|我的偏好|这是(?:我)?的(?:长期)?(?:偏好|要求)|"
    r"就行|就好|吧|啊|呢|呀|啦|谢谢|好的|行|可以|记住了|记下来|明白|知道了)$"
)

SCOPE_CUES = {
    "technical": re.compile(r"技术|代码|编程|调试|程序|函数|数据库|脚本|写代码|讨论代码"),
    "emotional_support": re.compile(r"难过|倾诉|伤心|吐槽|心情不好|难受|烦心"),
}
SCOPED_DETAILED = re.compile(
    r"详细|细致|多讲|多说|多解释|展开|多聊|多一点|长一点|具体"
)
SCOPED_BRIEF = re.compile(
    r"简短|简洁|简单|短一点|短点|短一些|少说|少讲|少解释|少说话|少一点|别太长|别啰嗦|别展开"
    r"|别(?:写|说|讲|解释|回复|回答)(?:得)?太(?:长|多)|不要(?:写|说|讲|解释|回复|回答)(?:得)?太(?:长|多)"
)
SCOPED_NEG_LEN = re.compile(
    r"(?:不用|别|不要|不再|不必)(?:再)?(?:说得|回复得?|回答得?)?(?:太|那么)?(?P<len>详细|简短|啰嗦|简洁|简单)了"
)
NEG_LISTEN = re.compile(r"(?:不用|别|不要|不再|不必|不需要|不需|无需)(?:再)?(?:先)?听我(?:说|讲)(?:了)?")
NEG_REFLECT = re.compile(r"(?:不用|别|不要|不再|不必|不需要|不需|无需)(?:再)?(?:先)?(?:帮我|陪我)梳理(?:了)?")
NEG_NEXT = re.compile(
    r"(?:不用|别|不要|不再|不必|不需要|不需|无需)(?:再)?"
    r"(?:和我一起想下一步|给我(?:一些)?建议)(?:了)?"
)
NEG_NICK = re.compile(
    r"(?:别|不要|不用|不许|不想|别再|不用再|不再)(?:再)?(?:那么|这样|这么)?(?:叫|喊|称呼)我"
    r"(?P<value>[^，,。！？!?]{1,8}?)(?:了|吧|就行|就好)?$"
)
NICK_DELETE_BAD = re.compile(r"的|名字|什么|谁|哪|一声|一下|干嘛|妈|爸|家人|大家|别人|操心|担心|生气|难过")
NEG_ASSISTANT_NAME = re.compile(
    r"(?:别|不要|不用|不许|不想|别再|不用再|不再)(?:再)?(?:那么|这样|这么)?(?:叫|喊|称呼)你"
    r"(?P<value>[^，,。！？!?]{1,8}?)(?:了|吧|就行|就好)?$"
)
ASSISTANT_NAME_BAD = re.compile(
    r"我|他|她|它|大家|别人|什么|谁|哪|名字|称呼|昵称|一声|一下|干嘛|过来|过去|出来|出去|一起|吃饭|起床|上班|回家"
)
ASSISTANT_NAME_CALL = re.compile(
    r"^(?:以后|今后|往后|长期|从现在起|之后|下次起|下次)?"
    r"(?:你)?(?:可以|能|想|要|就)?(?:称呼你(?:为)?|叫你|喊你|叫|叫做)"
    r"(?P<value>.+)$"
)
ASSISTANT_NAME_CHANGE = re.compile(
    r"^(?:我)?(?:把)?你的?(?:名字|称呼|昵称)"
    r"(?:改成|改为|换成|设成|设为|定成|叫成|叫作?)"
    r"(?P<value>.+)$"
)
ASSISTANT_NAME_DIRECT = re.compile(
    r"^(?:你)?的?(?:名字|称呼|昵称)(?:是|叫|为|改成|改为|换成|设成|设为|定成)"
    r"(?P<value>.+)$"
)
ASSISTANT_NAME_GIVE = re.compile(
    r"^(?:我)?(?:"
    r"(?:给你|帮你|替你)(?:取|起)(?:个|一个)?(?:名字|名)(?:叫|是|为)?"
    r"|(?:给你|帮你|替你)(?:改|换)(?:个|一个)?(?:名字|称呼)?(?:叫|为|成)?"
    r")(?P<value>.+)$"
)
META_NEGATION = re.compile(r"(?:没有|没|不是|并不是|谁)(?:不)?(?:让|叫|要)你")
META_ECHO = re.compile(
    r"^(?:你|你们|他|她|他们|她们|朋友|同事|同学|别人|有人|人家)"
    r"(?:之前|以前|刚才|一直)?(?:说|讲|提到|希望|让|要求|问我)"
)
META_TOPIC = re.compile(
    r"(?:先听我说|听我说|先帮我梳理|梳理感受|下一步建议|陪伴偏好|回复篇幅|篇幅偏好|记忆操作偏好|互动边界|话题边界"
    r"|建议方式偏好|建议风格偏好|情绪支持偏好|安慰偏好|建议不建议|什么建议)"
)
META_REFERENCE = re.compile(
    r"(?:别提|不要再提|别再说|不要说|别再聊|别聊|别问|不要再问).{0,8}"
    r"(?:先听我说|听我说|先帮我梳理|梳理感受|下一步建议|陪伴偏好|回复篇幅|篇幅偏好|记忆操作偏好|互动边界|话题边界"
    r"|建议方式偏好|建议风格偏好|情绪支持偏好|安慰偏好)"
)
THIRD_PARTY_NICK = re.compile(
    r"(?:朋友|同事|同学|室友|导师|他|她|别人|有人|人家|家人|姐姐|哥哥|弟弟|妹妹)"
    r".{0,8}(?:叫|喊|称呼)我"
)
LC_NICK_RENAME = re.compile(
    r"(?:把)?(?:我的|我)?(?:昵称|称呼|名字)(?:改成|改为|换成|定成|设为|设成|设置成|设定为|设定成)(?P<value>.+)$"
)
SELF_NICK = re.compile(r"^(?:我的(?:名字|称呼|昵称)(?:是|叫)|我叫)(?P<value>.+)$")
NICK_CALL = re.compile(r"(?:改)?(?:叫我|称呼我|喊我)(?:为|做|成)?(?P<value>.+)$")
NICK_CHAT = re.compile(r"(?:我们|咱们)?(?:聊天|对话|说话)(?:时|的时候)?(?:就)?叫(?P<value>.+)$")
NICK_PERMISSION = re.compile(
    r"(?:可以|能)(?:直接|就)?(?:叫|喊|称呼)我"
    r"|(?:聊天|对话|说话)(?:的)?(?:时候|时).{0,6}(?:叫|喊|称呼)我"
)
NICK_REQUEST_QUESTION = re.compile(
    r"^(?:那)?(?:你)?(?:可以|能)(?:直接|就)?(?:叫|喊|称呼)我"
    r"(?:为|做|成)?(?P<value>[^，,。！？!?]{1,10}?)(?:吗|嘛)$"
)
LC_NICK_BAD = re.compile(r"起床|迟到|一起|过来|吃饭|上班|回家|早点|别|不要|快|我|你|他|她|着|过|嘛|什么|谁|哪|一声|一下|还是|或者|或是")
SCOPE_ONLY = re.compile(
    r"^(?:在)?(?:我们|咱们)?(?:聊|讨论|谈|说|用)?(?:技术|代码|编程|技术话题|"
    r"倾诉|难过|伤心|崩溃|吐槽|心情不好)(?:的)?(?:时候|时)?$"
)

LISTEN = re.compile(
    r"先听我说|先听我讲|先听我把话(?:说|讲)(?:完)?|先让我把话(?:说|讲)完|先倾听"
    r"|先陪我(?:聊|待)|先陪我把话(?:说|讲)完|先别打断|别打断我|先让(?:我|你)?听我(?:说|讲)"
)
REFLECT = re.compile(r"先帮我梳理|帮我梳理|帮我理一理|陪我梳理|梳理(?:一下)?感受|理一理感受")
NEXT_STEP = re.compile(
    r"(?:给|告诉)我(?:一些|一个|点)?(?:的)?(?:下一步)?建议"
    r"|(?:一起|和我一起)想下一步|直接给我建议"
    r"|下一步(?:该|要)?(?:怎么|如何|做|办)"
)
CONTEXT_CORRECTION = re.compile(
    r"(?:其实)?我(?:现在)?更想(?:让)?你(?:帮我|陪我)(?:一起)?(?:理理|梳理(?:一下)?)[，,]"
    r"(?:而)?不是(?:光|只)听(?:我说)?[。！!]?$"
)

# advice_style / emotional_support：给建议方式与情绪回应方式（阶段11规则提取）
ADVICE_CONTEXT = re.compile(
    r"建议|意见|主意|方案|做决定|拿主意|出主意|参谋|分析问题|分析一下|分析下|利弊|优缺点|选项|选择"
)
ADVICE_STYLE_CUE = re.compile(
    r"直接|直说|先说|先给|先讲|先列|先分析|先解释|多列|多给|列清楚|列出来|列一下"
    r"|铺垫|绕弯|抽象|具体|例子|讲清楚|说清楚|不要长篇|别太长"
    r"|说重点|讲重点|给重点|把重点说出来|说结论|给结论|下结论|把选项|把可选项"
)
ADVICE_DIRECT_CUE = re.compile(
    r"绕弯|铺垫|直接告诉我(?:怎么办|怎么做|该怎么做)|直接说(?:结论|重点|答案|怎么办)"
    r"|先说结论|先给重点|先讲重点|把重点说出来|举个例子|具体例子|实际例子"
)
EMOTION_STATE = (
    r"心情不好|心情很差|心情差|心情低落|情绪不好|情绪低落|压力大|心里堵|堵得慌|"
    r"难过|伤心|委屈|想哭|哭|崩溃|焦虑|压力|烦躁|低落|难受|不开心|不高兴|郁闷|沮丧|无助|"
    r"心累|疲惫|失落|孤独|失眠|睡不着|害怕|紧张|撑不住|绷不住|受不了|破防|想不开|吐槽|倾诉"
)
EMOTION_FRAME = re.compile(
    rf"(?:我)?(?:平时|每次|一般|偶尔)?(?:我)?(?:{EMOTION_STATE})"
    rf"[^，,。！？!?]{{0,10}}?(?:的时候|时)"
)
EMOTION_SUPPORT_ACTION = re.compile(
    r"安慰|抱抱|抱一抱|抱一下|理解|听我|倾听|陪我|陪着我|缓一缓|缓一下|共情|让我说|让我把话说完"
    r"|站在我|心疼|关心|照顾|递纸巾|拍拍|别急着(?:分析|给建议|讲道理|说教)"
    r"|别(?:讲|说)(?:大)?道理|别分析|不要分析|先别分析|别问原因|别追问|不要追问|别催"
)
SUPPORT_CUE = re.compile(
    r"共情|安慰|抱抱|抱一抱|理解(?:我)?的?感受|缓一缓|别问原因|别分析|不要分析"
)
SUPPORT_FRAME = re.compile(
    r"^(?:你)?(?:"
    r"(?:每次|平时|一般|总是)?(?:安慰|哄|倾听|陪|陪着我|理解)[^，,。！？!?]{0,8}?(?:的时候|时)"
    r"|(?:每次|平时|一般|总是)(?:安慰|哄|倾听|陪)[^，,。！？!?]{0,6}?"
    r")"
)
STYLE_PREF_PREFIX = re.compile(
    r"^(?:我)?(?:更|比较|很|特别|最好)?(?:喜欢|希望|想要|需要|习惯)(?:你|我)?"
)
ADVICE_FRAME = re.compile(
    r"^(?:(?:出主意|拿主意|做决定|参谋|分析问题|分析一下|分析下)"
    r"|(?:你|我)?的?(?:建议|意见|主意|方案|决定|参谋)"
    r"|(?:给|提|出|告诉|提供|做|问)(?:我|我们|点|一些|一个|几个|几种|下|一下)?(?:的)?"
    r"(?:建议|意见|主意|方案|决定|参谋))"
    r"(?:的时候|时)?"
)
STYLE_LEAD = re.compile(
    r"^(?:请你|请|麻烦|你)(?=(?:先|多|少|别|不要|不用|最好|尽量|直接|把|帮|给|陪|安|抱|听|理|缓|共|讲|说|站|关|心|照|递|拍))"
)
STYLE_TRAIL = re.compile(r"(?:就行|就好|吧|啊|呢|呀|啦|哦|嘛|这样)+$")
STYLE_CONT_START = re.compile(
    r"^(?:先|多|少|别|不要|不用|最好|尽量|直接|把|帮我|陪|讲|说|列|给|理解|安慰|抱|听|具体)"
)
STYLE_ADVICE_CONT_CUE = re.compile(
    r"结论|重点|选项|利弊|优缺点|例子|铺垫|绕弯|抽象|具体|解释|原因|步骤|细节|清楚|长篇|建议|方案|分析"
    r"|直接(?:告诉|说|讲)"
)
STYLE_EMOTION_CONT_CUE = re.compile(
    r"安慰|抱|理解|感受|情绪|听|陪|缓|共情|道理|分析|原因|建议|追问|催|讲|说|让我"
)

DELETE_VERB = re.compile(r"删除|删掉|忘记|忘掉|取消|撤销|清除|移除")
NEGATED_DELETE = re.compile(r"(?:别|不要|不用|不能|不许)(?:再)?(?:删|删掉|删除|忘掉|忘记|取消|撤销|清除)")
AMBIGUOUS_DELETE = re.compile(
    r"(?:把之前(?:记|保存)的(?:那条)?(?:删掉|删除|忘掉|忘记)"
    r"|把刚才(?:记|保存)的(?:那条)?(?:删掉|删除|忘掉|忘记)"
    r"|删除全部记忆|忘掉所有记忆|把记忆都删掉|删除刚才记的(?:偏好)?)"
)
AMBIGUOUS_SAVE = re.compile(
    r"(?:请|帮我)?(?:长期)?(?:记住|记一下|记下来)"
    r"(?:这件事|那件事|这个|刚才那条|刚才说的|刚才讲的|上面说的|我刚才说的|我上面说的)(?:吧)?"
)
AMBIGUOUS_REMOVE = re.compile(r"(?:请)?(?:忘记|忘掉|删除)(?:我(?:之前)?说的)?(?:这件事|那件事|这个|那条)(?:吧)?")
REMOVE_OBJECT = re.compile(
    r"(?:请)?(?:(?:删除|忘掉|忘记)(?P<leading>.+)|把(?P<wrapped>.+?)(?:删掉|删除|忘掉|忘记))(?:吧)?"
)
SAVED_PREFIX = re.compile(r"^(?:(?:我)?(?:之前|刚才)?(?:保存|记下|记住|记)的|(?:我|之前|刚才)的)")
DELETE_SCOPES = (
    re.compile(r"(?:长期)?陪伴偏好(?:记忆|信息)?"),
    re.compile(r"(?:长期)?(?:回复)?篇幅偏好(?:记忆|信息)?"),
    re.compile(r"(?:长期)?建议(?:方式|风格)?偏好(?:记忆|信息)?"),
    re.compile(r"(?:长期)?(?:情绪支持|情感支持|情绪回应|安慰)偏好(?:记忆|信息)?"),
    re.compile(r"画像|用户画像|个人事实|事实记录|保存的事实"),
    re.compile(r"称呼|昵称|名字"),
    re.compile(r"(?:互动|话题)?边界"),
    re.compile(r"记忆操作偏好"),
)

# 记忆操作偏好：目标保留开放文本，只做轻量归一化
OPERATION_AVOID = re.compile(
    r"(?:(?:请|你)?)(?P<verb>不要|别|不用|不许|不准|不能|不需要)(?:再|主动)?"
    r"(?:记录|保存|记下|记住|记(?!错|恨|挂|混|偏))(?P<target>.+)"
)
OPERATION_ALLOW = re.compile(
    r"(?:(?:请|你)?)(?P<verb>可以|允许|能)(?:你)?(?:重新|再次|再)?"
    r"(?:记录|保存|记下|记住|记(?!错|恨|挂|混|偏))(?P<target>.+)"
)
OPERATION_ONLY_ALLOW = re.compile(
    r"(?:以后|今后|之后|请)?(?:只|仅)(?:记|记录|保存)(?!得)(?P<target>.+)"
)
OPERATION_DROP_SPECIFIC = re.compile(
    r"^(?:请)?(?:不要|别|不用|不必|不需要)(?:再)?记(?!录|下|住|着|得)(?P<content>.+?)了[。！!]?$"
)
TEMP_COMMAND_CUE = re.compile(
    r"记住|记下|记一下|偏好|回答|回复|说话|简短|简洁|详细|篇幅|策略|听我说|梳理|建议|别|不要"
)
OP_TARGET_DEICTIC = re.compile(r"^(?:这个|这条|这件事|这些|刚才说的|刚才的|任何内容|东西|它|这个了)$")
OP_TOPIC_DEICTIC = re.compile(
    r"^(?:这|那)(?:个|件|些|种|次)?(?:事|事情|话题|方面)?$"
    r"|^(?:刚才|之前|上次|以前)的?(?:事|事情|话题)?$"
)

# 互动边界：关键词只用于规则理解，写入后统一为开放 topic_key / boundary_value
PROHIBITION_VERB = re.compile(
    r"(?:别|不要|不用|不能|不可以|不得|不想|不许|不准|不需要|不愿|不聊|别再|别老|别总|少)"
    r"(?:那么|这样|这么|主动|再|老|总|随便|自己|替我|跟我|你|我)*(?:问|提(?:起)?|聊|谈|说|碰|管|关心|打听|挖|猜)(?:起|到)?"
)
TOPIC_OPEN = re.compile(
    r"(?P<topics>[^，,。！？!?]{1,36}?)(?:这些|两个|都)?(?:话题)?(?:都)?(?:由|让)我(?:先)?(?:来)?(?:提|说|聊|问|决定|开口)(?:了|吧)?$"
)
TOPIC_OPEN_STOP = re.compile(r"^(?:就|先|请|你|我|他|她|等|听|让|别|不要|再|那就|那|快|赶紧)+$")
LIFT_TOPIC = re.compile(
    r"(?<![不没未别无太再])(?:可以|能)(?:主动)?(?:再)?(?:问|提|聊|谈|说|碰|管|关心|打听)(?:起|到)?(?:我的|我)?(?P<topic>[^，,。！？!?]{1,16}?)(?:了|吧|$)"
    r"|不用(?:再)?回避(?:我的|我)?(?P<topic2>[^，,。！？!?]{1,16})"
)
BEHAVIOR_CUE = re.compile(
    r"催|逼|数落|说教|评价|评判|指责|埋怨|打断|追问|教育|教训|大道理|鸡汤|讲道理"
    r"|给建议|给(?:我)?(?:建议|压力)|拿我和|比较我|替我做决定|替我做主|一上来就|总是分析"
)
BEHAVIOR_PROHIBIT = re.compile(
    r"(?:请)?(?:别|不要|不用|不必|不许|不准|不想)(?:那么|这样|这么|总是|老|再|总|一上来就|急着)*"
    r"(?P<action>[^，,。！？!?]{2,30})"
)
TOPIC_SUFFIX = re.compile(r"(?:的)?(?:事情|事|话题|情况|方面|问题|相关(?:的)?事|这块|这方面|记录|记忆)$")
TOPIC_PREFIX = re.compile(r"^(?:再|主动|关于|有关|我的|我|跟你的|你的|和我|跟我)+")
TOPIC_SPLIT = re.compile(r"[、，,/]|和|与|及|以及")
GENERAL_DELETE = re.compile(
    r"(?:删除|删掉|清除|忘记|忘掉|移除)(?:关于|有关)?(?:我的|我)?(?P<target>[^，,。！？!?]{1,30}?)(?:的)?(?:记忆|记录|信息|事实)(?:吧|了)?$"
)
BOUNDARY_DELETE_TARGET = re.compile(
    r"(?:删除|删掉|清除|取消|撤销|移除)(?:关于)?(?P<target>[^，,。！？!?]{1,20}?)(?:的)?(?:话题|互动)?边界"
)

FACT_START = re.compile(
    r"^(?:我|在|正在|准备|备考|喜欢|爱|讨厌|不吃|不喝|对[^，,。]{1,8}过敏"
    r"|叫|是|来自|住在|从事|做|学|读|养|有)"
)
FACT_EXCLUDE = re.compile(r"^(?:你|他|她|它|这|那|我们|大家)|(?:呢|吗|么)[。！!？?]*$")
FACT_META = re.compile(
    r"^(?:我(?:说|讲|提)(?:过)?的(?:话|内容)"
    r"|我的(?:名字|称呼|昵称|信息|资料|偏好|记忆|生日|电话|手机号|住址|地址|爱好|喜好)(?:是什么)?)$"
)
SCENE_LIMITED = re.compile(
    r"^(?:(?:遇到|面对).{1,12}(?:问题|情况|时候|时)|(?:聊|谈|讨论|说到|提到)(?!得))"
)
SELF_EVALUATION_TOPIC = re.compile(
    r"^我.{0,6}(?:啰嗦|话多|烦|胖|丑|笨|老|慢|不行|不好|错了|了)$"
)
FACT_VALUE_BAD = re.compile(r"[\n\r]")


@dataclass(frozen=True)
class RuleParseResult:
    operations: tuple[RuleOperation, ...] = ()
    remaining: str | None = None
    withdrawn: bool = False


def _val(value: str) -> str:
    return value.strip().rstrip("。！!？?，,；;：:").strip()


def _strip_connectors(part: str) -> str:
    return CONNECTOR.sub("", part.strip()).strip()


def _scope_of(text: str) -> str | None:
    body = _strip_prefixes(text)[0]
    subject = SCENE_PREFIX.match(body) or IN_SCENE_PREFIX.match(body) or CONDITIONAL_SCENE_PREFIX.match(body)
    if subject:
        label = normalize_scope_label(subject["label"])
        for scope, pattern in SCOPE_CUES.items():
            if pattern.fullmatch(label):
                return scope
        if is_scope_label(label):
            return label
    for scope, pattern in SCOPE_CUES.items():
        if pattern.search(text):
            return scope
    return None


def explicit_scene_scope(text: str) -> str | None:
    body = _strip_prefixes(text)[0]
    if any(pattern.match(body) for pattern in (SCENE_PREFIX, IN_SCENE_PREFIX, CONDITIONAL_SCENE_PREFIX)):
        return _scope_of(text)
    return None


def scope_of(text: str) -> str | None:
    return _scope_of(text)


def _length_value(text: str) -> str | None:
    if re.search(r"(?:别|不要|不用)(?:太|那么|这么)?简短|(?:别|不要|不用)太简单", text):
        return "detailed"
    if SCOPED_BRIEF.search(text):
        return "brief"
    if SCOPED_DETAILED.search(text):
        return "detailed"
    return None


def length_value(text: str) -> str | None:
    return _length_value(text)


def _strip_prefixes(clause: str) -> tuple[str, bool, bool]:
    body = _strip_connectors(clause)
    lasting = False
    for _ in range(3):
        match = LASTING_PREFIX.match(body)
        if not match:
            break
        lasting = True
        body = body[match.end():].lstrip("，,：: ")
    auth = False
    if PREFACE_AUTH.match(body):
        auth = True
        body = PREFACE_AUTH.sub("", body).lstrip("，,：: ")
    match = AUTHORIZE.match(body)
    if match and not re.search(r"(?:别|不要|不用|不许|不想)$", body[:match.start()].strip()):
        auth = True
        body = body[match.end():].lstrip("，,：: ")
    if body.startswith(("记住", "记一下", "记下来", "记下")):
        auth = True
        body = body[2:].lstrip("，,：: ")
    if body.startswith(("请你", "请", "麻烦")) and not auth:
        body = re.sub(r"^(?:请你|请|麻烦)", "", body).lstrip("，,：: ")
    return body, auth, lasting


def _sentence_authorized(sentence: str) -> bool:
    if QUESTION.search(sentence.rstrip()):
        return False
    for clause in CLAUSE_SPLIT.split(sentence):
        body, auth, lasting = _strip_prefixes(clause)
        if auth or lasting:
            return True
    return False


def _normalize_nickname(value: str) -> str | None:
    value = _val(value)
    value = re.sub(r"(?:就行|就好|吧|啊|呢|呀|啦|哦|嘛|这样|来叫|来称呼我)+$", "", value).strip()
    if not (1 <= len(value) <= 8) or not FACT_VALUE.fullmatch(value) or LC_NICK_BAD.search(value):
        return None
    return value


def _normalize_assistant_name(value: str) -> str | None:
    value = _val(value)
    value = re.sub(r"(?:就行|就好|吧|啊|呢|呀|啦|哦|嘛)+$", "", value).strip()
    value = value.strip("“”\"'「」『』")
    if not (1 <= len(value) <= 8) or not FACT_VALUE.fullmatch(value) or ASSISTANT_NAME_BAD.search(value):
        return None
    return value


def _clean_operation_target(raw: str) -> str | None:
    text = _val(raw)
    text = re.sub(r"(?:了|吧|啊|呢|呀|啦)+$", "", text)
    text = re.sub(r"^(?:再|主动)+", "", text)
    text = re.sub(r"^(?:我(?:的)?(?:全部|所有)?|跟我有关的|关于我的|关于|我的)", "", text)
    text = re.sub(r"的?(?:全部)?(?:信息|资料|记忆|记录|内容|数据|事情|事)$", "", text)
    text = re.sub(r"^我(?:的)?", "", text).strip("，,。 ：:")
    if (len(text) < 2 or OP_TARGET_DEICTIC.fullmatch(text)
            or re.search(r"刚才|上面|刚才说的|这个|这条|就行|吧$", text)
            or QUESTION.search(text) or len(text) > 40):
        return None
    return text


def _clean_topic(raw: str) -> str | None:
    text = _val(raw).strip("，,。 ：:")
    text = re.sub(r"^(?:再|主动|关于|有关|跟我|和我|跟|和)", "", text)
    for _ in range(2):
        text = TOPIC_PREFIX.sub("", text).strip()
        text = TOPIC_SUFFIX.sub("", text).strip()
    if len(text) >= 3 and text.endswith("上"):
        text = text[:-1]
    text = re.sub(r"(?:就行|就好|吧|啊|呢|了|呀|啦)+$", "", text).strip()
    if (not text or len(text) > 20 or QUESTION.search(text)
            or OP_TARGET_DEICTIC.fullmatch(text) or OP_TOPIC_DEICTIC.fullmatch(text)):
        return None
    return text


def _split_topics(raw: str) -> list[str]:
    text = re.sub(r"^(?:关于|有关|我的|我)", "", _val(raw))
    text = re.sub(r"^(?:聊不聊|要不要聊|谈不谈|说不说|提不提|是否聊|是否提)", "", text)
    text = re.sub(r"(?:这些|两个|都)?(?:话题)?$", "", text).strip()
    parts = [part.strip() for part in TOPIC_SPLIT.split(text) if part.strip()]
    topics = []
    for part in parts:
        cleaned = _clean_topic(part)
        if cleaned and cleaned not in topics:
            topics.append(cleaned)
    return topics


def _topic_prelude(body: str) -> str | None:
    """支持“关于前任的事，以后别主动提”这类跨分句主题前挂。"""
    text = _val(body)
    if not text:
        return None
    match = re.match(r"^(?:关于|有关|至于|说到|提到)(?P<topic>.+)$", text)
    if match:
        return _clean_topic(match.group("topic"))
    match = re.match(r"^(?P<topic>.+?)(?:的)?(?:事情|事|方面|话题|问题)$", text)
    if match:
        return _clean_topic(match.group("topic"))
    return None


def _topic_payload(topic: str) -> dict:
    return {
        "boundary_type": "topic_restriction",
        "topic_key": topic,
        "boundary_value": f"未经用户主动提及，不要主动讨论{topic}。",
    }


def _behavior_payload(body: str) -> dict | None:
    match = BEHAVIOR_PROHIBIT.search(body)
    if not match or QUESTION.search(body):
        return None
    action = match.group("action").strip().rstrip("吧了").strip()
    if not action:
        return None
    cleaned = re.sub(
        r"^(?:那么|这样|这么|总是|老|再|总|一上来就|急着|随便|给我?|对我|跟我|替我)+",
        "", action,
    ).strip()
    if not (BEHAVIOR_CUE.match(action) or BEHAVIOR_CUE.match(cleaned)):
        return None
    return {"boundary_type": "behavior_restriction", "boundary_value": f"不要{action}。"}


def _fact_payload(subtype: str, value: str) -> dict:
    return {"subtype": subtype, "fact_value": value}


def _pref_payload(value: str) -> dict:
    return {"preference_value": value}


def _set_fact(subtype: str, value: str, *, replace_current: bool = False) -> RuleOperation:
    return RuleOperation(
        "personal_fact", "set", payload=_fact_payload(subtype, value),
        subtype=subtype, scope_key="global", replace_current=replace_current,
    )


def _delete_fact(subtype: str, *, target: str | None = None, all_values: bool = False) -> RuleOperation:
    return RuleOperation(
        "personal_fact", "delete", subtype=subtype, target=target,
        all_values=all_values, scope_key="global",
    )


def _set_pref(type_id: str, value: str, *, scope: str = "global",
              replace_current: bool = False) -> RuleOperation:
    return RuleOperation(
        type_id, "set", payload=_pref_payload(value),
        scope_key=scope, replace_current=replace_current,
    )


def _delete_pref(type_id: str, *, value: str | None = None, scope: str | None = "global",
                 all_values: bool = True) -> RuleOperation:
    return RuleOperation(
        type_id, "delete", target=value, scope_key=scope, all_values=all_values,
    )


def _style_clause_body(clause: str) -> str:
    body = _strip_connectors(clause)
    for _ in range(3):
        match = LASTING_PREFIX.match(body)
        if not match:
            break
        body = body[match.end():].lstrip("，,：: ")
    preface = re.match(
        r"^(我[^，,。！？!?]{0,12}?的时候)(?:你)?(?:请)?(?:长期)?记住", body,
    )
    if preface:
        body = preface.group(1)
    else:
        match = AUTHORIZE.match(body)
        if match and not re.search(r"(?:别|不要|不用|不许|不想)$", body[:match.start()].strip()):
            body = body[match.end():]
    for _ in range(2):
        match = LASTING_PREFIX.match(body)
        if not match:
            break
        body = body[match.end():]
    body = body.lstrip("，,：: ")
    body = re.sub(r"^(?:请你|请|麻烦)", "", body).lstrip("，,：: ")
    return body.strip()


def _clean_style_value(text: str) -> str:
    value = _val(text)
    value = STYLE_LEAD.sub("", value).strip()
    value = re.sub(r"^(?:帮我|帮忙)", "", value).strip()
    for _ in range(2):
        cleaned = STYLE_TRAIL.sub("", value).strip("，,：: ")
        if not cleaned:
            break
        value = cleaned
    return value


def _clean_advice_part(text: str) -> str:
    value = _val(text)
    value = STYLE_PREF_PREFIX.sub("", value).strip()
    value = re.sub(r"^(?:帮我|帮忙)", "", value).strip()
    value = re.sub(
        r"^你(?=(?:给|提|出|做|拿|分析|参谋|告诉|说|讲|列|先|多|少|别|不要|直接))",
        "", value,
    ).strip()
    frame = ADVICE_FRAME.match(value)
    if frame:
        value = value[frame.end():].lstrip("，,：: ")
    value = re.sub(r"^(?:帮我|帮忙)", "", value).strip()
    value = re.sub(
        r"^(?:能|可以|应该|要|就)(?=(?:直接|先|多|少|别|不要|给|说|讲|列|具体|有|把|帮))",
        "", value,
    ).strip()
    return _clean_style_value(value)


def _strip_support_frame(body: str) -> str:
    match = SUPPORT_FRAME.match(body)
    if not match:
        return body
    return body[match.end():].lstrip("，,：: ")


def _is_style_continuation(body: str, kind: str) -> bool:
    if not body or len(body) > 40:
        return False
    if DELETE_VERB.search(body) or OPERATION_AVOID.search(body) or OPERATION_DROP_SPECIFIC.search(body):
        return False
    if not STYLE_CONT_START.search(body):
        return False
    cue = STYLE_EMOTION_CONT_CUE if kind == "emotion" else STYLE_ADVICE_CONT_CUE
    return bool(cue.search(body))


def _style_preference_operation(
    parsed: list[tuple[str, bool, bool, str]], temporary_sentence: bool,
) -> tuple[RuleOperation, set[int]] | None:
    if temporary_sentence and not any(lasting for _, _, lasting, _ in parsed):
        return None
    clauses = [clause for _, _, _, clause in parsed]
    if WITHDRAW.search("，".join(clauses)):
        return None
    bodies = [_style_clause_body(clause) for clause in clauses]
    joined = "，".join(body for body in bodies if body)
    if not joined:
        return None
    if (META_NEGATION.search(joined) or META_REFERENCE.search(joined)
            or META_ECHO.search(joined)):
        return None
    if any(OPERATION_AVOID.match(body) or OPERATION_DROP_SPECIFIC.match(body) for body in bodies):
        return None

    for idx, body in enumerate(bodies):
        frame = EMOTION_FRAME.search(body)
        if not frame:
            continue
        parts: list[str] = []
        tail = body[frame.end():].lstrip("，,：: ")
        if tail:
            parts.append(tail)
        consumed = {idx}
        for next_idx in range(idx + 1, len(bodies)):
            next_body = bodies[next_idx]
            if not next_body:
                continue
            if _is_style_continuation(next_body, "emotion"):
                parts.append(next_body)
                consumed.add(next_idx)
            else:
                break
        raw_value = "，".join(parts)
        if raw_value and EMOTION_SUPPORT_ACTION.search(raw_value):
            cleaned = [_clean_style_value(part) for part in parts]
            value = "，".join(part for part in cleaned if part)
            if value and len(value) <= 80:
                return _set_pref("emotional_support", value), consumed
        return None

    stripped_bodies = [_strip_support_frame(body) for body in bodies]
    has_support_frame = any(
        body and stripped != body for body, stripped in zip(bodies, stripped_bodies)
    )
    support_text = "，".join(body for body in stripped_bodies if body)
    if (SUPPORT_CUE.search(joined) or has_support_frame) and EMOTION_SUPPORT_ACTION.search(support_text):
        start = next(
            (
                idx for idx, body in enumerate(bodies)
                if body and (
                    SUPPORT_CUE.search(body) or EMOTION_SUPPORT_ACTION.search(body)
                    or re.search(r"大道理|讲道理", body)
                    or stripped_bodies[idx] != body
                )
            ),
            None,
        )
        if start is not None:
            parts = [stripped_bodies[start]]
            consumed = {start}
            for next_idx in range(start + 1, len(bodies)):
                next_body = bodies[next_idx]
                if not next_body:
                    continue
                if _is_style_continuation(next_body, "emotion"):
                    parts.append(stripped_bodies[next_idx])
                    consumed.add(next_idx)
                else:
                    break
            raw_value = "，".join(parts)
            if raw_value and EMOTION_SUPPORT_ACTION.search(raw_value):
                cleaned = [_clean_style_value(part) for part in parts]
                value = "，".join(part for part in cleaned if part)
                if value and len(value) <= 80:
                    return _set_pref("emotional_support", value), consumed

    has_context = bool(ADVICE_CONTEXT.search(joined))
    has_style = bool(ADVICE_STYLE_CUE.search(joined))
    if not (has_style and (has_context or ADVICE_DIRECT_CUE.search(joined))):
        return None
    start = next(
        (
            idx for idx, body in enumerate(bodies)
            if body and (
                ADVICE_CONTEXT.search(body) or ADVICE_STYLE_CUE.search(body)
                or ADVICE_DIRECT_CUE.search(body)
            )
        ),
        None,
    )
    if start is None:
        return None
    parts = [_clean_advice_part(bodies[start])]
    consumed = {start}
    for next_idx in range(start + 1, len(bodies)):
        next_body = bodies[next_idx]
        if not next_body:
            continue
        if _is_style_continuation(next_body, "advice"):
            parts.append(_clean_style_value(next_body))
            consumed.add(next_idx)
        else:
            break
    value = "，".join(part for part in parts if part)
    if not value or len(value) > 80:
        return None
    return _set_pref("advice_style", value), consumed


def _set_boundary(payload: dict) -> RuleOperation:
    return RuleOperation(
        "interaction_boundary", "set", payload=payload,
        subtype=payload["boundary_type"], scope_key="global",
    )


def _delete_boundary(*, subtype: str | None = None, target: str | None = None,
                     all_values: bool = False) -> RuleOperation:
    return RuleOperation(
        "interaction_boundary", "delete", subtype=subtype, target=target,
        all_values=all_values, scope_key="global",
    )


def _set_operation(operation: str, target: str) -> RuleOperation:
    return RuleOperation(
        "memory_operation_preference", "set",
        payload={"operation": operation, "target": target}, scope_key="global",
    )


def _clarify() -> RuleOperation:
    return RuleOperation("", "clarify", target="delete")


def _parse_scoped_length_text(text: str) -> list[tuple[str, str]] | None:
    command = QUOTED.sub("", str(text)).strip().rstrip("。！!.")
    if not command or not (LASTING.search(command) or AUTHORIZE.search(command)):
        return None
    if CONDITIONAL.search(command) or REPORTED.search(command) or WITHDRAW.search(command):
        return None
    if QUESTION.search(command) or STRONG_TEMPORARY.search(command):
        return None
    items: list[tuple[str, str]] = []
    for raw in re.split(r"[，,：:]+", command):
        clause = _strip_prefixes(_strip_connectors(raw))[0]
        if not clause:
            continue
        if SCOPED_NEG_LEN.search(clause) or NEG_LISTEN.search(clause) or NEG_REFLECT.search(clause) or NEG_NEXT.search(clause):
            return None
        scope = _scope_of(clause)
        length = _length_value(clause)
        if scope and length is None and (AUTH_CLAUSE.fullmatch(clause) or not clause):
            continue
        if length and scope:
            if clause.startswith("我") and "你" not in clause:
                return None
            items.append((scope, length))
            continue
        if scope or AUTH_CLAUSE.fullmatch(clause) or FILLER.fullmatch(clause) or SCOPE_ONLY.fullmatch(clause):
            continue
        if re.fullmatch(r"(?:你)?(?:长期)?记住", clause):
            continue
        return None
    deduped = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped or None


def parse_scoped_length(text: str) -> list[tuple[str, str]]:
    return _parse_scoped_length_text(text) or []


def _parse_delete(body: str) -> list[RuleOperation]:
    all_values = bool(re.search(r"全部|所有|都(?:删|清|忘)", body))
    scope = _scope_of(body)
    if scope and re.search(r"简短|详细|回复|篇幅|说话", body):
        return [_delete_pref("communication_style", value=_length_value(body), scope=scope)]
    named = BOUNDARY_DELETE_TARGET.search(body)
    if named:
        topic = _clean_topic(named.group("target"))
        if topic:
            return [_delete_boundary(subtype="topic_restriction", target=topic, all_values=all_values)]
    if re.search(r"陪伴偏好|回复策略|策略偏好", body):
        return [
            _delete_pref("strategy_preference", all_values=True),
            _delete_pref("advice_style", all_values=True),
            _delete_pref("emotional_support", all_values=True),
        ]
    if re.search(r"建议(?:方式|风格)?偏好|给建议.{0,4}偏好", body):
        return [_delete_pref("advice_style", all_values=True)]
    if re.search(r"情绪支持偏好|情感支持偏好|情绪回应偏好|安慰偏好", body):
        return [_delete_pref("emotional_support", all_values=True)]
    if re.search(r"篇幅偏好|回复篇幅", body):
        if scope:
            return [_delete_pref("communication_style", scope=scope, all_values=True)]
        return [_delete_pref("communication_style", scope=None, all_values=True)]
    operation_cancel = re.search(
        r"(?:取消|撤销|删除|清除|移除)(?:掉)?(?:我)?(?:的)?(?:关于)?"
        r"(?:不要|别|不用|不必|可以|允许)(?:再)?(?:记录|保存|记下|记住|记)(?P<target>.+)$",
        body,
    )
    if operation_cancel:
        target = _clean_operation_target(operation_cancel.group("target"))
        return [RuleOperation(
            "memory_operation_preference", "delete",
            target=target, all_values=target is None, scope_key="global",
        )]
    if re.search(r"记忆操作偏好", body):
        target_match = re.search(r"关于(?P<target>.+?)的(?:记忆)?操作偏好", body)
        target = target_match.group("target").strip() if target_match else None
        return [RuleOperation(
            "memory_operation_preference", "delete",
            target=target, all_values=target is None, scope_key="global",
        )]
    if (re.search(r"你的?(?:名字|称呼|昵称)|对你的称呼|给你起的(?:名字|称呼)", body)
            and not re.search(r"宠物|猫|狗", body)):
        return [_delete_fact("assistant_name")]
    if re.search(r"称呼|昵称|名字", body) and not re.search(r"宠物|猫|狗", body):
        return [_delete_fact("nickname")]
    if re.search(r"互动边界|话题边界", body):
        return [_delete_boundary(all_values=True)]
    if re.search(r"个人事实|事实记录|保存的事实", body):
        return [_delete_fact("general", all_values=True)]
    generic = GENERAL_DELETE.search(body)
    if generic:
        target = generic.group("target").strip()
        if target in ("全部", "所有", "之前保存"):
            return [_delete_fact("general", all_values=True)]
        if target not in ("我", "我的"):
            return [_delete_fact("general", target=target, all_values=all_values)]
    return []


def parse_clause(body: str, active: bool, inherited_scope: str | None = None, *,
                 authorized_fact: bool = False, topic_hint: str | None = None) -> list[RuleOperation]:
    if not body:
        return []
    if (NEGATED_DELETE.search(body) or META_NEGATION.search(body)
            or META_REFERENCE.search(body) or META_ECHO.search(body)):
        return []
    if re.search(r"别急|急着", body) and re.search(r"给建议|建议", body):
        return []

    scope = _scope_of(body) or inherited_scope

    if DELETE_VERB.search(body):
        if LIFT_TOPIC.search(body):
            match = LIFT_TOPIC.search(body)
            topic = _clean_topic(match.group("topic") or match.group("topic2") or "")
            if topic:
                return [_delete_boundary(subtype="topic_restriction", target=topic)]
        return _parse_delete(body)

    lift = LIFT_TOPIC.search(body)
    if lift:
        topic = _clean_topic(lift.group("topic") or lift.group("topic2") or "")
        if topic:
            return [_delete_boundary(subtype="topic_restriction", target=topic)]

    if scope and SCOPED_NEG_LEN.search(body):
        match = SCOPED_NEG_LEN.search(body)
        value = "detailed" if match.group("len") == "详细" else "brief"
        return [_delete_pref("communication_style", value=value, scope=scope, all_values=False)]
    if not scope and SCOPED_NEG_LEN.search(body) and not SCENE_LIMITED.match(body):
        match = SCOPED_NEG_LEN.search(body)
        value = "detailed" if match.group("len") == "详细" else "brief"
        return [_delete_pref("communication_style", value=value, scope="global", all_values=False)]

    if NEG_LISTEN.search(body):
        return [_delete_pref("strategy_preference", value="listen", all_values=False)]
    if NEG_REFLECT.search(body):
        return [_delete_pref("strategy_preference", value="reflect", all_values=False)]
    if NEG_NEXT.search(body):
        return [_delete_pref("strategy_preference", value="next_step", all_values=False)]
    neg_nick = NEG_NICK.search(body)
    if neg_nick and not NICK_DELETE_BAD.search(neg_nick.group("value")) and _normalize_nickname(
        neg_nick.group("value")
    ):
        return [_delete_fact("nickname")]
    neg_assistant = NEG_ASSISTANT_NAME.search(body)
    if neg_assistant and _normalize_assistant_name(neg_assistant.group("value")):
        return [_delete_fact("assistant_name")]

    # “别记我的猫叫豆包了”是删除具体事实；“不要记我家的信息”才是长期操作偏好
    drop = OPERATION_DROP_SPECIFIC.search(body)
    if drop:
        content = drop.group("content").strip()
        if content and not re.search(r"(?:信息|事情|内容|偏好|记录|话题)$", content):
            return [_delete_fact("general", target=content)]
    # 记忆操作偏好：显式不要/可以记录某类信息
    avoid = OPERATION_AVOID.match(body)
    if avoid:
        target = _clean_operation_target(avoid.group("target"))
        if target:
            return [_set_operation("avoid_recording", target)]
    allow = OPERATION_ALLOW.match(body) or OPERATION_ONLY_ALLOW.match(body)
    if allow:
        target = _clean_operation_target(allow.group("target"))
        if target:
            return [_set_operation("allow_recording", target)]

    # 开放式主题边界：由我先提 / 别主动提
    open_match = TOPIC_OPEN.search(body)
    if (open_match and not TOPIC_OPEN_STOP.fullmatch(open_match.group("topics").strip())
            and (active or len(body) <= 40)):
        topics = _split_topics(open_match.group("topics"))
        if topics:
            return [_set_boundary(_topic_payload(topic)) for topic in topics]
    prohibition = PROHIBITION_VERB.search(body)
    if prohibition:
        raw_topic = body[prohibition.end():].strip("，,。！？!? ：:")
        if not raw_topic and topic_hint:
            raw_topic = topic_hint
        if (raw_topic and not META_TOPIC.search(raw_topic)
                and not SELF_EVALUATION_TOPIC.match(raw_topic)
                and (active or re.search(r"主动|总|老|每次|随时", body))):
            topics = _split_topics(raw_topic)
            if topics:
                return [_set_boundary(_topic_payload(topic)) for topic in topics]

    behavior = _behavior_payload(body)
    if behavior and (active or re.search(r"总|老|每次|随时|主动", body)):
        return [_set_boundary(behavior)]

    if scope and active and not (body.startswith("我") and "你" not in body):
        value = _length_value(body)
        if value:
            return [_set_pref("communication_style", value, scope=scope)]
    if active and not scope and not body.startswith("我") and not SCENE_LIMITED.match(body):
        value = _length_value(body)
        if value and (
            re.search(r"回复|回答|说话|篇幅|方式|表达|一点|点|简短|简洁|啰嗦|长一点|短一点", body)
            or re.search(
                r"(?:多|少)(?:说|讲|解释|写|回答|回复)"
                r"|(?:说|讲|解释|写|回答|回复)(?:得)?(?:简短|简洁|简单|详细|啰嗦|短|长)"
                r"|(?:别|不要|不用)(?:写|说|讲|解释|回复|回答)(?:得)?(?:太|那么)?(?:长|详细|啰嗦)",
                body,
            )
        ):
            return [_set_pref("communication_style", value, scope="global")]

    if active:
        if LISTEN.search(body):
            return [_set_pref("strategy_preference", "listen", replace_current=True)]
        if REFLECT.search(body):
            return [_set_pref("strategy_preference", "reflect", replace_current=True)]
        if NEXT_STEP.search(body):
            return [_set_pref("strategy_preference", "next_step", replace_current=True)]

    if ("猫" not in body and "狗" not in body and "宠物" not in body
            and not THIRD_PARTY_NICK.search(body)
            and not re.match(r"^(?:请)?(?:别|不要|不用|不许|不准|不想)", body)):
        for pattern in (ASSISTANT_NAME_CHANGE, ASSISTANT_NAME_DIRECT, ASSISTANT_NAME_GIVE):
            match = pattern.match(body)
            if match:
                value = _normalize_assistant_name(match.group("value"))
                if value:
                    return [_set_fact("assistant_name", value, replace_current=True)]
        assistant_permission = bool(re.match(r"^(?:你)?(?:可以|能)(?:叫|叫做)", body))
        if active or assistant_permission:
            match = ASSISTANT_NAME_CALL.match(body)
            if match:
                value = _normalize_assistant_name(match.group("value"))
                if value:
                    return [_set_fact("assistant_name", value, replace_current=True)]

    nick_permission = NICK_PERMISSION.search(body)
    if ("猫" not in body and "狗" not in body and "宠物" not in body
            and not THIRD_PARTY_NICK.search(body)
            and not re.match(r"^(?:请)?(?:别|不要|不用|不许|不准|不想)", body)):
        match = LC_NICK_RENAME.search(body)
        if match:
            value = _normalize_nickname(match.group("value"))
            if value:
                return [_set_fact("nickname", value, replace_current=True)]
        if active or nick_permission:
            match = NICK_CALL.search(body) or NICK_CHAT.search(body) or SELF_NICK.search(body)
            if match:
                value = _normalize_nickname(match.group("value"))
                if value:
                    return [_set_fact("nickname", value, replace_current=True)]

    # 普通事实要求保存授权；其他偏好里的长期措辞不能授权保存附带自述。
    if authorized_fact and not FILLER.fullmatch(body) and not re.search(r"(?:时候|之前|时)$", body):
        text = _val(body)
        if (2 <= len(text) <= 60 and not FACT_VALUE_BAD.search(text) and not FACT_EXCLUDE.search(text)
                and not FACT_META.fullmatch(text)
                and not re.search(r"(?:别|不要|不许)(?:再)?(?:问|提|聊|说|叫|喊)", text)):
            if text.startswith(("我", "我的", "我家")):
                statement = text
            elif FACT_START.match(text):
                statement = "我" + text
            else:
                statement = None
            if statement and not QUESTION.search(statement):
                return [_set_fact("general", statement)]
    return []


def mixed_lifecycle_allowed(clause: str, ops, authorized: bool) -> bool:
    if any(op.operation == "expire" for op in ops):
        return True
    if authorized:
        return True
    if any(op.type_id == "interaction_boundary" and op.operation == "set" for op in ops):
        return True
    if any(op.type_id == "personal_fact" and op.operation == "set"
           and op.subtype == "assistant_name" for op in ops):
        return True
    if (any(op.type_id == "personal_fact" and op.operation == "set"
            and op.subtype == "nickname" for op in ops)
            and NICK_PERMISSION.search(clause)):
        return True
    if any(op.type_id == "memory_operation_preference" and op.operation == "set" for op in ops):
        return True
    if any(op.operation == "delete" for op in ops):
        return bool(
            DELETE_VERB.search(clause) or LIFT_TOPIC.search(clause)
            or OPERATION_DROP_SPECIFIC.search(clause)
        )
    if any(op.operation == "set" for op in ops):
        return bool(re.search(r"把.{0,20}(?:改成|改为|换成|定成|设为|改叫|叫做|名字)", clause))
    return False


def _reduce_ops(operations: list[RuleOperation]) -> list[RuleOperation]:
    """同一句中后面的显式设置覆盖前面同槽位设置。"""
    result: list[RuleOperation] = []
    for operation in operations:
        if operation.operation == "set":
            key = (operation.type_id, operation.subtype, operation.scope_key)
            result = [
                row for row in result
                if not (row.operation == "set" and (row.type_id, row.subtype, row.scope_key) == key
                        and operation.type_id in (
                            "strategy_preference", "communication_style",
                            "advice_style", "emotional_support", "nickname",
                        ))
            ]
        result.append(operation)
    return result


def _whole_command_operations(text: str) -> list[RuleOperation]:
    command = QUOTED.sub("", str(text)).strip().rstrip("。！!.").strip()
    if not command:
        return []
    if CONTEXT_CORRECTION.fullmatch(command):
        return [_set_pref("strategy_preference", "reflect", replace_current=True)]
    scoped = _parse_scoped_length_text(command)
    if scoped:
        return [_set_pref("communication_style", label, scope=scope) for scope, label in scoped]
    if AMBIGUOUS_SAVE.fullmatch(command):
        return [RuleOperation("", "clarify", target="save")]
    if AMBIGUOUS_REMOVE.fullmatch(command):
        return [_clarify()]
    family_delete = re.fullmatch(
        r"把(?P<target>.+?)(?:的)?(?:信息|资料|记录|事实)(?:都|全部)?"
        r"(?:删掉|删除|清除|忘掉|忘记)(?:吧)?。?",
        command,
    )
    if family_delete:
        target = family_delete.group("target").strip()
        if not re.search(r"之前|刚才|保存|所有|全部|记忆", target):
            core = _clean_operation_target(target)
            if core:
                return [_delete_fact("general", target=core)]
    removal = REMOVE_OBJECT.fullmatch(command)
    if removal and not CLAUSE_SPLIT.search(command):
        target = (removal["leading"] or removal["wrapped"]).removesuffix("吧")
        standard = SAVED_PREFIX.sub("", target)
        known = any(pattern.fullmatch(standard) for pattern in (*DELETE_SCOPES,))
        if not known and ("保存的" in target or "记忆" in target
                          or target.startswith(("我的", "我", "关于"))):
            if not re.search(r"关于", target):
                return [_clarify()]
    return []


def parse_memory_rules(text: str, *, mixed: bool = False) -> RuleParseResult:
    cleaned = LC_QUOTED.sub("（引述）", str(text)).strip()
    if not cleaned:
        return RuleParseResult()
    whole = _whole_command_operations(cleaned)
    if whole:
        return RuleParseResult(tuple(whole))

    operations: list[RuleOperation] = []
    remaining: list[str] = []
    withdrawn = False
    for raw in SENTENCE_SPLIT.findall(cleaned):
        sentence = raw.strip()
        if not sentence:
            continue
        if LC_QUESTION.search(sentence) or LC_REPORTED.search(sentence) or CONDITIONAL.search(sentence):
            if not LC_REPORTED.search(sentence) and not CONDITIONAL.search(sentence):
                request = NICK_REQUEST_QUESTION.fullmatch(sentence.strip().rstrip("。；;！!？?").strip())
                value = _normalize_nickname(request.group("value")) if request else None
                if value:
                    op = _set_fact("nickname", value, replace_current=True)
                    if mixed and not mixed_lifecycle_allowed(sentence, [op], False):
                        remaining.append(sentence)
                    else:
                        operations.append(op)
                    continue
            remaining.append(sentence)
            continue
        plain = sentence.rstrip("。；;！!？?").strip()
        if AMBIGUOUS_DELETE.search(plain):
            operations.append(_clarify())
            continue
        if WITHDRAW_CLEAR.fullmatch(plain) or WITHDRAW_LAST.fullmatch(plain):
            operations = []
            withdrawn = True
            continue
        if BARE_CALM.fullmatch(plain):
            remaining.append(sentence)
            continue
        clauses = [part.strip() for part in CLAUSE_SPLIT.split(plain) if part.strip()]
        parsed = []
        sentence_active = False
        sentence_authorized = False
        for clause in clauses:
            body, auth, lasting = _strip_prefixes(clause)
            parsed.append((body, auth, lasting, clause))
            sentence_active = sentence_active or auth or lasting
            sentence_authorized = sentence_authorized or auth
        current_scope = None
        temporary_sentence = bool(re.match(r"^(?:我)?(?:今晚|今天|这次|这轮|本轮)", plain))
        sentence_unused = []
        pending_topic = None
        pending_prelude_clause = None
        style_result = _style_preference_operation(parsed, temporary_sentence)
        style_op = style_result[0] if style_result else None
        style_consumed = style_result[1] if style_result else set()
        style_first = min(style_consumed) if style_consumed else None
        for index, (body, auth, lasting, clause) in enumerate(parsed):
            if index in style_consumed:
                if index == style_first and style_op is not None:
                    active = sentence_active or auth or lasting
                    if mixed and not mixed_lifecycle_allowed(clause, [style_op], active):
                        for used_index in sorted(style_consumed):
                            used_body, _, _, used_clause = parsed[used_index]
                            if used_body:
                                sentence_unused.append(used_clause)
                    else:
                        operations.append(style_op)
                continue
            if re.search(r"(?:别|不要|不用)(?:再)?记(?:我)?(?:刚才|上面|之前)(?:说|讲)?的", clause):
                operations = []
                withdrawn = True
                continue
            deleting_saved = bool(
                DELETE_VERB.search(clause)
                and re.search(
                    r"称呼|昵称|陪伴偏好|篇幅|策略偏好|建议方式偏好|建议风格偏好|情绪支持偏好|情绪回应偏好|安慰偏好"
                    r"|边界|记忆|个人事实", clause)
            )
            own_scope = _scope_of(clause)
            if WITHDRAW_CLEAR.search(clause):
                operations = []
                withdrawn = True
                continue
            if not deleting_saved and ((temporary_sentence and not lasting)
                    or (LC_TEMPORARY.search(clause) and
                        (auth or lasting or own_scope or TEMP_COMMAND_CUE.search(clause)))):
                sentence_unused.append(clause)
                continue
            if WITHDRAW_LAST.search(clause):
                if operations:
                    operations.pop()
                withdrawn = not operations
                continue
            if BARE_CALM.fullmatch(body):
                if operations:
                    operations = []
                    withdrawn = True
                continue
            avoid_match = OPERATION_AVOID.search(clause)
            if avoid_match and _clean_operation_target(avoid_match.group("target")) is None:
                # “别记我刚才说的”这类退指表达视为撤回，而不是长期偏好
                raw_target = avoid_match.group("target")
                if (re.search(r"刚才|上面|之前|刚才说的|这个|这条|这件事|这些", raw_target)
                        and not re.search(r"画像|工作|家庭|学习|称呼|偏好|宠物|备考|信息|记录", clause)):
                    if operations:
                        operations.pop()
                    withdrawn = True
                    continue
            if own_scope:
                current_scope = own_scope
            active = sentence_active or auth or lasting
            prelude_topic = _topic_prelude(body)
            if (prelude_topic and not pending_topic and not PROHIBITION_VERB.search(body)
                    and not DELETE_VERB.search(body)):
                pending_topic = prelude_topic
                pending_prelude_clause = clause
            ops = parse_clause(
                body, active, current_scope, authorized_fact=sentence_authorized,
                topic_hint=pending_topic,
            )
            if pending_prelude_clause and clause != pending_prelude_clause:
                used_hint = any(
                    op.type_id == "interaction_boundary"
                    and (op.payload or {}).get("topic_key") == pending_topic
                    for op in ops
                )
                if used_hint and pending_prelude_clause in sentence_unused:
                    sentence_unused.remove(pending_prelude_clause)
                pending_topic = None
                pending_prelude_clause = None
            if ops:
                if mixed and not mixed_lifecycle_allowed(clause, ops, active):
                    sentence_unused.append(clause)
                    continue
                operations.extend(ops)
                continue
            if (not body or LC_FILLER.fullmatch(body) or NEGATED_DELETE.search(body)
                    or (own_scope and (SCOPE_ONLY.fullmatch(body) or SCENE_PREFIX.fullmatch(body)))):
                continue
            sentence_unused.append(clause)
        if sentence_unused:
            remaining.append("，".join(sentence_unused))
    reduced = _reduce_ops(operations)
    return RuleParseResult(tuple(reduced), "。".join(remaining) if remaining else None, withdrawn)


def parse_lifecycle_result(text: str, *, mixed: bool = False):
    result = parse_memory_rules(text, mixed=mixed)
    return list(result.operations), result.remaining or ""


def parse_lifecycle(text: str):
    return list(parse_memory_rules(text).operations)
