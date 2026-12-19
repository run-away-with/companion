from dataclasses import dataclass
import re
from typing import Literal, Protocol
from unicodedata import normalize

from app.contracts import Choice, Strategy
from app.memory_rules import CURRENT_LENGTH, SUPPORT_CUE, TECHNICAL_CUE

STRATEGIES: dict[Strategy, str] = {
    "listen": "先倾听并回应具体感受。",
    "reflect": "帮助用户梳理发生的事和感受。",
    "next_step": "和用户一起讨论一个可行的下一步。",
}

StrategySource = Literal["explicit", "current", "continuation", "preference", "default", "custom"]
IDEA_ACTION = r"(?:想|琢磨|找)(?:个|一个|点)?(?:招儿?|法子|路子)(?!牌|呼|募|聘)"
LISTENER_TARGET = r"听(?:听)?我(?=$|[吧啊呀呢呗 ]|说|讲|聊|吐槽|倾诉|唠|把|慢慢|发完)"
CUES: dict[Strategy, re.Pattern[str]] = {
    "listen": re.compile(
        r"只想(?:跟你|和你)?(?:说|讲|聊|吐槽|被听)|(?:先|就)" + LISTENER_TARGET
        + r"|(?:想|希望)(?:先)?被听|(?:想|希望)(?:让你|你能)?(?:先)?" + LISTENER_TARGET
        + r"|你听着就行"
        r"|(?:想|让我)先把.{0,10}说完|(?:只|先)听(?:着|完)|还没讲到最难受"
        r"|(?:先|就)(?:这样)?陪我(?:说说|聊聊)(?:话)?|等我(?:把.{0,10})?说完"
        r"|(?:让我|我想|我只想|我得先)(?:先)?(?:从头(?:讲|说)|把.{0,10}(?:讲完|说完)|讲完|说完)"
    ),
    "reflect": re.compile(
        r"(?:帮我|陪我|跟你一起|一起)(?:先|再)?(?:理一理|理一下|理一遍|理理|梳理|捋一捋|理清|理顺|分清)"
        r"|(?:想|能否|能不能).{0,8}(?:想清楚|搞清楚|分清)"
        r"|(?:分不清|区分).{0,12}(?:实情|事实|猜测)|(?:帮我|陪我).{0,10}(?:整理思路|看清|分析)"
        r"|(?:你说|你觉得|你看)(?:我这样|我|这样|这)?(?:是不是|会不会是)(?:我)?"
        r"(?:注意力(?:被挤占|被分散|不集中)|分心|太(?:紧张|焦虑|着急)|压力太大)"
    ),
    "next_step": re.compile(
        r"想听.{0,10}(?:建议|办法|做法)|给(?:我)?(?:一个|个|点|些|一点|一些)?(?:具体(?:一点)?的?)?(?:建议|办法)"
        r"|(?:一起|帮我|给我)想(?:个|一个|点|些)?(?:更?具体(?:一点)?的?)?(?:办法|对策|下一步)"
        r"|(?:给|替|帮)我出(?:个|一个|点)?主意"
        r"|(?:有(?:没有|没)|给(?:我)?).{0,12}(?:办法|做法|解决方案)"
        r"|(?:第一步|下一步).{0,10}(?:做什么|怎么做|怎么办)|(?:你说)?我(?:到底|究竟)?(?:该|能)怎么办"
        r"|(?:我|你觉得我)(?:现在|接下来|明天)?该怎么(?:办|做|说|开口|安排|面对)"
        r"|(?:咋|怎么)(?:开.{0,3}口|跟.{0,9}说合适)|能不能[^。!?]{0,8}推荐|可以[^。!?]{0,6}推荐"
        r"|第一句(?:话)?(?:要|该|应该|可以|能)?怎么(?:说|开口)"
        r"|(?:怎么|如何)(?:开始|着手)|需要一个.{0,8}(?:指令|建议)|总得有个开场"
        r"|(?:今天|今晚|明天|接下来|这次|这会儿|这一?块).{0,16}(?:还能|能|该)怎么"
        r"(?:卡(?:一下|住)|限(?:一下|个上限)|设(?:个|一个)?(?:上限|停点)|少(?:刷|搜|看)一点)"
        r"|(?:给我|有没有).{0,20}(?:话术|开场白|(?:直接|当面)问的问题)"
        r"|给我(?:一个|个|点|些)?(?:今天|今晚|现在|当下|明天|明早).{0,6}建议"
        r"|(?:能不能|能否|可不可以|可以|帮我|给我|请|你能).{0,4}" + IDEA_ACTION
    ),
}
QUOTED = re.compile(r"“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|\"[^\"\n]*\"")
SEPARATORS = re.compile(r"([,。.!?;:\n]|但是|不过|可是)")
REPORTED = re.compile(r"(?:朋友|同事|同学|[他她])(?:说|问|希望|表示|提到)")
NEGATED = re.compile(r"(?:不|没|别|不用|无需|不必|不要|停止)(?:再|先|急着|马上|继续|想|要|让|去|请|试着|给我){0,5}$")
UNREQUESTED_ADVICE = re.compile(r"(?:不需要你|不用你|不要你|别)(?:再|老|继续)?(?:告诉|教)$|(?:上来就|老是|总是)(?:告诉|教)$")
REFUSAL = r"(?:不(?:用|想|要|必|需要|愿意)|别(?!的)|无需|不是(?:来|想)|拒绝)(?:再|先|急着|马上|继续|老|主动){0,4}"
GuidanceRefusal = Literal["no_advice", "no_analysis", "no_questions"]
REFUSALS: dict[GuidanceRefusal, re.Pattern[str]] = {
    "no_advice": re.compile(
        REFUSAL + r"(?:.{0,9}?(?:建议|想办法|给办法|出方案|找解决方案)"
        r"|(?:让)?(?:你)?(?:替|帮|给)我(?:出|拿)(?:个|一个|点)?主意"
        r"|(?:让)?(?:你)?(?:替|帮|给)我.{0,2}(?:一个|个|点)(?:更?具体(?:一点)?的?)?(?:办法|法子|建议|方案)"
        r"|(?:让)?(?:你)?(?:(?:替|帮|给)我)?" + IDEA_ACTION + r")"
    ),
    "no_analysis": re.compile(
        REFUSAL + r".{0,9}?(?:分析|梳理|剖析|比较|对比)"
        r"|(?<![特分区差辨识告性级个类])" + REFUSAL
        + r"(?:让|请)?(?:你)?(?:替我|帮我|陪我)?(?:先|再)?理一(?:理|下|遍)"
    ),
    "no_questions": re.compile(REFUSAL + r".{0,5}?(?:追问|问(?:我|进展|细节|问题|了|下去))"),
}
DELAY_ADVICE = re.compile(
    r"(?:法子|办法|建议|主意|方案).{0,8}(?:再问|再听|再谈|再聊|之后说|先不聊)"
    r"|(?:过会儿|等会儿|晚点).{0,8}再(?:问|听|聊|谈|商量|给).{0,6}(?:法子|办法|建议|主意|方案)"
)
CAUSE_HYPOTHESIS = re.compile(
    r"我(?:在猜|猜|怀疑|总觉得|不确定|有点怀疑).{0,18}(?:是不是|会不会|是否|因为)"
    r".{0,14}(?:紧张|害怕|担心|不安|怕|焦虑|心慌|分心|委屈|介意|压力)"
)
ASK_OPINION = re.compile(r"(?:你怎么看|你怎么理解|你觉得呢|你看有(?:这|这个)可能吗|是这么回事吗)")
ASK_PREFIX = re.compile(r"\s*(?:那|所以|嗯)?\s*")
TOPIC_CHANGE = re.compile(r"换(?:个|一下)?话题|说点别的")
REFLECT_FACTS = re.compile(
    r"(?:帮我|陪我|和我一起|跟我一起)(?:先)?(?:拆开看(?:看|一下)?|拆一拆|分一分)"
    r".{0,25}(?:事实|猜测|脑补|已经知道|已经发生|自己补出来|想当然)"
)
REFLECT_FEELINGS = re.compile(
    r"(?:跟我|和我|帮我|陪我)(?:一起)?(?:先)?(?:弄明白|弄清楚|搞明白|想明白)"
    r"\s*[,:]?\s*我(?:到底|究竟)?(?:是不是|是(?:因为)?|为什么(?:会)?|更)?(?:在)?"
    r"(?:生气|气|委屈|难受|在意|介意|担心|害怕|紧张|烦)"
)
COMPARE = re.compile(r"(?:只|就)(?:想|要|需|请|帮我|需要){0,3}(?:比较|对比|列出.{0,8}利弊)"
                     r"|各自的利弊|分别意味着什么|(?:决定|选择)(?:留给我|我自己来)"
                     r"|(?:帮我|陪我)把?.{0,12}利弊.{0,5}(?:理一理|梳理|比较)")
CHANGE = re.compile(
    r"(?:^|(?<=[,。.!?;\n]))\s*(?:算了|改成|换成|先改为)"
    r"|(?:^|(?<=[。.!?;\n]))\s*还是先|我改口|我改主意"
)
ORDER = re.compile(
    r"(?:先[^。!?;\n]{1,35}?|等我(?:把.{0,10})?说完[, ]*)"
    r"(然后(?:再)?|之后再|(?<![别不])再(?=给|帮|想|听|说|聊|谈|讨论|梳理|分析|考虑))"
)
CONTINUE = re.compile(
    r"(?:(?:好(?:的|啊)?|嗯)[,。 ]*|(?:那行|行(?:啊|吧)?|可以|成)[,。 ]+)?(?:那(?:就)?|就)?(?:"
    r"(?:按|照)(?:(?P<assistant>你(?:刚才|刚刚|刚)?说的)|我(?:刚才|刚刚|刚)?说的|刚才(?:说的)?|之前说的|这个|那个)"
    r"(?:来|做|办|继续)|(?:继续|接着)(?:刚才(?:说的)?|上一件事)(?:吧)?|刚才那个吧)(?:吧)?[。.!? ]*"
)
ASSISTANT_PROPOSAL = re.compile(
    r"(?:我们)?(?:可以|不妨|要不要|愿不愿意|要是你愿意|要是你想|如果你愿意|我建议)"
    r"|我们(?:就|先|一起)|我(?:来|可以)"
)


@dataclass(frozen=True)
class StrategyDecision:
    name: Strategy
    instruction: str
    source: StrategySource = "custom"


class StrategyRouter(Protocol):
    def __call__(
        self,
        choice: Choice,
        user_text: str,
        preferences: list[dict],
        recent_messages: list[dict[str, str]],
    ) -> StrategyDecision: ...


@dataclass(frozen=True)
class IntentSignal:
    position: int
    strategy: Strategy | None = None
    refusal: GuidanceRefusal | None = None


@dataclass(frozen=True)
class ConversationIntent:
    strategies: tuple[Strategy, ...]
    rejected_guidance: bool
    scope: str | None
    current_length: bool


def reflection_matches(clause: str, has_recent_hypothesis: bool, following: list[str]) -> list[re.Match[str]]:
    # A comma or colon can introduce the feeling or fact the user wants to unpack.
    context = clause + "".join(following) if following and following[0] in (",", ":") else clause
    matches = [
        match for pattern in (REFLECT_FEELINGS, REFLECT_FACTS)
        for match in pattern.finditer(context) if match.start() < len(clause)
    ]
    opinion = ASK_OPINION.search(clause)
    if opinion:
        lead = clause[:opinion.start()]
        follows_hypothesis = has_recent_hypothesis and ASK_PREFIX.fullmatch(lead)
        if CAUSE_HYPOTHESIS.search(lead) or follows_hypothesis:
            matches.append(opinion)
    return matches


def intent_signals(text: str) -> list[IntentSignal]:
    signals = []
    offset = 0
    hypothesis_window = 0
    clauses = SEPARATORS.split(text)
    for index in range(0, len(clauses), 2):
        clause = clauses[index]
        introduced_as_quote = index >= 2 and clauses[index - 1] == ":" and REPORTED.search(clauses[index - 2])
        following = clauses[index + 1:index + 3]
        if TOPIC_CHANGE.search(clause):
            hypothesis_window = 0
        if introduced_as_quote or REPORTED.search(clause):
            hypothesis_window = 0
        else:
            refusals = [(kind, match) for kind, pattern in REFUSALS.items() for match in pattern.finditer(clause)]
            refusals.extend(("no_advice", match) for match in DELAY_ADVICE.finditer(clause))
            signals.extend(IntentSignal(offset + match.start(), refusal=kind) for kind, match in refusals)
            for name, pattern in CUES.items():
                matches = list(pattern.finditer(clause))
                if name == "reflect":
                    matches.extend(reflection_matches(clause, hypothesis_window > 0, following))
                for match in matches:
                    prefix = clause[:match.start()].rstrip()
                    if NEGATED.search(prefix) or UNREQUESTED_ADVICE.search(prefix):
                        continue
                    if any(block.start() <= match.start() < block.end() for _, block in refusals):
                        continue
                    signals.append(IntentSignal(offset + match.start(), strategy=name))
            comparison = COMPARE.search(clause)
            if comparison:
                prefix = clause[:comparison.start()].rstrip()
                refused = any(kind == "no_analysis" for kind, _ in refusals)
                if not (refused or NEGATED.search(prefix)):
                    signals.append(IntentSignal(offset + comparison.start(), strategy="reflect"))
            if not following or following[0] not in (",", "。", ":"):
                hypothesis_window = 0
            elif CAUSE_HYPOTHESIS.search(clause):
                hypothesis_window = 2
            else:
                hypothesis_window = max(0, hypothesis_window - 1)
        offset += len(clause) + (len(following[0]) if following else 0)
    return sorted(signals, key=lambda signal: signal.position)

def resolve_signals(signals: list[IntentSignal]) -> tuple[tuple[Strategy, ...], bool]:
    blocked: dict[GuidanceRefusal, Strategy] = {"no_advice": "next_step", "no_analysis": "reflect"}
    requests: list[Strategy] = []
    refusals: set[GuidanceRefusal] = set()
    for signal in signals:
        if signal.strategy is not None:
            requests.append(signal.strategy)
            for refusal, strategy in blocked.items():
                if strategy == signal.strategy:
                    refusals.discard(refusal)
        if signal.refusal is not None:
            refusals.add(signal.refusal)
            if signal.refusal in blocked:
                requests = [name for name in requests if name != blocked[signal.refusal]]
    return tuple(requests), bool(refusals)


def analyze_intent(text: str) -> ConversationIntent:
    cleaned = QUOTED.sub(" ", normalize("NFKC", text))
    changes = list(CHANGE.finditer(cleaned))
    current = cleaned[changes[-1].start():] if changes else cleaned
    signals = intent_signals(current)
    strategies, rejected = resolve_signals(signals)
    order = ORDER.search(current)
    if order:
        split = order.start(1)
        first, first_rejected = resolve_signals([signal for signal in signals if signal.position < split])
        later, _ = resolve_signals([signal for signal in signals if signal.position >= split])
        if first and later and first[-1] != later[-1]:
            strategies = first
            rejected = first_rejected
    technical, emotional = bool(TECHNICAL_CUE.search(cleaned)), bool(SUPPORT_CUE.search(cleaned))
    scope = ("technical" if technical else "emotional_support") if technical != emotional else None
    return ConversationIntent(strategies, rejected, scope, bool(CURRENT_LENGTH.search(cleaned)))


def decision(name: Strategy, source: StrategySource) -> StrategyDecision:
    return StrategyDecision(name, STRATEGIES[name], source)


def referenced_intent(reference: re.Match[str], recent_messages: list[dict[str, str]]) -> ConversationIntent | None:
    role = "assistant" if reference.group("assistant") else "user"
    for message in reversed(recent_messages[-4:]):
        if message["role"] != role:
            continue
        text = normalize("NFKC", message["text"]).strip()
        if role == "assistant":
            if (proposal := ASSISTANT_PROPOSAL.search(text)) is None:
                return None
            text = text[proposal.start():]
        elif CONTINUE.fullmatch(text):
            continue
        earlier = analyze_intent(text)
        if len(set(earlier.strategies)) == 1 or (not earlier.strategies and earlier.rejected_guidance):
            return earlier
        return None
    return None


def route_strategy(
    choice: Choice,
    user_text: str,
    preferences: list[dict],
    recent_messages: list[dict[str, str]],
    *,
    intent: ConversationIntent | None = None,
) -> StrategyDecision:
    if choice != "auto":
        return decision(choice, "explicit")
    intent = intent or analyze_intent(user_text)
    if intent.strategies:
        return decision(intent.strategies[-1], "current")
    if intent.rejected_guidance:
        return decision("listen", "current")
    reference = CONTINUE.fullmatch(normalize("NFKC", user_text).strip())
    if reference:
        earlier = referenced_intent(reference, recent_messages)
        if earlier:
            return decision(next(iter(earlier.strategies), "listen"), "continuation")
        return decision("listen", "continuation")
    for preference in preferences:
        if preference["kind"] == "preferred_strategy":
            return decision(preference["value"], "preference")
    return decision("listen", "default")
