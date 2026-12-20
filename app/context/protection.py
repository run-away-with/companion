"""跨轮决策证据保护、前后对比与预算平局约束。

核心职责：
- detect：从最近历史中识别“助手提出方案/选项 → 用户接受、拒绝、修改或设定限制”的证据束；
- project / render：当预算重建丢掉了历史对时，把仍被引用的关键证据按原说话人和顺序补回；
- assess / Window：对比重建前后的对话、召回、摘要和记忆，确认新方案没有丢失关键证据；
- BudgetWindow / tie_reason：只有在对话证据完全相同、且明确对应某组受保护的用户决定时，
  才接受回复预算更大的候选，避免用更多输出空间换走证据。

本模块只做确定性文本分析，不访问存储，也不调用模型。
"""

import re
from dataclasses import replace
from app.providers.exp029_prompt import build_exp029_messages, memory_lines
from app.context.recall import tokenize
from app.context.corrections import historical_question
from unicodedata import normalize

P = re.compile
FOLLOW = P(
    r"之前|先前|说好|定好|定下|约好|原来|上次|刚才|上回|那[个种套条]|这个|继续|照.{0,6}[做来]|下一步|接着|刚刚|前面|先做|从哪|怎么[办走]|往下|步骤|顺序|按.{0,7}[做来]|当时|后来|换一个|别的办法"
)
PLAN = P(
    r"先.{1,60}(再|接着|然后|之后)|第一[步个种项]|方案|选项|办法[一二]|甲[是为、]|[ＡA][、:：是.]|一是.{1,70}二是|一[、.]|或[者是]|要么"
)
CHOOSE = P(
    r"第[一二三四五六\d][个种项条套步项]?|[甲乙丙丁][方项]|[AB][款项]|前者|后者|[选用挑][甲乙丙丁AB]"
)
COMPARE = P(r"对比|比较|利弊|哪[个种项条套]|两个|怎么选|选项|区别|分别|都列|各自")
CONF = P(
    r"(?:我|那|就|还是|那我|我们)?(?:同意|赞成|认可|接受|决定|采纳|选|定了|就按|就照|按这个|照这个|愿意试|想试试|采用|确定用|照着|可以照|没问题就|照你|按你|觉得.{0,9}可以)"
)
NO = P(
    r"不[要愿再想能]|不(?:太)?(?:接受|赞成|同意|合适|考虑|打算)|拒绝|先不|不行|算了|行不通|放弃|取消|别再|不选|不按|不照|不采纳|否决"
)
REV = P(
    r"改[到为成叫选用回]|更正|纠正|改了|变成|改主意|说错|说反|记错|重新定|换成|不再|作废|准确的是|应该是|不是.{1,20}而是"
)
LIMIT = P(
    r"不[能会可愿做去开吃]|没法|无法|禁止|只能|必须|限于|不超过|最多|至少|不方便|不能|不要|别再|不允许|不接受|仅限|要求|做不到|不想|不适合|不喜欢|不能碰|忌|过敏|没时间|没办法|不能用"
)
REQUIRE = P(
    r"限制|要求|考虑|不能|不要|得避|条件|注意|计划|怎么安排|行程|合适|适合|办法|安排|选择|按.{0,5}[做来]|忌口|哪[个种]|怎么选"
)
SIDE = P(
    r"朋友说|同事说|室友说|他[说选]|她[说选]|他们选|替.{1,6}问|别人说|假如|假设|如果|要是|据说|引[用号]|复述|[「“].{0,8}(选|同意)|还没[决定选]|没[选定]|犹豫|没想好|再想想|不确定|可能|暂不|[吗呢？?]"
)
SWITCH = P(
    r"换个[话主]题|另[一有]件事|先不[聊谈说提]|别再提|忘掉|撤回|不要再提|删掉|别记|不用记|清除|另外一件|聊点别的"
)
DETAIL = P(
    r"[A-Za-z]*[0-9]+[A-Za-z0-9:-]*|周[一二三四五六日天]|星期[一二三四五六日天]|[零一二三四五六七八九十两]+[点号月日天楼层]|叫.{1,10}|[号名]为|是.{1,15}|改[叫成到为]"
)
SENT = P(r"[^。！？!?\n；;]+[。！？!?\n；;]?")
COMMON = set(
    "之前 先前 提过 提到 问过 还记 记得 上次 今天 这个 那个 时候 我们 用户 之前的 怎么 什么 我的 那个 方案 还是 刚才 前面".split()
)


def norm(t):
    return re.sub(r"[\s。！？!?；;]+", "", normalize("NFKC", t).casefold())


def terms(t):
    return {s for s in tokenize(t) if len(s) > 1 and s not in COMMON}


def recent(r):
    for t, u, a in zip(r.history_turns, r.recent_messages[::2], r.recent_messages[1::2], strict=True):
        assert (u["role"], a["role"]) == ("user", "assistant")
        yield t["seq"], u["text"], a["text"]


def units(text):
    return [(m.start(), m.end(), m.group()) for m in SENT.finditer(text)]


def attitude(u):
    if SIDE.search(u):
        return ""
    if REV.search(u):
        return "revise"
    if NO.search(u):
        return "reject"
    if CONF.search(u):
        return "accept"
    return ""


def detect(r):
    """Evidence bundles have a source speaker, ordinal, exact offsets and original text."""
    q = r.user_text
    qt = terms(q)
    rows = list(recent(r))
    if not rows or SWITCH.search(q) or historical_question(q):
        return [], "no_history_or_reset"
    # Only the most recent active topic. Do not turn quotation or hesitation into consent.
    cut = max([-1] + [i for i, (s, u, a) in enumerate(rows) if SWITCH.search(u)])
    rows = rows[cut + 1 :]
    candidates = []
    plans = []
    constraints = []

    def entry(k, txt, s, role):
        return (role, s, k[0], k[1], k[2])

    for i, (s, u, a) in enumerate(rows):
        act = attitude(u)
        if act and i:
            options = [v for v in plans if 0 < i - v[0] <= 3]
            if options:
                # Explicit immediate reply or a unique unambiguous referent.
                j, A, pre = options[-1]
                if i == j + 1 or len(options) == 1 and (terms(u) & terms(pre)):
                    if len(u) <= 220 and not re.search(r"别人|朋友|同事|室友|妈妈|妹妹|家人|转述|引用", u):
                        candidates.append((j, i, act, A + [("U", s, 0, len(u), u)], pre + " " + u))
        elif SIDE.search(u) and (CONF.search(u) or NO.search(u)):
            # A reported choice, tentative question or hypothetical should not promote a proposal.
            plans = []
            candidates = []
        if (
            len(u) <= 200
            and (LIMIT.search(u) or REV.search(u))
            and not SIDE.search(u)
            and not act in ("accept",)
        ):
            constraints.append((i, ("U", s, 0, len(u), u)))
        offers = [p for p in units(a) if PLAN.search(p[2])]
        if offers:
            # For multi-option descriptions retain the whole short statement to preserve order.
            if len(a) <= 210:
                A = [("A", s, 0, len(a), a)]
            elif (
                len(offers) == 1
                and len(offers[0][2]) <= 160
                and not re.search(r"第[一二三]|[甲乙]|[A-C][：、]", offers[0][2])
            ):
                A = [entry(offers[0], a, s, "A")]
            else:
                continue
            plans.append((i, A, u + " " + "".join(z[-1] for z in A)))
    links = []
    reason = "none"
    if FOLLOW.search(q) or COMPARE.search(q) or CHOOSE.search(q):
        live = {v[0]: v for v in candidates}
        if len(live) > 1:
            topic = [v for v in live.values() if qt & terms(v[-1])]
            if len(topic) == 1:
                live = {topic[0][0]: topic[0]}
            else:
                return [], "ambiguous"
        if live:
            _, i, k, spans, _ = next(iter(live.values()))
            if any(REV.search(u) or NO.search(u) for _, u, _ in rows[i + 1 :]) or REV.search(q):
                return [], "superseded"
            links.append((k, spans))
        elif len(plans) == 1 and (CHOOSE.search(q) or COMPARE.search(q)):
            links.append(("options", plans[0][1]))
        elif len(plans) > 1:
            return [], "ambiguous"
    if REQUIRE.search(q) or REV.search(q) or re.search(r"现在|最新|改[到成叫]|更正", q):
        relevant = [
            (i, v)
            for i, v in constraints
            if (qt & terms(v[-1]) or REQUIRE.search(q) and LIMIT.search(v[-1]))
        ]
        # A correction overrides earlier constraints. Avoid carrying ambiguous old facts.
        if relevant and not links and not REV.search(q):
            i, v = relevant[-1]
            if not any(REV.search(u) for _, u, _ in rows[i + 1 :]):
                links.append(("revision" if REV.search(v[-1]) else "limit", [v]))
    return links, ("linked" if links else reason)


def project(r, links):
    extras = {}
    present = {x["seq"] for x in r.history_turns}
    recalled = {x["seq"]: x["user_text"] for x in r.conversation_recall}
    for _, bundle in links:
        for role, s, lo, hi, text in bundle:
            if s in present or role == "U" and text in recalled.get(s, ""):
                continue
            extras[s, role] = [role, s, lo, hi, text]
    return sorted(extras.values(), key=lambda v: (v[1], v[0] == "A", v[2]))


def render(r, extra):
    if not extra:
        return build_exp029_messages(r)
    prefix = [dict(role="assistant" if k == "A" else "user", text=t) for k, s, lo, hi, t in extra]
    return build_exp029_messages(replace(r, recent_messages=prefix + list(r.recent_messages)))


def lines(r, extra):
    for seq, u, a in recent(r):
        yield "U", seq, u
        yield "A", seq, a
    for k, seq, _, _, txt in extra:
        yield k, seq, txt
    for h in r.conversation_recall:
        yield "U", h["seq"], h["user_text"]
    for h in r.conversation_summary:
        yield "S", h["source_seq"], h["text"]
    for v in memory_lines(r):
        yield "M", -1, v


def assess(q, before, after):
    qt = terms(q)

    def keys(group):
        important = set()
        useful = set()
        for role, s, text in group:
            if role == "M":
                important.add((role, norm(text)))
                continue
            for _, _, raw in units(text):
                z = norm(raw)
                if not z:
                    continue
                k = (role, z)
                if role == "A":
                    if PLAN.search(z) and (COMPARE.search(q) or CHOOSE.search(q) or FOLLOW.search(q)):
                        important.add(k)
                    continue
                if role == "S":
                    important.add(k)
                att = attitude(z)
                hard = REV.search(z) or LIMIT.search(z) or att
                if hard:
                    important.add(k)
                match = terms(z) & qt
                # Evidence can be a named/numbered value or an explicit change or constraint.
                if (
                    match
                    and (DETAIL.search(raw) or hard or len(match) >= 2)
                    or REV.search(z)
                    and re.search(r"现在|改|目前|最新", q)
                    or LIMIT.search(z)
                    and REQUIRE.search(q)
                    or att
                    and FOLLOW.search(q)
                ):
                    useful.add(k)
        return important, useful

    p, u = keys(before)
    a, v = keys(after)
    lost = (p | u) - (a | v)
    gain = v - u
    if lost:
        return False, "protected_loss", len(lost), len(gain)
    if gain:
        return True, "new_evidence", 0, len(gain)
    return False, "no_gain", 0, 0


class Window:
    """记录上下文重建轨迹，并用 assess 决定新方案是否允许替换旧方案。"""

    def __init__(self, r, h, guard):
        self.links, self.reason = detect(r) if h else ([], "off")
        self.guard = guard
        self.trace = []
        self.choice = None

    def build(self, r, stage):
        extra = project(r, self.links)
        m = render(r, extra)
        self.trace.append((r, m, extra, stage))
        return m

    def allow(self, first, proposed):
        f = next(i for i, z in enumerate(self.trace) if z[1] is first)
        c = next(i for i, z in enumerate(self.trace) if z[1] is proposed)
        a = self.trace[f]
        b = self.trace[c]
        value = (True, "baseline", 0, 0)
        if self.guard:
            value = assess(a[0].user_text, lines(a[0], a[2]), lines(b[0], b[2]))
        self.choice = [f, c, *value]
        return value[0]


CONCRETE = re.compile(
    r"[0-9０-９?？]|[周星期][一二三四五六日天]|[零一二三四五六七八九十两]+[点号月日天楼层分]|建议|提醒|需要|可以|不妨|请你|试试|别忘|记住|约定|编号|答应|承诺|先做|下一步"
)
CAUTION = (PLAN, REV, LIMIT, NO, CONF, CHOOSE, SWITCH, CONCRETE)


def dialogue(request, extras):
    # Keep source, speaker and chronology. Moving a reply into the system
    # retrieval block can put "I don't accept that" before the proposal.
    rows = [(k, n, text) for k, n, _, _, text in extras]
    for n, u, a in recent(request):
        rows.extend([("U", n, u), ("A", n, a)])
    return rows


def tie_reason(left, right, links):
    a, _, ea, _ = left
    b, _, eb, _ = right
    if (
        a.user_text != b.user_text
        or a.conversation_summary != b.conversation_summary
        or a.memories != b.memories
        or memory_lines(a) != memory_lines(b)
    ):
        return "context_changed"
    x, y = dialogue(a, ea), dialogue(b, eb)
    if [v for v in x if v[0] == "U"] != [v for v in y if v[0] == "U"]:
        return "user_source_or_position"
    if len(links) != 1 or links[0][0] not in ("accept", "reject", "revise"):
        return "uncertain_link"
    anchors = [(k, n, text) for k, n, _, _, text in links[0][1]]
    if (
        len(anchors) != 2
        or [v[0] for v in anchors] != ["A", "U"]
        or any([v for v in seq if v in anchors] != anchors for seq in (x, y))
    ):
        return "unverified_pair"
    # Only the unreferenced assistant follow-up to the protected user
    # decision may disappear. All other ordinary messages must match.
    drop = [v for v in x if v[:2] == ("A", anchors[-1][1])]
    if len(drop) != 1 or [v for v in x if v != drop[0]] != y:
        return "dialogue_changed"
    removed = drop[0][2]
    focus = terms(a.user_text) | terms(anchors[0][2]) | terms(anchors[1][2])
    if terms(removed) & focus or any(p.search(removed) for p in CAUTION):
        return "assistant_detail"

    def recalled(r):
        return [(v["seq"], v["user_text"], bool(v.get("truncated"))) for v in r.conversation_recall]

    old, new = recalled(a), recalled(b)
    if [v for v in new if v in old] != old:
        return "recall_loss"
    for n, t, clipped in new:
        if (n, t, clipped) in old:
            continue
        if (
            clipped
            or n >= anchors[1][1]
            or any(p.search(t) for p in (REV, LIMIT, NO, CONF, SWITCH))
            or any(k == "U" and s == n and text != t for k, s, text in x)
        ):
            return "unverified_recall"
    return "same_evidence_more_budget"


class BudgetWindow(Window):
    """在证据无增益时，只允许“同一证据换取更大输出预算”的平局胜出。"""

    def allow(self, first, proposed, before, after, cap):
        accepted = super().allow(first, proposed)
        if self.choice[3] != "no_gain":
            return accepted
        n, limit = before
        m, size = after
        if size != limit or min(size - m, cap) <= min(limit - n, cap):
            return accepted
        f, c = self.choice[:2]
        reason = tie_reason(self.trace[f], self.trace[c], self.links)
        self.choice[2:4] = [reason == "same_evidence_more_budget", reason]
        return self.choice[2]
