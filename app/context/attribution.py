"""请求内来源归属：区分本人原话、转述、第三方引文和未决方案。

本模块只在生成阶段处理当前请求的一份上下文副本：
- 不访问存储、不参与策略路由、不调用模型推理；
- 不代表任何长期记忆结算，只影响本次发给模型的历史文本与来源提示。

核心入口：
- prepare(original, enabled)：扫描历史，压缩可省略的第三方长引文，并返回投影后的请求
  与 SourceWindow；未启用归因时只返回普通 BudgetWindow。
- SourceWindow.annotate：在确认不会挤占证据和输出预算后，向系统消息追加固定【来源】提示。
- material / state：分别判断文本归属类型和识别“方案未定、他人选择、本人采纳、撤销”等状态，
  避免把助手建议或未决方案当成用户已确认事实。
"""

import re
from dataclasses import replace

from app.context.protection import (
    BudgetWindow,
    recent,
    terms,
    project,
    render,
    PLAN,
    NO,
    REV,
    SWITCH,
    FOLLOW,
    historical_question,
)

OTHER = re.compile(r"他人|别人|并非我|不属于我|不是我(?:自己)?的|与我无关|跟我.{0,4}无关|不要记成我的")
REPORT = re.compile(
    r"(?:朋友|同事|同学|室友|邻居|家人|姐姐|哥哥|同伴|亲戚|他|她)(?:跟我|对我|曾经|之前)?(?:说|告诉我|表示|提到|转给我)"
)
OWN = re.compile(
    r"我和.{0,8}(?:助手|你).{0,12}(?:对话|聊天|谈话)|我自己(?:以前|当时)?(?:说|写|讲)的|我(?:自己|本人)?的(?:日记|笔记)|我在.{0,10}(?:日记|笔记)里写"
)
START = re.compile(
    r"(?m)^[ \t]*(?:【|\[|〈|---\s*)(?:(?:对话|谈话|聊天|邮件|原文|消息|材料|引文|记录)(?:摘录|记录|节选|开始)?|摘录|引用开始)(?:】|\]|〉|\s*---)[ \t]*$"
)
END = re.compile(
    r"(?m)^[ \t]*(?:【|\[|〈|---\s*)(?:对话|谈话|聊天|邮件|原文|材料|引文|记录|摘录|引用)(?:记录)?(?:结束|完)(?:】|\]|〉|\s*---)[ \t]*$"
)
BACK = re.compile(r"^\s*(?:回到我|说回我|再说我的|我自己这边|说说我自己的|接下来说我|至于我)")
ASK = re.compile(
    r"引文|摘录|转述|别人|他人|记录里|那段|原文|材料|那句话|这段|这句话|她的|他[的说]|对方|聊天记录|发给你的|上述|引用|分别|分析一下|转发"
)
UNCERTAIN = re.compile(
    r"(?:我|自己|我这边|本人|暂时|还是|还)(?:自己|暂时|还|也|仍然|并|一直|都|没|尚|在|没有|不太){0,3}(?:没(?:有)?(?:拿定|想好|决定|定|选|确定)|未(?:定|决定)|不确定|犹豫|在考虑|想再考虑|再想想)"
)
THIRD = re.compile(
    r"(?:他|她|室友|同事|朋友|同学|别人|对方|家人|他们|她们).{0,8}(?:就按|照着|决定|采纳|选|接受|确定|同意)"
)
ADOPT = re.compile(
    r"(?:^|[，。！；\n])(?:那|不过|其实|现在|所以)?我(?:自己|本人)?(?:现在|后来|最终|也|还是|已经|这次|就|决定){0,4}(?:同意|采纳|赞成|就按|按.{0,12}(?:来|办|做|走)|决定采用|接受|照.{0,10}[来做])"
)
REFER = re.compile(r"这个|那个|这么|那样|想好|拿定|暂时|没定|在考虑")
PROBE = re.compile(
    r"方案|办法|安排|怎么改|点子|下一步|顺序|决定|选哪|采纳|同意|接受|做什么|怎么做|先做|计划"
)
PERSONAL = re.compile(r"区分|我说的|我的感受|我当时|我自己|当时又|我的想法|第一反应")
RESET = re.compile(r"作废|取消|撤销|撤回|重新决定|换个话题|别再提|忘掉|不按|不采纳|后来我改")
HINTS = {
    "unsettled": "本人当时未定，勿视为已执行。",
    "other_choice": "他人选择不代表本人。",
    "self_accept": "只有本人明确采纳的方案才算本人选择。确认方案不代表已执行。",
    "reported": "转述他人的话不可当作用户自身经历。",
    "unclear": "引文边界不明，不推断经历的归属。",
    "own_quote": "区分本人原话和历史回应，不将当时想法当作已发生的事。",
    "foreign_requested": "按问题引用第三方材料，保留原说话人的身份。",
    "compare_roles": "分别复述本人感受和助手解释，不混淆发言人。",
    "withdrawn": "先前决定已撤销，不沿用。",
}


def bounds(text):
    starts = list(START.finditer(text))
    ends = list(END.finditer(text))
    if len(starts) == len(ends) == 1 and starts[0].end() < ends[0].start():
        return starts[0].start(), ends[0].end()
    return None


def asked(q, body, tail):
    if ASK.search(q) or re.search(r"[?？]|帮助解读|总结|评价|怎么看|根据上面", q):
        return True
    # On uncertain relevance keep the text. Never use shared generic words alone.
    content = re.findall(r"[\u4e00-\u9fff]{4,}|[A-Za-z0-9-]{3,}", q)
    if any(s in body and s not in tail for s in content):
        return True
    return False


def material(text, q):
    """判断一段文本的来源归属，返回 (类型, 可见文本)。

    类型包括 foreign_requested（按用户要求引用第三方）、compress（可省略的长引文）、
    reported（转述）、own_quote（本人原话）、unclear（归属不明）或空字符串。
    """
    b = bounds(text)
    if b:
        i, j = b
        intro, body, tail = text[:i], text[i:j], text[j:]
        if OTHER.search(intro) and not OWN.search(intro):
            if asked(q, body, tail):
                return "foreign_requested", text
            # Omit only a bounded external block followed by unambiguous self-resumption.
            if (
                BACK.search(tail)
                and len(body) >= 240
                and len(tail.strip()) >= 10
                and not re.search(r"上述|前面的例子|同样的|也想照|跟.{0,6}一样", tail)
            ):
                return "compress", intro + "【第三方引文已略】" + tail
            return "reported", text
        if OWN.search(intro) and not OTHER.search(intro):
            return "own_quote", text
        return "unclear", text
    if START.search(text) or text.count("“") != text.count("”") or text.count("「") != text.count("」"):
        return "unclear", text
    if re.search(r'[“「『"]', text) and OWN.search(text):
        return "own_quote", text
    if REPORT.search(text):
        return "reported", text
    return "", text


def state(rows, query):
    """识别当前问题指向的未决方案或他人选择，返回证据链与对应标签。"""
    if not PROBE.search(query) or SWITCH.search(query) or historical_question(query):
        return (), ()
    plausible = []
    for i, (s, u, a) in enumerate(rows):
        if not i or len(u) > 160 or re.search(r"假如|要是|如果|[？?「“]", u):
            continue
        prev, topic, offer = rows[i - 1]
        if (
            not PLAN.search(offer)
            or len(offer) > 210
            or not UNCERTAIN.search(u)
            or not REFER.search(u)
            or SWITCH.search(topic)
            or ADOPT.search(u)
        ):
            continue
        if any(
            RESET.search(v) or SWITCH.search(v) or REV.search(v) or ADOPT.search(v) or NO.search(v)
            for _, v, _ in rows[i + 1 :]
        ):
            continue
        # A distant reference needs a topic match or a single explicit point of reference.
        exact = bool(terms(query) & terms(topic + " " + offer))
        if not exact and not (FOLLOW.search(query) and len([v for _, _, v in rows if PLAN.search(v)]) == 1):
            continue
        bundle = [("A", prev, 0, len(offer), offer), ("U", s, 0, len(u), u)]
        plausible.append((exact, bundle, THIRD.search(u) is not None))
    if ADOPT.search(query) or REV.search(query) or RESET.search(query):
        return (), ()
    focus = [p for p in plausible if p[0]] or plausible
    if len(focus) != 1:
        return (), ()
    _, bundle, other = focus[0]
    return [("pending", bundle)], (("unsettled", "other_choice") if other else ("unsettled",))


class SourceWindow(BudgetWindow):
    def __init__(self, r, kinds):
        super().__init__(r, True, True)
        rows = list(recent(r))
        self.pending, self.pending_tags = state(rows, r.user_text)
        self.kinds = kinds
        self.query = r.user_text
        # Deliberation must never be counted as a confirmed choice.
        if self.pending:
            self.links = [z for z in self.links if z[0] != "accept"]

    def permit_extension(self, hit, full):
        if self.kinds.get(hit["seq"]) == "compress":
            return False
        return material(full, self.query)[0] != "compress"

    def fact_history(self, history):
        return [
            a
            for a in history
            if a["role"] != "user"
            or ("【第三方引文已略】" not in a["text"] and not material(a["text"], self.query)[0])
        ]

    def build(self, r, stage):
        extras = project(r, self.links + list(self.pending))
        m = render(r, extras)
        self.trace.append((r, m, extras, stage))
        return m

    def annotate(self, obj, m, limit, budget, diag):
        r, _, extra, _ = next(z for z in self.trace if z[1] is m)
        active = {t["seq"] for t in r.history_turns}
        history = [v["text"] for v in r.recent_messages[::2]]
        tags = list(self.pending_tags)
        if self.reason == "superseded" and any(RESET.search(u) for u in history):
            tags.append("withdrawn")
        if not tags and PROBE.search(self.query) and not RESET.search(self.query):
            accepted = any(k == "accept" for k, _ in self.links)
            arrivals = [
                i
                for i, u in enumerate(history)
                if ADOPT.search(u)
                and not UNCERTAIN.search(u)
                and not re.search("[“「？?]|假如|如果|要是|假设", u)
                and not material(u, self.query)[0]
            ]
            direct = (
                len(arrivals) == 1
                and self.reason not in ("ambiguous", "superseded", "no_history_or_reset")
                and not any(
                    RESET.search(u) or REV.search(u) or NO.search(u) or UNCERTAIN.search(u)
                    for u in history[arrivals[0] + 1 :]
                )
            )
            if accepted or direct:
                tags.append("self_accept")
        if PERSONAL.search(self.query) and re.search(r"你|助手|解释|建议", self.query):
            tags.append("compare_roles")
        for s, kind in self.kinds.items():
            if s in active and kind:
                tags.append(kind)
        for hit in r.conversation_recall:
            txt = hit["user_text"]
            kind = "compress" if "【第三方引文已略】" in txt else material(txt, self.query)[0]
            if kind:
                tags.append(kind)
        tags = list(dict.fromkeys(tags))
        diag["tags"] = tags
        diag["pending"] = [(role, seq) for _, span in self.pending for role, seq, *_ in span]
        # Instructions are fixed literals. Quoted data never moves into the instructions.
        hints = [HINTS[k] for k in tags if k in HINTS]
        diag["notes"] = []
        if not hints:
            return m, budget
        from app.contracts import ModelFailure

        header = "【来源】" + "".join(hints) + "\n"
        new = [dict(m[0], content=m[0]["content"] + header), m[1]]
        try:
            size, win = obj.count_prompt_tokens(new)
        except ModelFailure:
            return m, budget
        diag["annotation_try"] = size
        if win != limit or size > limit - 512:
            return m, budget
        # Never evict evidence for a reminder. A confirmed proposal/undecided
        # pair carries a short role hint if it fits the existing output band.
        floor = 768 if budget >= 768 else (512 if self.pending else budget)
        if limit - size < floor:
            return m, budget
        diag["notes"] = [k for k in tags if k in HINTS]
        return new, min(budget, limit - size)


def prepare(original, enabled):
    """构造带来源归属处理的请求副本及对应窗口观察者。

    只改写发给模型的历史文本与历史召回投影，原始存储和安全请求保持不变。
    """
    if not enabled:
        return original, BudgetWindow(original, True, True)
    # Only history in the prompt is transformed. The storage and safety request stay untouched.
    q = original.user_text
    history = []
    kinds = {}
    cuts = {}
    for s, u, a in recent(original):
        kind, v = material(u, q)
        if kind:
            kinds[s] = kind
        if kind == "compress":
            cuts[s] = (u, v)
        history.extend([dict(role="user", text=v), dict(role="assistant", text=a)])

    def screen(r):
        hits = []
        for hit in r.conversation_recall:
            seq = hit["seq"]
            text = hit["user_text"]
            if seq in cuts and cuts[seq][0].startswith(text):
                u, v = cuts[seq]
                left = bounds(u)[0]
                if len(text) > left:
                    # Truncated material may never re-enter as a self-fact on refit.
                    hit = dict(hit, user_text=u[:left].strip() + "【第三方引文已略】")
            hits.append(hit)
        return replace(r, conversation_recall=tuple(hits))

    def refit(r):
        return screen(original.recall_for_history(r))

    projected = screen(
        replace(
            original,
            recent_messages=history,
            recall_for_history=refit if original.recall_for_history else None,
        )
    )
    return projected, SourceWindow(projected, kinds)
