"""上下文预算组装器。

职责：在不直接调用模型 HTTP、不直接访问数据库的前提下，协调一份 ModelRequest
在给定模型窗口内的最终形态。模型相关能力（tokenize、prompt 渲染、生成）由传入的
provider 适配器提供。

主要流程：
1. prepare：启用归因时先对历史做来源归属投影，生成观察者 SourceWindow。
2. select_memories：按长期记忆渲染文本的 token 数整条保留，超过 MEMORY_TOKENS 即停。
3. fit：循环渲染并计数；预算不足时优先走 choose_removal 动态裁剪，再按固定兜底顺序
   移除召回、摘要或最早的历史对；必要时尝试用旧历史换入历史召回证据。
4. finish：在不挤占输出预算的空闲 token 内扩展被截断的历史原文，并附加来源提示。

本文件同时包含仅由组装器使用的纯策略函数：
- omit_covered_facts / omit_covered_summary：去除与近期原文重复的记忆或摘要；
- choose_removal：按当前问题相关性、信息唯一性和约束保护给可删项打代价。
"""

from collections import Counter, defaultdict
from dataclasses import replace
import logging
import re
from unicodedata import normalize

from app.context.attribution import prepare
from app.context.corrections import CORRECTION
from app.context.recall import expand, tokenize
from app.contracts import GenerationLimit, ModelFailure, ModelRequest
from app.providers.exp029_prompt import build_exp029_messages, memory_lines, rendered_memory_ids

MAX_TOKENS = 512
MEMORY_TOKENS = 256
MAX_CONVERSATION_TOKENS = 768
logger = logging.getLogger("app.providers.exp029")


def fact_sentence(text):
    return " ".join(normalize("NFKC", text).casefold().split()).strip("。.!?；;")


def omit_covered_facts(memories, history):
    if not any(row["kind"] == "personal_fact" for row in memories):
        return memories
    user_sentences = {
        fact_sentence(sentence)
        for message in history if message["role"] == "user"
        for sentence in re.split(r"[。！？!?；;\n]", message["text"])
    }
    return [
        row for row in memories
        if row["kind"] != "personal_fact" or fact_sentence(row["fact_value"]) not in user_sentences
    ]


def omit_covered_summary(request):
    sources = {
        turn["seq"]: (turn["turn_id"], message["text"])
        for turn, message in zip(request.history_turns, request.recent_messages[::2])
        if message["role"] == "user"
    }
    kept = []
    for entry in request.conversation_summary:
        source = sources.get(entry.get("source_seq"))
        if source and entry.get("kind") in ("progress", "pending"):
            turn_id, text = source
            summary_text = fact_sentence(entry.get("text", ""))
            topic = fact_sentence(entry.get("topic", ""))
            sentences = {fact_sentence(sentence) for sentence in re.split(r"[。！？!?；;\n]", text)}
            if (summary_text and summary_text in sentences and topic in fact_sentence(text)
                    and entry.get("source_turn_id", turn_id) == turn_id):
                continue
        kept.append(entry)
    return tuple(kept)


def omit_summary_visible_sources(summary, history_turns):
    """Exclude structured summary entries whose source turn is still in visible history."""
    if not summary or not history_turns:
        return tuple(summary)
    visible = {
        turn["turn_id"]: turn.get("seq")
        for turn in history_turns if turn.get("turn_id")
    }
    kept = []
    for entry in summary:
        if not isinstance(entry, dict) or entry.get("kind") == "overview":
            kept.append(entry)
            continue
        source_id = entry.get("source_turn_id")
        if source_id in visible:
            source_seq = entry.get("source_seq")
            visible_seq = visible[source_id]
            if source_seq is None or visible_seq is None or source_seq == visible_seq:
                continue
        kept.append(entry)
    return tuple(kept)


def choose_removal(req, ordinary):
    """Pick the lowest-cost removable item based on evidence in this request."""
    history = req.recent_messages
    q = req.user_text
    actions = []
    evidence = []

    def add(key, txt, bonus=0):
        terms = {x for x in tokenize(txt) if len(x) > 1}
        evidence.append((key, terms, bonus))

    for i, row in enumerate(reversed(ordinary)):
        key = ("memory", i)
        actions.append(key)
        txt = "\n".join(memory_lines(replace(req, memories=[row])))
        # A rendered current profile or user fact is useful even for implicit references.
        fixed = row.get("subtype") in ("nickname", "assistant_name") or row.get("kind") in (
            "strategy_preference",
            "communication_style",
        )
        add(key, txt, (8 if fixed else 2) if txt else 0)
    if req.conversation_recall:
        actions.append(("recall", 0))
    for hit in req.conversation_recall:
        add(("recall", 0), hit["user_text"], 1)
    for it in req.conversation_summary:
        add(("summary", 0), it["text"], 5 if it.get("kind") == "correction" else 0)
    if req.conversation_summary and len(history) <= 8:
        actions.append(("summary", 0))
    if history:
        actions.append(("pair", 0))
    for i in range(0, len(history), 2):
        u, a = history[i]["text"], history[i + 1]["text"]
        bonus = 0
        if CORRECTION.search(u) or re.search("改到|改为|改成|不再|不能|不要|别再|只想|我同意", u):
            bonus += 4
        if re.search("第.{1,3}个|选项|说好|方案|顺序", q) and re.search(
            "第.{1,3}个|方案|甲是|乙是|先.+再", a
        ):
            bonus += 5
        add(("pair", i // 2), u + "\n" + a, bonus)
    if len(actions) < 2:
        return None

    owners = defaultdict(set)
    for k, terms, _ in evidence:
        for t in terms:
            owners[t].add(k)
    ask = {x for x in tokenize(q) if len(x) > 1}
    cost = Counter()
    for key, terms, bonus in evidence:
        cost[key] += bonus + sum(3 if len(owners[t]) == 1 else 1 for t in ask & terms)
    return min(actions, key=lambda a: cost[a])


class ContextAssembler:
    """通过 provider 提供的分词、渲染能力组装最终模型上下文。

    provider 需要提供：prompt_builder、count_prompt_tokens、count_memory_tokens、
    memory_token_count、integrated_context、attribution_enabled、context_cap。
    组装结果只返回消息、输出预算和已渲染记忆 id，不修改存储。
    """

    def __init__(self, provider):
        self.provider = provider

    def select_memories(self, request):
        provider = self.provider
        if provider.prompt_builder is not build_exp029_messages:
            return request
        counter = provider.memory_token_count or provider.count_memory_tokens
        boundaries = [row for row in request.memories if row["kind"] == "interaction_boundary"][:5]

        ordinary = [
            row for row in request.memories
            if row["kind"] != "interaction_boundary"
            and not (row["kind"] == "strategy_preference"
                     and row["value"] != request.strategy)
        ]
        selected = []
        try:
            for row in (*ordinary, *boundaries):
                candidate = [*selected, row]
                text = "\n".join(memory_lines(replace(request, memories=candidate)))
                if counter(text) <= MEMORY_TOKENS:
                    selected = candidate
                else:
                    # 按排序从尾部整条丢弃，不截断单条记忆，也不让低优先级项插空补位。
                    break
        except (ValueError, KeyError, TypeError, ModelFailure):
            selected = []
        return replace(request, memories=selected)

    def fit_without_summary_overlap(self, request, observer):
        provider = self.provider
        if provider.prompt_builder is not build_exp029_messages or not request.conversation_recall:
            return None, 0
        summary = omit_covered_summary(request)
        if summary == request.conversation_summary:
            return None, 0
        candidate = replace(request, conversation_summary=summary)
        messages = observer.build(candidate, "summary") if observer else provider.prompt_builder(candidate)
        try:
            count, limit = provider.count_prompt_tokens(messages)
        except ModelFailure as error:
            logger.info("exp029_summary_overlap_refit_unavailable category=%s", error.category)
            return None, 1
        if limit - count < MAX_TOKENS:
            return None, 1
        logger.info("exp029_summary_overlap_trimmed entries_removed=%d",
                    len(request.conversation_summary) - len(summary))
        return (candidate, messages, count, limit), 1

    def fit_recalled_window(self, fitted, observer, summary_source=None):
        provider = self.provider
        if summary_source is None:
            summary_source = fitted.conversation_summary
        tokenize_calls = 0
        attempts = 2 if len(fitted.history_turns) > 1 else 1
        for removed in range(attempts):
            history_turns = fitted.history_turns[removed:]
            window = replace(
                fitted, recent_messages=fitted.recent_messages[removed * 2:],
                history_turns=history_turns,
                conversation_summary=omit_summary_visible_sources(summary_source, history_turns),
            )
            refreshed = fitted.recall_for_history(window)
            if not refreshed.conversation_recall:
                break
            messages = observer.build(refreshed, "refit") if observer else provider.prompt_builder(refreshed)
            tokenize_calls += 1
            try:
                count, limit = provider.count_prompt_tokens(messages)
            except ModelFailure as error:
                logger.info("exp029_recall_refit_unavailable category=%s", error.category)
                break
            if limit - count >= MAX_TOKENS:
                return (refreshed, messages, count, limit), tokenize_calls
            deduplicated, extra_calls = self.fit_without_summary_overlap(refreshed, observer)
            tokenize_calls += extra_calls
            if deduplicated:
                return deduplicated, tokenize_calls
        return None, tokenize_calls

    def fit(self, request: ModelRequest):
        provider = self.provider
        observer = None
        cap = MAX_CONVERSATION_TOKENS
        if ((provider.integrated_context or provider.attribution_enabled)
                and provider.prompt_builder is build_exp029_messages and not request.safety_instruction
                and len(request.history_turns) * 2 == len(request.recent_messages)):
            request, observer = prepare(request, provider.attribution_enabled)
            cap = 384 if request.concise_retry else provider.context_cap
        history = list(request.recent_messages)
        uses_default_builder = provider.prompt_builder is build_exp029_messages
        memories = list(request.memories)
        original_summary = tuple(request.conversation_summary)
        summary_enabled = True
        recall = tuple(request.conversation_recall)
        candidate_turns = len(request.recent_messages) // 2
        history_meta = request.history_turns if len(request.history_turns) == candidate_turns else ()
        tokenize_calls = 0
        while True:
            selected_turns = len(history) // 2
            removed_turns = candidate_turns - selected_turns
            selected_meta = history_meta[removed_turns:] if history_meta else ()
            summary = (omit_summary_visible_sources(original_summary, selected_meta)
                       if summary_enabled else ())
            fact_history = observer.fact_history(history) if observer and provider.attribution_enabled else history
            visible = omit_covered_facts(memories, fact_history) if uses_default_builder else memories
            selected = self.select_memories(
                replace(request, recent_messages=history, memories=visible,
                        conversation_summary=summary, conversation_recall=recall),
            ).memories
            fitted = replace(
                request, recent_messages=history, history_turns=selected_meta, memories=selected,
                conversation_summary=summary, conversation_recall=recall,
            )
            messages = observer.build(fitted, "first") if observer else provider.prompt_builder(fitted)
            count, limit = provider.count_prompt_tokens(messages)
            tokenize_calls += 1
            available = limit - count
            if available < MAX_TOKENS and not selected:
                deduplicated, extra_calls = self.fit_without_summary_overlap(fitted, observer)
                tokenize_calls += extra_calls
                if deduplicated:
                    fitted, messages, count, limit = deduplicated
                    summary = fitted.conversation_summary
                    available = limit - count
            if available >= MAX_TOKENS:
                # A second attempt can trade one oldest pair for the requested evidence.
                if uses_default_builder and request.recall_for_history and removed_turns and history_meta:
                    recalled, extra_calls = self.fit_recalled_window(
                        fitted, observer, original_summary if summary_enabled else (),
                    )
                    tokenize_calls += extra_calls
                    if recalled and (not observer or observer.allow(
                            messages, recalled[1], (count, limit), recalled[2:], cap)):
                        fitted, messages, count, limit = recalled
                        selected_meta = fitted.history_turns
                        selected_turns = len(selected_meta)
                        removed_turns = candidate_turns - selected_turns
                        selected = fitted.memories
                        summary, recall = fitted.conversation_summary, fitted.conversation_recall
                        available = limit - count
                output_budget = min(available, cap)
                if removed_turns:
                    logger.info("exp029_context_clipped history_messages_removed=%d prompt_tokens=%d context_tokens=%d",
                                removed_turns * 2, count, limit)
                logger.info(
                    "exp029_context_fit candidate_turns=%d selected_turns=%d removed_turns=%d "
                    "selected_seq_start=%s selected_seq_end=%s summary_entries=%d recall_entries=%d "
                    "tokenize_calls=%d prompt_tokens=%d context_tokens=%d output_budget=%d",
                    candidate_turns, selected_turns, removed_turns,
                    selected_meta[0]["seq"] if selected_meta else None,
                    selected_meta[-1]["seq"] if selected_meta else None,
                    len(summary), len(recall), tokenize_calls, count, limit, output_budget,
                )
                if observer:
                    messages, output_budget, _ = self.finish(
                        fitted, observer, messages, count, limit, output_budget,
                    )
                ids = rendered_memory_ids(fitted) if uses_default_builder else ()
                return messages, output_budget, ids

            if observer:
                action = choose_removal(fitted, selected)
                if action:
                    which, idx = action
                    if which == "memory":
                        item = selected[-1 - idx]
                        memories = [row for row in memories if row is not item]
                    elif which == "recall":
                        recall = ()
                    elif which == "summary":
                        summary = ()
                        summary_enabled = False
                    else:
                        history = history[2:]
                    continue
            if selected and uses_default_builder:
                drop = selected[-1]
                memories = [row for row in memories if row is not drop]
                continue
            if recall:
                logger.info("exp029_recall_dropped recall_entries=%d prompt_tokens=%d context_tokens=%d",
                            len(recall), count, limit)
                recall = ()
                continue
            if summary and len(history) > 8:
                history = history[2:]
                continue
            if summary:
                logger.info("exp029_summary_dropped summary_entries=%d prompt_tokens=%d context_tokens=%d",
                            len(summary), count, limit)
                summary = ()
                summary_enabled = False
                continue
            if not history:
                logger.info(
                    "exp029_input_limit candidate_turns=%d selected_turns=0 removed_turns=%d "
                    "tokenize_calls=%d prompt_tokens=%d context_tokens=%d",
                    candidate_turns, candidate_turns, tokenize_calls, count, limit,
                )
                raise GenerationLimit("input_limit")
            # Stored ordinary history contains complete user/assistant pairs oldest first.
            history = history[2:]

    def finish(self, fitted, observer, messages, count, limit, output_budget):
        """Use only spare tokens for source extensions, then cost the role hints separately."""
        provider = self.provider
        diag = dict(extra=0, fragment_calls=0, room=limit - count - output_budget,
                    base_nt=count, base_budget=output_budget, reason="no_context",
                    refit=observer.choice[3] if observer.choice else None)
        if fitted.elastic_context and not fitted.concise_retry:
            try:
                messages = expand(provider, fitted.elastic_context, fitted, messages,
                                  limit, output_budget, diag, observer)
            except (ModelFailure, GenerationLimit):
                diag["reason"] = "optional_count_unavailable"
        if provider.attribution_enabled:
            messages, output_budget = observer.annotate(provider, messages, limit, output_budget, diag)
        logger.info("exp029_fit_final refit=%s recall=%s source_hints=%d output_budget=%d",
                    diag["refit"], diag["reason"], len(diag.get("notes", ())), output_budget)
        return messages, output_budget, diag
