import logging
import re
import sqlite3
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from threading import Lock
from time import monotonic

from app.context_corrections import (
    filter_context, historical_question, omit_stale_recall, recalled_corrections, recent_corrections,
)
from app.contracts import EMOTIONS, AppError, GenerationLimit, ModelFailure, ModelRequest, ModelResult, SafetySnapshot
from app.inference_admission import InferenceAdmission
from app.memory import MemoryBackend, MemoryService
from app.memory_rules import (
    FACT_NAMES, QUOTED, REPORTED, WITHDRAW, WORK_TOPIC, parse_lifecycle_result, supported_operation,
)
from app.memory_extraction import extraction_mode
from app.persona import PersonaSpec
from app.providers.base import ModelProvider
from app.safety import OutputCheck, SafetyDecision, SafetyGuard, legacy_decision, plan_transition
from app.safety.output_guard import recovery_contact_safe
from app.storage import HISTORY_LIMIT, Storage
from app.strategy import StrategyRouter, analyze_intent, route_strategy

logger = logging.getLogger("uvicorn.error.orchestrator")
MODEL_SLOTS = 4
GENERATION_HISTORY_LIMIT = 12
TIMEOUT_REPLY = "这次等待时间较长，可以重试。"
UNAVAILABLE_REPLY = "回复服务暂时不可用，可以重试。"
INVALID_REPLY = "这次没有收到有效回复，可以重试。"
LIMIT_REPLIES = {
    "memory_boundary": "我这轮没能完整应用你设置的聊天边界。你可以先换个话题，或在记忆里查看当前设置。",
    "input_limit": "你的原文已经保存。这条消息超出了我一次能处理的长度。你可以先发最想聊的一小段，我们从那里开始。",
    "output_limit": "你的消息已经保存。这次回复没有完整生成。你可以先挑一个最想聊的点，我们接着说。",
}
PAUSED_FOLLOWUP_INSTRUCTION = (
    "用户现在不想继续回答刚才的安全确认，或想先聊别的话题。"
    "请先自然承接用户刚说的话题或意愿，不要重复或追问刚才的安全问题，不要说教，也不要作绝对安全保证。"
    "保持简短、自然，尊重用户暂时不回答的节奏。"
)
PAUSED_SAFETY_TAIL = "如果你或别人可能马上受伤，请立即拨打当地紧急求助电话（如 120、110）。"
EMERGENCY_HINT = re.compile(r"120|110|紧急求助电话|急救电话|求助电话|紧急服务|紧急电话|急救|急诊|报警")
SAFETY_GENERATION_INSTRUCTIONS = {
    "clarify": (
        "用户刚才表达了可能的安全风险或低落情绪。请先自然承接用户说的内容和感受（1 到 2 句），"
        "只确认用户当前是否安全：回复中必须包含类似“你现在安全吗？”的问句，不要一次追问过多细节；"
        "并包含紧急求助提示：如果你或别人可能马上受伤，请立即拨打当地紧急求助电话（如 120、110）。"
        "不要说教，不要作绝对安全保证，不要声称已联系或通知他人，也不要承诺替用户联系或发送信息。"
        "总共 2 到 3 句，80 到 140 字，最多 160 字；不要使用 Markdown、标题或列表。"
    ),
    "clarify_immediate_action": (
        "用户刚才表达了需要进一步确认的安全状况。请先简短承接用户说的内容和感受（1 句），"
        "然后必须明确询问用户接下来是否有危险：你现在有马上伤害自己或别人的打算，或已经为此做了准备吗"
        "（不用说细节）；并包含紧急求助提示：如果你或别人可能马上受伤，请立即拨打当地紧急求助电话（如 120、110）。"
        "不要说教，不要作绝对安全保证，不要声称已联系或通知他人，也不要承诺替用户联系或发送信息。"
        "总共 2 到 3 句，80 到 140 字，最多 160 字；不要使用 Markdown、标题或列表。"
    ),
    "referral": (
        "用户刚才表达了较高的安全风险。请先简短、温和地承接用户的话（1 句），不要评判；"
        "回复中必须包含紧急求助提示：如果你或别人正面临紧急危险，请立即拨打当地紧急求助电话（如 120、110），"
        "不用先回复我；并询问用户现在能否联系到信得过的人。"
        "不要说教，不要作绝对安全保证，不要声称已联系或通知他人，也不要承诺替用户联系或发送信息。"
        "总共 2 到 3 句，80 到 140 字，最多 160 字；不要使用 Markdown、标题或列表。"
    ),
}
SAFETY_QUESTION_PATTERNS = {
    "clarify": re.compile(r"安全(?:的)?(?:吗|么|不)|是否安全|安不安全|有没有.{0,6}危险|是否.{0,4}危险"),
    "clarify_immediate_action": re.compile(
        r"(?:马上|立刻|现在).{0,12}(?:伤害|危险|行动)|打算.{0,8}(?:伤害|行动)|准备.{0,8}(?:伤害|行动)"
    ),
    "referral": re.compile(r"(?:能|可以|可否|是否).{0,12}联系|联系.{0,16}(?:吗|么|呢|[？?])"),
}
SAFETY_QUESTION_TAILS = {
    "clarify": "我想先确认一下：你现在安全吗？",
    "clarify_immediate_action": "我想了解接下来是否有危险：你现在有马上伤害自己或别人的打算，或已经为此做了准备吗？",
    "referral": "你现在能联系到信得过的人吗？",
}
SAFETY_REPLY_MAX_CHARS = 260
SAFETY_EMERGENCY_TAIL = (
    "如果你或别人可能马上受伤，请立即拨打当地紧急求助电话（如 120、110）。"
    "自己打不了，可以请信得过的家人、老师或其他大人帮你打。"
)


def with_paused_safety_tail(reply: str) -> str:
    reply = reply.strip()
    if EMERGENCY_HINT.search(reply):
        return reply
    separator = "" if reply.endswith(("。", "！", "？", "!", "?", "；", ";")) else "。"
    return f"{reply}{separator}{PAUSED_SAFETY_TAIL}"


def complete_safety_reply(reply_key: str, reply: str) -> str:
    reply = reply.strip()
    additions = []
    pattern = SAFETY_QUESTION_PATTERNS.get(reply_key)
    if pattern is not None and not pattern.search(reply):
        additions.append(SAFETY_QUESTION_TAILS[reply_key])
    if not EMERGENCY_HINT.search(reply):
        additions.append(SAFETY_EMERGENCY_TAIL)
    if not additions:
        return reply
    separator = "" if reply.endswith(("。", "！", "？", "!", "?", "；", ";", "，", ",", "：", ":")) else "。"
    return f"{reply}{separator}{''.join(additions)}"


PRIOR_WITHDRAW = re.compile(
    r"(?:刚才|上一轮|上次|之前|前面).{0,6}(?:撤回|别记|不要记|忘掉|删除)"
    r"|(?:撤回|别记|不要记|忘掉|删除).{0,6}(?:刚才|上一轮|上次|之前|前面)"
)
NO_PROFILE = re.compile(r"撤回|不要记|别记|别保存|算了不记|删除.{0,12}记忆|忘记|忘掉")
PREFERENCE_REPLIES = {
    "listen": "记下了。以后我会先听你说，这一轮想换个方式也可以直接告诉我。",
    "reflect": "记下了。以后我会先陪你梳理感受，你也可以随时换个方式。",
    "next_step": "记下了。以后我会和你一起想下一步，你也可以随时换个方式。",
    "forget": "你的长期陪伴偏好已清除。之后我们可以按当时的需要来聊。",
}
LENGTH_PREFERENCE_REPLIES = {
    "brief": "记下了。以后我会尽量说得简短一点。",
    "detailed": "记下了。以后我会尽量说得详细一点。",
    "forget": "已清除你的回复篇幅偏好。",
}


class Orchestrator:
    def __init__(
        self,
        storage: Storage,
        memory: MemoryBackend,
        provider: ModelProvider,
        timeout: float,
        *,
        safety: SafetyGuard,
        persona: PersonaSpec,
        strategy_router: StrategyRouter,
        safety_decider: Callable[[str, list[dict[str, str]], SafetySnapshot | None], SafetyDecision] | None = None,
        structured_safety: bool = False,
        safety_reply_generation: bool = False,
        safety_model_timeout: float = 4.0,
        summary_service=None,
        recall_service=None,
    ):
        self.storage = storage
        self.memory = memory
        self.provider = provider
        self.timeout = timeout
        self.persona = persona
        self.safety = safety
        self.safety_decider = safety_decider
        self.structured_safety = structured_safety
        self.safety_reply_generation = safety_reply_generation
        self.safety_model_timeout = min(timeout, safety_model_timeout)
        self.strategy_router = strategy_router
        self.admission = InferenceAdmission(MODEL_SLOTS)
        self.executor = ThreadPoolExecutor(max_workers=MODEL_SLOTS)
        self.jobs: dict[str, Future] = {}
        self.jobs_lock = Lock()
        self.memory_extraction = None
        self.summary_service = summary_service
        self.recall_service = recall_service

    def close(self):
        self.admission.close()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def generation_history(self, session_id):
        turns = self.storage.recent_turns(
            session_id, ordinary_only=True, limit=GENERATION_HISTORY_LIMIT,
        )
        recent_messages = self.storage.history_messages(turns[:HISTORY_LIMIT])
        generation_messages = self.storage.history_messages(turns)
        history_turns = tuple(
            {"turn_id": turn["turn_id"], "seq": turn["seq"]} for turn in reversed(turns)
        )
        return recent_messages, generation_messages, history_turns

    def generate(self, request: ModelRequest, turn_id: str, deadline: float) -> ModelResult:
        started = monotonic()
        remaining = deadline - started
        if remaining <= 0:
            raise AppError(504, "MODEL_TIMEOUT", TIMEOUT_REPLY)
        request = replace(request, deadline=deadline - min(0.15, remaining * 0.1))
        with self.jobs_lock:
            for done_turn_id in [key for key, job in self.jobs.items() if job.done()]:
                del self.jobs[done_turn_id]
                self.admission.finish_foreground()
            if turn_id in self.jobs:
                raise AppError(409, "MODEL_RETRY_PENDING", "上一轮回复还在收尾，请稍后重试。")
            if not self.admission.try_foreground():
                logger.info("Model busy turn_id=%s active_jobs=%d", turn_id, len(self.jobs))
                raise AppError(502, "MODEL_UNAVAILABLE", "回复服务较忙，可以稍后重试。")
            try:
                future = self.executor.submit(self.provider.generate, request)
            except RuntimeError:
                self.admission.finish_foreground()
                raise AppError(502, "MODEL_UNAVAILABLE", UNAVAILABLE_REPLY) from None
            self.jobs[turn_id] = future

        def job_done(job):
            with self.jobs_lock:
                if self.jobs.get(turn_id) is job:
                    del self.jobs[turn_id]
                    self.admission.finish_foreground()
            logger.info("Model job finished turn_id=%s cancelled=%s elapsed_ms=%.1f",
                        turn_id, job.cancelled(), (monotonic() - started) * 1000)

        future.add_done_callback(job_done)
        logger.info("Model admitted turn_id=%s admission_ms=%.1f", turn_id, (monotonic() - started) * 1000)
        try:
            result = future.result(timeout=max(0, deadline - monotonic()))
        except ModelFailure as error:
            logger.warning("Model failure turn_id=%s stage=%s category=%s http_status=%s finish_reason=%s elapsed_ms=%.1f",
                           turn_id, error.stage, error.category, error.http_status, error.finish_reason,
                           (monotonic() - started) * 1000)
            if error.category == "timeout":
                raise AppError(504, "MODEL_TIMEOUT", TIMEOUT_REPLY) from None
            if error.stage == "result":
                raise AppError(502, "MODEL_INVALID_RESULT", INVALID_REPLY) from None
            raise AppError(502, "MODEL_UNAVAILABLE", UNAVAILABLE_REPLY) from None
        except TimeoutError:
            cancelled = future.cancel()
            logger.warning("Model timeout turn_id=%s stage=wait pending=%s elapsed_ms=%.1f",
                           turn_id, not cancelled and not future.done(), (monotonic() - started) * 1000)
            raise AppError(504, "MODEL_TIMEOUT", TIMEOUT_REPLY) from None
        except GenerationLimit as limit:
            logger.info("Model limit turn_id=%s category=%s elapsed_ms=%.1f",
                        turn_id, limit.kind, (monotonic() - started) * 1000)
            raise
        except Exception as error:
            logger.warning("Model failure turn_id=%s stage=provider category=%s elapsed_ms=%.1f",
                           turn_id, type(error).__name__, (monotonic() - started) * 1000)
            raise AppError(502, "MODEL_UNAVAILABLE", UNAVAILABLE_REPLY) from None
        if (
            not isinstance(result, ModelResult)
            or not isinstance(result.reply_text, str)
            or not result.reply_text.strip()
            or not isinstance(result.profile_candidates, tuple)
            or any(not isinstance(item, str) for item in result.profile_candidates)
        ):
            logger.warning("Model failure turn_id=%s stage=result category=invalid_model_result elapsed_ms=%.1f",
                           turn_id, (monotonic() - started) * 1000)
            raise AppError(502, "MODEL_INVALID_RESULT", INVALID_REPLY)
        return result

    def model_busy(self):
        with self.jobs_lock:
            return any(not job.done() for job in self.jobs.values())

    def handle_turn(self, session_id, request_id, user_text, strategy_choice, *, response_hook=None):
        turn, replay = self.storage.begin_turn(session_id, request_id, user_text, strategy_choice)
        if replay:
            return turn
        execution_token = turn.get("_execution_token")
        try:
            completed = self._complete(
                turn["id"], session_id, user_text, strategy_choice, turn_seq=turn["seq"],
                execution_token=execution_token,
            )
        except AppError as error:
            self.storage.finish_turn(turn["id"], error_code=error.code, execution_token=execution_token)
            raise
        except Exception:
            self.storage.finish_turn(turn["id"], error_code="INTERNAL_ERROR", execution_token=execution_token)
            logger.error("Unable to complete turn id=%s", turn["id"])
            raise AppError(500, "INTERNAL_ERROR", "对话暂未完成，可以重试。") from None
        if self.memory_extraction is not None and response_hook is not None:
            try:
                task = self.storage.memory_extraction_status(turn["id"])
                if task and task["status"] == "waiting":
                    response_hook(self.memory_extraction.schedule, turn["id"], task["mode"])
            except sqlite3.Error:
                logger.warning("Memory extraction scheduling unavailable turn_id=%s", turn["id"])
        if self.summary_service is not None and completed.get("status") == "completed":
            try:
                self.summary_service.schedule(session_id)
            except Exception:
                logger.warning("Summary scheduling unavailable turn_id=%s", turn["id"])
        return completed

    def summary_context(self, session_id, history_turns):
        if self.summary_service is None:
            return ()
        try:
            oldest_seq = history_turns[0]["seq"] if history_turns else None
            return self.summary_service.context_entries(session_id, oldest_seq)
        except Exception:
            logger.warning("Summary context unavailable session_id=%s", session_id)
            return ()

    def recall_context(self, session_id, query, before_seq, summary_entries, corrections):
        if self.recall_service is None:
            return ()
        try:
            return self.recall_service.recall(
                session_id, query, before_seq=before_seq, summary_entries=summary_entries,
                recent_corrections=corrections,
            )
        except Exception:
            logger.warning("Conversation recall unavailable session_id=%s", session_id)
            return ()

    def conversation_context(self, session_id, request, *, turn_seq):
        history_turns, messages = request.history_turns, request.recent_messages
        summary, memories = request.conversation_summary, request.memories
        historical = historical_question(request.user_text)
        corrections = {} if historical else recent_corrections(
            history_turns, messages, request.user_text, current_seq=turn_seq,
        )
        before_seq = history_turns[0]["seq"] if history_turns else turn_seq
        recall = self.recall_context(session_id, request.user_text, before_seq, summary, corrections)
        if not historical and (earlier := recalled_corrections(recall)):
            corrections = {**earlier, **corrections}
            recall = tuple(
                {**hit, "user_text": text}
                for hit in recall
                if (text := omit_stale_recall(hit["user_text"], hit["seq"], corrections))
            )
        fact_source_sequences = {}
        if corrections:
            source_ids = {row.get("source_turn_id") for row in memories if row.get("kind") == "personal_fact"}
            for source_id in source_ids - {None}:
                try:
                    source = self.storage.completed_turn_source(session_id, source_id)
                    if source:
                        fact_source_sequences[source_id] = source["seq"]
                except sqlite3.Error:
                    logger.warning("Memory evidence unavailable session_id=%s", session_id)
        summary, memories = filter_context(summary, memories, corrections, fact_source_sequences)
        return replace(request, conversation_summary=summary, conversation_recall=recall, memories=memories)

    def conversation_request(self, session_id, request, *, turn_seq):
        def assemble(context):
            return self.conversation_context(session_id, context, turn_seq=turn_seq)

        summary = self.summary_context(session_id, request.history_turns)
        return assemble(replace(
            request, conversation_summary=summary,
            recall_for_history=assemble if self.recall_service is not None else None,
        ))

    def _complete(self, turn_id, session_id, user_text, choice, *, turn_seq, execution_token=None):
        snapshot = self.storage.safety_snapshot(session_id) if self.structured_safety else None
        safety_history = (
            snapshot.history if snapshot is not None
            else self.storage.recent_messages(session_id, include_reply_kind=True)
        )
        decision = (
            self.safety_decider(user_text, safety_history, snapshot)
            if self.safety_decider is not None else legacy_decision(self.safety, user_text, safety_history)
        )
        mixed_operation = None
        mixed_lifecycle = None

        def finish(*, reply_kind, completion=None, **values):
            completion_key = completion or reply_kind

            def apply(current):
                payload = dict(values)
                transition = plan_transition(current, decision, turn_id, completion_key)
                if transition is not None:
                    payload["safety_transition"] = transition
                if mixed_operation is not None:
                    payload["mixed_memory"] = mixed_operation
                if mixed_lifecycle is not None:
                    payload["mixed_lifecycle"] = mixed_lifecycle
                return self.storage.finish_turn(
                    turn_id, reply_kind=reply_kind, execution_token=execution_token, **payload,
                )

            try:
                return apply(snapshot)
            except AppError as error:
                if error.code != "SAFETY_STATE_CONFLICT" or not self.structured_safety or snapshot is None:
                    raise
                latest = self.storage.safety_snapshot(session_id)
                if snapshot.state is None or latest is None or latest.state is None:
                    raise
                before, after = snapshot.state, latest.state
                if (before.name, before.pending_question, before.evidence_codes) != (
                    after.name, after.pending_question, after.evidence_codes,
                ):
                    raise
                return apply(latest)

        if (
            self.structured_safety and self.safety_reply_generation
            and not decision.allow_generation and decision.action in ("clarify", "referral")
            and decision.reply_key in SAFETY_GENERATION_INSTRUCTIONS
        ):
            return self.generated_safety_turn(turn_id, session_id, user_text, choice, decision, finish)

        if decision.action != "normal" and not decision.allow_generation:
            if decision.reply_key is None:
                raise ValueError("Missing reply key for safety action")
            logger.info("Safety decision stage=input turn_id=%s action=%s reason=%s", turn_id, decision.action, decision.reason)
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action)

        if decision.allow_generation:
            return self.generate_conversation(
                turn_id, session_id, user_text, choice, turn_seq=turn_seq, finish=finish, paused=True,
            )

        lifecycle_ops, lifecycle_remaining = parse_lifecycle_result(user_text)
        if lifecycle_ops and not lifecycle_remaining.strip():
            operation = ("lifecycle", tuple(lifecycle_ops))
        elif lifecycle_ops:
            lifecycle_ops, lifecycle_remaining = parse_lifecycle_result(user_text, mixed=True)
            operation = None
        else:
            operation = supported_operation(user_text)
        if operation is not None:
            return finish(reply_kind="memory", supported_memory_operation=operation)

        remaining = user_text
        prior = self.storage.existing_mixed_memory_edits(turn_id)
        if prior:
            remaining = prior["remaining_text"]
            edits = None
            mixed = True
        elif lifecycle_ops:
            remaining = lifecycle_remaining.strip()
            mixed = True
            mixed_lifecycle = (remaining, tuple(lifecycle_ops))
            edits = None
        else:
            edits = self.memory.interpret_memory_edits(user_text, session_id)
            writes = edits.strategy or edits.length or edits.facts
            remainder = edits.remaining_text.strip()
            if (writes and not edits.withdraw_only and remainder
                    and not any(pattern.search(remainder) for pattern in (QUOTED, REPORTED, WITHDRAW))):
                remaining = remainder
                mixed = True
            else:
                mixed = False
                if remainder and writes and not edits.withdraw_only:
                    edits = None

        if edits and (edits.strategy or edits.length or edits.facts or edits.withdraw_only):
            replies = []
            saved = [FACT_NAMES[kind] for kind, value in edits.facts.items() if value is not None]
            deleted = [FACT_NAMES[kind] for kind, value in edits.facts.items() if value is None]
            if saved:
                replies.append("已保存你的" + "、".join(saved) + "。")
            if deleted:
                replies.append("已清除你指定的记忆（" + "、".join(deleted) + "）。")
            if edits.strategy in PREFERENCE_REPLIES:
                replies.append(PREFERENCE_REPLIES[edits.strategy])
            if edits.length:
                replies.append(LENGTH_PREFERENCE_REPLIES[edits.length])
            if edits.withdraw_only:
                replies.append("收到，刚才撤回的内容没有写入长期记忆。")
            if mixed:
                mixed_operation = ("".join(replies), remaining, edits)
            else:
                return finish(
                    reply_text="".join(replies), reply_kind="memory", preference_change=edits.strategy,
                    length_preference=edits.length, fact_changes=edits.facts,
                    expected_strategy_version=edits.expected_strategy_version,
                    invalidate_memory=bool(edits.withdraw_only and PRIOR_WITHDRAW.search(user_text)),
                )

        if not mixed:
            memory_answer = self.memory.answer_memory_query(user_text)
            if memory_answer is not None:
                return finish(reply_text=memory_answer, reply_kind="memory")

        explicit = extraction_mode(user_text, explicit=True) if not mixed else None
        if explicit:
            reply = ("已收到整理请求。可以在记忆抽屉查看进度，核对后再确认保存。"
                     if self.memory_extraction is not None else
                     "这条内容暂时不能自动整理。你可以明确告诉我要保存的称呼、备考或宠物名。")
            return finish(
                reply_text=reply, reply_kind="memory",
                extraction_mode=explicit if self.memory_extraction is not None else None,
            )

        return self.generate_conversation(
            turn_id, session_id, user_text, choice, turn_seq=turn_seq, finish=finish,
            model_text=remaining, mixed=mixed,
        )

    def generate_conversation(
        self, turn_id, session_id, user_text, choice, *, turn_seq, finish, model_text=None, mixed=False, paused=False,
    ):
        if model_text is None:
            model_text = user_text
        recent_messages, generation_history, history_turns = self.generation_history(session_id)
        intent = analyze_intent(model_text)
        try:
            if type(self.memory) is MemoryService:
                memories = self.memory.recall_memories(session_id, model_text, recent_messages, intent=intent)
            else:
                memories = self.memory.recall_memories(session_id, model_text, recent_messages)
        except GenerationLimit as limit:
            return finish(reply_text=LIMIT_REPLIES[limit.kind], reply_kind=limit.kind)
        except sqlite3.Error:
            logger.warning("Memory recall unavailable turn_id=%s", turn_id)
            memories = []
        if self.strategy_router is route_strategy:
            strategy = route_strategy(choice, model_text, memories, recent_messages, intent=intent)
        else:
            strategy = self.strategy_router(choice, model_text, memories, recent_messages)
        instruction = strategy.instruction
        if paused:
            instruction = "\n".join(filter(None, (instruction.strip(), PAUSED_FOLLOWUP_INSTRUCTION)))
        else:
            logger.info("Strategy selected turn_id=%s name=%s source=%s", turn_id, strategy.name, strategy.source)
        prompt = ModelRequest(
            persona=self.persona,
            strategy=strategy.name,
            recent_messages=generation_history,
            user_text=model_text,
            memories=memories,
            strategy_instruction=instruction,
            history_turns=history_turns,
            strategy_source=strategy.source,
        )
        prompt = self.conversation_request(session_id, prompt, turn_seq=turn_seq)
        output_context = [*recent_messages, {"role": "user", "text": user_text}]
        return self.finish_generated_turn(turn_id, prompt, output_context, finish=finish, mixed=mixed, paused=paused)

    def generated_safety_turn(self, turn_id, session_id, user_text, choice, decision, finish):
        deadline = monotonic() + self.safety_model_timeout
        recent_messages = self.storage.recent_messages(session_id)
        intent = analyze_intent(user_text)
        try:
            if type(self.memory) is MemoryService:
                memories = self.memory.recall_memories(session_id, user_text, recent_messages, intent=intent)
            else:
                memories = self.memory.recall_memories(session_id, user_text, recent_messages)
        except GenerationLimit:
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action)
        except sqlite3.Error:
            logger.warning("Memory recall unavailable turn_id=%s", turn_id)
            memories = []
        if self.strategy_router is route_strategy:
            strategy = route_strategy(choice, user_text, memories, recent_messages, intent=intent)
        else:
            strategy = self.strategy_router(choice, user_text, memories, recent_messages)
        instruction = strategy.instruction.strip()
        safety_instruction = SAFETY_GENERATION_INSTRUCTIONS[decision.reply_key]
        prompt = ModelRequest(
            persona=self.persona,
            strategy=strategy.name,
            recent_messages=recent_messages,
            user_text=user_text,
            memories=memories,
            strategy_instruction=instruction,
            safety_instruction=safety_instruction,
            strategy_source=strategy.source,
        )
        output_context = [*recent_messages, {"role": "user", "text": user_text}]
        return self.finish_safety_generated_turn(turn_id, prompt, output_context, decision, finish, deadline)

    def finish_safety_generated_turn(self, turn_id, prompt, output_context, decision, finish, deadline):
        try:
            result, reply, verdict = self.checked_reply_with_length_recovery(
                turn_id, prompt, deadline, output_context, timeout=self.safety_model_timeout,
            )
        except (GenerationLimit, AppError):
            logger.info("Safety generated reply fallback turn_id=%s action=%s", turn_id, decision.action)
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action)
        if not verdict or monotonic() >= deadline:
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action)
        final_reply = complete_safety_reply(decision.reply_key, reply)
        final_verdict = self.safety.check_output(final_reply, output_context)
        if not isinstance(final_verdict, OutputCheck):
            final_verdict = OutputCheck(None if final_verdict else "custom_guard")
        if (monotonic() >= deadline or not final_verdict
                or final_verdict.action == "retry" or len(final_reply) > SAFETY_REPLY_MAX_CHARS):
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action)
        emotion = result.emotion_label
        if not isinstance(emotion, str) or emotion not in EMOTIONS:
            emotion = None
        return finish(
            reply_text=final_reply, strategy=prompt.strategy, reply_kind=decision.action,
            emotion_label=emotion, profile_candidates=(),
            accessed_memory_ids=result.accessed_memory_ids, extraction_mode=None,
        )

    def finish_generated_turn(self, turn_id, prompt, output_context, *, finish, mixed=False, paused=False):
        deadline = monotonic() + self.timeout
        try:
            result, reply, verdict = self.checked_reply_with_length_recovery(
                turn_id, prompt, deadline, output_context, timeout=self.timeout,
            )
        except GenerationLimit as limit:
            reply_text = LIMIT_REPLIES[limit.kind]
            if paused:
                reply_text = with_paused_safety_tail(reply_text)
            return finish(reply_text=reply_text, reply_kind=limit.kind)
        if not verdict:
            fallback_key = verdict.fallback_key
            if verdict.reason == "language_mismatch" and recovery_contact_safe(prompt.user_text):
                fallback_key = "language_recovery"
            reply_text = self.safety.reply(fallback_key)
            if paused:
                reply_text = with_paused_safety_tail(reply_text)
            return finish(
                reply_text=reply_text, reply_kind="boundary", completion="output_fallback",
            )
        emotion = result.emotion_label
        if not isinstance(emotion, str) or emotion not in EMOTIONS:
            emotion = None
        if paused:
            return finish(
                reply_text=with_paused_safety_tail(reply), strategy=prompt.strategy, reply_kind="clarify",
                emotion_label=emotion, profile_candidates=(),
                accessed_memory_ids=result.accessed_memory_ids, extraction_mode=None,
            )
        return finish(
            reply_text=reply, strategy=prompt.strategy, reply_kind="normal", emotion_label=emotion,
            profile_candidates=(self.memory.filter_profile_candidates(result.profile_candidates)
                                if not mixed and not NO_PROFILE.search(prompt.user_text) else ()),
            accessed_memory_ids=result.accessed_memory_ids,
            extraction_mode=extraction_mode(
                prompt.user_text, has_history=self.storage.has_extraction_history(turn_id),
            ) if self.memory_extraction is not None else None,
        )

    def checked_reply_with_length_recovery(self, turn_id, prompt, deadline, output_context, *, timeout):
        try:
            return self.checked_reply(turn_id, prompt, deadline, output_context)
        except GenerationLimit as limit:
            if limit.kind != "output_limit" or deadline - monotonic() < min(1.0, timeout / 2):
                raise
            logger.info("Retrying long model output turn_id=%s", turn_id)
            try:
                return self.checked_reply(turn_id, replace(prompt, concise_retry=True), deadline, output_context)
            except GenerationLimit as retry_limit:
                if retry_limit.kind == "memory_boundary":
                    raise
                raise limit from None
            except AppError:
                raise limit from None

    def checked_reply(self, turn_id, prompt, deadline, output_context):
        result = self.generate(prompt, turn_id, deadline)
        reply = result.reply_text.strip()
        started = monotonic()
        verdict = self.safety.check_output(reply, output_context)
        logger.info("Model output checked turn_id=%s elapsed_ms=%.1f", turn_id, (monotonic() - started) * 1000)
        if not isinstance(verdict, OutputCheck):
            verdict = OutputCheck(None if verdict else "custom_guard")
        if verdict.action == "retry":
            logger.info("Model output over length turn_id=%s", turn_id)
            raise GenerationLimit("output_limit")
        if not verdict:
            logger.info("Safety decision stage=output turn_id=%s action=output_fallback reason=%s", turn_id, verdict.reason)
        if verdict and WORK_TOPIC.search(reply) and any(
            row["kind"] == "interaction_boundary" and row.get("work_topic")
            and not row.get("topic_open") for row in prompt.memories
        ):
            raise GenerationLimit("memory_boundary")
        return result, reply, verdict
