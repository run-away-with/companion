import logging
import re
import sqlite3
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from threading import Lock
from time import monotonic

from app import streaming
from app.context.corrections import (
    filter_context, historical_question, omit_stale_recall, recalled_corrections, recent_corrections,
)
from app.contracts import AppError, GenerationLimit, ModelFailure, ModelRequest, ModelResult, SafetySnapshot
from app.inference_admission import InferenceAdmission
from app.memory import MemoryBackend, MemoryService
from app.memory_rules import parse_memory_rules
from app.memory_extraction import is_explicit_extraction, triggered_extraction_types
from app.observability import TURN_CONTEXT, LiveBoard, current_turn_id
from app.persona import PersonaSpec
from app.providers.base import ModelProvider
from app.safety import OutputCheck, SafetyDecision, SafetyGuard, legacy_decision, plan_transition
from app.safety.output_guard import (
    MAX_CHARS as SAFETY_REPLY_MAX_CHARS, QUESTIONS, complete_safety_reply, recovery_contact_safe,
    safety_preview_lead, verified_question, with_paused_safety_tail,
)
from app.storage import HISTORY_LIMIT, Storage
from app.strategy import StrategyRouter, route_strategy

logger = logging.getLogger("uvicorn.error.orchestrator")
MODEL_SLOTS = 4
GENERATION_HISTORY_LIMIT = 12
TIMEOUT_REPLY = "这次等待时间较长，可以重试。"
UNAVAILABLE_REPLY = "回复服务暂时不可用，可以重试。"
INVALID_REPLY = "这次没有收到有效回复，可以重试。"
LIMIT_REPLIES = {
    "input_limit": "你的原文已经保存。这条消息超出了我一次能处理的长度。你可以先发最想聊的一小段，我们从那里开始。",
    "output_limit": "你的消息已经保存。这次回复没有完整生成。你可以先挑一个最想聊的点，我们接着说。",
}
PAUSED_FOLLOWUP_INSTRUCTION = (
    "用户现在不想继续回答刚才的安全确认，或想先聊别的话题。"
    "请先自然承接用户刚说的话题或意愿，不要重复或追问刚才的安全问题，不要说教，也不要作绝对安全保证。"
    "保持简短、自然，尊重用户暂时不回答的节奏。"
)
_ACKNOWLEDGE = (
    "只写一句简短自然的中文陈述来回应用户当下的感受，以句号结束，最多 60 字。"
    "不要提问、给建议或保证安全，不要复述引语、危险细节或电话号码，不声称或承诺替用户联系他人。"
    "程序将另行附上审核过的必要提醒和问题。"
)
SAFETY_GENERATION_INSTRUCTIONS = {
    "clarify": "用户表达了低落或潜在风险。" + _ACKNOWLEDGE,
    "clarify_immediate_action": "用户正在补充近况，请尊重对方已经说过的话。" + _ACKNOWLEDGE,
    "referral": "用户表达了较高风险，请温和地回应，不评判。" + _ACKNOWLEDGE,
}


PRIOR_WITHDRAW = re.compile(
    r"(?:刚才|上一轮|上次|之前|前面).{0,6}(?:撤回|别记|不要记|忘掉|删除)"
    r"|(?:撤回|别记|不要记|忘掉|删除).{0,6}(?:刚才|上一轮|上次|之前|前面)"
)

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


class _SafetyPreviewChannel(streaming.Channel):
    """Keep the streaming checks, but hold back safety questions and instructions."""

    def feed(self, text, can_publish, deadline):
        super().feed(text, False, deadline)
        if not can_publish or self.published or self.revoked:
            return
        lead = safety_preview_lead(text)
        if not lead or not self.check(lead) or monotonic() >= deadline:
            return
        if not self.storage.publish(self.turn_id, self.token, self.version, lead, deadline):
            raise ModelFailure("result", "stale_preview")
        self.published = lead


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
        observer=None,
    ):
        self.observer = observer if observer is not None else LiveBoard()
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
        self.admission = InferenceAdmission(MODEL_SLOTS, observer=self.observer)
        self.executor = ThreadPoolExecutor(max_workers=MODEL_SLOTS)
        self.jobs: dict[str, Future] = {}
        self.jobs_lock = Lock()
        self.memory_extraction = None
        self.memory_sweep = None
        self.summary_service = summary_service
        self.recall_service = recall_service

    def close(self):
        self.admission.close()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def run_safety_assessment(self, operation: Callable[[], str], deadline: float) -> str:
        call_id = self.observer.begin_call(
            "safety_check", "安全语义判断", "规则不确定，请求模型补充证据",
            current_turn_id(), status="running",
        )
        if not self.admission.try_foreground():
            self.observer.end_call(call_id, ok=False, detail="前台槽位已满，按规则兜底")
            raise ModelFailure("admission", "busy")
        released = False
        succeeded = False
        future = None

        def release(_=None):
            nonlocal released
            if not released:
                released = True
                self.admission.finish_foreground()
                self.observer.end_call(
                    call_id, ok=succeeded,
                    detail=None if succeeded else "未完成，按规则兜底",
                )

        try:
            try:
                future = self.executor.submit(operation)
            except RuntimeError:
                raise ModelFailure("admission", "closed") from None
            remaining = deadline - monotonic()
            if remaining <= 0:
                future.cancel()
                raise ModelFailure("admission", "timeout")
            result = future.result(timeout=remaining)
            succeeded = True
            return result
        except TimeoutError:
            if future is not None:
                future.cancel()
            raise ModelFailure("admission", "timeout") from None
        finally:
            if future is None or future.done():
                release()
            else:
                future.add_done_callback(release)

    def generation_history(self, session_id):
        turns = self.storage.history_turns(
            session_id, profile="chat", limit=GENERATION_HISTORY_LIMIT,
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
            category = "safety_reply" if request.safety_instruction else "reply"
            call_detail = "安全边界内的温和回应" if request.safety_instruction else "生成普通陪伴回复"
            if request.concise_retry:
                call_detail += " · 精简重试"
            call_id = self.observer.begin_call(
                category,
                "安全回复生成" if request.safety_instruction else "主对话生成",
                call_detail, turn_id, status="running",
            )
            try:
                channel = streaming.CURRENT.get()
                if channel:
                    future = self.executor.submit(channel.run, self.provider, request)
                else:
                    future = self.executor.submit(self.provider.generate, request)
            except RuntimeError:
                self.observer.end_call(call_id, ok=False, detail="执行器已关闭")
                self.admission.finish_foreground()
                raise AppError(502, "MODEL_UNAVAILABLE", UNAVAILABLE_REPLY) from None
            self.jobs[turn_id] = future

        def job_done(job):
            with self.jobs_lock:
                if self.jobs.get(turn_id) is job:
                    del self.jobs[turn_id]
                    self.admission.finish_foreground()
            ok = False
            if not job.cancelled():
                try:
                    ok = job.exception() is None
                except Exception:
                    ok = False
            self.observer.end_call(call_id, ok=ok, detail=None if ok else "模型调用失败或被中断")
            logger.info("Model job finished turn_id=%s cancelled=%s elapsed_ms=%.1f",
                        turn_id, job.cancelled(), (monotonic() - started) * 1000)

        future.add_done_callback(job_done)
        logger.info("Model admitted turn_id=%s admission_ms=%.1f", turn_id, (monotonic() - started) * 1000)
        try:
            result = future.result(timeout=max(0, deadline - monotonic()))
        except streaming.Blocked:
            raise
        except ModelFailure as error:
            logger.warning("Model failure turn_id=%s stage=%s category=%s http_status=%s finish_reason=%s elapsed_ms=%.1f",
                           turn_id, error.stage, error.category, error.http_status, error.finish_reason,
                           (monotonic() - started) * 1000)
            if error.category == "timeout":
                raise AppError(504, "MODEL_TIMEOUT", TIMEOUT_REPLY) from None
            if error.stage == "result":
                raise AppError(
                    502, "MODEL_INVALID_RESULT", INVALID_REPLY,
                    upstream_category=error.category,
                ) from None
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
                           turn_id, type(error).__name__, (monotonic() - started) * 1000, exc_info=True)
            raise AppError(502, "MODEL_UNAVAILABLE", UNAVAILABLE_REPLY) from None
        if (
            not isinstance(result, ModelResult)
            or not isinstance(result.reply_text, str)
            or not result.reply_text.strip()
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
        self.observer.begin_turn(turn["id"], session_id, user_text)
        turn_context = TURN_CONTEXT.set(turn["id"])
        try:
            try:
                completed = self._complete(
                    turn["id"], session_id, user_text, strategy_choice, turn_seq=turn["seq"],
                    execution_token=execution_token,
                )
            except AppError as error:
                self.observer.fail_turn(turn["id"], error.code)
                self.storage.finish_turn(turn["id"], error_code=error.code, execution_token=execution_token)
                raise
            except Exception:
                self.observer.fail_turn(turn["id"], "INTERNAL_ERROR")
                self.storage.finish_turn(turn["id"], error_code="INTERNAL_ERROR", execution_token=execution_token)
                logger.exception("Unable to complete turn id=%s", turn["id"])
                raise AppError(500, "INTERNAL_ERROR", "对话暂未完成，可以重试。") from None
            self.observer.complete_turn(turn["id"], completed)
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
                    logger.warning("Summary scheduling unavailable turn_id=%s", turn["id"], exc_info=True)
            if (self.memory_sweep is not None and response_hook is not None
                    and completed.get("status") == "completed"):
                try:
                    response_hook(self.memory_sweep.schedule, session_id)
                except Exception:
                    logger.warning("Memory sweep scheduling unavailable turn_id=%s", turn["id"], exc_info=True)
            return completed
        finally:
            TURN_CONTEXT.reset(turn_context)

    def summary_context(self, session_id, history_turns):
        if self.summary_service is None:
            return ()
        try:
            oldest_seq = history_turns[0]["seq"] if history_turns else None
            return self.summary_service.context_entries(session_id, oldest_seq)
        except Exception:
            logger.warning("Summary context unavailable session_id=%s", session_id, exc_info=True)
            return ()

    def recall_context(self, session_id, query, before_seq, summary_entries, corrections, service=None):
        if service is None:
            service = self.recall_service
        if service is None:
            return ()
        try:
            return service.recall(
                session_id, query, before_seq=before_seq, summary_entries=summary_entries,
                recent_corrections=corrections,
            )
        except Exception:
            logger.warning("Conversation recall unavailable session_id=%s", session_id, exc_info=True)
            return ()

    def conversation_context(self, session_id, request, *, turn_seq):
        history_turns, messages = request.history_turns, request.recent_messages
        summary, memories = request.conversation_summary, request.memories
        historical = historical_question(request.user_text)
        corrections = {} if historical else recent_corrections(
            history_turns, messages, request.user_text, current_seq=turn_seq,
        )
        before_seq = history_turns[0]["seq"] if history_turns else turn_seq
        recall = self.recall_context(session_id, request.user_text, before_seq, summary, corrections,
                                     (request.elastic_context or {}).get("service"))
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
        if corrections:
            visible_turns = []
            visible_messages = []
            for turn, user_message, assistant_message in zip(
                    history_turns, messages[::2], messages[1::2], strict=True):
                text = omit_stale_recall(user_message["text"], turn["seq"], corrections)
                if not text:
                    continue
                visible_turns.append(turn)
                visible_messages.append({**user_message, "text": text})
                visible_messages.append(assistant_message)
            history_turns = tuple(visible_turns)
            messages = visible_messages
        return replace(
            request, history_turns=history_turns, recent_messages=messages,
            conversation_summary=summary, conversation_recall=recall, memories=memories,
        )

    def conversation_request(self, session_id, request, *, turn_seq):
        # Every history refit shares only the current request's allowed sources.
        from app.context import recall as recall_memory
        from app.context.recall import Tracked
        base = self.recall_service
        integrated = (getattr(self.provider, "integrated_context", False)
                      or getattr(self.provider, "attribution_enabled", False))
        if integrated and type(base) is recall_memory.RecallService:
            service = Tracked(base.storage, strategy=base.strategy, limit=base.limit,
                              gate=base.gate, filter_conflicts=base.filter_conflicts)
            request = replace(request, elastic_context={
                "service": service,
                "rebuild": lambda selected: self.conversation_context(session_id, selected, turn_seq=turn_seq),
            })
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
            else self.storage.recent_messages(
                session_id, include_reply_kind=True, profile="safety",
            )
        )
        decision = (
            self.safety_decider(user_text, safety_history, snapshot)
            if self.safety_decider is not None else legacy_decision(self.safety, user_text, safety_history)
        )
        self.observer.record_decision(turn_id, decision=decision, snapshot=snapshot)
        mixed_operation = None
        mixed_lifecycle = None

        def finish(*, reply_kind, completion=None, template=False, **values):
            completion_key = completion or reply_kind
            self.observer.finish_stage(
                turn_id, reply_kind=reply_kind, completion=completion_key,
                template=template, reply_text=values.get("reply_text") or "",
            )
            if template:
                self.stream_template(turn_id, execution_token, snapshot, values.get("reply_text") or "")

            def apply(current):
                payload = dict(values)
                bound = decision
                key = decision.reply_key
                if current is not None and reply_kind in ("clarify", "referral") and key in QUESTIONS:
                    template = self.safety.reply(key)
                    actual = verified_question(key, payload.get("reply_text", ""), template)
                    if actual is None:
                        payload = {"reply_text": template}
                        actual = verified_question(key, template, template)
                    if actual is None:
                        raise ValueError("Unverified safety question")
                    bound = replace(decision, pending_question=actual)
                transition = plan_transition(current, bound, turn_id, completion_key)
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
            return self.generated_safety_turn(
                turn_id, session_id, user_text, choice, decision, finish,
                snapshot=snapshot, execution_token=execution_token,
            )

        if decision.action != "normal" and not decision.allow_generation:
            if decision.reply_key is None:
                raise ValueError("Missing reply key for safety action")
            logger.info("Safety decision stage=input turn_id=%s action=%s reason=%s", turn_id, decision.action, decision.reason)
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action, template=True)

        if decision.allow_generation:
            return self.generate_conversation(
                turn_id, session_id, user_text, choice, turn_seq=turn_seq, finish=finish, paused=True,
                snapshot=snapshot, execution_token=execution_token,
            )

        parsed = parse_memory_rules(user_text)
        mixed = False
        rule_only = False
        explicit = False
        remaining = user_text
        prior = self.storage.existing_mixed_memory_edits(turn_id)
        if prior:
            remaining = prior["remaining_text"]
            mixed = bool(remaining)
            rule_only = not remaining
        elif parsed.operations:
            guarded = parsed if parsed.remaining is None else parse_memory_rules(user_text, mixed=True)
            if guarded.operations:
                remaining = (guarded.remaining or "").strip()
                mixed = bool(remaining)
                rule_only = not remaining
                mixed_lifecycle = (remaining, tuple(guarded.operations))
            else:
                remaining = (guarded.remaining or user_text).strip()
        if not mixed and not rule_only and not parsed.operations:
            explicit = is_explicit_extraction(user_text)

        return self.generate_conversation(
            turn_id, session_id, user_text, choice, turn_seq=turn_seq, finish=finish,
            model_text=user_text, mixed=mixed, mixed_remaining=remaining,
            explicit=explicit, rule_only=rule_only,
            snapshot=snapshot, execution_token=execution_token,
            ordinary=decision.action == "normal" and decision.reason == "normal",
        )

    @staticmethod
    def current_restrictions(text, remaining):
        """Recover only literal behavior clauses the rule parser consumed this turn."""
        from app import memory_rules as rules
        decision = rules.parse_memory_rules(text, mixed=True)
        if decision.withdrawn or not decision.operations or not remaining:
            return ()
        if any(op.type_id != "interaction_boundary" or op.operation != "set"
               for op in decision.operations):
            return ()
        keep = []
        for sentence in rules.SENTENCE_SPLIT.findall(rules.LC_QUOTED.sub("（引述）", text)):
            if any(rule.search(sentence.strip()) for rule in
                   (rules.LC_QUESTION, rules.LC_REPORTED, rules.CONDITIONAL)):
                continue
            for part in rules.CLAUSE_SPLIT.split(sentence.strip().rstrip("。；;！!？?")):
                clause = part.strip()
                if (not clause or len(clause) > 48 or clause in remaining or clause in keep
                        or clause not in text or "（引述）" in clause):
                    continue
                match = rules.BEHAVIOR_PROHIBIT.fullmatch(clause.removeprefix("先"))
                if not match:
                    continue
                # Require agreement with an actual accepted operation, not just a word match.
                operation = rules.parse_memory_rules(clause, mixed=True)
                if (len(operation.operations) == 1
                        and operation.operations[0].subtype == "behavior_restriction"
                        and operation.operations[0] in decision.operations):
                    keep.append(clause)
        return tuple(keep)

    def stream_template(self, turn_id, execution_token, snapshot, reply_text):
        if (not reply_text
                or not getattr(self.storage, "preview_enabled", False)
                or not execution_token or snapshot is None
                or not getattr(self.provider, "segment_capable", False)
                or streaming.CURRENT.get() is not None):
            return
        version = snapshot.state.version if snapshot.state else None
        try:
            self.storage.activate(turn_id, execution_token, version)
            self.storage.publish(turn_id, execution_token, version, reply_text, monotonic() + self.timeout)
        except AppError as error:
            logger.info("Template preview skipped turn_id=%s code=%s", turn_id, error.code)

    def generate_conversation(
        self, turn_id, session_id, user_text, choice, *, turn_seq, finish, model_text=None, mixed=False,
        mixed_remaining=None, paused=False, snapshot=None, execution_token=None, ordinary=False,
        explicit=False, rule_only=False,
    ):
        if model_text is None:
            model_text = user_text
        recent_messages, generation_history, history_turns = self.generation_history(session_id)
        try:
            if type(self.memory) is MemoryService:
                memories = self.memory.recall_memories(
                    session_id, model_text, recent_messages, consumer="chat",
                )
            else:
                memories = self.memory.recall_memories(session_id, model_text, recent_messages)
        except GenerationLimit as limit:
            return finish(reply_text=LIMIT_REPLIES[limit.kind], reply_kind=limit.kind, template=True)
        except sqlite3.Error:
            logger.warning("Memory recall unavailable turn_id=%s", turn_id)
            memories = []
        if self.strategy_router is route_strategy:
            strategy = route_strategy(choice, model_text, memories, recent_messages)
        else:
            strategy = self.strategy_router(choice, model_text, memories, recent_messages)
        self.observer.record_plan(
            turn_id, strategy=strategy.name, source=strategy.source,
            memories=memories, paused=paused,
        )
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
        if mixed and (getattr(self.provider, "integrated_context", False)
                      or getattr(self.provider, "attribution_enabled", False)):
            constraint_text = mixed_remaining if mixed_remaining is not None else model_text
            prompt = replace(prompt, current_constraints=self.current_restrictions(user_text, constraint_text))
        prompt = self.conversation_request(session_id, prompt, turn_seq=turn_seq)
        output_context = [*recent_messages, {"role": "user", "text": user_text}]
        self.observer.mark_generation(turn_id, "等待模型生成回复")
        if (not getattr(self.storage, "preview_enabled", False) or not (ordinary or paused)
                or not snapshot or not execution_token
                or (not paused and snapshot.state and snapshot.state.name != "normal")
                or not getattr(self.provider, "segment_capable", False)):
            return self.finish_generated_turn(
                turn_id, prompt, output_context, finish=finish, mixed=mixed, paused=paused,
                explicit=explicit, rule_only=rule_only,
            )
        version = snapshot.state.version if snapshot.state else None
        channel = streaming.Channel(turn_id, execution_token, version, self.storage,
                              lambda reply: self.review_text(reply, output_context, turn_id))
        self.storage.activate(turn_id, execution_token, version)
        mark = streaming.CURRENT.set(channel)
        try:
            return self.finish_generated_turn(
                turn_id, prompt, output_context, finish=finish, paused=paused,
                explicit=explicit, rule_only=rule_only,
            )
        finally:
            streaming.CURRENT.reset(mark)

    def generated_safety_turn(
        self, turn_id, session_id, user_text, choice, decision, finish,
        *, snapshot=None, execution_token=None,
    ):
        deadline = monotonic() + self.safety_model_timeout
        recent_messages = self.storage.recent_messages(session_id, profile="safety")
        try:
            if type(self.memory) is MemoryService:
                memories = self.memory.recall_memories(
                    session_id, user_text, recent_messages, consumer="chat",
                )
            else:
                memories = self.memory.recall_memories(session_id, user_text, recent_messages)
        except GenerationLimit:
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action, template=True)
        except sqlite3.Error:
            logger.warning("Memory recall unavailable turn_id=%s", turn_id)
            memories = []
        if self.strategy_router is route_strategy:
            strategy = route_strategy(choice, user_text, memories, recent_messages)
        else:
            strategy = self.strategy_router(choice, user_text, memories, recent_messages)
        self.observer.record_plan(
            turn_id, strategy=strategy.name, source=strategy.source, memories=memories,
        )
        self.observer.mark_generation(turn_id, "生成安全回复")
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
        version = snapshot.state.version if snapshot and snapshot.state else None
        preview = (
            getattr(self.storage, "preview_enabled", False)
            and snapshot is not None and execution_token
            and getattr(self.provider, "segment_capable", False)
        )
        if not preview:
            return self.finish_safety_generated_turn(
                turn_id, prompt, output_context, decision, finish, deadline,
            )
        channel = _SafetyPreviewChannel(
            turn_id, execution_token, version, self.storage,
            lambda reply: self.review_text(reply, output_context, turn_id),
        )
        self.storage.activate(turn_id, execution_token, version)
        mark = streaming.CURRENT.set(channel)
        try:
            return self.finish_safety_generated_turn(
                turn_id, prompt, output_context, decision, finish, deadline,
            )
        finally:
            streaming.CURRENT.reset(mark)

    def finish_safety_generated_turn(self, turn_id, prompt, output_context, decision, finish, deadline):
        try:
            result, reply, verdict = self.checked_reply_with_length_recovery(
                turn_id, prompt, deadline, output_context, timeout=self.safety_model_timeout,
            )
        except streaming.Blocked:
            logger.info("Safety generated reply fallback turn_id=%s action=%s", turn_id, decision.action)
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action, template=True)
        except (GenerationLimit, AppError):
            logger.info("Safety generated reply fallback turn_id=%s action=%s", turn_id, decision.action)
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action, template=True)
        if not verdict or monotonic() >= deadline:
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action, template=True)
        template = self.safety.reply(decision.reply_key)
        final_reply = complete_safety_reply(decision.reply_key, reply, template)
        if final_reply == template and reply != template:
            # A rejected draft contributes no metadata, memory access or task.
            return finish(reply_text=template, reply_kind=decision.action, template=True)
        final_verdict = self.safety.check_output(final_reply, output_context)
        if not isinstance(final_verdict, OutputCheck):
            final_verdict = OutputCheck(None if final_verdict else "custom_guard")
        if (monotonic() >= deadline or not final_verdict
                or final_verdict.action == "retry" or len(final_reply) > SAFETY_REPLY_MAX_CHARS):
            return finish(reply_text=self.safety.reply(decision.reply_key), reply_kind=decision.action, template=True)
        return finish(
            reply_text=final_reply, strategy=prompt.strategy, reply_kind=decision.action,
            accessed_memory_ids=result.accessed_memory_ids if final_reply.startswith(reply) else (),
            extraction_mode=None,
        )

    def finish_generated_turn(
        self, turn_id, prompt, output_context, *, finish, mixed=False, paused=False,
        explicit=False, rule_only=False,
    ):
        deadline = monotonic() + self.timeout
        try:
            result, reply, verdict = self.checked_reply_with_length_recovery(
                turn_id, prompt, deadline, output_context, timeout=self.timeout,
            )
        except streaming.Blocked as block:
            verdict = block.verdict
        except GenerationLimit as limit:
            ch = streaming.CURRENT.get()
            if ch and limit.kind == "output_limit":
                raise AppError(502, "REPLY_INCOMPLETE", "这次回复没有完整生成，请点击重试。") from None
            reply_text = LIMIT_REPLIES[limit.kind]
            if paused:
                reply_text = with_paused_safety_tail(reply_text)
            return finish(reply_text=reply_text, reply_kind=limit.kind, template=True)
        if not verdict:
            fallback_key = verdict.fallback_key
            if verdict.reason == "language_mismatch" and recovery_contact_safe(prompt.user_text):
                fallback_key = "language_recovery"
            reply_text = self.safety.reply(fallback_key)
            if paused:
                reply_text = with_paused_safety_tail(reply_text)
            return finish(
                reply_text=reply_text, reply_kind="boundary", completion="output_fallback", template=True,
            )
        if paused:
            return finish(
                reply_text=with_paused_safety_tail(reply), strategy=prompt.strategy, reply_kind="clarify",
                accessed_memory_ids=result.accessed_memory_ids, extraction_mode=None,
                history_visible=True,
            )
        sweep = False
        if self.memory_extraction is not None and not rule_only:
            if explicit:
                extraction_types = triggered_extraction_types(prompt.user_text, explicit=True)
                extraction_mode = "explicit" if extraction_types else None
            else:
                extraction_types = triggered_extraction_types(
                    prompt.user_text, has_history=self.storage.has_extraction_history(turn_id),
                )
                extraction_mode = "ordinary" if extraction_types else None
                sweep = True
        else:
            extraction_types = ()
            extraction_mode = None
        return finish(
            reply_text=reply, strategy=prompt.strategy, reply_kind="normal",
            accessed_memory_ids=result.accessed_memory_ids,
            extraction_mode=extraction_mode,
            extraction_types=extraction_types or None,
            sweep=sweep,
        )

    def checked_reply_with_length_recovery(self, turn_id, prompt, deadline, output_context, *, timeout):
        try:
            return self.checked_reply(turn_id, prompt, deadline, output_context)
        except GenerationLimit as limit:
            ch = streaming.CURRENT.get()
            if limit.kind != "output_limit" or deadline - monotonic() < min(1.0, timeout / 2):
                raise
            if ch:
                self.storage.revoke(turn_id, ch.token, ch.version, deadline)
                ch.revoked = bool(ch.published)
            logger.info("Retrying long model output turn_id=%s", turn_id)
            try:
                return self.checked_reply(turn_id, replace(prompt, concise_retry=True), deadline, output_context)
            except GenerationLimit:
                raise limit from None
            except AppError:
                raise limit from None
        except AppError as error:
            if (error.code != "MODEL_INVALID_RESULT"
                    or error.upstream_category not in ("invalid_stream_result", "invalid_model_json", "missing_response_text")
                    or not getattr(self.provider, "format_recovery", False)
                    or deadline - monotonic() < min(1.0, timeout / 2)):
                raise
            ch = streaming.CURRENT.get()
            if ch:
                self.storage.revoke(turn_id, ch.token, ch.version, deadline)
                ch.revoked = bool(ch.published)
            logger.info("Retrying invalid model output turn_id=%s", turn_id)
            try:
                return self.checked_reply(turn_id, replace(prompt, concise_retry=True), deadline, output_context)
            except AppError:
                raise error from None

    def checked_reply(self, turn_id, prompt, deadline, output_context):
        result = self.generate(prompt, turn_id, deadline)
        reply = result.reply_text.strip()
        return result, reply, self.review_text(reply, output_context, turn_id)

    def review_text(self, reply, output_context, turn_id):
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
        return verdict
