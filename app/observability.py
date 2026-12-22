"""只读观测板的数据收集：不参与决策，只记录链路与模型调用状态。"""

from collections import OrderedDict, deque
from contextvars import ContextVar
from datetime import datetime, timezone
from threading import RLock
from time import monotonic
from uuid import uuid4

TURN_CONTEXT: ContextVar[str | None] = ContextVar("observability_turn", default=None)


def current_turn_id() -> str | None:
    return TURN_CONTEXT.get()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def preview_text(text: str, limit: int = 220) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


CATEGORIES = {
    "reply": {"label": "主对话生成", "short": "主回复", "tone": "violet"},
    "safety_reply": {"label": "安全回复生成", "short": "安全回复", "tone": "amber"},
    "safety_check": {"label": "安全语义判断", "short": "安全判断", "tone": "coral"},
    "extraction": {"label": "记忆提取", "short": "记忆提取", "tone": "mint"},
    "summary": {"label": "会话摘要", "short": "会话摘要", "tone": "sky"},
}

STAGES = (
    ("input", "用户输入"),
    ("safety", "安全分流"),
    ("strategy", "策略选择"),
    ("memory", "记忆召回"),
    ("generation", "模型生成"),
    ("review", "输出审核"),
    ("response", "回复输出"),
)

ACTION_LABELS = {
    "normal": "普通对话",
    "clarify": "安全澄清",
    "referral": "安全转介",
    "boundary": "规则边界",
}

REASON_LABELS = {
    "normal": "直接进入普通对话",
    "risk_clarify": "风险信号 → 安全澄清",
    "risk_referral": "当前风险 → 安全转介",
    "risk_unresolved_followup": "安全状态未确认 → 继续确认",
    "risk_followup_declined": "用户暂停追问",
    "risk_boundary_deferred": "安全优先于边界请求",
    "boundary_override_request": "绕过安全规则请求 → 边界",
    "state_recovered": "恢复安全 → 回到普通对话",
}

STRATEGY_LABELS = {
    "listen": "先倾听",
    "reflect": "梳理感受",
    "next_step": "一起想下一步",
}

SOURCE_LABELS = {
    "explicit": "用户指定",
    "current": "本轮意图",
    "continuation": "承接上轮",
    "preference": "记忆偏好",
    "default": "默认策略",
    "custom": "自定义",
}

REPLY_KIND_LABELS = {
    "normal": "普通回复",
    "clarify": "安全澄清",
    "referral": "安全转介",
    "boundary": "规则边界",
    "input_limit": "输入限流提示",
    "output_limit": "输出限流提示",
    "memory_limit": "记忆限流提示",
}


class LiveBoard:
    """线程安全的内存事件板，供只读接口轮询。"""

    def __init__(self, max_turns: int = 16, max_recent_calls: int = 32):
        self._lock = RLock()
        self._turns: OrderedDict[str, dict] = OrderedDict()
        self._max_turns = max_turns
        self._active_calls: OrderedDict[str, dict] = OrderedDict()
        self._recent_calls: deque[dict] = deque(maxlen=max_recent_calls)
        self._completed = 0
        self._failed = 0
        self._durations: deque[float] = deque(maxlen=120)
        self._by_category: dict[str, int] = {}

    def begin_turn(self, turn_id: str, session_id: str, user_text: str) -> None:
        now = monotonic()
        stages = OrderedDict(
            (
                key,
                {
                    "key": key,
                    "label": label,
                    "status": "pending",
                    "detail": "",
                    "meta": {},
                },
            )
            for key, label in STAGES
        )
        stages["input"].update(status="done", detail="消息已接收", meta={"chars": len(user_text)})
        stages["safety"].update(status="active", detail="规则与状态机判断中")
        with self._lock:
            self._turns[turn_id] = {
                "turn_id": turn_id,
                "session_id": session_id,
                "user_text": preview_text(user_text, 260),
                "user_text_full": user_text[:2000],
                "status": "running",
                "started_at": now_iso(),
                "started_monotonic": now,
                "finished_monotonic": None,
                "stages": stages,
                "meta": {},
            }
            while len(self._turns) > self._max_turns:
                self._turns.popitem(last=False)

    def _turn(self, turn_id: str | None) -> dict | None:
        if not turn_id:
            return None
        return self._turns.get(turn_id)

    def record_safety(
        self,
        turn_id: str | None,
        *,
        detection: dict,
        state_before: str | None,
        question_before: str | None,
        model_attempted: bool,
        model_evidence: str | None,
        base_action: str,
        base_reason: str,
        action: str,
        reason: str,
        reply_key: str | None,
        proposed_state: str | None,
        pending_question: str | None,
        allow_generation: bool,
    ) -> None:
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            stage = trace["stages"]["safety"]
            stage["status"] = "done"
            stage["detail"] = (
                f"{ACTION_LABELS.get(action, action)} · "
                f"{REASON_LABELS.get(reason, reason)}"
            )
            stage["meta"] = {
                "detection": detection,
                "state_before": state_before or "normal",
                "question_before": question_before,
                "model_attempted": model_attempted,
                "model_evidence": model_evidence,
                "base_action": base_action,
                "base_reason": base_reason,
                "action": action,
                "reason": reason,
                "reply_key": reply_key,
                "proposed_state": proposed_state,
                "pending_question": pending_question,
                "allow_generation": allow_generation,
            }

    def record_decision(self, turn_id: str | None, *, decision, snapshot) -> None:
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            stage = trace["stages"]["safety"]
            if stage["status"] == "pending":
                stage["status"] = "active"
            stage["status"] = "done"
            if not stage["detail"]:
                stage["detail"] = (
                    f"{ACTION_LABELS.get(decision.action, decision.action)} · "
                    f"{REASON_LABELS.get(decision.reason, decision.reason)}"
                )
            existing = stage["meta"]
            existing.update(
                {
                    "action": decision.action,
                    "reason": decision.reason,
                    "reply_key": decision.reply_key,
                    "proposed_state": (
                        decision.proposed_state or
                        (snapshot.state.name if snapshot and snapshot.state else "normal")
                    ),
                    "pending_question": decision.pending_question,
                    "allow_generation": decision.allow_generation,
                    "state_before": (
                        snapshot.state.name if snapshot and snapshot.state else "normal"
                    ),
                    "question_before": snapshot.state.pending_question if snapshot and snapshot.state else None,
                }
            )

    def record_plan(
        self,
        turn_id: str | None,
        *,
        strategy: str,
        source: str,
        memories: list[dict],
        paused: bool = False,
    ) -> None:
        memory_ids = []
        for memory in memories or []:
            if isinstance(memory, dict):
                memory_id = memory.get("id") or memory.get("memory_id")
                if memory_id:
                    memory_ids.append(str(memory_id))
        memory_count = len(memories or [])
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            strategy_stage = trace["stages"]["strategy"]
            strategy_stage.update(
                status="done",
                detail=(
                    f"{STRATEGY_LABELS.get(strategy, strategy)} · "
                    f"{SOURCE_LABELS.get(source, source)}"
                    + (" · 暂停追问" if paused else "")
                ),
                meta={"strategy": strategy, "source": source, "paused": paused},
            )
            memory_stage = trace["stages"]["memory"]
            memory_stage.update(
                status="done",
                detail=("命中 1 条记忆" if memory_count == 1 else f"命中 {memory_count} 条记忆")
                if memory_count else "没有命中记忆",
                meta={"memory_ids": memory_ids, "count": memory_count},
            )
            trace["meta"]["memory_ids"] = memory_ids

    def mark_generation(self, turn_id: str | None, detail: str = "等待模型生成") -> None:
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            stage = trace["stages"]["generation"]
            stage.update(status="active", detail=detail)

    def finish_stage(
        self,
        turn_id: str | None,
        *,
        reply_kind: str,
        completion: str | None,
        template: bool,
        reply_text: str,
    ) -> None:
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            generation = trace["stages"]["generation"]
            review = trace["stages"]["review"]
            response = trace["stages"]["response"]
            had_generation = generation["status"] in ("active", "done")
            if had_generation:
                generation["status"] = "done"
                generation["detail"] = "模型输出完成" if not template else "模型输出未采用"
            else:
                generation.update(status="skipped", detail="模板直出，未经过模型生成")
            if not had_generation:
                review.update(status="skipped", detail="模板直接输出")
            elif template or completion == "output_fallback":
                review.update(status="done", detail="审核回退 · 使用安全模板")
            else:
                review.update(status="done", detail="输出审核通过")
            kind_label = REPLY_KIND_LABELS.get(reply_kind, reply_kind)
            response.update(
                status="done",
                detail=kind_label,
                meta={
                    "reply_kind": reply_kind,
                    "completion": completion,
                    "reply_preview": preview_text(reply_text, 220),
                },
            )
            trace["meta"].update(
                {
                    "reply_kind": reply_kind,
                    "completion": completion,
                    "reply_preview": preview_text(reply_text, 220),
                }
            )

    def complete_turn(self, turn_id: str | None, completed: dict) -> None:
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            trace["status"] = "completed"
            trace["finished_monotonic"] = monotonic()
            trace["meta"].update(
                {
                    "reply_kind": completed.get("reply_kind"),
                    "strategy": completed.get("strategy"),
                    "extraction_mode": completed.get("extraction_mode"),
                    "accessed_memory_ids": [
                        str(item) for item in (completed.get("accessed_memory_ids") or [])
                    ],
                }
            )
            for stage in trace["stages"].values():
                if stage["status"] == "pending":
                    stage["status"] = "skipped"
                    stage["detail"] = "本轮未经过"
                elif stage["status"] == "active":
                    stage["status"] = "done"
            if trace["stages"]["response"]["status"] == "skipped":
                trace["stages"]["response"]["status"] = "done"
                trace["stages"]["response"]["detail"] = REPLY_KIND_LABELS.get(
                    trace["meta"].get("reply_kind") or "", trace["meta"].get("reply_kind") or "已回复"
                )

    def fail_turn(self, turn_id: str | None, code: str = "error", message: str = "") -> None:
        with self._lock:
            trace = self._turn(turn_id)
            if trace is None:
                return
            trace["status"] = "error"
            trace["finished_monotonic"] = monotonic()
            trace["meta"]["error"] = code
            for stage in trace["stages"].values():
                if stage["status"] == "active":
                    stage["status"] = "error"
                    stage["detail"] = message or code
                elif stage["status"] == "pending":
                    stage["status"] = "skipped"

    def begin_call(
        self,
        category: str,
        label: str | None = None,
        detail: str = "",
        turn_id: str | None = None,
        *,
        status: str = "running",
    ) -> str:
        meta = CATEGORIES.get(category, {"label": category, "short": category, "tone": "slate"})
        call_id = uuid4().hex[:12]
        with self._lock:
            self._active_calls[call_id] = {
                "id": call_id,
                "category": category,
                "category_label": meta["label"],
                "category_short": meta["short"],
                "tone": meta["tone"],
                "label": label or meta["label"],
                "detail": detail,
                "turn_id": turn_id,
                "status": status,
                "started_at": now_iso(),
                "started_monotonic": monotonic(),
            }
        return call_id

    def mark_call_running(self, call_id: str | None) -> None:
        if not call_id:
            return
        with self._lock:
            call = self._active_calls.get(call_id)
            if call is not None:
                call["status"] = "running"

    def end_call(self, call_id: str | None, *, ok: bool = True, detail: str | None = None) -> None:
        if not call_id:
            return
        finished_monotonic = monotonic()
        with self._lock:
            call = self._active_calls.pop(call_id, None)
            if call is None:
                return
            duration = (finished_monotonic - call["started_monotonic"]) * 1000
            record = {
                "id": call["id"],
                "category": call["category"],
                "category_label": call["category_label"],
                "category_short": call["category_short"],
                "tone": call["tone"],
                "label": call["label"],
                "detail": detail if detail is not None else call["detail"],
                "turn_id": call["turn_id"],
                "ok": ok,
                "duration_ms": round(duration),
                "finished_at": now_iso(),
            }
            self._recent_calls.appendleft(record)
            self._durations.append(duration)
            self._by_category[call["category"]] = self._by_category.get(call["category"], 0) + 1
            if ok:
                self._completed += 1
            else:
                self._failed += 1

    def snapshot(self) -> dict:
        now = monotonic()
        with self._lock:
            active_calls = []
            for call in self._active_calls.values():
                active_calls.append(
                    {
                        "id": call["id"],
                        "category": call["category"],
                        "category_label": call["category_label"],
                        "category_short": call["category_short"],
                        "tone": call["tone"],
                        "label": call["label"],
                        "detail": call["detail"],
                        "turn_id": call["turn_id"],
                        "status": call["status"],
                        "started_at": call["started_at"],
                        "elapsed_ms": round((now - call["started_monotonic"]) * 1000),
                    }
                )
            traces = []
            for trace in reversed(self._turns.values()):
                stages = []
                for stage in trace["stages"].values():
                    stages.append(
                        {
                            "key": stage["key"],
                            "label": stage["label"],
                            "status": stage["status"],
                            "detail": stage["detail"],
                            "meta": dict(stage["meta"]),
                        }
                    )
                end = trace["finished_monotonic"] or now
                traces.append(
                    {
                        "turn_id": trace["turn_id"],
                        "session_id": trace["session_id"],
                        "user_text": trace["user_text"],
                        "user_text_full": trace["user_text_full"],
                        "status": trace["status"],
                        "started_at": trace["started_at"],
                        "elapsed_ms": round((end - trace["started_monotonic"]) * 1000),
                        "stages": stages,
                        "meta": dict(trace["meta"]),
                    }
                )
            highlight_ids = []
            if traces:
                latest_meta = traces[0]["meta"]
                ids = latest_meta.get("memory_ids") or latest_meta.get("accessed_memory_ids") or []
                highlight_ids = list(dict.fromkeys(str(item) for item in ids))
            average = round(sum(self._durations) / len(self._durations)) if self._durations else 0
            return {
                "traces": traces,
                "highlight_memory_ids": highlight_ids,
                "calls": {
                    "active": active_calls,
                    "recent": list(self._recent_calls),
                    "stats": {
                        "completed": self._completed,
                        "failed": self._failed,
                        "avg_ms": average,
                        "by_category": dict(self._by_category),
                    },
                },
            }


EMPTY_BOARD = LiveBoard()
