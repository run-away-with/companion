"""演示看板的只读快照：只读取已有状态，不写库、不触发任何任务。"""

from datetime import datetime, timezone
import logging

from app.memory_types.communication_style import LENGTH_LABELS
from app.memory_types.strategy_preference import STRATEGY_LABELS
from app.memory_types.user_profile import PROFILE_HEADINGS
from app.observability import ACTION_LABELS, CATEGORIES, REASON_LABELS, SOURCE_LABELS
from app.profile import PROFILE_LABELS

logger = logging.getLogger("uvicorn.error")

KIND_META = {
    "user_profile": {"label": "画像特质", "tone": "violet", "icon": "◈"},
    "personal_fact": {"label": "个人事实", "tone": "sky", "icon": "✦"},
    "strategy_preference": {"label": "回应偏好", "tone": "mint", "icon": "◐"},
    "communication_style": {"label": "表达长度", "tone": "amber", "icon": "≡"},
    "advice_style": {"label": "建议方式", "tone": "rose", "icon": "➤"},
    "emotional_support": {"label": "情绪支持", "tone": "peach", "icon": "♡"},
    "interaction_boundary": {"label": "互动边界", "tone": "coral", "icon": "⊘"},
    "memory_operation_preference": {"label": "记忆偏好", "tone": "cyan", "icon": "◎"},
}

FACT_SUBTYPES = {
    "nickname": "称呼",
    "assistant_name": "助手称呼",
    "general": "个人事实",
}

BOUNDARY_TYPES = {
    "topic_restriction": "话题边界",
    "behavior_restriction": "行为边界",
}

OPERATION_LABELS = {
    "avoid_recording": "不希望记录",
    "allow_recording": "可以记录",
}

STATUS_LABELS = {
    "active": "生效中",
    "pending": "待确认",
}

READ_ONLY_NOTICE = "只读观测 · 不修改任何记忆与会话"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _safe(label: str, func, default):
    try:
        return func()
    except Exception:
        logger.warning("Dashboard snapshot part failed: %s", label, exc_info=True)
        return default


def _format_memory(item: dict) -> dict:
    kind = str(item.get("kind") or "unknown")
    payload = item.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    meta = KIND_META.get(kind, {"label": kind, "tone": "slate", "icon": "•"})
    tags = []
    if kind == "user_profile":
        dimension = str(payload.get("dimension") or "")
        value = str(payload.get("value") or "")
        title = PROFILE_HEADINGS.get(dimension, "画像特质")
        content = PROFILE_LABELS.get(dimension, {}).get(value, value or "未记录")
        tags.append(meta["label"])
    elif kind == "personal_fact":
        subtype = str(payload.get("subtype") or "general")
        title = FACT_SUBTYPES.get(subtype, "个人事实")
        content = str(payload.get("fact_value") or payload.get("statement") or "未记录")
        tags.append(title)
    elif kind == "strategy_preference":
        value = str(payload.get("preference_value") or "")
        title = "回应方式偏好"
        content = STRATEGY_LABELS.get(value, value or "未记录")
        tags.append("偏好")
    elif kind == "communication_style":
        value = str(payload.get("preference_value") or "")
        title = "回复长度偏好"
        content = LENGTH_LABELS.get(value, value or "未记录")
        tags.append("风格")
    elif kind == "advice_style":
        title = "建议方式"
        content = str(payload.get("preference_value") or "未记录")
        tags.append("偏好")
    elif kind == "emotional_support":
        title = "情绪支持"
        content = str(payload.get("preference_value") or "未记录")
        tags.append("偏好")
    elif kind == "interaction_boundary":
        boundary_type = str(payload.get("boundary_type") or "")
        title = BOUNDARY_TYPES.get(boundary_type, "互动边界")
        content = str(payload.get("boundary_value") or "未记录")
        topic = payload.get("topic_key")
        if topic:
            tags.append(f"主题 · {topic}")
    elif kind == "memory_operation_preference":
        operation = str(payload.get("operation") or "")
        title = OPERATION_LABELS.get(operation, "记忆偏好")
        content = str(payload.get("target") or "未记录")
        tags.append("记忆管理")
    else:
        title = meta["label"]
        content = " / ".join(f"{key}: {value}" for key, value in payload.items()) or "未记录"

    scope_key = str(item.get("scope_key") or "global")
    scope_label = "全局生效" if scope_key == "global" else f"限定范围 · {scope_key[:18]}"
    status = str(item.get("status") or "active")
    confidence = item.get("confidence")
    confidence_value = max(0.0, float(confidence)) if isinstance(confidence, (int, float)) else 0.0
    confidence_pct = (
        round(confidence_value * 100)
        if confidence_value <= 1.0
        else round(confidence_value / (confidence_value + 1.0) * 100)
    )
    return {
        "id": str(item.get("id") or ""),
        "kind": kind,
        "kind_label": meta["label"],
        "tone": meta["tone"],
        "icon": meta["icon"],
        "title": title,
        "content": content,
        "tags": tags,
        "scope_key": scope_key,
        "scope_label": scope_label,
        "status": status,
        "status_label": STATUS_LABELS.get(status, status),
        "confidence": round(confidence_value, 2),
        "confidence_pct": max(0, min(100, confidence_pct)),
        "revision": item.get("revision") or 1,
        "source_type": item.get("source_type") or "",
        "source_turn_id": item.get("source_turn_id") or "",
        "source_session_id": item.get("source_session_id") or "",
        "created_at": item.get("created_at") or "",
        "updated_at": item.get("updated_at") or "",
    }


def _memory_payload(storage, highlight_ids: list[str]) -> dict:
    raw_items = storage.list_memory_items()
    highlight = set(str(item) for item in highlight_ids)
    items = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        item = _format_memory(raw)
        item["highlight"] = item["id"] in highlight
        items.append(item)

    kind_counts = {}
    for item in items:
        kind_counts[item["kind"]] = kind_counts.get(item["kind"], 0) + 1
    kinds = [
        {
            "id": kind,
            "label": meta["label"],
            "tone": meta["tone"],
            "icon": meta["icon"],
            "count": kind_counts.get(kind, 0),
        }
        for kind, meta in KIND_META.items()
    ]
    for kind, count in kind_counts.items():
        if kind not in KIND_META:
            kinds.append(
                {"id": kind, "label": kind, "tone": "slate", "icon": "•", "count": count}
            )
    active = [item for item in items if item["status"] == "active"]
    pending = [item for item in items if item["status"] == "pending"]
    average_confidence = (
        round(sum(item["confidence_pct"] for item in active) / len(active))
        if active else 0
    )
    return {
        "items": items,
        "kinds": kinds,
        "stats": {
            "total": len(items),
            "active": len(active),
            "pending": len(pending),
            "highlighted": sum(1 for item in items if item["highlight"]),
            "avg_confidence_pct": average_confidence,
        },
    }


def _build_queue_entries(runtime, board_snapshot: dict) -> list[dict]:
    queued = []
    extraction = getattr(runtime, "extraction", None)
    if extraction is not None:
        try:
            for entry in extraction.snapshot():
                mode = entry.get("mode") or "extraction"
                mode_label = "完整提取" if mode == "full" else ("定向提取" if mode == "targeted" else str(mode))
                queued.append(
                    {
                        "id": f"queue-extraction-{entry.get('turn_id')}",
                        "category": "extraction",
                        "category_label": CATEGORIES["extraction"]["label"],
                        "category_short": CATEGORIES["extraction"]["short"],
                        "tone": CATEGORIES["extraction"]["tone"],
                        "label": "记忆提取",
                        "detail": f"{mode_label} · 等待工作线程",
                        "turn_id": entry.get("turn_id"),
                        "status": "queued",
                        "elapsed_ms": entry.get("wait_ms") or 0,
                    }
                )
        except Exception:
            logger.warning("Dashboard extraction queue snapshot failed", exc_info=True)
    summary_worker = getattr(runtime, "summary_worker", None)
    if summary_worker is not None:
        try:
            for entry in summary_worker.snapshot():
                session_id = str(entry.get("session_id") or "")
                queued.append(
                    {
                        "id": f"queue-summary-{session_id}",
                        "category": "summary",
                        "category_label": CATEGORIES["summary"]["label"],
                        "category_short": CATEGORIES["summary"]["short"],
                        "tone": CATEGORIES["summary"]["tone"],
                        "label": "会话摘要",
                        "detail": "整理并压缩历史对话 · 等待工作线程",
                        "turn_id": None,
                        "session_id": session_id,
                        "status": "queued",
                        "elapsed_ms": entry.get("wait_ms") or 0,
                    }
                )
        except Exception:
            logger.warning("Dashboard summary queue snapshot failed", exc_info=True)
    return queued


def _build_calls(board_snapshot: dict, queued: list[dict]) -> dict:
    calls = board_snapshot.get("calls") or {}
    active = list(calls.get("active") or [])
    recent = list(calls.get("recent") or [])
    stats = calls.get("stats") or {}
    waiting = [call for call in active if call.get("status") == "waiting"]
    running = [call for call in active if call.get("status") != "waiting"]
    lanes = []
    for category, meta in CATEGORIES.items():
        lane_active = [call for call in active if call.get("category") == category]
        lane_queued = [entry for entry in queued if entry.get("category") == category]
        lanes.append(
            {
                "category": category,
                "label": meta["label"],
                "short": meta["short"],
                "tone": meta["tone"],
                "running": sum(1 for call in lane_active if call.get("status") != "waiting"),
                "waiting": sum(1 for call in lane_active if call.get("status") == "waiting")
                + len(lane_queued),
                "active": lane_active,
                "queued": lane_queued,
                "completed": (stats.get("by_category") or {}).get(category, 0),
            }
        )
    return {
        "active": active,
        "queued": queued,
        "waiting": waiting + queued,
        "running": running,
        "recent": recent,
        "lanes": lanes,
        "stats": {
            "completed": stats.get("completed", 0),
            "failed": stats.get("failed", 0),
            "avg_ms": stats.get("avg_ms", 0),
            "active_count": len(active) + len(queued),
            "running_count": len(running),
            "waiting_count": len(waiting) + len(queued),
            "by_category": stats.get("by_category") or {},
        },
    }


def _admission_payload(runtime) -> dict:
    admission = getattr(runtime.orchestrator, "admission", None)
    if admission is None:
        return {"slots": 0, "foreground": 0, "background": 0, "used": 0, "available": 0}
    with admission.condition:
        foreground = int(admission.foreground_active)
        background = 1 if admission.background_active else 0
        slots = int(admission.slots)
    used = foreground + background
    return {
        "slots": slots,
        "foreground": foreground,
        "background": background,
        "used": used,
        "available": max(0, slots - used),
    }


def _trace_payload(board_snapshot: dict) -> dict:
    traces = []
    for trace in board_snapshot.get("traces") or []:
        stages = []
        for stage in trace.get("stages") or []:
            stages.append(stage)
        meta = trace.get("meta") or {}
        safety = next((stage for stage in stages if stage.get("key") == "safety"), None)
        strategy = next((stage for stage in stages if stage.get("key") == "strategy"), None)
        generation = next((stage for stage in stages if stage.get("key") == "generation"), None)
        response = next((stage for stage in stages if stage.get("key") == "response"), None)
        safety_meta = (safety or {}).get("meta") or {}
        decision = {
            "action": safety_meta.get("action") or "",
            "action_label": ACTION_LABELS.get(
                safety_meta.get("action") or "", safety_meta.get("action") or "等待判断"
            ),
            "reason": safety_meta.get("reason") or "",
            "reason_label": REASON_LABELS.get(
                safety_meta.get("reason") or "", safety_meta.get("reason") or ""
            ),
            "base_action": safety_meta.get("base_action") or "",
            "base_action_label": ACTION_LABELS.get(
                safety_meta.get("base_action") or "", safety_meta.get("base_action") or ""
            ),
            "base_reason": safety_meta.get("base_reason") or "",
            "base_reason_label": REASON_LABELS.get(
                safety_meta.get("base_reason") or "", safety_meta.get("base_reason") or ""
            ),
            "model_attempted": bool(safety_meta.get("model_attempted")),
            "model_evidence": safety_meta.get("model_evidence"),
            "state_before": safety_meta.get("state_before") or "normal",
            "proposed_state": safety_meta.get("proposed_state") or "normal",
            "pending_question": safety_meta.get("pending_question"),
            "allow_generation": safety_meta.get("allow_generation"),
            "reply_key": safety_meta.get("reply_key"),
            "detection": safety_meta.get("detection") or {},
            "overridden": bool(
                safety_meta.get("base_action")
                and safety_meta.get("action")
                and safety_meta.get("base_action") != safety_meta.get("action")
            ),
        }
        strategy_meta = (strategy or {}).get("meta") or {}
        plan = {
            "strategy": strategy_meta.get("strategy") or meta.get("strategy") or "",
            "source": strategy_meta.get("source") or "",
            "source_label": SOURCE_LABELS.get(strategy_meta.get("source") or "", strategy_meta.get("source") or ""),
            "paused": bool(strategy_meta.get("paused")),
            "memory_count": (next(
                (stage for stage in stages if stage.get("key") == "memory"), {}
            ).get("meta") or {}).get("count", 0),
        }
        traces.append(
            {
                "turn_id": trace.get("turn_id"),
                "session_id": trace.get("session_id"),
                "user_text": trace.get("user_text") or "",
                "user_text_full": trace.get("user_text_full") or trace.get("user_text") or "",
                "status": trace.get("status") or "running",
                "started_at": trace.get("started_at") or "",
                "elapsed_ms": trace.get("elapsed_ms") or 0,
                "stages": stages,
                "meta": meta,
                "decision": decision,
                "plan": plan,
                "reply_kind": meta.get("reply_kind") or "",
                "reply_preview": meta.get("reply_preview") or "",
                "memory_ids": meta.get("memory_ids") or [],
                "accessed_memory_ids": meta.get("accessed_memory_ids") or [],
                "generation_active": bool(generation and generation.get("status") == "active"),
                "response_detail": (response or {}).get("detail") or "",
            }
        )
    return {
        "traces": traces,
        "active": any(trace.get("status") == "running" for trace in traces),
    }


def build_snapshot(app, runtime, account_id: str) -> dict:
    board = getattr(runtime.orchestrator, "observer", None)
    board_snapshot = _safe(
        "board", board.snapshot, {"traces": [], "highlight_memory_ids": [], "calls": {}}
    ) if board is not None else {"traces": [], "highlight_memory_ids": [], "calls": {}}
    highlight_ids = list(board_snapshot.get("highlight_memory_ids") or [])
    memory = _safe(
        "memory",
        lambda: _memory_payload(runtime.storage, highlight_ids),
        {"items": [], "kinds": [], "stats": {
            "total": 0, "active": 0, "pending": 0, "highlighted": 0, "avg_confidence_pct": 0,
        }},
    )
    queued = _safe("queues", lambda: _build_queue_entries(runtime, board_snapshot), [])
    calls = _build_calls(board_snapshot, queued)
    pipeline = _trace_payload(board_snapshot)
    admission = _safe("admission", lambda: _admission_payload(runtime), {
        "slots": 0, "foreground": 0, "background": 0, "used": 0, "available": 0,
    })
    accounts = []
    current_account = {"id": account_id, "name": account_id}
    accounts_source = getattr(app.state, "accounts", None)
    if accounts_source is not None:
        try:
            for account in accounts_source.list_accounts():
                accounts.append({"id": account["id"], "name": account["name"]})
                if account["id"] == account_id:
                    current_account = {"id": account["id"], "name": account["name"]}
        except Exception:
            logger.warning("Dashboard account list failed", exc_info=True)
    sessions = _safe(
        "sessions",
        lambda: [
            {"id": session.get("id"), "title": session.get("title") or "新对话",
             "updated_at": session.get("updated_at") or ""}
            for session in runtime.storage.list_sessions()[:6]
        ],
        [],
    )
    session_count = _safe(
        "session_count", lambda: len(runtime.storage.list_sessions()), len(sessions)
    )
    provider_name = getattr(app.state, "provider_name", "mock")
    mode_label = "真实模型服务" if provider_name == "exp029" else "本地演示模型"
    return {
        "server_time": _now_iso(),
        "read_only_notice": READ_ONLY_NOTICE,
        "account": current_account,
        "accounts": accounts,
        "system": {
            "provider": provider_name,
            "mode_label": mode_label,
            "preview_enabled": bool(getattr(runtime.storage, "preview_enabled", False)),
            "structured_safety": bool(
                getattr(runtime.orchestrator, "structured_safety", False)
            ),
            "extraction_enabled": getattr(runtime, "extraction", None) is not None,
            "summary_enabled": getattr(runtime, "summary_worker", None) is not None,
            "recall_enabled": getattr(runtime.orchestrator, "recall_service", None) is not None,
            "session_count": session_count,
            "sessions": sessions,
        },
        "admission": admission,
        "memory": memory,
        "pipeline": pipeline,
        "calls": calls,
    }
