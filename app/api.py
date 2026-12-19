from typing import Literal
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Header, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.contracts import AppError, Choice, Strategy
from app.profile import PROFILE_LABELS

router = APIRouter(prefix="/api")
MAX_USER_TEXT_CHARS = 12_000


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TurnBody(Body):
    client_request_id: UUID
    user_text: str = Field(max_length=MAX_USER_TEXT_CHARS)
    strategy_choice: Choice = "auto"

    @field_validator("user_text")
    @classmethod
    def nonempty(cls, text: str):
        if not text.strip():
            raise ValueError("请输入消息。")
        return text.strip()


class PreferenceBody(Body):
    value: Strategy
    source_turn_id: UUID | None = None


class ChangedMemoryItem(Body):
    action: Literal["confirm", "correct"]
    revision: int = Field(ge=1)
    payload: dict[str, str] | None = None
    replace_id: UUID | None = None
    replace_revision: int | None = Field(default=None, ge=1)


def success(request: Request, **payload):
    return {"data": payload, "request_id": request.state.request_id}


@router.get("/health")
def health(request: Request):
    return success(request, status="ok", model_provider=request.app.state.provider_name,
                   max_user_text_chars=MAX_USER_TEXT_CHARS)


@router.get("/sessions")
def sessions(request: Request):
    return success(request, sessions=request.app.state.storage.list_sessions())


@router.post("/sessions", status_code=201)
def create_session(request: Request, body: Body):
    return success(request, session=request.app.state.storage.create_session())


@router.get("/sessions/{session_id}")
def session(request: Request, session_id: UUID):
    return success(request, **request.app.state.storage.get_session(str(session_id)))


@router.post("/sessions/{session_id}/turns")
def post_turn(request: Request, session_id: UUID, body: TurnBody, background_tasks: BackgroundTasks):
    request.state.session_id = str(session_id)
    turn = request.app.state.orchestrator.handle_turn(
        str(session_id), str(body.client_request_id), body.user_text, body.strategy_choice,
        response_hook=background_tasks.add_task,
    )
    request.state.strategy = turn["strategy"]
    request.state.reply_kind = turn["reply_kind"]
    return success(request, turn=turn, model_provider=request.app.state.provider_name)


@router.get("/preferences")
def preferences(request: Request):
    memory = request.app.state.memory
    return success(request, preferences={"preferred_strategy": memory.read_preference()})


@router.put("/preferences/preferred_strategy")
def update_preference(request: Request, body: PreferenceBody):
    source_id = str(body.source_turn_id) if body.source_turn_id else None
    return success(request, preference=request.app.state.memory.update_preference(body.value, source_id))


@router.delete("/preferences/preferred_strategy")
def delete_preference(request: Request):
    request.app.state.memory.delete_preference()
    return success(request, deleted_key="preferred_strategy")


@router.get("/memory-items")
def memory_items(request: Request):
    memory = request.app.state.memory
    return success(
        request, items=memory.list_memory_items(), labels=PROFILE_LABELS,
        extractions=memory.recent_memory_extractions(),
    )


@router.get("/memory-items/{item_id}/evidence")
def memory_item_evidence(request: Request, item_id: UUID):
    return success(
        request, item_id=str(item_id),
        evidence=request.app.state.memory.list_memory_evidence(str(item_id)),
    )


@router.get("/memory-items/{item_id}/timeline")
def memory_item_timeline(request: Request, item_id: UUID):
    return success(request, timeline=request.app.state.memory.memory_timeline(str(item_id)))


@router.patch("/memory-items/{item_id}")
def change_memory_item(request: Request, item_id: UUID, body: ChangedMemoryItem):
    if (body.action == "correct") != (body.payload is not None) or (body.replace_id is None) != (body.replace_revision is None):
        raise AppError(422, "INVALID_INPUT", "请检查操作、内容及记忆版本。")
    item = request.app.state.memory.change_memory_item(
        str(item_id), body.revision, body.action, body.payload,
        str(body.replace_id) if body.replace_id is not None else None, body.replace_revision,
    )
    return success(request, item=item)


@router.delete("/memory-items/{item_id}")
def delete_memory_item(request: Request, item_id: UUID, if_match: str = Header()):
    revision = if_match.strip('"')
    if not revision.isascii() or not revision.isdigit() or len(revision) > 16 or int(revision) < 1:
        raise AppError(422, "INVALID_INPUT", "请提供有效的记忆版本。")
    request.app.state.memory.delete_memory_item(str(item_id), int(revision))
    return success(request, deleted_id=str(item_id))


@router.api_route("/{unknown_path:path}", methods=["GET", "POST", "PATCH", "DELETE"])
def unknown_endpoint():
    raise AppError(404, "NOT_FOUND", "找不到这个接口。")
