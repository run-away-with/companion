from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.contracts import AppError, Choice
from app.dashboard import build_snapshot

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


class AccountBody(Body):
    name: str


def success(request: Request, **payload):
    return {"data": payload, "request_id": request.state.request_id}


def runtime(request: Request):
    account_id = (request.headers.get("x-account-id") or "default").strip() or "default"
    request.state.account_id = account_id
    return request.app.state.runtimes.get(account_id)


@router.get("/health")
def health(request: Request):
    active = runtime(request)
    return success(request, status="ok", model_provider=request.app.state.provider_name,
                   **({"segment_preview": True} if active.storage.preview_enabled else {}),
                   max_user_text_chars=MAX_USER_TEXT_CHARS)


@router.get("/accounts")
def accounts(request: Request):
    return success(request, accounts=request.app.state.accounts.list_accounts())


@router.post("/accounts", status_code=201)
def create_account(request: Request, body: AccountBody):
    account = request.app.state.accounts.create_account(body.name)
    request.app.state.runtimes.get(account["id"])
    return success(request, account=account)


@router.get("/sessions")
def sessions(request: Request):
    return success(request, sessions=runtime(request).storage.list_sessions())


@router.post("/sessions", status_code=201)
def create_session(request: Request, body: Body):
    return success(request, session=runtime(request).storage.create_session())


@router.get("/sessions/{session_id}")
def session(request: Request, session_id: UUID):
    return success(request, **runtime(request).storage.get_session(str(session_id)))


@router.get("/sessions/{session_id}/turns/{client_request_id}/progress")
def progress(request: Request, session_id: UUID, client_request_id: UUID):
    request.state.session_id = str(session_id)
    storage = runtime(request).storage
    return success(request, **storage.progress(str(session_id), str(client_request_id)))


@router.post("/sessions/{session_id}/turns")
def post_turn(request: Request, session_id: UUID, body: TurnBody, background_tasks: BackgroundTasks):
    request.state.session_id = str(session_id)
    active = runtime(request)
    turn = active.orchestrator.handle_turn(
        str(session_id), str(body.client_request_id), body.user_text, body.strategy_choice,
        response_hook=background_tasks.add_task,
    )
    request.state.strategy = turn["strategy"]
    request.state.reply_kind = turn["reply_kind"]
    return success(request, turn=turn, model_provider=request.app.state.provider_name)


@router.get("/dashboard/live")
def dashboard_live(request: Request):
    active = runtime(request)
    return success(request, **build_snapshot(request.app, active, request.state.account_id))


@router.api_route("/{unknown_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def unknown_endpoint():
    raise AppError(404, "NOT_FOUND", "找不到这个接口。")
