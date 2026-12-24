from collections.abc import Callable
from contextlib import asynccontextmanager
import logging
import os
import socket
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.accounts import AccountDirectory, DEFAULT_ACCOUNT_ID
from app.api import MAX_USER_TEXT_CHARS, router
from app.config import ROOT, Settings
from app.contracts import AppError
from app.memory import MemoryBackend, MemoryService
from app.memory_extraction import ExtractionWorker, MemorySweepWorker
from app.observability import LiveBoard
from app.orchestrator import Orchestrator
from app.persona import PersonaLoader, load_persona
from app.providers.base import ModelProvider
from app.providers.exp029 import Exp029Provider, load_memory_tokenizer
from app.providers.mock import MockProvider
from app.context.recall import RecallService
from app.context.summary import SummaryService, SummaryWorker
from app.safety import Safety, SafetyGuard
from app.safety.model import SafetyModelAssessor
from app.storage import Storage
from app.strategy import StrategyRouter, route_strategy

logger = logging.getLogger("uvicorn.error")


def _allowed_hosts() -> list[str]:
    override = os.environ.get("ALLOWED_HOSTS")
    if override is not None:
        hosts = [item.strip() for item in override.split(",") if item.strip()]
        if hosts:
            return hosts
    hosts = ["127.0.0.1", "localhost", "testserver"]
    try:
        for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if item[4][0] not in hosts:
                hosts.append(item[4][0])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            address = probe.getsockname()[0]
            if address and address not in hosts:
                hosts.append(address)
    except OSError:
        pass
    return hosts


class AccountRuntime:
    def __init__(self, storage, orchestrator, extraction=None, summary_worker=None, sweep_worker=None):
        self.storage = storage
        self.orchestrator = orchestrator
        self.extraction = extraction
        self.summary_worker = summary_worker
        self.sweep_worker = sweep_worker

    def close(self):
        self.orchestrator.admission.close()
        try:
            if self.summary_worker is not None:
                self.summary_worker.close()
        finally:
            try:
                if self.sweep_worker is not None:
                    self.sweep_worker.close()
            finally:
                try:
                    if self.extraction is not None:
                        self.extraction.close()
                finally:
                    self.orchestrator.close()


class RuntimeManager:
    def __init__(self, directory: AccountDirectory, builder):
        self.directory = directory
        self._builder = builder
        self._lock = Lock()
        self._runtimes: dict[str, AccountRuntime] = {}

    def get(self, account_id: str) -> AccountRuntime:
        path = self.directory.database_for(account_id)
        with self._lock:
            runtime = self._runtimes.get(account_id)
            if runtime is None:
                runtime = self._builder(path)
                self._runtimes[account_id] = runtime
            return runtime

    def close_all(self):
        with self._lock:
            runtimes = list(self._runtimes.values())
            self._runtimes.clear()
        for runtime in reversed(runtimes):
            runtime.close()


def error_response(request: Request, status: int, code: str, message: str):
    request.state.error_code = code
    return JSONResponse(
        {"error": {"code": code, "message": message}, "request_id": request.state.request_id},
        status_code=status,
    )


def create_app(
    settings: Settings | None = None,
    provider: ModelProvider | None = None,
    *,
    safety_factory: Callable[[], SafetyGuard] = Safety,
    persona_loader: PersonaLoader = load_persona,
    strategy_router: StrategyRouter = route_strategy,
    memory_factory: Callable[[Storage], MemoryBackend] = MemoryService,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.model_timeout_seconds <= 0:
        raise ValueError("MODEL_TIMEOUT_SECONDS must be positive.")
    if not 0 < settings.safety_model_timeout_seconds < float("inf"):
        raise ValueError("SAFETY_MODEL_TIMEOUT_SECONDS must be finite and positive.")
    if provider is None and settings.model_provider not in {"mock", "exp029"}:
        raise ValueError("MODEL_PROVIDER must be mock or exp029.")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        safety_decider = None
        structured_safety = False
        persona = persona_loader()
        owned_provider = None
        active_provider = provider
        if active_provider is None:
            if settings.model_provider == "exp029":
                owned_provider = Exp029Provider(settings.exp029_base_url, settings.model_timeout_seconds)
                try:
                    owned_provider.memory_token_count = load_memory_tokenizer()
                except (ImportError, OSError, RuntimeError, ValueError):
                    logger.info("Local memory tokenizer unavailable, using local vLLM tokenizer")
                    owned_provider.memory_token_count = owned_provider.count_memory_tokens
                active_provider = owned_provider
            else:
                active_provider = MockProvider()
        if safety_factory is Safety:
            structured_safety = settings.structured_safety_enabled
            shared_safety = None
        else:
            structured_safety = False
            shared_safety = safety_factory()
        preview_enabled = (
            settings.segmented_preview_enabled and structured_safety
            and settings.model_provider == "exp029"
            and getattr(active_provider, "segment_capable", False)
        )

        def build_runtime(database_path):
            storage = Storage(database_path)
            storage.initialize(structured_safety=structured_safety)
            storage.preview_enabled = preview_enabled
            memory = memory_factory(storage)
            board = LiveBoard()
            assessor = None
            if safety_factory is Safety:
                if (
                    structured_safety and settings.safety_model_evidence
                    and getattr(type(active_provider), "safety_assessment_capable", False) is True
                ):
                    assessor = SafetyModelAssessor(active_provider, settings.safety_model_timeout_seconds)
                runtime_safety = Safety(
                    structured=structured_safety, evidence_assessor=assessor, observer=board,
                )
                safety_decider = runtime_safety.decide
            else:
                runtime_safety = shared_safety
                safety_decider = None
            orchestrator = Orchestrator(
                storage, memory, active_provider, settings.model_timeout_seconds,
                safety=runtime_safety, persona=persona, strategy_router=strategy_router,
                safety_decider=safety_decider, structured_safety=structured_safety,
                safety_reply_generation=settings.safety_reply_generation,
                safety_model_timeout=settings.safety_model_timeout_seconds,
                observer=board,
            )
            if assessor is not None:
                assessor.runner = orchestrator.run_safety_assessment
            extraction = None
            sweep_worker = None
            if (settings.memory_extraction_enabled and settings.model_provider == "exp029"
                    and isinstance(active_provider, Exp029Provider)):
                extraction = ExtractionWorker(
                    storage, active_provider, orchestrator.model_busy, admission=orchestrator.admission,
                )
                orchestrator.memory_extraction = extraction
                sweep_worker = MemorySweepWorker(
                    storage, active_provider, orchestrator.model_busy,
                    admission=orchestrator.admission,
                    batch_turns=settings.memory_sweep_batch_turns,
                    batch_chars=settings.memory_sweep_batch_chars,
                    max_turns=settings.memory_sweep_max_turns,
                )
                orchestrator.memory_sweep = sweep_worker
            summary_worker = None
            if (settings.summary_enabled and settings.model_provider == "exp029"
                    and isinstance(active_provider, Exp029Provider)):
                try:
                    summary_service = SummaryService(
                        storage, active_provider, strategy=settings.summary_strategy, admission=orchestrator.admission,
                    )
                    summary_worker = SummaryWorker(summary_service, orchestrator.model_busy)
                    summary_service.worker = summary_worker
                    orchestrator.summary_service = summary_service
                except ValueError:
                    logger.warning("Unknown SUMMARY_STRATEGY=%s, summary worker disabled", settings.summary_strategy)
            if (settings.recall_enabled and settings.model_provider == "exp029"
                    and isinstance(active_provider, Exp029Provider)):
                try:
                    orchestrator.recall_service = RecallService(storage, strategy=settings.recall_strategy)
                except ValueError:
                    logger.warning("Unknown RECALL_STRATEGY=%s, recall disabled", settings.recall_strategy)
            return AccountRuntime(storage, orchestrator, extraction, summary_worker, sweep_worker)

        accounts = AccountDirectory(settings.database_path)
        runtimes = RuntimeManager(accounts, build_runtime)
        default_runtime = runtimes.get(DEFAULT_ACCOUNT_ID)
        application.state.storage = default_runtime.storage
        application.state.orchestrator = default_runtime.orchestrator
        application.state.accounts = accounts
        application.state.runtimes = runtimes
        application.state.provider_name = settings.model_provider
        try:
            yield
        finally:
            try:
                runtimes.close_all()
            finally:
                if owned_provider is not None:
                    owned_provider.close()

    app = FastAPI(title="情感陪伴网页", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())

    @app.middleware("http")
    async def log_api(request: Request, call_next):
        request.state.request_id = str(uuid4())
        started = monotonic()
        origin = request.headers.get("origin")
        if request.method in {"POST", "PATCH", "DELETE"} and origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            response = error_response(request, 403, "ORIGIN_NOT_ALLOWED", "请从本地应用打开页面。")
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception(
                    "Unhandled API error request_id=%s path=%s",
                    request.state.request_id, request.url.path,
                )
                response = error_response(request, 500, "INTERNAL_ERROR", "本地服务暂时无法完成请求。")
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            logger.info(
                "request_id=%s path=%s status=%s session_id=%s strategy=%s reply_kind=%s mode=%s elapsed_ms=%.1f error=%s",
                request.state.request_id, request.url.path, response.status_code,
                getattr(request.state, "session_id", None), getattr(request.state, "strategy", None),
                getattr(request.state, "reply_kind", None), settings.model_provider,
                (monotonic() - started) * 1000, getattr(request.state, "error_code", None),
            )
        return response

    @app.exception_handler(AppError)
    async def handle_error(request: Request, error: AppError):
        return error_response(request, error.status, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def handle_invalid(request: Request, error: RequestValidationError):
        if any(issue["loc"] == ("body", "user_text") and issue["type"] == "string_too_long"
               for issue in error.errors()):
            return error_response(request, 422, "MESSAGE_TOO_LONG",
                                  f"单条消息最多 {MAX_USER_TEXT_CHARS:,} 字符，可分段发送。")
        return error_response(request, 422, "INVALID_INPUT", "请检查消息内容、长度或选项。")

    app.include_router(router)
    app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True))
    return app


app = create_app()
