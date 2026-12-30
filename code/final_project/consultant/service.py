"""FastAPI Agent Service dựng trực tiếp trên `agentscope.app.create_app` (Ch 10)."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import openai
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentscope.app import create_app
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import AsyncSQLAlchemyStorage
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.model import ChatModelBase
from chapter10.workbench.sandbox import is_bubblewrap_available

from final_project.consultant.config import (
    BackendConfig,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
)
from final_project.consultant.indexer import CourseIndexer
from final_project.consultant.memory import (
    ConsultantMemoryManager,
    ConsultationStore,
    _safe_slug,
    _safe_user_dir_name,
)
from final_project.consultant.pipeline import (
    BlueprintResult,
    run_deep_blueprint,
    run_fast_consult,
)

logger = logging.getLogger(__name__)

_MAX_CACHED_EVENT_SESSIONS = 256
_NON_TERMINAL_STATUSES: frozenset[str] = frozenset({"pending", "running"})
_CONNECTION_ERROR_TYPES: tuple[type[BaseException], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    ConnectionRefusedError,
    ConnectionError,
    openai.APIConnectionError,
)

__all__ = [
    "BlueprintRequest",
    "ConsultRequest",
    "create_consultant_app",
]


class ConsultRequest(BaseModel):
    """Payload cho `POST /api/v1/consult` (bỏ qua mọi trường lạ)."""

    model_config = ConfigDict(extra="ignore")

    question: str = Field(..., min_length=1)
    remember: bool = False
    auto_memory: bool = False

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace-only.")
        return cleaned


class BlueprintRequest(BaseModel):
    """Payload cho `POST /api/v1/blueprint` (tuyệt đối KHÔNG nhận `out_dir` từ client)."""

    model_config = ConfigDict(extra="ignore")

    request: str = Field(..., min_length=1)
    enable_judge: bool = False
    max_repair_rounds: int = Field(default=2, ge=0, le=5)

    @field_validator("request")
    @classmethod
    def _validate_request(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("request must not be empty or whitespace-only.")
        return cleaned


def _resolve_user_id(
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
) -> str:
    """Đọc header `X-User-ID` tùy chọn (mặc định `'default'`, chặn null byte và chuỗi rỗng)."""
    if x_user_id is None:
        return "default"
    cleaned = x_user_id.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(status_code=400, detail="Invalid X-User-ID header.")
    return cleaned


def _extract_connection_error(exc: BaseException) -> Exception | None:
    """Truy ngược chuỗi `__cause__`/`__context__` để nhận diện lỗi kết nối backend."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _CONNECTION_ERROR_TYPES) and isinstance(
            current, Exception
        ):
            return current
        current = current.__cause__ or current.__context__
    return None


def _format_connection_error(exc: Exception, config: BackendConfig) -> str:
    """Định dạng lỗi kết nối theo đúng backend (`vllm` local vs `deepseek` cloud)."""
    if config.backend == "vllm":
        return format_local_backend_error(exc, config)
    return (
        f"Không thể kết nối tới DeepSeek Cloud tại {config.base_url} "
        f"(model={config.model}): {type(exc).__name__}: {exc}\n"
        "Hãy kiểm tra kết nối mạng, giá trị DEEPSEEK_API_KEY trong .env, "
        "hoặc chuyển sang backend cục bộ bằng cờ --backend vllm."
    )


def _compute_server_blueprint_dir(
    work_dir: Path,
    *,
    user_id: str,
    request_text: str,
    session_id: str,
) -> Path:
    """Sinh thư mục đầu ra blueprint do server quản lý tuyệt đối trong `work_dir/blueprints`."""
    blueprints_root = (work_dir / "blueprints").resolve()
    user_dir = (blueprints_root / _safe_user_dir_name(user_id)).resolve()
    if not user_dir.is_relative_to(blueprints_root):
        raise ValueError("Resolved user blueprint directory escapes blueprints root.")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = _safe_slug(request_text, fallback="blueprint", max_len=36)
    run_dir = (user_dir / f"{ts}-{slug}-{session_id[-8:]}").resolve()
    if not run_dir.is_relative_to(blueprints_root):
        raise ValueError("Resolved blueprint output directory escapes blueprints root.")
    return run_dir


def _format_sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_consultant_app(
    *,
    db_path: Path,
    work_dir: Path,
    index_dir: Path | None = None,
    config: BackendConfig | None = None,
    model_factory: Callable[[BackendConfig], ChatModelBase] | None = None,
    embedding_model: Any | None = None,
    use_local_embedding_reme: bool = True,
    prefer_bwrap: bool = True,
) -> FastAPI:
    """Khởi tạo FastAPI Consultant trực tiếp qua `agentscope.app.create_app`.

    - Tắt `channel_worker`, `scheduler`, `index_worker` nội bộ của AgentScope và đặt
      `allowed_stdio_commands=[]` (deny-by-default).
    - Nối tiếp (`chain`) `app.router.lifespan_context` gốc để giữ nguyên việc tạo bảng
      của `AsyncSQLAlchemyStorage` đồng thời khởi tạo `ConsultationStore`, hủy/chờ
      background blueprint tasks và đóng `ConsultantMemoryManager` khi tắt dịch vụ.
    - Nối tiếp khóa đơn luồng `asyncio.Semaphore(1)` cho backend cục bộ (`vllm`) trên cả
      `/api/v1/consult` lẫn `/api/v1/blueprint`.
    """
    resolved_db = Path(db_path).resolve()
    resolved_work = Path(work_dir).resolve()
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    resolved_work.mkdir(parents=True, exist_ok=True)

    resolved_index_dir = (
        Path(index_dir).resolve()
        if index_dir is not None
        else (resolved_work / "course_index").resolve()
    )
    cfg = config or resolve_backend_config()

    storage = AsyncSQLAlchemyStorage(
        f"sqlite+aiosqlite:///{resolved_db}",
        create_tables=True,
    )
    message_bus = InMemoryMessageBus()
    workspace_manager = LocalWorkspaceManager(basedir=str(resolved_work))

    app: FastAPI = create_app(
        storage=storage,
        message_bus=message_bus,
        workspace_manager=workspace_manager,
        enable_index_worker=False,
        enable_channel_worker=False,
        enable_scheduler=False,
        allowed_stdio_commands=[],
        title="AI-Agent Consultant",
    )

    store = ConsultationStore(resolved_db)
    memory_manager = ConsultantMemoryManager(
        resolved_work / "memory",
        use_local_embedding=use_local_embedding_reme,
        embedding_model=embedding_model,
    )
    indexer = CourseIndexer(
        index_dir=resolved_index_dir,
        embedding_model=embedding_model,
    )

    gpu_semaphore: asyncio.Semaphore | None = (
        asyncio.Semaphore(1) if cfg.backend == "vllm" else None
    )
    index_lock = asyncio.Lock()
    background_tasks: dict[str, asyncio.Task[Any]] = {}
    active_sessions: set[str] = set()
    session_events: dict[str, list[dict[str, Any]]] = {}
    session_subscribers: dict[str, set[asyncio.Queue[dict[str, Any] | None]]] = {}
    session_done: set[str] = set()
    session_done_order: deque[str] = deque()

    app.state.consultant_config = cfg
    app.state.consultant_store = store
    app.state.consultant_memory = memory_manager
    app.state.consultant_indexer = indexer
    app.state.consultant_work_dir = resolved_work

    def _build_model() -> ChatModelBase:
        if model_factory is not None:
            return model_factory(cfg)
        return create_consultant_model(cfg)

    @asynccontextmanager
    async def _inference_slot() -> AsyncIterator[None]:
        if gpu_semaphore is None:
            yield
            return
        async with gpu_semaphore:
            yield

    async def _ensure_index_ready() -> None:
        if indexer._chunks is not None or indexer.chunks_path.is_file():
            return
        async with index_lock:
            if indexer._chunks is None and not indexer.chunks_path.is_file():
                await indexer.build(force=False)

    def _publish_event(
        session_id: str,
        event: dict[str, Any],
        *,
        terminal: bool = False,
    ) -> None:
        if session_id in session_done:
            return
        history = session_events.setdefault(session_id, [])
        history.append(event)
        if terminal:
            session_done.add(session_id)
            session_done_order.append(session_id)
        for queue in list(session_subscribers.get(session_id, ())):
            queue.put_nowait(event)
            if terminal:
                queue.put_nowait(None)
        while len(session_done_order) > _MAX_CACHED_EVENT_SESSIONS:
            oldest = session_done_order.popleft()
            session_events.pop(oldest, None)
            session_done.discard(oldest)

    async def _mark_failed_if_non_terminal(
        *,
        session_id: str,
        user_id: str,
        mode: str,
        prompt: str,
        output_dir: Path | None,
        error_text: str,
    ) -> None:
        try:
            existing = await store.get_session(session_id, user_id=user_id)
            if existing is not None and existing["status"] not in _NON_TERMINAL_STATUSES:
                return
            await store.upsert_session(
                session_id=session_id,
                user_id=user_id,
                mode=mode,
                prompt=prompt,
                backend=cfg.backend,
                model=cfg.model,
                status="failed",
                output_dir=str(output_dir) if output_dir is not None else None,
                result={"error": error_text},
            )
        except Exception:
            logger.exception("Failed to mark session %s as failed", session_id)

    async def _persist_cancelled_session(
        *,
        session_id: str,
        user_id: str,
        mode: str,
        prompt: str,
        output_dir: Path | None,
    ) -> None:
        persist_task = asyncio.create_task(
            _mark_failed_if_non_terminal(
                session_id=session_id,
                user_id=user_id,
                mode=mode,
                prompt=prompt,
                output_dir=output_dir,
                error_text="cancelled",
            )
        )
        while not persist_task.done():
            try:
                await asyncio.shield(persist_task)
            except asyncio.CancelledError:
                continue

    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _consultant_lifespan(target_app: FastAPI) -> AsyncIterator[Any]:
        async with original_lifespan(target_app) as lifespan_state:
            await store.initialize()
            try:
                yield lifespan_state
            finally:
                tasks = list(background_tasks.values())
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                background_tasks.clear()
                for subs in list(session_subscribers.values()):
                    for queue in list(subs):
                        queue.put_nowait(None)
                    subs.clear()
                await memory_manager.close()

    app.router.lifespan_context = _consultant_lifespan

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        index_ready = (
            indexer.chunks_path.is_file() and indexer.symbols_path.is_file()
        )
        return {
            "status": "ok",
            "backend": cfg.backend,
            "model": cfg.model,
            "bwrap_available": bool(is_bubblewrap_available()),
            "index_ready": index_ready,
        }

    @app.post("/api/v1/consult")
    async def consult_endpoint(
        payload: ConsultRequest,
        user_id: str = Depends(_resolve_user_id),
    ) -> dict[str, Any]:
        sid = f"consult-{uuid.uuid4().hex[:12]}"
        active_sessions.add(sid)

        def _on_consult_event(ev: dict[str, Any]) -> None:
            event_payload = dict(ev)
            event_payload.setdefault("session_id", sid)
            _publish_event(
                sid,
                event_payload,
                terminal=event_payload.get("type") == "CONSULT_COMPLETED",
            )

        try:
            async with _inference_slot():
                await _ensure_index_ready()
                active_model = _build_model()
                result = await run_fast_consult(
                    payload.question,
                    config=cfg,
                    model=active_model,
                    indexer=indexer,
                    store=store,
                    memory_manager=memory_manager,
                    user_id=user_id,
                    session_id=sid,
                    remember=payload.remember,
                    auto_memory=payload.auto_memory,
                    on_event=_on_consult_event,
                )
            return asdict(result)
        except Exception as exc:
            conn_err = _extract_connection_error(exc)
            detail = (
                _format_connection_error(conn_err, cfg)
                if conn_err is not None
                else f"{type(exc).__name__}: {exc}"
            )
            await _mark_failed_if_non_terminal(
                session_id=sid,
                user_id=user_id,
                mode="consult",
                prompt=payload.question,
                output_dir=None,
                error_text=detail,
            )
            _publish_event(
                sid,
                {
                    "type": "CONSULT_FAILED",
                    "session_id": sid,
                    "error": detail,
                },
                terminal=True,
            )
            if conn_err is not None:
                raise HTTPException(status_code=503, detail=detail) from exc
            raise
        finally:
            active_sessions.discard(sid)

    @app.post("/api/v1/blueprint")
    async def blueprint_endpoint(
        payload: BlueprintRequest,
        wait: bool = Query(default=False),
        user_id: str = Depends(_resolve_user_id),
    ) -> JSONResponse:
        sid = f"blueprint-{uuid.uuid4().hex[:12]}"
        out_dir = _compute_server_blueprint_dir(
            resolved_work,
            user_id=user_id,
            request_text=payload.request,
            session_id=sid,
        )
        await store.upsert_session(
            session_id=sid,
            user_id=user_id,
            mode="blueprint",
            prompt=payload.request,
            backend=cfg.backend,
            model=cfg.model,
            status="pending",
            output_dir=str(out_dir),
        )
        active_sessions.add(sid)
        _publish_event(
            sid,
            {
                "type": "BLUEPRINT_QUEUED",
                "session_id": sid,
                "status": "pending",
                "output_dir": str(out_dir),
            },
        )

        def _on_bp_event(ev: dict[str, Any]) -> None:
            event_payload = dict(ev)
            event_payload.setdefault("session_id", sid)
            _publish_event(
                sid,
                event_payload,
                terminal=event_payload.get("type") == "BLUEPRINT_FINISHED",
            )

        async def _execute_blueprint() -> BlueprintResult:
            async with _inference_slot():
                await _ensure_index_ready()
                active_model = _build_model()
                result = await run_deep_blueprint(
                    payload.request,
                    output_dir=out_dir,
                    config=cfg,
                    model=active_model,
                    indexer=indexer,
                    store=store,
                    memory_manager=memory_manager,
                    user_id=user_id,
                    session_id=sid,
                    enable_judge=payload.enable_judge,
                    max_repair_rounds=payload.max_repair_rounds,
                    prefer_bwrap=prefer_bwrap,
                    on_event=_on_bp_event,
                )
            _publish_event(
                sid,
                {
                    "type": "BLUEPRINT_FINISHED",
                    "session_id": sid,
                    "status": result.status,
                    "sop_phase": result.sop_phase,
                    "output_dir": result.output_dir,
                },
                terminal=True,
            )
            return result

        if wait:
            try:
                result = await _execute_blueprint()
            except asyncio.CancelledError:
                await _persist_cancelled_session(
                    session_id=sid,
                    user_id=user_id,
                    mode="blueprint",
                    prompt=payload.request,
                    output_dir=out_dir,
                )
                _publish_event(
                    sid,
                    {
                        "type": "BLUEPRINT_FAILED",
                        "session_id": sid,
                        "error": "cancelled",
                    },
                    terminal=True,
                )
                raise
            except Exception as exc:
                conn_err = _extract_connection_error(exc)
                detail = (
                    _format_connection_error(conn_err, cfg)
                    if conn_err is not None
                    else f"{type(exc).__name__}: {exc}"
                )
                await _mark_failed_if_non_terminal(
                    session_id=sid,
                    user_id=user_id,
                    mode="blueprint",
                    prompt=payload.request,
                    output_dir=out_dir,
                    error_text=detail,
                )
                _publish_event(
                    sid,
                    {
                        "type": "BLUEPRINT_FAILED",
                        "session_id": sid,
                        "error": detail,
                    },
                    terminal=True,
                )
                if conn_err is not None:
                    raise HTTPException(status_code=503, detail=detail) from exc
                raise
            finally:
                active_sessions.discard(sid)
            return JSONResponse(status_code=200, content=asdict(result))

        async def _run_background() -> None:
            try:
                await _execute_blueprint()
            except asyncio.CancelledError:
                await _persist_cancelled_session(
                    session_id=sid,
                    user_id=user_id,
                    mode="blueprint",
                    prompt=payload.request,
                    output_dir=out_dir,
                )
                _publish_event(
                    sid,
                    {
                        "type": "BLUEPRINT_FAILED",
                        "session_id": sid,
                        "error": "cancelled",
                    },
                    terminal=True,
                )
                raise
            except Exception as exc:
                conn_err = _extract_connection_error(exc)
                detail = (
                    _format_connection_error(conn_err, cfg)
                    if conn_err is not None
                    else f"{type(exc).__name__}: {exc}"
                )
                logger.warning("Background blueprint %s failed: %s", sid, detail)
                await _mark_failed_if_non_terminal(
                    session_id=sid,
                    user_id=user_id,
                    mode="blueprint",
                    prompt=payload.request,
                    output_dir=out_dir,
                    error_text=detail,
                )
                _publish_event(
                    sid,
                    {
                        "type": "BLUEPRINT_FAILED",
                        "session_id": sid,
                        "error": detail,
                    },
                    terminal=True,
                )
            finally:
                background_tasks.pop(sid, None)
                active_sessions.discard(sid)

        background_tasks[sid] = asyncio.create_task(
            _run_background(),
            name=f"blueprint-{sid}",
        )
        return JSONResponse(
            status_code=202,
            content={"session_id": sid, "status": "pending"},
        )

    @app.get("/api/v1/sessions")
    async def list_sessions_endpoint(
        limit: int = Query(default=20, ge=1, le=200),
        user_id: str = Depends(_resolve_user_id),
    ) -> dict[str, Any]:
        rows = await store.list_sessions(user_id=user_id, limit=limit)
        return {"sessions": rows}

    @app.get("/api/v1/sessions/{session_id}")
    async def get_session_endpoint(
        session_id: str,
        user_id: str = Depends(_resolve_user_id),
    ) -> dict[str, Any]:
        try:
            row = await store.get_session(session_id, user_id=user_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return row

    @app.get("/api/v1/sessions/{session_id}/events")
    async def stream_session_events(
        session_id: str,
        user_id: str = Depends(_resolve_user_id),
    ) -> StreamingResponse:
        try:
            row = await store.get_session(session_id, user_id=user_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        session_subscribers.setdefault(session_id, set()).add(queue)
        history = list(session_events.get(session_id, ()))
        is_done = session_id in session_done
        is_active = session_id in active_sessions
        row_is_terminal = row["status"] not in _NON_TERMINAL_STATUSES

        async def _event_stream() -> AsyncIterator[str]:
            try:
                for event in history:
                    yield _format_sse(event)
                if is_done:
                    return
                if not history and row_is_terminal:
                    yield _format_sse(
                        {
                            "type": "SESSION_TERMINAL",
                            "session_id": session_id,
                            "status": row["status"],
                            "output_dir": row.get("output_dir"),
                            "result": row.get("result"),
                        }
                    )
                    return
                if not row_is_terminal and not is_active:
                    yield _format_sse(
                        {
                            "type": "SESSION_TERMINAL",
                            "session_id": session_id,
                            "status": row["status"],
                            "error": "orphaned session (no active task in this process)",
                            "output_dir": row.get("output_dir"),
                            "result": row.get("result"),
                        }
                    )
                    return
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield _format_sse(event)
            finally:
                subs = session_subscribers.get(session_id)
                if subs is not None:
                    subs.discard(queue)
                    if not subs:
                        session_subscribers.pop(session_id, None)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
