"""Travel Assistant v4 (Chương 4 — Hoàn thiện Phần 1): RAG (ZvecStore) + Ký ức Xuyên phiên."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from agentscope.agent import Agent, ContextConfig
from agentscope.message import AssistantMsg, HintBlock, TextBlock, ToolResultState, UserMsg
from agentscope.middleware import (
    AgenticMemoryMiddleware,
    MiddlewareBase,
    RAGMiddleware,
)
from agentscope.model import ChatModelBase
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
)
from agentscope.permission._context import AdditionalWorkingDirectory
from agentscope.rag import KnowledgeBase
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Read, ToolBase, ToolChunk, Toolkit, Write
from agentscope.workspace import LocalWorkspace

from chapter04.travel_assistant.rag_setup import (
    DEFAULT_GUIDES_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_ZVEC_DB_DIR,
    build_travel_knowledge_base,
    expand_chunk_neighbors,
    verify_source_version,
)
from shared.config import create_deepseek_model
from shared.embeddings import LocalEmbeddingModel
from shared.trace_view import collect_agent_trace, format_trace_markdown

DEFAULT_MEMORY_DIR = DEFAULT_OUTPUTS_DIR / "memory"
DEFAULT_PREFS_DB_PATH = DEFAULT_OUTPUTS_DIR / "preferences.db"
DEFAULT_WORKSPACE_DIR = DEFAULT_OUTPUTS_DIR / "workspace"

SYSTEM_PROMPT_V4 = """Bạn là Travel Assistant (bản hoàn chỉnh Phần 1) hỗ trợ lập kế hoạch du lịch Việt Nam.

Nguyên tắc bắt buộc:
1. **Trả lời có căn cứ (Grounding):** Với mọi giá vé, giờ mở cửa, mã tuyến và quy định nội bộ, hãy gọi công cụ tra cứu kho tri thức trước khi kết luận và luôn trích dẫn tên tệp nguồn (ví dụ: `[source: da_lat_guide.md]`).
2. **Thành thật khi thiếu dữ liệu (Abstention):** Nếu tài liệu không ghi rõ thông tin (đặc biệt là thời gian chờ thực tế ngày mai, cổng kiểm soát đang mở, thời tiết trực tiếp hoặc quy định chưa nêu), hãy nói rõ "tài liệu hiện có không cung cấp thông tin này" — tuyệt đối không bịa con số.
3. **Ký ức sở thích xuyên phiên:** Tôn trọng nghiêm ngặt mọi sở thích/dị ứng/yêu cầu lưu trú đã được lưu từ các phiên trước (ví dụ dị ứng hải sản, ưu tiên nơi yên tĩnh). Khi người dùng yêu cầu ghi nhớ sở thích mới, hãy lưu ngay bằng công cụ ký ức được cấp.
4. **Dữ liệu mô phỏng:** Ghi chú ngắn gọn rằng số liệu trong cẩm nang là dữ liệu mô phỏng học tập và cần xác nhận lại trước khi khởi hành.
5. Không tuyên bố đã đặt phòng, đặt xe hay mua vé thành công."""


class RevisionConflict(RuntimeError):
    """Phát sinh khi ``expected_revision`` không khớp phiên bản mới nhất trong SQLite."""


@dataclass(frozen=True)
class PreferenceRecord:
    """Một bản ghi sở thích du lịch có phạm vi, nguồn gốc, revision và thời điểm hiệu lực."""

    user_id: str
    task_id: str
    field: str
    value: Any
    source: str
    revision: int
    effective_at: str
    created_at: str
    retracted: bool


def _to_utc_iso(dt: datetime | None) -> str:
    value = dt if dt is not None else datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _parse_utc_ts(iso_str: str) -> float:
    return datetime.fromisoformat(iso_str).astimezone(timezone.utc).timestamp()


class PreferenceMemoryStore:
    """Kho ký ức sở thích du lịch bền vững dùng SQLite (append-only revisions).

    Hỗ trợ:
    - Cô lập phạm vi theo ``(user_id, task_id)``.
    - Khóa lạc quan (optimistic concurrency) bằng ``expected_revision``.
    - Phân biệt ``effective_at`` (thời điểm hiệu lực) với ``created_at``/``revision`` (thời điểm ghi).
    - Rút lại (retraction) bằng cách nối thêm bản ghi ``value=None, retracted=1`` thay vì xóa dòng cũ.
    """

    def __init__(self, db_path: Path = DEFAULT_PREFS_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preference_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    field TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    retracted INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    effective_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, task_id, field, revision)
                )
                """
            )

    def get_latest_revision(self, user_id: str, task_id: str, field: str) -> int:
        """Trả về số revision ghi mới nhất (0 nếu chưa từng có bản ghi)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(MAX(revision), 0) AS latest
                FROM preference_revisions
                WHERE user_id = ? AND task_id = ? AND field = ?
                """,
                (user_id, task_id, field),
            ).fetchone()
        return int(row["latest"]) if row is not None else 0

    def save_preference(
        self,
        *,
        user_id: str,
        task_id: str,
        field: str,
        value: Any,
        source: str,
        expected_revision: int | None = None,
        effective_at: datetime | None = None,
    ) -> int:
        """Ghi nối thêm một revision mới trong transaction ``BEGIN IMMEDIATE``."""
        eff_iso = _to_utc_iso(effective_at)
        created_iso = _to_utc_iso(None)
        retracted = 1 if value is None else 0
        payload = json.dumps(value, ensure_ascii=False)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT COALESCE(MAX(revision), 0) AS latest
                FROM preference_revisions
                WHERE user_id = ? AND task_id = ? AND field = ?
                """,
                (user_id, task_id, field),
            ).fetchone()
            current_rev = int(row["latest"]) if row is not None else 0
            if expected_revision is not None and current_rev != expected_revision:
                raise RevisionConflict(
                    f"Xung đột revision cho ({user_id}, {task_id}, {field}): "
                    f"mong đợi {expected_revision}, hiện có {current_rev}."
                )
            next_rev = current_rev + 1
            conn.execute(
                """
                INSERT INTO preference_revisions
                    (user_id, task_id, field, value_json, retracted, source, revision, effective_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    task_id,
                    field,
                    payload,
                    retracted,
                    source,
                    next_rev,
                    eff_iso,
                    created_iso,
                ),
            )
            conn.execute("COMMIT")
            return next_rev
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def retract_preference(
        self,
        *,
        user_id: str,
        task_id: str,
        field: str,
        source: str,
        expected_revision: int | None = None,
        effective_at: datetime | None = None,
    ) -> int:
        """Đánh dấu rút lại sở thích bằng cách append bản ghi ``value=None``."""
        return self.save_preference(
            user_id=user_id,
            task_id=task_id,
            field=field,
            value=None,
            source=source,
            expected_revision=expected_revision,
            effective_at=effective_at,
        )

    def get_current_preferences(
        self,
        *,
        user_id: str,
        task_id: str,
        as_of: datetime | None = None,
        include_retracted: bool = False,
    ) -> dict[str, PreferenceRecord]:
        """Lấy trạng thái hiệu lực hiện tại của từng ``field`` theo ``(effective_at, revision)``."""
        as_of_ts = _parse_utc_ts(_to_utc_iso(as_of)) if as_of is not None else None
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT user_id, task_id, field, value_json, retracted, source,
                       revision, effective_at, created_at
                FROM preference_revisions
                WHERE user_id = ? AND task_id = ?
                """,
                (user_id, task_id),
            ).fetchall()

        winners: dict[str, tuple[tuple[float, int], PreferenceRecord]] = {}
        for row in rows:
            eff_ts = _parse_utc_ts(row["effective_at"])
            if as_of_ts is not None and eff_ts > as_of_ts:
                continue
            rank_key = (eff_ts, int(row["revision"]))
            record = PreferenceRecord(
                user_id=row["user_id"],
                task_id=row["task_id"],
                field=row["field"],
                value=json.loads(row["value_json"]),
                source=row["source"],
                revision=int(row["revision"]),
                effective_at=row["effective_at"],
                created_at=row["created_at"],
                retracted=bool(row["retracted"]),
            )
            prev = winners.get(record.field)
            if prev is None or rank_key > prev[0]:
                winners[record.field] = (rank_key, record)

        return {
            field: record
            for field, (_, record) in sorted(winners.items())
            if include_retracted or not record.retracted
        }

    def get_history(
        self,
        *,
        user_id: str,
        task_id: str,
        field: str | None = None,
    ) -> list[PreferenceRecord]:
        """Trả về toàn bộ lịch sử revision để kiểm tra và đối chiếu."""
        query = (
            "SELECT user_id, task_id, field, value_json, retracted, source, "
            "revision, effective_at, created_at FROM preference_revisions "
            "WHERE user_id = ? AND task_id = ?"
        )
        params: list[Any] = [user_id, task_id]
        if field is not None:
            query += " AND field = ?"
            params.append(field)
        query += " ORDER BY id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            PreferenceRecord(
                user_id=r["user_id"],
                task_id=r["task_id"],
                field=r["field"],
                value=json.loads(r["value_json"]),
                source=r["source"],
                revision=int(r["revision"]),
                effective_at=r["effective_at"],
                created_at=r["created_at"],
                retracted=bool(r["retracted"]),
            )
            for r in rows
        ]

    def format_snapshot(self, *, user_id: str, task_id: str) -> str:
        """Định dạng ngắn gọn các sở thích đang hiệu lực và các trường đã rút lại."""
        prefs = self.get_current_preferences(
            user_id=user_id,
            task_id=task_id,
            include_retracted=True,
        )
        if not prefs:
            return ""
        lines = [
            "## Sở thích người dùng đã lưu xuyên phiên",
            f"(scope: user_id={user_id}, task_id={task_id})",
        ]
        for field, rec in prefs.items():
            if rec.retracted:
                lines.append(
                    f"- `{field}`: [ĐÃ RÚT LẠI ở rev {rec.revision}] — không áp dụng ràng buộc cũ này nữa."
                )
            else:
                lines.append(f"- `{field}`: {rec.value} (nguồn: \"{rec.source}\", rev {rec.revision})")
        return "\n".join(lines)


class PreferenceMemoryMiddleware(MiddlewareBase):
    """Middleware nạp sở thích SQLite ở bước đầu mỗi lượt (`on_reasoning`) và cấp tool đọc/ghi."""

    def __init__(
        self,
        store: PreferenceMemoryStore,
        *,
        user_id: str,
        task_id: str,
    ) -> None:
        self._store = store
        self._user_id = user_id
        self._task_id = task_id

    async def list_tools(self) -> list[ToolBase]:
        store = self._store
        user_id = self._user_id
        task_id = self._task_id

        async def save_travel_preference(
            field: str,
            value: str,
            source: str,
        ) -> ToolChunk:
            """Lưu một sở thích hoặc ràng buộc du lịch xuyên phiên cho người dùng hiện tại.

            Args:
                field: Tên ngắn gọn của trường sở thích (vd `dietary_allergy`, `lodging_style`, `walk_km_per_day`).
                value: Giá trị cần lưu (vd `"dị ứng hải sản"`, `"khách sạn yên tĩnh"`).
                source: Câu nguyên văn từ người dùng làm căn cứ xác nhận.
            """
            rev = store.save_preference(
                user_id=user_id,
                task_id=task_id,
                field=field,
                value=value,
                source=source,
            )
            return ToolChunk(
                content=[
                    TextBlock(
                        text=f"Đã lưu sở thích `{field}` = {value!r} (rev {rev}) cho ({user_id}, {task_id})."
                    )
                ],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )

        async def read_travel_preferences() -> ToolChunk:
            """Đọc lại toàn bộ sở thích đang có hiệu lực và lịch sử đã rút lại của người dùng hiện tại."""
            snap = store.format_snapshot(user_id=user_id, task_id=task_id)
            return ToolChunk(
                content=[TextBlock(text=snap or "Chưa có sở thích nào được lưu cho phạm vi hiện tại.")],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )

        return [
            FunctionTool(save_travel_preference, is_read_only=False),
            FunctionTool(read_travel_preferences, is_read_only=True),
        ]

    async def on_reasoning(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        hint: HintBlock | None = None
        if agent.state.cur_iter == 0:
            snapshot = self._store.format_snapshot(
                user_id=self._user_id,
                task_id=self._task_id,
            )
            if snapshot:
                hint = HintBlock(
                    hint=f"<system-reminder>\n{snapshot}\n</system-reminder>",
                    source=json.dumps({"label": "PreferenceMemoryStore", "sublabel": self._task_id}),
                )
                agent.state.append_context(agent.name, [hint])
        try:
            async for evt in next_handler(**input_kwargs):
                yield evt
        finally:
            # Gỡ HintBlock tạm sau bước reasoning để tránh lặp lại cũ khi sở thích thay đổi
            if hint is not None:
                for msg in reversed(agent.state.context):
                    if msg.id != agent.state.reply_id:
                        continue
                    msg.content = [b for b in msg.content if b.id != hint.id]
                    break


def calculate_budget(
    lodging_vnd: int,
    food_vnd: int,
    transport_vnd: int,
    tickets_vnd: int,
    max_budget_vnd: int = 4_500_000,
) -> ToolChunk:
    """Tính tổng chi phí dự kiến và kiểm tra mức chênh so với ngân sách tối đa."""
    total = lodging_vnd + food_vnd + transport_vnd + tickets_vnd
    remaining = max_budget_vnd - total
    status = "TRONG_NGAN_SACH" if remaining >= 0 else "VUOT_NGAN_SACH"
    payload = json.dumps(
        {
            "total_vnd": total,
            "max_budget_vnd": max_budget_vnd,
            "remaining_vnd": remaining,
            "status": status,
        },
        ensure_ascii=False,
    )
    return ToolChunk(
        content=[TextBlock(text=payload)],
        state=ToolResultState.SUCCESS,
        is_last=True,
    )


def build_read_source_chunks_tool(kb: KnowledgeBase, docs_dir: Path) -> FunctionTool:
    """Tạo tool đọc mở rộng chunk lân cận có kiểm tra SHA-256 phiên bản tệp gốc."""

    async def read_source_chunks(document_id: str, chunk_index: int, window: int = 1) -> ToolChunk:
        """Đọc mở rộng các đoạn lân cận quanh một chunk đã tìm thấy trong kho cẩm nang.

        Args:
            document_id: Mã tài liệu (không có đuôi `.md`, vd `da_lat_guide`, `hue_guide`).
            chunk_index: Chỉ số chunk bắt đầu từ 0.
            window: Số chunk mở rộng mỗi bên (mặc định 1, tối đa 3).
        """
        bounded_window = max(0, min(window, 3))
        start = max(0, chunk_index - bounded_window)
        chunks = await kb.list_chunks(document_id, offset=start, limit=2 * bounded_window + 1)
        if not chunks:
            return ToolChunk(
                content=[TextBlock(text=f"Không tìm thấy chunk quanh ({document_id}, {chunk_index}).")],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )
        lines: list[str] = []
        for ch in chunks:
            fresh = verify_source_version(docs_dir, ch)
            tag = "fresh" if fresh else "SOURCE_CHANGED_REINDEX"
            body = ch.content.text if isinstance(ch.content, TextBlock) else ""
            lines.append(
                f"[{ch.source} chunk={ch.chunk_index}/{ch.total_chunks - 1} status={tag}]\n{body}"
            )
        return ToolChunk(
            content=[TextBlock(text="\n\n".join(lines))],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    return FunctionTool(read_source_chunks, is_read_only=True)


async def build_travel_assistant_v4(
    *,
    kb: KnowledgeBase,
    model: ChatModelBase | None = None,
    docs_dir: Path = DEFAULT_GUIDES_DIR,
    rag_mode: Literal["agentic", "static"] = "agentic",
    rag_top_k: int = 4,
    memory_backend: Literal["sqlite", "agentic"] = "sqlite",
    prefs_db_path: Path = DEFAULT_PREFS_DB_PATH,
    memory_dir: Path = DEFAULT_MEMORY_DIR,
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    user_id: str = "traveler-default",
    task_id: str = "vietnam-trip-2026",
    session_id: str | None = None,
    max_input_tokens: int = 16_000,
) -> tuple[Agent, RAGMiddleware, MiddlewareBase]:
    """Khởi tạo Travel Assistant v4 tích hợp Toolkit + ContextConfig + RAGMiddleware + Long-term Memory."""
    resolved_model = model or create_deepseek_model(
        model="deepseek-chat",
        temperature=0.0,
        thinking_enable=False,
        max_tokens=1500,
    )
    resolved_model.context_size = max_input_tokens

    rag_mw = RAGMiddleware(
        knowledge_bases=[kb],
        parameters=RAGMiddleware.Parameters(
            mode=rag_mode,
            top_k=rag_top_k,
            emit_hint_event=True,
        ),
    )

    memory_mw: MiddlewareBase
    tools: list[ToolBase] = [
        FunctionTool(calculate_budget, is_read_only=True),
        build_read_source_chunks_tool(kb, docs_dir),
        *(await rag_mw.list_tools()),
    ]
    if memory_backend == "sqlite":
        store = PreferenceMemoryStore(prefs_db_path)
        memory_mw = PreferenceMemoryMiddleware(store, user_id=user_id, task_id=task_id)
        tools.extend(await memory_mw.list_tools())
    else:
        memory_dir.mkdir(parents=True, exist_ok=True)
        memory_mw = AgenticMemoryMiddleware(
            workdir=str(memory_dir.parent),
            memory_dir=memory_dir.name,
            parameters=AgenticMemoryMiddleware.Parameters(
                retrieval_async=False,
            ),
        )
        tools.extend([Read(), Write()])

    workspace_dir.mkdir(parents=True, exist_ok=True)
    offloader = LocalWorkspace(workdir=str(workspace_dir))
    state_kwargs: dict[str, Any] = {}
    if session_id:
        state_kwargs["session_id"] = session_id
    if memory_backend == "sqlite":
        # Cho phép tool ghi SQLite đã khóa cứng (user_id, task_id) chạy không dừng ASK dưới PermissionMode.DEFAULT.
        state_kwargs["permission_context"] = PermissionContext(
            mode=PermissionMode.DEFAULT,
            allow_rules={
                "save_travel_preference": [
                    PermissionRule(
                        tool_name="save_travel_preference",
                        rule_content=None,
                        behavior=PermissionBehavior.ALLOW,
                        source="session",
                    ),
                ],
            },
        )
    else:
        # Cho phép công cụ Write ghi tệp bộ nhớ Markdown chỉ trong phạm vi `memory_dir`.
        mem_key = str(memory_dir.resolve())
        state_kwargs["permission_context"] = PermissionContext(
            mode=PermissionMode.ACCEPT_EDITS,
            working_directories={
                mem_key: AdditionalWorkingDirectory(path=mem_key, source="session"),
            },
        )
    state = AgentState(**state_kwargs)

    agent = Agent(
        name="travel-assistant-v4",
        system_prompt=SYSTEM_PROMPT_V4,
        model=resolved_model,
        toolkit=Toolkit(tools=tools),
        middlewares=[rag_mw, memory_mw],
        state=state,
        offloader=offloader,
        context_config=ContextConfig(
            trigger_ratio=0.75,
            reserve_ratio=0.15,
            context_buffer_ratio=0.05,
            tool_result_limit=1500,
        ),
    )
    return agent, rag_mw, memory_mw


async def _run_cli(args: argparse.Namespace) -> None:
    emb = LocalEmbeddingModel()
    kb = await build_travel_knowledge_base(
        docs_dir=Path(args.docs_dir),
        db_dir=Path(args.db_dir),
        embedding_model=emb,
    )
    try:
        agent, _, _ = await build_travel_assistant_v4(
            kb=kb,
            docs_dir=Path(args.docs_dir),
            rag_mode=args.rag_mode,
            memory_backend=args.memory_backend,
            prefs_db_path=Path(args.prefs_db),
            memory_dir=Path(args.memory_dir),
            user_id=args.user_id,
            task_id=args.task_id,
        )
        summary = await collect_agent_trace(
            agent,
            UserMsg(name="user", content=args.prompt),
        )
        print(format_trace_markdown(summary, title="Travel Assistant v4 Trace"))
    finally:
        await kb.vector_store.__aexit__(None, None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Travel Assistant v4 (Chương 4)")
    parser.add_argument(
        "--prompt",
        default="Giá vé khứ hồi tàu lửa Đà Lạt đi Trại Mát mã DL-TR-07 là bao nhiêu và chính sách trả phòng muộn Villa Thông Xanh thế nào?",
        help="Câu hỏi người dùng.",
    )
    parser.add_argument("--docs-dir", default=str(DEFAULT_GUIDES_DIR), help="Thư mục chứa cẩm nang Markdown.")
    parser.add_argument("--db-dir", default=str(DEFAULT_ZVEC_DB_DIR), help="Thư mục ZvecStore (mặc định outputs/zvec_db).")
    parser.add_argument("--rag-mode", choices=["agentic", "static"], default="agentic", help="Chế độ RAGMiddleware.")
    parser.add_argument("--memory-backend", choices=["sqlite", "agentic"], default="sqlite", help="Backend ký ức xuyên phiên.")
    parser.add_argument("--prefs-db", default=str(DEFAULT_PREFS_DB_PATH), help="Tệp SQLite sở thích.")
    parser.add_argument("--memory-dir", default=str(DEFAULT_MEMORY_DIR), help="Thư mục Markdown cho AgenticMemoryMiddleware.")
    parser.add_argument("--user-id", default="traveler-default", help="Mã người dùng.")
    parser.add_argument("--task-id", default="vietnam-trip-2026", help="Mã chuyến đi.")
    args = parser.parse_args()
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
