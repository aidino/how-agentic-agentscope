"""Kho lưu trữ SQLite WAL đơn điệu, ReMe 0-LLM theo `user_id` và JSONL trajectory (Ch 8)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import aiosqlite

from agentscope.middleware import ReMeMiddleware
from agentscope.model import ChatModelBase
from chapter05.feya_assistant.reme_bridge import (
    create_reme_middleware,
    search_reme_memories,
    write_reme_daily_card,
)

VALID_SESSION_STATUSES: frozenset[str] = frozenset(
    {"pending", "running", "completed", "verified", "failed"}
)
_TERMINAL_SESSION_STATUSES: frozenset[str] = frozenset(
    {"completed", "verified", "failed"}
)
_DATE_INDEX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.md$")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9_-]+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9_]+")

__all__ = [
    "ConsultantMemoryManager",
    "ConsultationStore",
    "VALID_SESSION_STATUSES",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain null bytes.")
    return value.strip()


def _fold_text(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower()


def _safe_slug(value: str, *, fallback: str = "item", max_len: int = 40) -> str:
    folded = _fold_text(value)
    slug = _SLUG_NON_ALNUM_RE.sub("-", folded).strip("-_")
    if not slug:
        slug = fallback
    return slug[:max_len].strip("-_") or fallback


def _safe_user_dir_name(user_id: str) -> str:
    """Chuyển `user_id` thành tên thư mục an toàn, không đụng độ giữa hai user khác nhau."""
    validated = _validate_identifier(user_id, "user_id")
    slug = _safe_slug(validated, fallback="user", max_len=32)
    digest = hashlib.sha256(validated.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}"


def _row_to_session(row: tuple[Any, ...]) -> dict[str, Any]:
    result_raw = row[8]
    return {
        "session_id": str(row[0]),
        "user_id": str(row[1]),
        "mode": str(row[2]),
        "prompt": str(row[3]),
        "backend": str(row[4]),
        "model": str(row[5]),
        "status": str(row[6]),
        "output_dir": str(row[7]) if row[7] is not None else None,
        "result": json.loads(result_raw) if result_raw is not None else None,
        "attempt_version": int(row[9]),
        "created_at": str(row[10]),
        "updated_at": str(row[11]),
    }


class ConsultationStore:
    """Sổ cái phiên tư vấn SQLite WAL đơn điệu và cô lập tuyệt đối theo `user_id`.

    Mỗi thao tác tự mở và đóng kết nối `aiosqlite` (tương tự `SQLiteStateStore` của Chương 10)
    để tránh rò rỉ luồng nền hoặc file descriptor khi tiến trình bị ngắt đột ngột.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    async def __aenter__(self) -> ConsultationStore:
        await self.initialize()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @asynccontextmanager
    async def _connect(
        self,
        *,
        isolation_level: str | None = "",
    ) -> AsyncIterator[aiosqlite.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(
            self.db_path, isolation_level=isolation_level
        ) as db:
            await db.execute("PRAGMA busy_timeout=5000;")
            yield db

    async def initialize(self) -> None:
        """Bật WAL, `busy_timeout=5000` và tạo schema `consult_sessions` (luôn idempotent)."""
        async with self._connect() as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute("PRAGMA busy_timeout=5000;")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS consult_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output_dir TEXT,
                    result_json TEXT,
                    attempt_version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_consult_sessions_user_updated
                ON consult_sessions (user_id, updated_at DESC, session_id ASC)
                """
            )
            await db.commit()

    async def upsert_session(
        self,
        *,
        session_id: str,
        user_id: str,
        mode: str,
        prompt: str,
        backend: str,
        model: str,
        status: str,
        output_dir: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Thêm hoặc cập nhật phiên tư vấn với chuyển trạng thái đơn điệu nguyên tử.

        Quy tắc:
        - Cho phép upsert cùng trạng thái không kết thúc (`pending -> pending`, `running -> running`).
        - Cấm lùi `running -> pending`.
        - Mọi trạng thái kết thúc (`completed`, `verified`, `failed`) là bất biến: cấm mọi
          chuyển đổi tiếp theo (kể cả ghi đè sang trạng thái kết thúc khác hoặc cùng trạng thái).
        - Cấm đụng độ `session_id` giữa hai `user_id` khác nhau.
        """
        clean_sid = _validate_identifier(session_id, "session_id")
        clean_uid = _validate_identifier(user_id, "user_id")
        if status not in VALID_SESSION_STATUSES:
            raise ValueError(
                f"Invalid session status {status!r}. "
                f"Expected one of: {sorted(VALID_SESSION_STATUSES)}"
            )

        await self.initialize()
        now = _utc_now_iso()
        encoded_result = (
            json.dumps(result, ensure_ascii=False) if result is not None else None
        )

        async with self._connect(isolation_level=None) as db:
            in_tx = False
            try:
                await db.execute("BEGIN IMMEDIATE")
                in_tx = True
                async with db.execute(
                    """
                    SELECT
                        session_id, user_id, mode, prompt, backend, model,
                        status, output_dir, result_json, attempt_version,
                        created_at, updated_at
                    FROM consult_sessions
                    WHERE session_id = ?
                    """,
                    (clean_sid,),
                ) as cursor:
                    existing = await cursor.fetchone()

                if existing is None:
                    await db.execute(
                        """
                        INSERT INTO consult_sessions (
                            session_id, user_id, mode, prompt, backend, model,
                            status, output_dir, result_json, attempt_version,
                            created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            clean_sid,
                            clean_uid,
                            mode,
                            prompt,
                            backend,
                            model,
                            status,
                            output_dir,
                            encoded_result,
                            now,
                            now,
                        ),
                    )
                    stored_row = (
                        clean_sid,
                        clean_uid,
                        mode,
                        prompt,
                        backend,
                        model,
                        status,
                        output_dir,
                        encoded_result,
                        1,
                        now,
                        now,
                    )
                else:
                    existing_uid = str(existing[1])
                    existing_status = str(existing[6])
                    if existing_uid != clean_uid:
                        raise ValueError(
                            f"Session {clean_sid!r} already belongs to a different user."
                        )
                    if existing_status in _TERMINAL_SESSION_STATUSES:
                        raise ValueError(
                            f"Cannot transition session {clean_sid!r} out of terminal "
                            f"status {existing_status!r} to {status!r}."
                        )
                    if existing_status == "running" and status == "pending":
                        raise ValueError(
                            f"Cannot regress session {clean_sid!r} from 'running' to 'pending'."
                        )

                    next_output_dir = output_dir if output_dir is not None else existing[7]
                    next_result_json = (
                        encoded_result if result is not None else existing[8]
                    )
                    next_version = int(existing[9]) + 1
                    created_at = str(existing[10])

                    await db.execute(
                        """
                        UPDATE consult_sessions
                        SET mode = ?, prompt = ?, backend = ?, model = ?,
                            status = ?, output_dir = ?, result_json = ?,
                            attempt_version = ?, updated_at = ?
                        WHERE session_id = ? AND user_id = ?
                        """,
                        (
                            mode,
                            prompt,
                            backend,
                            model,
                            status,
                            next_output_dir,
                            next_result_json,
                            next_version,
                            now,
                            clean_sid,
                            clean_uid,
                        ),
                    )
                    stored_row = (
                        clean_sid,
                        clean_uid,
                        mode,
                        prompt,
                        backend,
                        model,
                        status,
                        next_output_dir,
                        next_result_json,
                        next_version,
                        created_at,
                        now,
                    )

                await db.execute("COMMIT")
                in_tx = False
                return _row_to_session(stored_row)
            except BaseException:
                if in_tx:
                    await db.execute("ROLLBACK")
                raise

    async def get_session(
        self, session_id: str, *, user_id: str
    ) -> dict[str, Any] | None:
        """Đọc phiên theo `(session_id, user_id)`, trả `None` nếu không tồn tại hoặc khác user."""
        clean_sid = _validate_identifier(session_id, "session_id")
        clean_uid = _validate_identifier(user_id, "user_id")
        await self.initialize()
        async with self._connect() as db:
            async with db.execute(
                """
                SELECT
                    session_id, user_id, mode, prompt, backend, model,
                    status, output_dir, result_json, attempt_version,
                    created_at, updated_at
                FROM consult_sessions
                WHERE session_id = ? AND user_id = ?
                """,
                (clean_sid, clean_uid),
            ) as cursor:
                row = await cursor.fetchone()
        return _row_to_session(row) if row is not None else None

    async def list_sessions(
        self, *, user_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Liệt kê các phiên gần nhất thuộc riêng `user_id`."""
        clean_uid = _validate_identifier(user_id, "user_id")
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}.")
        if limit == 0:
            return []
        await self.initialize()
        async with self._connect() as db:
            async with db.execute(
                """
                SELECT
                    session_id, user_id, mode, prompt, backend, model,
                    status, output_dir, result_json, attempt_version,
                    created_at, updated_at
                FROM consult_sessions
                WHERE user_id = ?
                ORDER BY updated_at DESC, session_id ASC
                LIMIT ?
                """,
                (clean_uid, limit),
            ) as cursor:
                rows = await cursor.fetchall()
        return [_row_to_session(row) for row in rows]

    async def close(self) -> None:
        """Đóng kho lưu trữ (mỗi thao tác đã tự đóng kết nối `aiosqlite`)."""
        return None


class ConsultantMemoryManager:
    """Quản lý ReMe 0-LLM theo từng `user_id` và ghi trajectory JSONL tương thích Chương 8."""

    def __init__(
        self,
        base_dir: Path,
        *,
        use_local_embedding: bool = True,
        embedding_model: Any | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self._reme_root = (self.base_dir / "reme").resolve()
        self._trajectories_dir = (self.base_dir / "trajectories").resolve()
        self.use_local_embedding = use_local_embedding
        self.embedding_model = embedding_model
        self._middlewares: dict[str, ReMeMiddleware] = {}
        self._auto_middlewares: list[ReMeMiddleware] = []
        self._user_locks: dict[str, asyncio.Lock] = {}

    async def __aenter__(self) -> ConsultantMemoryManager:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _workspace_for_user(self, user_id: str) -> Path:
        slug = _safe_user_dir_name(user_id)
        ws = (self._reme_root / slug).resolve()
        if not ws.is_relative_to(self._reme_root) or ws == self._reme_root:
            raise ValueError(f"Resolved workspace escapes memory root for user {user_id!r}.")
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    def _get_lock(self, slug: str) -> asyncio.Lock:
        lock = self._user_locks.get(slug)
        if lock is None:
            lock = asyncio.Lock()
            self._user_locks[slug] = lock
        return lock

    def _get_or_create_middleware(self, user_id: str) -> ReMeMiddleware:
        slug = _safe_user_dir_name(user_id)
        existing = self._middlewares.get(slug)
        if existing is not None:
            return existing
        ws = self._workspace_for_user(user_id)
        mw = create_reme_middleware(
            workspace_dir=ws,
            chat_model=None,
            embedding_model=self.embedding_model,
            mode="both",
            top_k=5,
            use_local_embedding=self.use_local_embedding,
        )
        self._middlewares[slug] = mw
        return mw

    def _iter_daily_markdown_files(self, ws: Path) -> list[Path]:
        daily_dir = ws / "daily"
        if not daily_dir.is_dir():
            return []
        files: list[Path] = []
        for candidate in sorted(daily_dir.rglob("*.md")):
            if candidate.is_symlink():
                continue
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue
            if resolved.is_relative_to(ws) and resolved.is_file():
                files.append(resolved)
        return files

    def _search_markdown_fallback(
        self,
        ws: Path,
        query: str,
        *,
        user_id: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        md_files = self._iter_daily_markdown_files(ws)
        if not md_files:
            return []
        note_files = [p for p in md_files if not _DATE_INDEX_RE.match(p.name)]
        candidates = note_files if note_files else md_files

        q_tokens = [tok for tok in _TOKEN_SPLIT_RE.split(_fold_text(query)) if tok]
        if not q_tokens:
            return []

        scored: list[tuple[int, str, Path, str]] = []
        for md_path in candidates:
            try:
                text = md_path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                continue
            if not text:
                continue
            folded = _fold_text(text)
            score = sum(1 for tok in set(q_tokens) if tok in folded)
            if score > 0:
                rel = md_path.relative_to(ws).as_posix()
                scored.append((score, rel, md_path, text))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {
                "text": text,
                "user_id": user_id,
                "source": "markdown_fallback",
                "path": rel,
                "rank": idx,
            }
            for idx, (_, rel, _, text) in enumerate(scored[:top_k], start=1)
        ]

    async def search(
        self,
        query: str,
        *,
        user_id: str = "default",
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Truy hồi ký ức 0-LLM trong workspace riêng của `user_id`."""
        clean_uid = _validate_identifier(user_id, "user_id")
        if top_k <= 0 or not query.strip():
            return []
        ws = self._workspace_for_user(clean_uid)
        if not self._iter_daily_markdown_files(ws):
            return []

        slug = _safe_user_dir_name(clean_uid)
        async with self._get_lock(slug):
            mw = self._get_or_create_middleware(clean_uid)
            raw_hits = await search_reme_memories(mw, query, limit=top_k)

        hits = [
            {
                "text": str(text),
                "user_id": clean_uid,
                "source": "reme",
                "rank": idx,
            }
            for idx, text in enumerate(raw_hits, start=1)
            if str(text).strip()
        ]
        if hits:
            return hits[:top_k]
        return self._search_markdown_fallback(ws, query, user_id=clean_uid, top_k=top_k)

    async def record_card(
        self,
        *,
        user_id: str,
        session_id: str,
        title: str,
        summary: str,
        chapters: list[str],
        status: str,
    ) -> Path:
        """Ghi thẻ ký ức Markdown 0-LLM bằng `write_reme_daily_card` và rebuild chỉ mục."""
        clean_uid = _validate_identifier(user_id, "user_id")
        clean_sid = _validate_identifier(session_id, "session_id")
        clean_title = _validate_identifier(title, "title")
        clean_summary = _validate_identifier(summary, "summary")
        clean_status = _validate_identifier(status, "status")

        ws = self._workspace_for_user(clean_uid)
        slug = _safe_user_dir_name(clean_uid)
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        digest = hashlib.sha1(
            f"{clean_sid}:{clean_title}".encode("utf-8")
        ).hexdigest()[:8]
        card_name = (
            f"{_safe_slug(clean_sid, fallback='sess', max_len=24)}-"
            f"{_safe_slug(clean_title, fallback='card', max_len=36)}-{digest}"
        )
        chapters_str = ", ".join(ch.strip() for ch in chapters if ch.strip()) or "none"
        content = (
            f"# {clean_title}\n\n"
            f"- Session: `{clean_sid}`\n"
            f"- Status: `{clean_status}`\n"
            f"- Chapters: {chapters_str}\n\n"
            f"{clean_summary}\n"
        )

        async with self._get_lock(slug):
            mw = self._get_or_create_middleware(clean_uid)
            await write_reme_daily_card(
                mw,
                name=card_name,
                description=clean_title,
                session_id=clean_sid,
                content=content,
                date=date_str,
                metadata={
                    "user_id": clean_uid,
                    "status": clean_status,
                    "chapters": [ch.strip() for ch in chapters if ch.strip()],
                },
                reindex=True,
            )

        expected = (ws / "daily" / date_str / f"{card_name}.md").resolve()
        if expected.is_file() and expected.is_relative_to(ws):
            return expected
        day_dir = ws / "daily" / date_str
        if day_dir.is_dir():
            candidates = sorted(
                (p.resolve() for p in day_dir.glob("*.md") if not p.is_symlink()),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )
            if candidates:
                return candidates[0]
        return expected

    def create_auto_memory_middleware(
        self,
        chat_model: ChatModelBase,
        *,
        user_id: str = "default",
    ) -> ReMeMiddleware:
        """Tạo `ReMeMiddleware` có `chat_model` cho chế độ tùy chọn `--auto-memory`."""
        ws = self._workspace_for_user(user_id)
        mw = create_reme_middleware(
            workspace_dir=ws,
            chat_model=chat_model,
            embedding_model=self.embedding_model,
            mode="both",
            top_k=5,
            use_local_embedding=self.use_local_embedding,
        )
        self._auto_middlewares.append(mw)
        return mw

    def append_trajectory(self, record: dict[str, Any]) -> Path:
        """Ghi nối thêm một bản ghi rollout JSONL tương thích Chương 8."""
        self._trajectories_dir.mkdir(parents=True, exist_ok=True)
        traj_path = (self._trajectories_dir / "consultant_trajectories.jsonl").resolve()
        payload = dict(record)
        payload.setdefault("recorded_at", _utc_now_iso())
        with traj_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return traj_path

    async def close(self) -> None:
        """Đóng toàn bộ `ReMeMiddleware` đã tạo để không rò rỉ luồng/task nền."""
        handles: list[ReMeMiddleware] = []
        seen_ids: set[int] = set()
        for mw in list(self._middlewares.values()) + list(self._auto_middlewares):
            if id(mw) not in seen_ids:
                seen_ids.add(id(mw))
                handles.append(mw)
        self._middlewares.clear()
        self._auto_middlewares.clear()

        first_error: BaseException | None = None
        for mw in handles:
            try:
                await mw.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
