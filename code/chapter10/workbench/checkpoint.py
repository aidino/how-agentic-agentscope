"""Lưu trữ checkpoint bền vững cho AgentState và sổ cái operation trên SQLite (aiosqlite)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import aiosqlite

from agentscope.state import AgentState

_VALID_OP_STATUSES = frozenset(
    {"pending", "started", "completed", "failed", "needs_review"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStateStore:
    """Kho lưu trữ trạng thái AgentState và nhật ký thao tác lũy đẳng (idempotent ledger).

    Mỗi thao tác mở và đóng kết nối `aiosqlite` trong block `async with` để tránh rò rỉ
    luồng nền hoặc file descriptor khi tiến trình bị ngắt đột ngột. JSON được ghi với
    `ensure_ascii=False` để bảo toàn trọn vẹn Unicode tiếng Việt có dấu.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False

    async def __aenter__(self) -> "SQLiteStateStore":
        await self.initialize()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """Mở kết nối SQLite với `busy_timeout=5000` ms để tránh lỗi khóa tức thời."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA busy_timeout=5000;")
            yield db

    async def initialize(self) -> None:
        """Bật WAL, tạo schema SQLite và migration cột nếu thiếu (luôn idempotent).

        Không bỏ qua DDL chỉ dựa vào cờ `self._initialized` để đảm bảo an toàn cả khi
        tệp DB bên ngoài bị thay thế bằng tệp rỗng hoặc phiên bản schema cũ hơn.
        """
        async with self._connect() as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_states (
                    session_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS operation_ledger (
                    session_id TEXT NOT NULL,
                    op_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    attempt_version INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, op_id)
                )
                """
            )
            async with db.execute("PRAGMA table_info(operation_ledger)") as cursor:
                columns = {str(row[1]) for row in await cursor.fetchall()}
            if "attempt_version" not in columns:
                await db.execute(
                    "ALTER TABLE operation_ledger "
                    "ADD COLUMN attempt_version INTEGER NOT NULL DEFAULT 0"
                )
            await db.commit()
        self._initialized = True

    async def save_state(self, session_id: str, state: dict[str, Any]) -> None:
        """Lưu snapshot dict của trạng thái theo `session_id`."""
        if not session_id.strip():
            raise ValueError("session_id không được để trống.")
        await self.initialize()
        payload = json.dumps(state, ensure_ascii=False)
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO agent_states (session_id, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, payload, _utc_now_iso()),
            )
            await db.commit()

    async def load_state(self, session_id: str) -> dict[str, Any] | None:
        """Đọc snapshot trạng thái theo `session_id`, trả `None` nếu chưa có."""
        await self.initialize()
        async with self._connect() as db:
            async with db.execute(
                "SELECT state_json FROM agent_states WHERE session_id = ?",
                (session_id,),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    async def list_sessions(self) -> list[str]:
        """Liệt kê tất cả `session_id` đang lưu, sắp xếp mới nhất trước."""
        await self.initialize()
        async with self._connect() as db:
            async with db.execute(
                "SELECT session_id FROM agent_states ORDER BY updated_at DESC, session_id ASC"
            ) as cursor:
                rows = await cursor.fetchall()
        return [str(r[0]) for r in rows]

    async def delete_session(self, session_id: str) -> bool:
        """Xóa snapshot và sổ cái thao tác thuộc `session_id`."""
        await self.initialize()
        async with self._connect() as db:
            cursor = await db.execute(
                "DELETE FROM agent_states WHERE session_id = ?",
                (session_id,),
            )
            await db.execute(
                "DELETE FROM operation_ledger WHERE session_id = ?",
                (session_id,),
            )
            await db.commit()
            return cursor.rowcount > 0

    async def save_agent_state(self, session_id: str, state: AgentState) -> None:
        """Lưu trực tiếp đối tượng `AgentState` của AgentScope 2.0.13."""
        await self.save_state(session_id, state.model_dump(mode="json"))

    async def load_agent_state(self, session_id: str) -> AgentState | None:
        """Khôi phục đối tượng `AgentState` từ SQLite."""
        data = await self.load_state(session_id)
        if data is None:
            return None
        return AgentState.model_validate(data)

    async def record_operation(
        self,
        session_id: str,
        op_id: str,
        status: str,
        result: dict[str, Any] | None = None,
        *,
        fencing_token: int | None = None,
    ) -> bool:
        """Ghi nhận đơn điệu trạng thái thao tác công cụ (`completed` là bất biến).

        Trả về `True` nếu bản ghi được thêm/cập nhật, `False` nếu bị bỏ qua vì bản ghi đã
        đạt trạng thái kết thúc `"completed"` hoặc `fencing_token` cũ hơn `attempt_version`.
        """
        if status not in _VALID_OP_STATUSES:
            raise ValueError(
                f"Trạng thái operation không hợp lệ: {status!r}. "
                f"Chấp nhận: {sorted(_VALID_OP_STATUSES)}"
            )
        if fencing_token is not None and fencing_token < 0:
            raise ValueError(f"fencing_token phải >= 0, nhận {fencing_token!r}.")
        await self.initialize()
        result_json = json.dumps(result, ensure_ascii=False) if result is not None else None
        now = _utc_now_iso()
        async with self._connect() as db:
            if fencing_token is None:
                cursor = await db.execute(
                    """
                    INSERT INTO operation_ledger (
                        session_id, op_id, status, result_json, attempt_version, updated_at
                    )
                    VALUES (?, ?, ?, ?, 0, ?)
                    ON CONFLICT(session_id, op_id) DO UPDATE SET
                        status = excluded.status,
                        result_json = excluded.result_json,
                        updated_at = excluded.updated_at
                    WHERE operation_ledger.status != 'completed'
                    """,
                    (session_id, op_id, status, result_json, now),
                )
            else:
                cursor = await db.execute(
                    """
                    INSERT INTO operation_ledger (
                        session_id, op_id, status, result_json, attempt_version, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, op_id) DO UPDATE SET
                        status = excluded.status,
                        result_json = excluded.result_json,
                        attempt_version = excluded.attempt_version,
                        updated_at = excluded.updated_at
                    WHERE operation_ledger.status != 'completed'
                      AND excluded.attempt_version >= operation_ledger.attempt_version
                    """,
                    (session_id, op_id, status, result_json, fencing_token, now),
                )
            await db.commit()
            return cursor.rowcount > 0

    async def get_operation(self, session_id: str, op_id: str) -> dict[str, Any] | None:
        """Truy vấn trạng thái đã lưu của một thao tác để quyết định tái sử dụng hay đối soát."""
        await self.initialize()
        async with self._connect() as db:
            async with db.execute(
                """
                SELECT status, result_json, attempt_version, updated_at
                FROM operation_ledger
                WHERE session_id = ? AND op_id = ?
                """,
                (session_id, op_id),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return {
            "session_id": session_id,
            "op_id": op_id,
            "status": str(row[0]),
            "result": json.loads(row[1]) if row[1] is not None else None,
            "attempt_version": int(row[2]),
            "updated_at": str(row[3]),
        }

    async def close(self) -> None:
        """Đóng kho lưu trữ (mỗi thao tác đã tự đóng kết nối `aiosqlite`)."""
        return None
