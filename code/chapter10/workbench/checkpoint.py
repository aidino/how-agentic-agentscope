"""Lưu trữ checkpoint bền vững cho AgentState và sổ cái operation trên SQLite (aiosqlite)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

    async def initialize(self) -> None:
        """Tạo schema SQLite nếu chưa tồn tại (idempotent)."""
        if self._initialized and self.db_path.exists():
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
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
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, op_id)
                )
                """
            )
            await db.commit()
        self._initialized = True

    async def save_state(self, session_id: str, state: dict[str, Any]) -> None:
        """Lưu snapshot dict của trạng thái theo `session_id`."""
        if not session_id.strip():
            raise ValueError("session_id không được để trống.")
        await self.initialize()
        payload = json.dumps(state, ensure_ascii=False)
        async with aiosqlite.connect(self.db_path) as db:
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
        async with aiosqlite.connect(self.db_path) as db:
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
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT session_id FROM agent_states ORDER BY updated_at DESC, session_id ASC"
            ) as cursor:
                rows = await cursor.fetchall()
        return [str(r[0]) for r in rows]

    async def delete_session(self, session_id: str) -> bool:
        """Xóa snapshot và sổ cái thao tác thuộc `session_id`."""
        await self.initialize()
        async with aiosqlite.connect(self.db_path) as db:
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
    ) -> None:
        """Ghi nhận trạng thái từng thao tác công cụ (`started`, `completed`, `needs_review`...)."""
        if status not in _VALID_OP_STATUSES:
            raise ValueError(
                f"Trạng thái operation không hợp lệ: {status!r}. "
                f"Chấp nhận: {sorted(_VALID_OP_STATUSES)}"
            )
        await self.initialize()
        result_json = json.dumps(result, ensure_ascii=False) if result is not None else None
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO operation_ledger (session_id, op_id, status, result_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, op_id) DO UPDATE SET
                    status = excluded.status,
                    result_json = excluded.result_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, op_id, status, result_json, _utc_now_iso()),
            )
            await db.commit()

    async def get_operation(self, session_id: str, op_id: str) -> dict[str, Any] | None:
        """Truy vấn trạng thái đã lưu của một thao tác để quyết định tái sử dụng hay đối soát."""
        await self.initialize()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """
                SELECT status, result_json, updated_at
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
            "updated_at": str(row[2]),
        }

    async def close(self) -> None:
        """Đóng kho lưu trữ (mỗi thao tác đã tự đóng kết nối `aiosqlite`)."""
        return None
