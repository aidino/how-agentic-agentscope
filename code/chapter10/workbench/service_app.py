"""Khởi tạo FastAPI Agent Service qua `agentscope.app.create_app` (agentscope[service])."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI

from agentscope.app import create_app
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import AsyncSQLAlchemyStorage
from agentscope.app.workspace_manager import LocalWorkspaceManager


def build_workbench_app(
    db_path: Path,
    work_dir: Path,
    *,
    title: str = "Agent Workbench",
    enable_scheduler: bool = False,
    allowed_stdio_commands: list[str] | None = None,
    extra_agent_middlewares: Any | None = None,
) -> FastAPI:
    """Dựng ứng dụng FastAPI trực tiếp bằng `agentscope.app.create_app`.

    Cấu hình phát triển/học tập đơn tiến trình:
    - `storage`: `AsyncSQLAlchemyStorage("sqlite+aiosqlite:///...")` (tự tạo bảng trong lifespan).
    - `message_bus`: `InMemoryMessageBus` (chỉ dùng cho 1 tiến trình; production dùng `RedisMessageBus`).
    - `workspace_manager`: `LocalWorkspaceManager` (không cần tải bootstrap qua mạng).
    - `enable_channel_worker=False`: tắt kết nối dài tới bot platform trong chế độ workbench cục bộ.
    - `allowed_stdio_commands`: mặc định `[]` (deny-by-default) để chặn đăng ký lệnh stdio tùy ý.
    """
    resolved_db = Path(db_path).resolve()
    resolved_work = Path(work_dir).resolve()
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    resolved_work.mkdir(parents=True, exist_ok=True)

    storage = AsyncSQLAlchemyStorage(
        f"sqlite+aiosqlite:///{resolved_db}",
        create_tables=True,
    )
    message_bus = InMemoryMessageBus()
    workspace_manager = LocalWorkspaceManager(
        basedir=str(resolved_work),
    )

    return create_app(
        storage=storage,
        message_bus=message_bus,
        workspace_manager=workspace_manager,
        enable_channel_worker=False,
        enable_scheduler=enable_scheduler,
        allowed_stdio_commands=(
            [] if allowed_stdio_commands is None else allowed_stdio_commands
        ),
        extra_agent_middlewares=extra_agent_middlewares,
        title=title,
    )
