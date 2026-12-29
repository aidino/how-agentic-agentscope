"""Lớp quản lý sandbox workspace cho Agent Workbench (BubblewrapWorkspace + fallback)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from agentscope.tool import BackendBase
from agentscope.workspace import (
    BubblewrapBackend,
    BubblewrapWorkspace,
    LocalWorkspace,
    WorkspaceBase,
)

DEFAULT_OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"


def is_bubblewrap_available() -> bool:
    """Kiểm tra hệ thống Linux hiện tại có sẵn binary `bwrap` trong PATH."""
    return sys.platform.startswith("linux") and shutil.which("bwrap") is not None


def _ensure_non_overlapping(work_dir: Path, cache_dir: Path) -> None:
    """Chặn lỗi mount chồng lấn giữa `host_workdir` và `host_cache_dir`."""
    work_real = work_dir.resolve()
    cache_real = cache_dir.resolve()
    if work_real == cache_real or work_real in cache_real.parents or cache_real in work_real.parents:
        raise ValueError(
            f"host_cache_dir ({cache_real}) không được chồng lấn với work_dir ({work_real})."
        )


def create_safe_workspace(
    work_dir: Path,
    *,
    prefer_bubblewrap: bool = True,
    host_cache_dir: Path | None = None,
) -> WorkspaceBase:
    """Khởi tạo workspace cô lập: ưu tiên `BubblewrapWorkspace`, fallback `LocalWorkspace`.

    Lưu ý quan trọng trên `agentscope==2.0.13`:
    - `BubblewrapWorkspace.initialize()` bootstrap một venv MCP gateway bên trong sandbox
      (tải `uv`, `ripgrep`, `agentscope` qua mạng) và bắt buộc `share_net=True`.
    - **Cảnh báo bảo mật mạng:** Gọi trực tiếp `await ws.initialize()` trên
      `BubblewrapWorkspace(..., share_net=True)` sẽ giữ nguyên kết nối tới mạng host
      (bao gồm loopback `127.0.0.1` và địa chỉ cloud metadata `169.254.169.254`). Khi chỉ cần
      thực thi lệnh/tệp cô lập cục bộ không phụ thuộc mạng, dùng
      `sandbox_backend_context(workspace, share_net=False)` để lấy `BubblewrapBackend` với
      network namespace tách biệt (`--unshare-all`).
    - Không tự ý tạo sẵn thư mục `.bwrap-cache` khi chưa cần; chỉ khi truyền tường minh
      `host_cache_dir` thì đường dẫn đó mới được chuyển tiếp cho `BubblewrapWorkspace` và
      `sandbox_backend_context()` (tạo thư mục tại thời điểm thực sự khởi chạy sandbox).
    """
    resolved_work_dir = Path(work_dir).resolve()
    resolved_work_dir.mkdir(parents=True, exist_ok=True)

    if prefer_bubblewrap and is_bubblewrap_available():
        cache_dir_arg: str | None = None
        if host_cache_dir is not None:
            cache_dir = Path(host_cache_dir).resolve()
            _ensure_non_overlapping(resolved_work_dir, cache_dir)
            cache_dir_arg = str(cache_dir)
        return BubblewrapWorkspace(
            host_workdir=str(resolved_work_dir),
            host_cache_dir=cache_dir_arg,
            gateway_port=None,
            share_net=True,
        )

    return LocalWorkspace(workdir=str(resolved_work_dir))


@asynccontextmanager
async def sandbox_backend_context(
    workspace: WorkspaceBase,
    *,
    share_net: bool = False,
    host_cache_dir: Path | None = None,
) -> AsyncIterator[BackendBase]:
    """Mở `BackendBase` an toàn cho `BubblewrapWorkspace` hoặc `LocalWorkspace` và tự dọn dẹp.

    Với `BubblewrapWorkspace`, tạo `BubblewrapBackend` gắn trực tiếp vào `host_workdir` tại
    `/workspace` mà không cần tải `uv`/`ripgrep` qua mạng. Mặc định `share_net=False` để cô lập
    cả network namespace (`--unshare-all`). Khi bỏ trống `host_cache_dir`, kế thừa đúng
    `host_cache_dir` đã cấu hình trên `BubblewrapWorkspace` (nếu có).

    Lưu ý tương thích: hàm này đọc thuộc tính nội bộ (private)
    `BubblewrapWorkspace._host_cache_dir_input`, được ghim theo `agentscope==2.0.13`.
    """
    if isinstance(workspace, BubblewrapWorkspace):
        host_workdir = Path(workspace.host_workdir).resolve()
        host_workdir.mkdir(parents=True, exist_ok=True)
        configured_cache = (
            host_cache_dir
            if host_cache_dir is not None
            else getattr(workspace, "_host_cache_dir_input", None)
        )
        cache_dir = Path(configured_cache).resolve() if configured_cache else None
        if cache_dir is not None:
            _ensure_non_overlapping(host_workdir, cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmpdir = tempfile.TemporaryDirectory(prefix="ch10-bwrap-tmp-")
        try:
            backend = BubblewrapBackend(
                host_workdir=str(host_workdir),
                host_tmpdir=tmpdir.name,
                host_cache_dir=str(cache_dir) if cache_dir is not None else None,
                workdir="/workspace",
                share_net=share_net,
                env=workspace.env,
            )
            yield backend
        finally:
            tmpdir.cleanup()
        return

    entered = False
    if not getattr(workspace, "is_alive", False):
        await workspace.initialize()
        entered = True
    try:
        yield workspace.get_backend()
    finally:
        if entered:
            await workspace.close()
