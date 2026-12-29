"""Cầu nối tái sử dụng giữa AgentScope 2.0.13 và ReMe (`reme-ai==0.4.2.3`).

Module này giữ chữ ký gọn nhẹ để Chương 5 và Chương 7 có thể import trực tiếp
`create_reme_middleware` mà không giấu API gốc của `ReMeMiddleware`.

Lưu ý kỹ thuật đã xác minh trên `.venv` (`agentscope==2.0.13`, `reme-ai==0.4.2.3`):
- `ReMeMiddleware` nhúng ứng dụng `reme.ReMe` **in-process** và tiêm trực tiếp
  `chat_model` (`ChatModelBase`) và `embedding_model` (`EmbeddingModelBase`)
  vào component `as_llm/default` và `as_embedding/default` trước khi `start()`.
- Do đó `LocalEmbeddingModel` (`fastembed`, 384 chiều, offline) hoạt động trực tiếp
  trong cùng tiến trình mà không cần API key ngoài.
- Nếu chạy `reme` standalone qua HTTP server bên ngoài yêu cầu OpenAI-compatible
  `/v1/embeddings`, dùng `start_reme_http_embedding_adapter()`.
- **Ghim thuộc tính nội bộ (private API pin):** các helper `write_reme_daily_card`,
  `reindex_reme_workspace` và `search_reme_memories` gọi trực tiếp thuộc tính nội bộ
  của **`agentscope==2.0.13`** (`_app`, `_ensure_started`, `_search`). Khi nâng cấp
  `agentscope`, cần kiểm tra lại hợp đồng nội bộ của `ReMeMiddleware`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from agentscope.embedding import EmbeddingModelBase
from agentscope.middleware import ReMeMiddleware
from agentscope.model import ChatModelBase

from shared.embeddings import LocalEmbeddingModel, start_local_embedding_server

DEFAULT_REME_WORKSPACE_DIR = (
    Path(__file__).resolve().parents[1] / "outputs" / "reme_workspace"
)


def create_reme_middleware(
    workspace_dir: Path | str = DEFAULT_REME_WORKSPACE_DIR,
    *,
    chat_model: ChatModelBase | None = None,
    embedding_model: EmbeddingModelBase | None = None,
    mode: Literal["static_control", "agent_control", "both"] = "both",
    top_k: int = 5,
    use_local_embedding: bool = True,
) -> ReMeMiddleware:
    """Khởi tạo `ReMeMiddleware` chuẩn AgentScope 2.0.13 với local embedding mặc định.

    Args:
        workspace_dir: Thư mục vault lưu thẻ Markdown và chỉ mục BM25/vector của ReMe.
            Mặc định trỏ vào `code/chapter05/outputs/reme_workspace` (đã gitignore).
        chat_model: `ChatModelBase` dùng cho job `auto_memory` (tự rút trích sau reply).
            Có thể để `None` nếu chỉ dùng `daily_write` + `reindex` + `search` offline.
        embedding_model: `EmbeddingModelBase` tùy biến; nếu `None` và
            `use_local_embedding=True`, tự tạo `LocalEmbeddingModel()` (384d ONNX).
        mode: Chế độ truy hồi của `ReMeMiddleware` (`static_control`, `agent_control`, `both`).
        top_k: Số lượng đoạn ký ức tối đa trả về mỗi lần tìm kiếm.
        use_local_embedding: Bật vector search cục bộ bằng `fastembed` khi không truyền
            `embedding_model`. Đặt `False` nếu muốn chế độ keyword BM25 thuần.
    """
    ws_path = Path(workspace_dir)
    ws_path.mkdir(parents=True, exist_ok=True)

    resolved_embedding = embedding_model
    if resolved_embedding is None and use_local_embedding:
        resolved_embedding = LocalEmbeddingModel()

    params = ReMeMiddleware.Parameters(
        chat_model=chat_model,
        embedding_model=resolved_embedding,
        mode=mode,
        top_k=top_k,
    )
    return ReMeMiddleware(
        workspace_dir=str(ws_path),
        parameters=params,
    )


async def write_reme_daily_card(
    mw: ReMeMiddleware,
    *,
    name: str,
    description: str,
    session_id: str,
    content: str,
    date: str,
    metadata: dict[str, Any] | None = None,
    reindex: bool = True,
) -> Any:
    """Ghi một thẻ ký ức Markdown vào ReMe qua job `daily_write`.

    Gọi trực tiếp `mw._app.run_job("daily_write", name=...)` để tránh xung đột
    tên tham số `name` trong `ReMeMiddleware._run_job(self, name, **kwargs)`.
    """
    await mw._ensure_started()
    if mw._app is None:
        raise RuntimeError(
            "ReMeMiddleware._app chưa được khởi tạo sau _ensure_started(); "
            "kiểm tra tương thích phiên bản agentscope==2.0.13."
        )
    kwargs: dict[str, Any] = {
        "name": name,
        "description": description,
        "session_id": session_id,
        "content": content,
        "date": date,
    }
    if metadata is not None:
        kwargs["metadata"] = metadata
    response = await mw._app.run_job("daily_write", **kwargs)
    if getattr(response, "success", True) is False:
        raise RuntimeError(
            f"ReMe daily_write thất bại: {getattr(response, 'answer', '')}"
        )
    if reindex:
        await reindex_reme_workspace(mw)
    return response


async def reindex_reme_workspace(mw: ReMeMiddleware) -> Any:
    """Xây lại chỉ mục BM25 + vector cho toàn bộ thẻ Markdown trong workspace ReMe."""
    await mw._ensure_started()
    if mw._app is None:
        raise RuntimeError(
            "ReMeMiddleware._app chưa được khởi tạo sau _ensure_started(); "
            "kiểm tra tương thích phiên bản agentscope==2.0.13."
        )
    response = await mw._app.run_job("reindex")
    if getattr(response, "success", True) is False:
        raise RuntimeError(
            f"ReMe reindex thất bại: {getattr(response, 'answer', '')}"
        )
    return response


async def search_reme_memories(
    mw: ReMeMiddleware,
    query: str,
    *,
    limit: int | None = None,
) -> list[str]:
    """Tìm ký ức trong workspace ReMe bằng kết hợp BM25 + vector (nếu có embedding)."""
    return await mw._search(query, limit=limit)


def start_reme_http_embedding_adapter(
    model: LocalEmbeddingModel | None = None,
) -> tuple[str, Callable[[], None]]:
    """Khởi động HTTP adapter `/v1/embeddings` cục bộ cho ReMe standalone nếu cần.

    Trả về `(base_url, shutdown_fn)`. Với `ReMeMiddleware` in-process mặc định,
    không cần bật server này vì `LocalEmbeddingModel` được tiêm trực tiếp.
    """
    return start_local_embedding_server(model=model)
