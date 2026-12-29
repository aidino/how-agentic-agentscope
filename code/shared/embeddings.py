"""Local embedding model dùng fastembed (ONNX) cho các chương RAG/Memory offline."""

from __future__ import annotations

import asyncio
import json
import os

# Tránh lỗi `hf-xet==1.8.2` (`os error 17`) khi tải model ONNX lần đầu — đặt trước mọi import liên quan.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Type
from urllib.parse import urlsplit

from agentscope.credential import CredentialBase
from agentscope.embedding import (
    EmbeddingModelBase,
    EmbeddingResponse,
    EmbeddingUsage,
)

from shared.config import read_env_value

DEFAULT_LOCAL_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
MAX_BODY_BYTES = 16 * 1024 * 1024
_KNOWN_DIMENSIONS: dict[str, int] = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
    "intfloat/multilingual-e5-large": 1024,
    "minishlab/potion-multilingual-128M": 256,
}


def _resolve_model_dimensions(model_name: str) -> int:
    """Tra cứu số chiều vector cho model fastembed đã chọn."""
    if model_name in _KNOWN_DIMENSIONS:
        return _KNOWN_DIMENSIONS[model_name]
    from fastembed import TextEmbedding

    for item in TextEmbedding.list_supported_models():
        if item.get("model") == model_name and item.get("dim"):
            return int(item["dim"])
    raise ValueError(
        f"Không xác định được số chiều (dimensions) cho model '{model_name}'. "
        "Hãy truyền tham số `dimensions` tường minh."
    )


class LocalEmbeddingCredential(CredentialBase):
    """Credential giả lập cho backend embedding chạy hoàn toàn cục bộ."""

    type: Literal["local_embedding_credential"] = "local_embedding_credential"
    name: str = "Local FastEmbed"

    @classmethod
    def get_embedding_model_class(cls) -> Type["EmbeddingModelBase"]:
        return LocalEmbeddingModel


class LocalEmbeddingModel(EmbeddingModelBase[str]):
    """EmbeddingModelBase[str] chạy cục bộ bằng fastembed (ONNX), không cần API key."""

    def __init__(
        self,
        model: str | None = None,
        *,
        dimensions: int | None = None,
        context_size: int = 512,
        batch_size: int = 32,
        max_retries: int = 1,
        retry_delay: float = 0.2,
        env_path: Path | None = None,
    ) -> None:
        resolved_model = (
            model
            or read_env_value("LOCAL_EMBEDDING_MODEL", env_path=env_path)
            or DEFAULT_LOCAL_EMBEDDING_MODEL
        )
        resolved_dims = (
            dimensions
            if dimensions is not None
            else _resolve_model_dimensions(resolved_model)
        )
        super().__init__(
            credential=LocalEmbeddingCredential(),
            model=resolved_model,
            dimensions=resolved_dims,
            parameters=None,
            context_size=context_size,
            batch_size=batch_size,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        self._engine: Any | None = None
        self._engine_lock = threading.Lock()

    def _get_engine(self) -> Any:
        if self._engine is None:
            with self._engine_lock:
                if self._engine is None:
                    from fastembed import TextEmbedding

                    self._engine = TextEmbedding(model_name=self.model)
        return self._engine

    def embed_sync(self, texts: list[str]) -> tuple[list[list[float]], float]:
        """Sinh embedding đồng bộ cho một batch văn bản."""
        t0 = time.perf_counter()
        engine = self._get_engine()
        vectors = [vec.tolist() for vec in engine.embed(texts)]
        elapsed = time.perf_counter() - t0
        return vectors, elapsed

    async def _call_api(
        self,
        inputs: list[Any],
        **kwargs: Any,
    ) -> EmbeddingResponse:
        texts = [str(item) for item in inputs]
        vectors, elapsed = await asyncio.to_thread(self.embed_sync, texts)
        return EmbeddingResponse(
            embeddings=vectors,
            usage=EmbeddingUsage(time=elapsed, tokens=None),
            source="api",
        )


def start_local_embedding_server(
    model: LocalEmbeddingModel | None = None,
) -> tuple[str, Callable[[], None]]:
    """Khởi động HTTP server localhost tương thích `/v1/embeddings` của OpenAI.

    Chỉ bật khi thành phần Open Stack (ví dụ `reme-ai`) yêu cầu HTTP endpoint.
    Các trường `usage` (`prompt_tokens: 0, total_tokens: 0`) là placeholder cho
    local offline embeddings. Trả về `(base_url, shutdown_fn)`.
    """
    emb_model = model or LocalEmbeddingModel()

    class _EmbeddingHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if urlsplit(self.path).path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": emb_model.model,
                        "dimensions": emb_model.dimensions,
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if urlsplit(self.path).path.rstrip("/") not in {
                "/v1/embeddings",
                "/embeddings",
            }:
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if length < 0:
                self._send_json(400, {"error": "Content-Length must be non-negative"})
                return
            if length > MAX_BODY_BYTES:
                self._send_json(
                    413,
                    {"error": f"Request body exceeds {MAX_BODY_BYTES} bytes"},
                )
                return
            try:
                raw_body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw_body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Malformed JSON body"})
                return
            if not isinstance(payload, dict) or "input" not in payload:
                self._send_json(
                    400, {"error": "Request JSON must be an object containing `input`"}
                )
                return
            raw_input = payload["input"]
            if isinstance(raw_input, str):
                texts = [raw_input]
            elif isinstance(raw_input, list) and all(
                isinstance(item, str) for item in raw_input
            ):
                texts = raw_input
            else:
                self._send_json(
                    400,
                    {"error": "`input` must be a string or a list of strings"},
                )
                return
            try:
                vectors: list[list[float]] = (
                    emb_model.embed_sync(texts)[0] if texts else []
                )
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "model": emb_model.model,
                        "data": [
                            {"object": "embedding", "index": i, "embedding": vec}
                            for i, vec in enumerate(vectors)
                        ],
                        "usage": {"prompt_tokens": 0, "total_tokens": 0},
                    },
                )
            except Exception as exc:  # pragma: no cover - defensive boundary
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbeddingHandler)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever,
        name="local-embedding-server",
        daemon=True,
    )
    thread.start()

    def _shutdown() -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    return f"http://127.0.0.1:{port}", _shutdown
