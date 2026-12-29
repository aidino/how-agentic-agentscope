"""Middleware đo cache DeepSeek, offload qua LocalWorkspace và hàm tiện ích Chương 3."""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncGenerator, Awaitable, Callable

import tiktoken

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ReActConfig
from agentscope.message import TextBlock, ToolResultState
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, StructuredResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolChunk, Toolkit
from agentscope.workspace import LocalWorkspace

from shared.config import create_deepseek_model

CHAPTER_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = CHAPTER_DIR / "data"
DEFAULT_CATALOG_PATH = DEFAULT_DATA_DIR / "long_hotel_catalog.txt"
# Luôn đặt thư mục offload runtime trong outputs/ (đã gitignore), không đặt trong data/.
DEFAULT_OFFLOAD_DIR = CHAPTER_DIR / "outputs" / "offload"

DEFAULT_CONTEXT_SYSTEM_PROMPT = (
    "Bạn là Trợ lý Du lịch Đà Lạt (v3) giỏi quản lý ngữ cảnh.\n"
    "- Khi kết quả công cụ bị cắt kèm `<<<TRUNCATED>>>` và đường dẫn tệp offload, "
    "tuyệt đối không đoán nội dung đã bị lược bỏ.\n"
    "- Hãy dùng công cụ `read_offloaded_file` với `query` hoặc `offset` để đọc lại đúng "
    "đoạn thông tin cần thiết từ tệp đã offload.\n"
    "- Luôn giữ đầy đủ các ràng buộc người dùng đã nêu từ đầu cuộc trò chuyện (ngân sách, "
    "yêu cầu yên tĩnh, giờ rời trung tâm, ghi chú dữ liệu mô phỏng học tập).\n"
    "- Nếu đang thấy bản tóm tắt nén ngữ cảnh (`<system-info>`), kiểm chứng lại các chi tiết "
    "cụ thể trước khi khẳng định."
)


@lru_cache(maxsize=8)
def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def estimate_tokens(text: str, *, encoding_name: str = "cl100k_base") -> int:
    """Đếm token tham chiếu bằng tiktoken (mặc định `cl100k_base`)."""
    if not text:
        return 0
    return len(_get_encoding(encoding_name).encode(text))


def estimate_utf8_byte_tokens(text: str) -> int:
    """Mô phỏng công thức ước lượng nhanh của `ChatModelBase.count_tokens` trong AgentScope 2.0.13."""
    if not text:
        return 0
    return int(len(text.encode("utf-8")) / 4 + 0.5)


def estimate_kv_cache_bytes(
    *,
    batch_size: int,
    num_layers: int,
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> int:
    """Ước lượng dung lượng KV Cache thuần (byte): 2 * N_batch * L * T * H_kv * d_head * b."""
    return (
        2
        * batch_size
        * num_layers
        * seq_len
        * num_kv_heads
        * head_dim
        * bytes_per_element
    )


def build_prefix_stability_report(
    prompt_a: str,
    prompt_b: str,
    *,
    encoding_name: str = "cl100k_base",
) -> dict[str, Any]:
    """Đo tỷ lệ trùng tiền tố dài nhất (LCP) ở mức token giữa hai chuỗi prompt liên tiếp."""
    enc = _get_encoding(encoding_name)
    tokens_a = enc.encode(prompt_a)
    tokens_b = enc.encode(prompt_b)
    common = 0
    for ta, tb in zip(tokens_a, tokens_b):
        if ta != tb:
            break
        common += 1
    denom = max(len(tokens_a), len(tokens_b))
    overlap = (common / denom) if denom > 0 else 1.0
    return {
        "encoding": encoding_name,
        "tokens_a": len(tokens_a),
        "tokens_b": len(tokens_b),
        "common_prefix_tokens": common,
        "prefix_overlap_ratio": round(overlap, 6),
        "first_diff_token_index": None if common == len(tokens_a) == len(tokens_b) else common,
    }


@dataclass
class CallCacheMetric:
    """Số liệu token và prefix cache cho một lần gọi LLM qua `on_model_call`."""

    call_index: int
    model: str
    input_tokens: int
    output_tokens: int
    prompt_cache_hit_tokens: int
    prompt_cache_miss_tokens: int
    cache_hit_ratio: float
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CacheMetricsMiddleware(MiddlewareBase):
    """Ghi nhận `input_tokens`, `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `cache_hit_ratio`."""

    def __init__(self) -> None:
        self.records: list[CallCacheMetric] = []

    def reset(self) -> None:
        """Xóa lịch sử số liệu đã ghi."""
        self.records.clear()

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_hit_tokens(self) -> int:
        return sum(r.prompt_cache_hit_tokens for r in self.records)

    @property
    def total_miss_tokens(self) -> int:
        return sum(r.prompt_cache_miss_tokens for r in self.records)

    @property
    def overall_hit_ratio(self) -> float:
        total = self.total_input_tokens
        return (self.total_hit_tokens / total) if total > 0 else 0.0

    def _record_usage(
        self,
        *,
        model_name: str,
        usage: ChatUsage | None,
        elapsed_s: float,
    ) -> CallCacheMetric:
        input_tokens = int(usage.input_tokens) if usage else 0
        output_tokens = int(usage.output_tokens) if usage else 0
        hit_tokens = int(usage.cache_input_tokens or 0) if usage else 0
        miss_tokens = max(0, input_tokens - hit_tokens)
        ratio = (hit_tokens / input_tokens) if input_tokens > 0 else 0.0
        metric = CallCacheMetric(
            call_index=len(self.records) + 1,
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            prompt_cache_hit_tokens=hit_tokens,
            prompt_cache_miss_tokens=miss_tokens,
            cache_hit_ratio=round(ratio, 6),
            elapsed_s=round(elapsed_s, 4),
        )
        self.records.append(metric)
        return metric

    def format_markdown(self, title: str = "Cache Metrics") -> str:
        """Xuất bảng Markdown tóm tắt các lần gọi mô hình."""
        lines = [
            f"### {title}",
            "",
            "| # | Model | Input | Output | Cache Hit | Cache Miss | Hit Ratio | Thời gian |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in self.records:
            lines.append(
                f"| {r.call_index} | `{r.model}` | {r.input_tokens} | {r.output_tokens} | "
                f"{r.prompt_cache_hit_tokens} | {r.prompt_cache_miss_tokens} | "
                f"{r.cache_hit_ratio * 100:.1f}% | {r.elapsed_s * 1000:.0f} ms |"
            )
        lines.append(
            f"| **Tổng** | — | **{self.total_input_tokens}** | **{self.total_output_tokens}** | "
            f"**{self.total_hit_tokens}** | **{self.total_miss_tokens}** | "
            f"**{self.overall_hit_ratio * 100:.1f}%** | — |"
        )
        return "\n".join(lines)

    async def on_model_call(
        self,
        agent: Agent,
        input_kwargs: dict[str, Any],
        next_handler: Callable[
            ...,
            Awaitable[ChatResponse | AsyncGenerator[ChatResponse, None]],
        ],
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        model_obj = input_kwargs.get("current_model")
        model_name = str(getattr(model_obj, "model", model_obj or "unknown"))
        t0 = time.perf_counter()
        result = await next_handler(**input_kwargs)

        if inspect.isasyncgen(result):

            async def _wrapped_stream() -> AsyncGenerator[ChatResponse, None]:
                latest_usage: ChatUsage | None = None
                try:
                    async for chunk in result:
                        if getattr(chunk, "usage", None) is not None:
                            latest_usage = chunk.usage
                        yield chunk
                finally:
                    self._record_usage(
                        model_name=model_name,
                        usage=latest_usage,
                        elapsed_s=time.perf_counter() - t0,
                    )

            return _wrapped_stream()

        self._record_usage(
            model_name=model_name,
            usage=getattr(result, "usage", None),
            elapsed_s=time.perf_counter() - t0,
        )
        return result


@dataclass
class ClassifierCallMetric:
    """Số liệu token và độ trễ của một lần gọi `classifier_model` trong `ModelRouterMiddleware`."""

    call_index: int
    model: str
    input_tokens: int
    output_tokens: int
    cache_input_tokens: int
    elapsed_s: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RouterTelemetryWrapper:
    """Bọc `ChatModelBase` làm classifier để đo chi phí ẩn (bypass `on_model_call`) của `ModelRouterMiddleware`.

    Lưu ý: Chỉ bọc `ChatModelBase` (nhánh `generate_structured_output`); với `ClassifierModelBase`
    thuần nội bộ (0 token), `ModelRouterMiddleware._route` kiểm tra `isinstance(..., ClassifierModelBase)`.
    """

    def __init__(self, model: ChatModelBase) -> None:
        self._model = model
        self.model = str(getattr(model, "model", model or "unknown"))
        self.records: list[ClassifierCallMetric] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def reset(self) -> None:
        """Xóa lịch sử gọi classifier đã ghi."""
        self.records.clear()

    @property
    def total_calls(self) -> int:
        return len(self.records)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_cache_hit_tokens(self) -> int:
        return sum(r.cache_input_tokens for r in self.records)

    @property
    def total_elapsed_s(self) -> float:
        return sum(r.elapsed_s for r in self.records)

    async def generate_structured_output(
        self,
        messages: list[Any],
        structured_model: Any,
        **kwargs: Any,
    ) -> StructuredResponse:
        t0 = time.perf_counter()
        usage: ChatUsage | None = None
        error_msg: str | None = None
        try:
            res = await self._model.generate_structured_output(
                messages=messages,
                structured_model=structured_model,
                **kwargs,
            )
            usage = getattr(res, "usage", None)
            return res
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.records.append(
                ClassifierCallMetric(
                    call_index=len(self.records) + 1,
                    model=self.model,
                    input_tokens=int(usage.input_tokens) if usage else 0,
                    output_tokens=int(usage.output_tokens) if usage else 0,
                    cache_input_tokens=int(usage.cache_input_tokens or 0) if usage else 0,
                    elapsed_s=round(time.perf_counter() - t0, 4),
                    error=error_msg,
                )
            )

    def format_markdown(self, title: str = "Classifier Routing Overhead") -> str:
        """Xuất bảng Markdown tóm tắt token & độ trễ của các lần gọi classifier."""
        lines = [
            f"### {title}",
            "",
            "| # | Classifier Model | Input | Output | Cache Hit | Thời gian | Lỗi |",
            "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in self.records:
            lines.append(
                f"| {r.call_index} | `{r.model}` | {r.input_tokens} | {r.output_tokens} | "
                f"{r.cache_input_tokens} | {r.elapsed_s * 1000:.0f} ms | {r.error or '—'} |"
            )
        lines.append(
            f"| **Tổng ({self.total_calls} calls)** | — | **{self.total_input_tokens}** | "
            f"**{self.total_output_tokens}** | **{self.total_cache_hit_tokens}** | "
            f"**{self.total_elapsed_s * 1000:.0f} ms** | — |"
        )
        return "\n".join(lines)


def _json_chunk(payload: dict[str, Any], *, is_error: bool = False) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.ERROR if is_error else ToolResultState.SUCCESS,
        is_last=True,
    )


def build_load_catalog_tool(catalog_path: Path = DEFAULT_CATALOG_PATH) -> FunctionTool:
    """Công cụ trả toàn văn danh mục khách sạn lớn (> 12 KB) để kích hoạt offload tự nhiên."""

    def load_hotel_catalog() -> ToolChunk:
        """Tải toàn bộ danh mục lưu trú Đà Lạt mô phỏng (48 cơ sở, > 12 KB)."""
        if not catalog_path.is_file():
            return _json_chunk(
                {
                    "ok": False,
                    "error_type": "file_not_found",
                    "message": f"Không tìm thấy tệp danh mục: {catalog_path.name}",
                },
                is_error=True,
            )
        text = catalog_path.read_text(encoding="utf-8")
        return ToolChunk(
            content=[TextBlock(text=text)],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    return FunctionTool(
        load_hotel_catalog,
        name="load_hotel_catalog",
        is_read_only=True,
        is_concurrency_safe=True,
    )


def build_read_offloaded_file_tool(offload_dir: Path) -> FunctionTool:
    """Công cụ đọc lại theo phân đoạn hoặc từ khóa từ tệp đã offload (chặn path traversal)."""
    root = offload_dir.resolve()

    def read_offloaded_file(
        path: str,
        offset: int = 0,
        max_chars: int = 2000,
        query: str | None = None,
        start_offset: int = 0,
    ) -> ToolChunk:
        """Đọc lại nội dung đã offload trong thư mục offload theo `offset` hoặc từ khóa `query`.

        Args:
            path: Đường dẫn tuyệt đối hoặc tương đối bên trong thư mục offload.
            offset: Vị trí ký tự bắt đầu đọc khi không truyền `query`.
            max_chars: Số ký tự tối đa trả về mỗi lần đọc (tối đa 4000).
            query: Từ khóa hoặc mã cần tìm (ví dụ 'dalat-p10-42', 'DOC-SACH-3N2D').
            start_offset: Vị trí ký tự bắt đầu tìm `query` (dùng `next_search_offset` để nhảy sang kết quả tiếp theo).
        """
        if "\x00" in path:
            return _json_chunk(
                {
                    "ok": False,
                    "error_type": "invalid_path",
                    "message": "Đường dẫn chứa ký tự null byte không hợp lệ.",
                },
                is_error=True,
            )
        try:
            raw_path = Path(path)
            candidate = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
        except ValueError:
            return _json_chunk(
                {
                    "ok": False,
                    "error_type": "invalid_path",
                    "message": "Đường dẫn không hợp lệ.",
                },
                is_error=True,
            )
        if not candidate.is_relative_to(root):
            return _json_chunk(
                {
                    "ok": False,
                    "error_type": "path_outside_offload_dir",
                    "message": "Đường dẫn nằm ngoài thư mục offload được phép.",
                },
                is_error=True,
            )
        if not candidate.is_file():
            return _json_chunk(
                {
                    "ok": False,
                    "error_type": "file_not_found",
                    "message": f"Không tìm thấy tệp offload: {candidate.name}",
                },
                is_error=True,
            )

        try:
            text = candidate.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return _json_chunk(
                {
                    "ok": False,
                    "error_type": "invalid_utf8",
                    "message": f"Không thể giải mã UTF-8 từ tệp offload: {candidate.name}",
                },
                is_error=True,
            )
        clamped_limit = max(200, min(int(max_chars), 4000))

        if query:
            needle = query.casefold()
            search_start = max(0, min(int(start_offset), len(text)))
            pos = text.casefold().find(needle, search_start)
            if pos < 0:
                return _json_chunk(
                    {
                        "ok": True,
                        "path": str(candidate),
                        "query": query,
                        "search_start_offset": search_start,
                        "found": False,
                        "total_chars": len(text),
                        "content": "",
                        "hint": "Không tìm thấy từ khóa; thử đọc tuần tự bằng `offset`.",
                    }
                )
            start = max(0, pos - 300)
            end = min(len(text), start + clamped_limit)
            return _json_chunk(
                {
                    "ok": True,
                    "path": str(candidate),
                    "query": query,
                    "search_start_offset": search_start,
                    "found": True,
                    "match_offset": pos,
                    "next_search_offset": pos + len(needle),
                    "start": start,
                    "end": end,
                    "total_chars": len(text),
                    "has_more": end < len(text),
                    "next_offset": end if end < len(text) else None,
                    "content": text[start:end],
                }
            )

        start = max(0, min(int(offset), len(text)))
        end = min(len(text), start + clamped_limit)
        return _json_chunk(
            {
                "ok": True,
                "path": str(candidate),
                "start": start,
                "end": end,
                "total_chars": len(text),
                "has_more": end < len(text),
                "next_offset": end if end < len(text) else None,
                "content": text[start:end],
            }
        )

    return FunctionTool(
        read_offloaded_file,
        name="read_offloaded_file",
        is_read_only=True,
        is_concurrency_safe=True,
    )


def build_context_agent(
    *,
    max_input_tokens: int,
    offload_dir: Path = DEFAULT_OFFLOAD_DIR,
    model: ChatModelBase | None = None,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    tool_result_limit: int = 750,
    trigger_ratio: float = 0.75,
    reserve_ratio: float = 0.2,
    context_buffer_ratio: float = 0.15,
    inject_runtime_state: bool = False,
    compression_tool_enabled: bool = True,
    middlewares: list[MiddlewareBase] | None = None,
    session_id: str = "ch03-travel",
    system_prompt: str | None = None,
    max_iters: int = 10,
) -> tuple[Agent, CacheMetricsMiddleware]:
    """Tạo Travel Assistant v3 tích hợp LocalWorkspace offload, ContextConfig và CacheMetricsMiddleware."""
    resolved_offload = Path(offload_dir).resolve()
    resolved_offload.mkdir(parents=True, exist_ok=True)

    resolved_model = model or create_deepseek_model(
        temperature=0.0,
        thinking_enable=False,
        max_tokens=2048,
    )
    resolved_model.context_size = max_input_tokens

    workspace = LocalWorkspace(
        workdir=str(resolved_offload),
        instructions="<workspace>Thư mục offload ({backend}): {workdir}</workspace>",
    )

    toolkit = Toolkit(
        tools=[
            build_load_catalog_tool(catalog_path=catalog_path),
            build_read_offloaded_file_tool(offload_dir=resolved_offload),
        ]
    )

    engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
    for tool_name in ("load_hotel_catalog", "read_offloaded_file"):
        engine.add_rule(
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="contextPolicy",
            )
        )

    cache_mw = CacheMetricsMiddleware()
    all_middlewares: list[MiddlewareBase] = [cache_mw, *(middlewares or [])]

    context_cfg = ContextConfig(
        trigger_ratio=trigger_ratio,
        reserve_ratio=reserve_ratio,
        context_buffer_ratio=context_buffer_ratio,
        tool_result_limit=tool_result_limit,
        compression_tool_enabled=compression_tool_enabled,
        compression_fallback_to_truncation=True,
    )
    injection_cfg = InjectionConfig(
        inject_runtime_state=inject_runtime_state,
    )

    agent = Agent(
        name="TravelAssistantV3",
        system_prompt=system_prompt or DEFAULT_CONTEXT_SYSTEM_PROMPT,
        model=resolved_model,
        toolkit=toolkit,
        middlewares=all_middlewares,
        state=AgentState(
            session_id=session_id,
            permission_context=engine.context,
        ),
        offloader=workspace,
        context_config=context_cfg,
        react_config=ReActConfig(max_iters=max_iters),
        injection_config=injection_cfg,
    )
    return agent, cache_mw
