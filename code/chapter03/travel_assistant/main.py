"""CLI chạy Travel Assistant v3 (Chương 3): Offload, Compaction, Budget, Cache Metrics & Routing."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentscope.agent import ContextConfig
from agentscope.classifier import ClassifierModelBase
from agentscope.message import UserMsg
from agentscope.middleware import (
    ChatModelCandidate,
    ModelRouterMiddleware,
    ReplyBudgetControlMiddleware,
)
from agentscope.model import ChatModelBase

from chapter03.travel_assistant.context_middleware import (
    DEFAULT_OFFLOAD_DIR,
    RouterTelemetryWrapper,
    build_context_agent,
)
from shared.config import create_deepseek_model
from shared.trace_view import collect_agent_trace, format_trace_markdown

DEFAULT_PROMPT = (
    "Ràng buộc chuyến đi của tôi: đi 1 mình 3 ngày 2 đêm ở Đà Lạt, ngân sách tối đa 4.500.000 VND, "
    "ưu tiên phòng yên tĩnh tự nhận phòng, và ngày 3 phải rời trung tâm trước 16:00 ra sân bay Liên Khương. "
    "Hãy gọi `load_hotel_catalog` để tìm thông tin về cơ sở `dalat-p10-42` (Villa Thông Xanh 42) — "
    "nếu kết quả bị cắt hãy đọc lại tệp đã offload — và cho biết ngoại lệ trả phòng muộn kèm mã ưu đãi."
)


def build_router_middleware(
    *,
    max_input_tokens: int,
    fast_max_tokens: int = 800,
    deep_max_tokens: int = 6000,
    compress_after: bool = False,
    fast_model: ChatModelBase | None = None,
    deep_model: ChatModelBase | None = None,
    classifier_model: ClassifierModelBase | ChatModelBase | RouterTelemetryWrapper | None = None,
) -> tuple[ChatModelBase, ModelRouterMiddleware]:
    """Khởi tạo cặp model + ModelRouterMiddleware và đồng bộ `context_size = max_input_tokens`.

    Khi `compress_after=True`, tự động nâng `max_tokens` của `fast_model` tối thiểu lên `2048`
    để tránh bẫy cắt cụt JSON `SummarySchema` khi `ModelRouterMiddleware` khôi phục `agent.model`.
    """
    effective_fast_max_tokens = max(fast_max_tokens, 2048) if compress_after else fast_max_tokens
    resolved_fast = fast_model or create_deepseek_model(
        model="deepseek-chat",
        temperature=0.0,
        thinking_enable=False,
        max_tokens=effective_fast_max_tokens,
    )
    current_max_tokens = getattr(resolved_fast.parameters, "max_tokens", None)
    if compress_after and current_max_tokens is not None and current_max_tokens < 2048:
        resolved_fast.parameters.max_tokens = 2048

    resolved_deep = deep_model or create_deepseek_model(
        model="deepseek-reasoner",
        thinking_enable=True,
        max_tokens=deep_max_tokens,
    )
    resolved_classifier = classifier_model or create_deepseek_model(
        model="deepseek-chat",
        temperature=0.0,
        thinking_enable=False,
        max_tokens=100,
    )
    if not isinstance(resolved_classifier, (ClassifierModelBase, RouterTelemetryWrapper)):
        resolved_classifier = RouterTelemetryWrapper(resolved_classifier)

    resolved_fast.context_size = max_input_tokens
    resolved_deep.context_size = max_input_tokens
    router = ModelRouterMiddleware(
        classifier_model=resolved_classifier,
        candidates=[
            ChatModelCandidate(
                name="fast",
                model=resolved_fast,
                description="Tra cứu ngắn, câu hỏi đơn giản hoặc chỉ đọc một thông tin.",
            ),
            ChatModelCandidate(
                name="deep",
                model=resolved_deep,
                description="Tối ưu lịch trình nhiều ràng buộc (ngân sách, mưa chiều, giờ rời trung tâm).",
            ),
        ],
    )
    return resolved_fast, router


async def run_cli(args: argparse.Namespace) -> None:
    extra_middlewares = []
    default_model: ChatModelBase | None = None
    router_mw: ModelRouterMiddleware | None = None
    if args.budget > 0:
        extra_middlewares.append(
            ReplyBudgetControlMiddleware(
                token_budget=args.budget,
                input_token_weight=1.0,
                output_token_weight=2.0,
            )
        )
    if args.use_router:
        default_model, router_mw = build_router_middleware(
            max_input_tokens=args.max_input_tokens,
            compress_after=bool(args.compress_after),
        )
        extra_middlewares.append(router_mw)

    agent, cache_mw = build_context_agent(
        max_input_tokens=args.max_input_tokens,
        offload_dir=Path(args.offload_dir),
        model=default_model,
        tool_result_limit=args.tool_result_limit,
        middlewares=extra_middlewares,
    )

    summary = await collect_agent_trace(
        agent,
        UserMsg(name="user", content=args.prompt),
    )

    if args.compress_after:
        before_msgs = len(agent.state.context)
        await agent.compress_context(
            context_config=ContextConfig(
                trigger_ratio=0.05,
                reserve_ratio=0.02,
                context_buffer_ratio=0.01,
                tool_result_limit=args.tool_result_limit,
            )
        )
        print(
            f"[compress_context] messages: {before_msgs} -> {len(agent.state.context)} | "
            f"summary_len={len(str(agent.state.summary))}"
        )

    print(format_trace_markdown(summary, title="Travel Assistant v3 Trace"))
    print()
    print(cache_mw.format_markdown(title="DeepSeek Cache Metrics (on_model_call)"))
    if router_mw is not None and isinstance(router_mw.classifier_model, RouterTelemetryWrapper):
        print()
        print(router_mw.classifier_model.format_markdown(title="Classifier Routing Overhead (Hidden LLM Calls)"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Travel Assistant v3 (Chương 3)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Yêu cầu người dùng.")
    parser.add_argument("--max-input-tokens", type=int, default=8000, help="Ngân sách model.context_size.")
    parser.add_argument("--tool-result-limit", type=int, default=750, help="Ngưỡng token trước khi offload tool result.")
    parser.add_argument("--offload-dir", default=str(DEFAULT_OFFLOAD_DIR), help="Thư mục offload (mặc định outputs/offload).")
    parser.add_argument("--budget", type=int, default=0, help="Giới hạn ReplyBudgetControlMiddleware (0 = tắt).")
    parser.add_argument("--use-router", action="store_true", help="Bật ModelRouterMiddleware (chat vs reasoner).")
    parser.add_argument("--compress-after", action="store_true", help="Gọi agent.compress_context() sau lượt trả lời.")
    args = parser.parse_args()
    asyncio.run(run_cli(args))


if __name__ == "__main__":
    main()
