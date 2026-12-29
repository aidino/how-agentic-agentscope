"""Soi từng sự kiện EventBase và AgentState bên trong vòng lặp ReAct của AgentScope 2.0.13."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from agentscope.event import (
    EventBase,
    ExceedMaxItersEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
)
from agentscope.message import Msg, UserMsg

from chapter01.travel_assistant.main import create_travel_agent, parse_positive_int
from shared.trace_view import TraceSummary, format_trace_markdown

_DELTA_EVENT_NAMES = {
    "TEXT_BLOCK_DELTA",
    "THINKING_BLOCK_DELTA",
    "DATA_BLOCK_DELTA",
    "TOOL_CALL_DELTA",
    "TOOL_RESULT_TEXT_DELTA",
    "TOOL_RESULT_DATA_DELTA",
}


def _as_text(value: object) -> str:
    return value.value if hasattr(value, "value") else str(value)


def format_event_line(event: EventBase) -> str:
    """Định dạng một sự kiện AgentScope thành một dòng log dễ đọc khi học."""
    ev_type = getattr(event, "type", None)
    label = ev_type.name if ev_type is not None else type(event).__name__

    if isinstance(event, ReplyStartEvent):
        return f"[{label}] session={event.session_id} reply={event.reply_id} agent={event.name}"
    if isinstance(event, ModelCallStartEvent):
        return f"[{label}] reply={event.reply_id} model={event.model_name}"
    if isinstance(event, ModelCallEndEvent):
        return (
            f"[{label}] reply={event.reply_id} in={event.input_tokens} "
            f"out={event.output_tokens} cache_hit={event.cache_input_tokens} "
            f"reason={_as_text(event.finished_reason)}"
        )
    if isinstance(event, ToolCallStartEvent):
        return f"[{label}] id={event.tool_call_id} tool={event.tool_call_name}"
    if isinstance(event, ToolCallEndEvent):
        return f"[{label}] id={event.tool_call_id}"
    if isinstance(event, ToolResultStartEvent):
        return f"[{label}] id={event.tool_call_id}"
    if isinstance(event, ToolResultEndEvent):
        return f"[{label}] id={event.tool_call_id} state={_as_text(event.state)}"
    if isinstance(event, ExceedMaxItersEvent):
        return f"[{label}] reply={event.reply_id} agent={event.name}"
    if isinstance(event, ReplyEndEvent):
        err_part = f" error={event.error}" if event.error else ""
        return (
            f"[{label}] reply={event.reply_id} "
            f"reason={_as_text(event.finished_reason)}{err_part}"
        )
    return f"[{label}]"


async def inspect_trace(
    prompt: str,
    *,
    data_dir: Path | None = None,
    max_iters: int = 8,
    show_deltas: bool = False,
) -> TraceSummary:
    """Chạy `TravelAssistant` qua `reply_stream` và in toàn bộ vòng đời sự kiện + AgentState."""
    agent = create_travel_agent(data_dir=data_dir, max_iters=max_iters)
    turns = 0
    tool_calls: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    cache_miss_tokens = 0
    final_text = ""
    events: list[str] = []

    print("=== Bắt đầu stream sự kiện từ Agent.reply_stream ===")
    t0 = time.perf_counter()
    async for item in agent.reply_stream(
        UserMsg(name="user", content=prompt),
        yield_final_msg=True,
    ):
        if isinstance(item, Msg):
            final_text = item.get_text_content()
            continue

        if isinstance(item, EventBase):
            ev_type = getattr(item, "type", None)
            ev_name = ev_type.name if ev_type is not None else type(item).__name__
            events.append(ev_name.lower())
            if show_deltas or ev_name not in _DELTA_EVENT_NAMES:
                print(f"  {format_event_line(item)}")

        if isinstance(item, ModelCallEndEvent):
            turns += 1
            input_tokens += item.input_tokens
            output_tokens += item.output_tokens
            hit = item.cache_input_tokens
            cache_hit_tokens += hit
            cache_miss_tokens += max(0, item.input_tokens - hit)
        elif isinstance(item, ToolCallStartEvent):
            tool_calls.append(item.tool_call_name)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary = TraceSummary(
        turns=turns,
        tool_calls=tool_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit_tokens=cache_hit_tokens,
        cache_miss_tokens=cache_miss_tokens,
        elapsed_ms=elapsed_ms,
        final_text=final_text,
        events=events,
    )

    print("\n=== Trạng thái AgentState sau khi hoàn tất ===")
    print(f"session_id={agent.state.session_id} | cur_iter={agent.state.cur_iter}")
    print(f"Số Msg trong state.context: {len(agent.state.context)}")
    for idx, msg in enumerate(agent.state.context):
        block_types = [block.type for block in msg.content]
        print(f"  [{idx}] role={msg.role} name={msg.name} blocks={block_types}")

    print("\n" + format_trace_markdown(summary, title="Trace Inspector Summary"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="In từng sự kiện EventBase của vòng lặp ReAct trong AgentScope 2.0.13."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Hãy đọc preferences.md và constraints.md, tìm nơi lưu trú yên tĩnh "
            "dưới 700.000 VND/đêm và tính dự toán cho 3 ngày 2 đêm."
        ),
    )
    parser.add_argument(
        "--max-iters",
        type=parse_positive_int,
        default=8,
        help="Giới hạn số vòng lặp ReAct (>= 1, mặc định: 8).",
    )
    parser.add_argument(
        "--show-deltas",
        action="store_true",
        help="Hiển thị thêm các sự kiện *_DELTA (mặc định ẩn để dễ đọc vòng lặp chính).",
    )
    args = parser.parse_args()
    asyncio.run(
        inspect_trace(
            args.prompt,
            max_iters=args.max_iters,
            show_deltas=args.show_deltas,
        )
    )


if __name__ == "__main__":
    main()
