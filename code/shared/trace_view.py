"""Thu thập và định dạng trace sự kiện từ Agent.reply_stream trong AgentScope 2.0.13."""

from __future__ import annotations

import time
from dataclasses import dataclass

from agentscope.agent import Agent
from agentscope.event import (
    EventBase,
    ModelCallEndEvent,
    ToolCallStartEvent,
)
from agentscope.message import Msg


@dataclass
class TraceSummary:
    """Tóm tắt số liệu một lượt chạy của Agent để học và đối chiếu thí nghiệm."""

    turns: int
    tool_calls: list[str]
    input_tokens: int
    output_tokens: int
    cache_hit_tokens: int
    cache_miss_tokens: int
    elapsed_ms: float
    final_text: str
    events: list[str]


async def collect_agent_trace(
    agent: Agent,
    user_msg: Msg,
    *,
    verbose: bool = False,
) -> TraceSummary:
    """Chạy agent qua reply_stream và gom usage, cache tokens, tool calls và sự kiện."""
    turns = 0
    tool_calls: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    cache_miss_tokens = 0
    final_text = ""
    events: list[str] = []

    t0 = time.perf_counter()
    async for item in agent.reply_stream(user_msg, yield_final_msg=True):
        if isinstance(item, Msg):
            final_text = item.get_text_content()
            if verbose:
                print(f"[final_msg] {final_text}")
            continue

        if isinstance(item, EventBase):
            event_type = getattr(item, "type", None)
            event_name = (
                str(event_type.value).lower()
                if event_type is not None and hasattr(event_type, "value")
                else type(item).__name__.lower()
            )
            events.append(event_name)
            if verbose:
                print(f"[event] {event_name}")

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
    return TraceSummary(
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


def format_trace_markdown(summary: TraceSummary, title: str = "Trace") -> str:
    """Định dạng TraceSummary thành bảng Markdown gọn nhẹ để nhúng vào tài liệu."""
    tools_str = ", ".join(summary.tool_calls) if summary.tool_calls else "(không có)"
    hit_rate = (
        (summary.cache_hit_tokens / summary.input_tokens * 100.0)
        if summary.input_tokens > 0
        else 0.0
    )
    events_preview = ", ".join(summary.events) if summary.events else "(không có)"
    lines = [
        f"### {title}",
        "",
        "| Chỉ số | Giá trị |",
        "| --- | --- |",
        f"| Số lượt gọi LLM (`turns`) | {summary.turns} |",
        f"| Tool calls | {tools_str} |",
        f"| Input tokens | {summary.input_tokens} |",
        f"| Output tokens | {summary.output_tokens} |",
        f"| Cache hit tokens | {summary.cache_hit_tokens} ({hit_rate:.1f}%) |",
        f"| Cache miss tokens | {summary.cache_miss_tokens} |",
        f"| Thời gian chạy | {summary.elapsed_ms:.1f} ms |",
        f"| Chuỗi sự kiện (`events`) | {events_preview} |",
        "",
        f"**Kết quả cuối:** {summary.final_text}",
    ]
    return "\n".join(lines)
