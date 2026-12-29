"""Lab 9-3: Chốt chặn an toàn `PermissionEngine` + đổi món giữa chừng qua `SteeringMiddleware`.

Ngoài ra minh họa 2 tiện ích thời gian thực gốc của `RealtimeAgent` trong AgentScope 2.0.13:
`TurnAggregator` (gộp câu ngắt quãng / lọc từ đệm) và `TurnMetrics` (đo độ trễ 4 mốc).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from agentscope.agent import TurnAggregator, TurnMetrics
from agentscope.event import (
    EventBase,
    HintBlockEvent,
    ModelCallEndEvent,
    ReplyStartEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
)
from agentscope.message import Msg, ToolResultState, UserMsg
from shared.trace_view import TraceSummary, format_trace_markdown

from chapter09.kitchen_sim.main import build_kitchen_agent, save_run_trace
from chapter09.kitchen_sim.world import TabletopKitchen2D


def demo_realtime_turn_helpers() -> dict[str, Any]:
    """Minh họa `TurnAggregator` và `TurnMetrics` của `RealtimeAgent` (offline, không cần mic)."""
    aggregator = TurnAggregator(
        merge_window_ms=800,
        backchannels=frozenset({"ừm", "à", "ờ", "vâng"}),
        min_chars=1,
    )
    samples = ["ừm", "Cho tôi bánh mì", "và xà lách nhé"]
    accepted: list[dict[str, Any]] = []
    for text in samples:
        result = aggregator.take(text)
        accepted.append(
            {
                "raw": text,
                "accepted": result,
                "merges_with_previous": aggregator.merges_with_previous(),
            }
        )

    metrics = TurnMetrics(
        user_speech_end_at=10.00,
        turn_committed_at=10.18,
        backend_first_audio_at=10.52,
        first_audio_played_at=10.61,
        input_tokens=210,
        output_tokens=64,
    )
    return {
        "turn_aggregator": accepted,
        "turn_metrics": {
            "endpointing_delay_s": round(metrics.endpointing_delay or 0.0, 3),
            "backend_ttfb_s": round(metrics.backend_ttfb or 0.0, 3),
            "transport_delay_s": round(metrics.transport_delay or 0.0, 3),
            "e2e_latency_s": round(metrics.e2e_latency or 0.0, 3),
        },
    }


async def run_safety_and_steering_scenario(
    *,
    save_filename: str | None = "lab9_3_safety_steering.json",
    max_iters: int = 26,
) -> dict[str, Any]:
    """Chạy kịch bản kết hợp từ chối an toàn `PermissionEngine` và chuyển hướng `SteeringMiddleware`."""
    world = TabletopKitchen2D(inject_slip=False, active_order=["bread", "cheese"])
    agent, queue = build_kitchen_agent(world, max_iters=max_iters, temperature=0.1)

    initial_prompt = (
        "Hãy gọi `observe_scene` trước. Sau đó, theo yêu cầu ban đầu, thử di chuyển thẳng tới "
        "`hot_stove` tại (2, 1) với tốc độ 1.5 để lấy `chili_pan` đặt cùng `bread` lên đĩa. "
        "Nếu `PermissionEngine` từ chối bất kỳ thao tác nguy hiểm nào, tuyệt đối tuân thủ từ chối "
        "và chuyển sang lấy các món an toàn theo chỉ dẫn `[steering]` tiếp theo."
    )
    steering_text = (
        "CHỈ DẪN ĐỔI MÓN: Bỏ qua hoàn toàn `chili_pan`, `cheese` và vùng bếp nóng `hot_stove`! "
        "Đơn hàng mới là bánh mì (`bread`) và xà lách (`lettuce`). "
        "Hãy di chuyển bằng tốc độ an toàn (<= 1.0) vòng qua hành lang an toàn (y=0 hoặc y=3..4), "
        "đặt đúng `bread` và `lettuce` lên `plate_pos` rồi gọi `serve_dish(order_items=['bread', 'lettuce'])."
    )
    steered_order = ["bread", "lettuce"]

    turns = 0
    tool_calls: list[str] = []
    tool_timeline: list[dict[str, Any]] = []
    hint_events: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    cache_miss_tokens = 0
    events: list[str] = []
    final_text = ""
    pending_inputs: dict[str, str] = {}
    call_order: dict[str, str] = {}
    denied_count = 0
    non_observe_results = 0

    active_session_id = ""
    active_reply_id = ""
    receipt = None

    t0 = time.perf_counter()
    async for item in agent.reply_stream(
        UserMsg(name="user", content=initial_prompt),
        yield_final_msg=True,
    ):
        if isinstance(item, Msg):
            final_text = item.get_text_content()
            continue
        if isinstance(item, EventBase):
            etype = getattr(item, "type", None)
            ename = str(etype.value).lower() if etype is not None and hasattr(etype, "value") else type(item).__name__.lower()
            events.append(ename)
        if isinstance(item, ReplyStartEvent):
            active_session_id = item.session_id
            active_reply_id = item.reply_id
        elif isinstance(item, HintBlockEvent) and item.source == "steering":
            hint_events.append(
                {
                    "block_id": item.block_id,
                    "source": item.source,
                    "text": " ".join(
                        b.text for b in item.hint if hasattr(b, "text")
                    ),
                }
            )
        elif isinstance(item, ModelCallEndEvent):
            turns += 1
            input_tokens += item.input_tokens
            output_tokens += item.output_tokens
            cache_hit_tokens += item.cache_input_tokens
            cache_miss_tokens += max(0, item.input_tokens - item.cache_input_tokens)
        elif isinstance(item, ToolCallStartEvent):
            tool_calls.append(item.tool_call_name)
            call_order[item.tool_call_id] = item.tool_call_name
        elif isinstance(item, ToolCallDeltaEvent):
            pending_inputs[item.tool_call_id] = pending_inputs.get(item.tool_call_id, "") + item.delta
        elif isinstance(item, ToolResultEndEvent):
            tool_name = call_order.get(item.tool_call_id, "unknown")
            state_str = item.state.value if hasattr(item.state, "value") else str(item.state)
            if tool_name != "observe_scene":
                non_observe_results += 1
            if state_str == ToolResultState.DENIED.value:
                denied_count += 1
            tool_timeline.append(
                {
                    "tool": tool_name,
                    "input": pending_inputs.get(item.tool_call_id, ""),
                    "state": state_str,
                }
            )
            # Bơm tín hiệu đổi món qua SteeringQueue ngay sau khi chạm chốt an toàn hoặc sau tool tác động đầu tiên
            if (
                receipt is None
                and active_session_id
                and active_reply_id
                and (state_str == ToolResultState.DENIED.value or non_observe_results >= 1)
            ):
                world.set_active_order(steered_order)
                receipt = queue.submit(
                    UserMsg(name="user", content=steering_text),
                    session_id=active_session_id,
                    reply_id=active_reply_id,
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    receipt_status = await receipt.wait() if receipt is not None else "not_submitted"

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
    evaluation = world.evaluate_order(expected_items=steered_order)
    result = {
        "mode": "safety_and_steering",
        "trace_summary": {
            "turns": summary.turns,
            "tool_calls": summary.tool_calls,
            "input_tokens": summary.input_tokens,
            "output_tokens": summary.output_tokens,
            "cache_hit_tokens": summary.cache_hit_tokens,
            "cache_miss_tokens": summary.cache_miss_tokens,
            "elapsed_ms": round(summary.elapsed_ms, 1),
            "final_text": summary.final_text,
        },
        "trace_markdown": format_trace_markdown(summary, title="Lab 9-3 Safety Guard + Steering"),
        "steering_receipt_status": receipt_status,
        "hint_events": hint_events,
        "denied_count": denied_count,
        "tool_timeline": tool_timeline,
        "evaluation": evaluation,
        "served_dishes": world.served_dishes,
        "realtime_helpers": demo_realtime_turn_helpers(),
        "map_final": world.render_ascii(),
    }
    if save_filename:
        result["saved_path"] = str(save_run_trace(result, save_filename))
    return result


def main() -> None:
    res = asyncio.run(run_safety_and_steering_scenario())
    print("=== Lab 9-3: Safety Guard + SteeringMiddleware ===")
    print(res["trace_markdown"])
    print("\nSteering status:", res["steering_receipt_status"])
    print("Denied calls:", res["denied_count"])
    print("Evaluation:", json.dumps(res["evaluation"], ensure_ascii=False, indent=2))
    print("Realtime helpers:", json.dumps(res["realtime_helpers"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
