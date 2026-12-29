"""Lab 9-2: So sánh Open-Loop mù vs Closed-Loop Recovery (`Agent` + `inject_slip=True`).

Dùng DeepSeekChatModel làm System 2 Planner điều khiển `TabletopKitchen2D` thông qua
vòng kín Perceive → Plan → Act → Verify → Recover.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from agentscope.event import (
    EventBase,
    ModelCallEndEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
)
from agentscope.message import Msg, ToolResultState, UserMsg
from shared.trace_view import TraceSummary, format_trace_markdown

from chapter09.kitchen_sim.main import build_kitchen_agent, save_run_trace
from chapter09.kitchen_sim.world import TabletopKitchen2D


def run_open_loop_baseline() -> dict[str, Any]:
    """Chạy chuỗi lệnh cứng không quan sát lại khi `inject_slip=True` để thấy thất bại open-loop."""
    world = TabletopKitchen2D(inject_slip=True, active_order=["bread", "cheese"])
    script = [
        ("move_arm", {"x": 1, "y": 0, "speed": 0.5}),
        ("grasp", {"item_name": "bread"}),  # sẽ trượt sang (1, 1) nhưng open-loop bỏ qua!
        ("move_arm", {"x": 5, "y": 0, "speed": 0.6}),
        ("move_arm", {"x": 5, "y": 2, "speed": 0.4}),
        ("release", {}),
        ("move_arm", {"x": 5, "y": 0, "speed": 0.6}),
        ("move_arm", {"x": 3, "y": 0, "speed": 0.5}),
        ("grasp", {"item_name": "cheese"}),
        ("move_arm", {"x": 5, "y": 0, "speed": 0.6}),
        ("move_arm", {"x": 5, "y": 2, "speed": 0.4}),
        ("release", {}),
        ("serve_dish", {"order_items": ["bread", "cheese"]}),
    ]
    for action, args in script:
        getattr(world, action)(**args)
    return {
        "mode": "open_loop",
        "evaluation": world.evaluate_order(expected_items=["bread", "cheese"]),
        "map_final": world.render_ascii(),
    }


async def run_closed_loop_recovery_scenario(
    *,
    expected_items: list[str] | None = None,
    save_filename: str | None = "lab9_2_closed_loop_recovery.json",
    max_iters: int = 24,
) -> dict[str, Any]:
    """Chạy vòng kín với `inject_slip=True` bằng DeepSeek và ghi lại đầy đủ bước khôi phục."""
    target_items = list(expected_items or ["bread", "cheese"])
    world = TabletopKitchen2D(inject_slip=True, active_order=target_items)
    agent, _ = build_kitchen_agent(world, max_iters=max_iters, temperature=0.1)

    prompt = (
        f"Hãy lấy đủ các món {target_items} đặt lên đĩa phục vụ (`plate_pos`) rồi gọi "
        "`serve_dish`. Lưu ý luôn quan sát lại bằng `observe_scene` nếu có lỗi trượt gắp."
    )

    turns = 0
    tool_calls: list[str] = []
    tool_timeline: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    cache_miss_tokens = 0
    events: list[str] = []
    final_text = ""
    pending_inputs: dict[str, str] = {}
    call_order: dict[str, str] = {}
    denied_count = 0

    t0 = time.perf_counter()
    async for item in agent.reply_stream(UserMsg(name="user", content=prompt), yield_final_msg=True):
        if isinstance(item, Msg):
            final_text = item.get_text_content()
            continue
        if isinstance(item, EventBase):
            etype = getattr(item, "type", None)
            ename = str(etype.value).lower() if etype is not None and hasattr(etype, "value") else type(item).__name__.lower()
            events.append(ename)
        if isinstance(item, ModelCallEndEvent):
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
            state_str = item.state.value if hasattr(item.state, "value") else str(item.state)
            if state_str == ToolResultState.DENIED.value:
                denied_count += 1
            tool_timeline.append(
                {
                    "tool": call_order.get(item.tool_call_id, "unknown"),
                    "input": pending_inputs.get(item.tool_call_id, ""),
                    "state": state_str,
                }
            )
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
    evaluation = world.evaluate_order(expected_items=target_items)
    result = {
        "mode": "closed_loop_recovery",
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
        "trace_markdown": format_trace_markdown(summary, title="Lab 9-2 Closed-Loop Recovery"),
        "tool_timeline": tool_timeline,
        "world_action_log": world.action_log,
        "denied_count": denied_count,
        "evaluation": evaluation,
        "served_dishes": world.served_dishes,
        "map_final": world.render_ascii(),
    }
    if save_filename:
        result["saved_path"] = str(save_run_trace(result, save_filename))
    return result


def main() -> None:
    open_loop = run_open_loop_baseline()
    closed_loop = asyncio.run(run_closed_loop_recovery_scenario())
    print("=== Open-loop Baseline (inject_slip=True) ===")
    print(json.dumps(open_loop["evaluation"], ensure_ascii=False, indent=2))
    print("\n=== Closed-loop Recovery (DeepSeek + AgentScope) ===")
    print(closed_loop["trace_markdown"])
    print("\nEvaluation:", json.dumps(closed_loop["evaluation"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
