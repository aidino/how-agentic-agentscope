"""Kiểm thử live với DeepSeek API cho Chương 1 (2 kịch bản cốt lõi)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from agentscope.event import EventBase, ModelCallEndEvent, ToolCallStartEvent
from agentscope.message import (
    Msg,
    SystemMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.state import AgentState

from chapter01.trace_inspector import _DELTA_EVENT_NAMES, format_event_line
from chapter01.travel_assistant.main import create_travel_agent
from chapter01.travel_assistant.tools import build_travel_toolkit
from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import TraceSummary, format_trace_markdown

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Chưa cấu hình DEEPSEEK_API_KEY trong môi trường hoặc .env",
)


async def _run_and_record(agent, prompt: str, title: str):
    turns = 0
    tool_calls: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    cache_miss_tokens = 0
    final_text = ""
    events: list[str] = []
    event_lines: list[str] = []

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
            if ev_name not in _DELTA_EVENT_NAMES:
                event_lines.append(format_event_line(item))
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

    tool_records: list[dict] = []
    calls_by_id: dict[str, ToolCallBlock] = {}
    for msg in agent.state.context:
        for block in msg.content:
            if isinstance(block, ToolCallBlock):
                calls_by_id[block.id] = block
            elif isinstance(block, ToolResultBlock):
                call = calls_by_id.get(block.id)
                raw_text = "".join(
                    part.text for part in block.output if isinstance(part, TextBlock)
                )
                try:
                    parsed_out = json.loads(raw_text)
                except json.JSONDecodeError:
                    parsed_out = raw_text
                try:
                    parsed_in = json.loads(call.input) if call else {}
                except json.JSONDecodeError:
                    parsed_in = call.input if call else {}
                tool_records.append(
                    {
                        "name": call.name if call else block.name,
                        "input": parsed_in,
                        "state": str(block.state),
                        "output": parsed_out,
                    }
                )

    print(f"\n===== {title} =====")
    print(f"cur_iter={agent.state.cur_iter} | state.context len={len(agent.state.context)}")
    for line in event_lines:
        print(f"  {line}")
    print("\n-- Tool calls & outputs --")
    for idx, rec in enumerate(tool_records, start=1):
        out_preview = rec["output"]
        if isinstance(out_preview, dict) and "content" in out_preview:
            out_preview = {
                **out_preview,
                "content": f"<{len(out_preview['content'])} ký tự>",
            }
        print(f"  {idx}. {rec['name']}({rec['input']}) -> {rec['state']} | {out_preview}")
    print("\n" + format_trace_markdown(summary, title=title))
    return summary, tool_records


async def _invoke_toolkit_json(toolkit, name: str, payload: dict) -> dict:
    call = ToolCallBlock(
        id=f"wf_{name}",
        name=name,
        input=json.dumps(payload, ensure_ascii=False),
    )
    final_resp = None
    async for item in toolkit.call_tool(call, AgentState()):
        final_resp = item
    assert final_resp is not None
    raw_text = "".join(
        block.text for block in final_resp.content if isinstance(block, TextBlock)
    )
    return json.loads(raw_text)


@pytest.mark.asyncio
async def test_live_dalat_itinerary_uses_tools_within_budget():
    agent = create_travel_agent(data_dir=DATA_DIR, max_iters=8, max_tokens=1500)
    prompt = (
        "Hãy đọc preferences.md và constraints.md, tìm nơi lưu trú phù hợp tại Đà Lạt "
        "(yên tĩnh, hợp lý với ngân sách), dùng estimate_budget để tính dự toán chi phí "
        "3 ngày 2 đêm theo giới hạn 4.500.000 VND, rồi lập lịch trình ngắn gọn."
    )
    summary, tool_records = await _run_and_record(
        agent, prompt, "Scenario 1: Đà Lạt 3 ngày 2 đêm (Agent Loop)"
    )

    called_names = set(summary.tool_calls)
    assert {"read_travel_doc", "search_stays", "estimate_budget"}.issubset(called_names)
    assert summary.turns >= 3
    assert "reply_start" in summary.events and "reply_end" in summary.events
    assert "Đà Lạt" in summary.final_text

    doc_files = {
        rec["input"].get("filename")
        for rec in tool_records
        if rec["name"] == "read_travel_doc"
    }
    assert {"preferences.md", "constraints.md"}.issubset(doc_files)

    budget_results = [
        rec["output"]
        for rec in tool_records
        if rec["name"] == "estimate_budget" and isinstance(rec["output"], dict)
    ]
    assert budget_results, "Agent phải gọi estimate_budget ít nhất 1 lần."
    assert any(
        res.get("within_budget") is True and res.get("budget_limit") == 4_500_000
        for res in budget_results
    )


@pytest.mark.asyncio
async def test_live_workflow_vs_agent_adapts_to_mid_change():
    # (a) Fixed Workflow: luôn chạy đúng 1 trình tự cứng, 1 lần gọi LLM không có tool.
    toolkit = build_travel_toolkit(DATA_DIR)
    t_wf = time.perf_counter()
    prefs = await _invoke_toolkit_json(
        toolkit, "read_travel_doc", {"filename": "preferences.md"}
    )
    cons = await _invoke_toolkit_json(
        toolkit, "read_travel_doc", {"filename": "constraints.md"}
    )
    wf_stays = await _invoke_toolkit_json(
        toolkit,
        "search_stays",
        {
            "area": "Hồ Tuyền Lâm",
            "max_price_per_night": 700_000,
            "quiet_only": True,
        },
    )
    wf_model = create_deepseek_model(temperature=0.0, max_tokens=500)
    wf_prompt = (
        f"Sở thích:\n{prefs['content']}\n\n"
        f"Ràng buộc:\n{cons['content']}\n\n"
        f"Kết quả tìm phòng cố định (Hồ Tuyền Lâm <= 700k, quiet=True):\n"
        f"{json.dumps(wf_stays, ensure_ascii=False)}\n\n"
        "Người dùng đổi ý giảm trần ngân sách còn 3.200.000 VND và tối đa 700.000 VND/đêm. "
        "Chỉ dựa trên dữ liệu trên (không có tool), hãy tóm tắt tình huống trong 4 câu."
    )
    wf_input_tokens = 0
    wf_output_tokens = 0
    wf_cache_hit = 0
    wf_text_parts: list[str] = []
    wf_final_text = ""
    wf_result = await wf_model(
        [
            SystemMsg(
                name="system",
                content="Bạn là bước tổng hợp cuối của một Workflow cố định.",
            ),
            UserMsg(name="user", content=wf_prompt),
        ]
    )
    if hasattr(wf_result, "__aiter__"):
        async for chunk in wf_result:
            chunk_text = "".join(
                block.text for block in chunk.content if isinstance(block, TextBlock)
            )
            if chunk.is_last:
                wf_final_text = chunk_text
            elif chunk_text:
                wf_text_parts.append(chunk_text)
            if chunk.usage is not None:
                wf_input_tokens = chunk.usage.input_tokens
                wf_output_tokens = chunk.usage.output_tokens
                wf_cache_hit = chunk.usage.cache_input_tokens
    else:
        wf_final_text = "".join(
            block.text for block in wf_result.content if isinstance(block, TextBlock)
        )
        if wf_result.usage is not None:
            wf_input_tokens = wf_result.usage.input_tokens
            wf_output_tokens = wf_result.usage.output_tokens
            wf_cache_hit = wf_result.usage.cache_input_tokens
    wf_elapsed_ms = (time.perf_counter() - t_wf) * 1000.0
    wf_text = wf_final_text or "".join(wf_text_parts)

    print("\n===== Scenario 2a: Fixed Workflow Baseline =====")
    print(
        f"turns=1 | fixed_tools=3 (wf_stays count={wf_stays['count']}) | "
        f"in={wf_input_tokens} out={wf_output_tokens} cache_hit={wf_cache_hit} "
        f"elapsed={wf_elapsed_ms:.1f} ms"
    )
    print(f"wf_text: {wf_text}")
    assert wf_stays["count"] == 0

    # (b) Autonomous Agent: tự phát hiện 0 kết quả ở Hồ Tuyền Lâm <= 700k, tự mở rộng bộ lọc và tính lại dự toán.
    agent = create_travel_agent(data_dir=DATA_DIR, max_iters=8, max_tokens=1000)
    change_prompt = (
        "Tôi vừa đổi ý giữa chừng: vẫn muốn phòng yên tĩnh gần thiên nhiên nhất có thể, "
        "ưu tiên hỏi khu vực 'Hồ Tuyền Lâm' trước, nhưng giảm giá phòng tối đa còn "
        "700.000 VND/đêm và giảm tổng ngân sách còn 3.200.000 VND cho 3 ngày 2 đêm. "
        "Hãy đọc preferences.md và constraints.md, tìm phòng (nếu không có kết quả ở "
        "Hồ Tuyền Lâm thì tự điều chỉnh bộ lọc để tìm phương án yên tĩnh thay thế), "
        "tính lại dự toán bằng estimate_budget theo budget_limit=3200000 và trả lời ngắn gọn."
    )
    summary, tool_records = await _run_and_record(
        agent, change_prompt, "Scenario 2b: Adaptive Agent (đổi điều kiện giữa chừng)"
    )

    stay_calls = [rec for rec in tool_records if rec["name"] == "search_stays"]
    assert len(stay_calls) >= 2, (
        f"Agent phải tự gọi search_stays ít nhất 2 lần sau khi gặp 0 kết quả, thực tế: {stay_calls}"
    )
    assert stay_calls[0]["output"].get("count") == 0
    assert any(call["output"].get("count", 0) >= 1 for call in stay_calls[1:])

    budget_calls = [
        rec["output"]
        for rec in tool_records
        if rec["name"] == "estimate_budget" and isinstance(rec["output"], dict)
    ]
    assert any(
        res.get("within_budget") is True and res.get("budget_limit") == 3_200_000
        for res in budget_calls
    )
    assert summary.turns >= 3
