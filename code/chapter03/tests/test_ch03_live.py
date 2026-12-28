"""Kiểm thử live với DeepSeek API cho Chương 3 (3 kịch bản đối chiếu cốt lõi)."""

from __future__ import annotations

import shutil

import pytest

from agentscope.agent import ContextConfig
from agentscope.message import UserMsg

from chapter03.labs.lab3_3_kv_prefix_cache import run_live_experiment
from chapter03.labs.lab3_4_model_routing import run_live as run_router_live
from chapter03.travel_assistant.context_middleware import (
    DEFAULT_OFFLOAD_DIR,
    build_context_agent,
)
from shared.config import has_deepseek_api_key
from shared.trace_view import TraceSummary, collect_agent_trace


def _print_compact_trace(summary: TraceSummary, title: str) -> None:
    """In bảng Markdown gọn (gộp delta liên tiếp) để đọc trace live dễ dàng."""
    collapsed: list[str] = []
    for ev in summary.events:
        if ev.endswith("_delta") and collapsed and collapsed[-1].startswith(ev):
            continue
        collapsed.append(ev)
    hit_rate = (
        summary.cache_hit_tokens / summary.input_tokens * 100.0
        if summary.input_tokens > 0
        else 0.0
    )
    print(f"\n### {title}")
    print(f"- turns={summary.turns} | tools={summary.tool_calls}")
    print(
        f"- input={summary.input_tokens} | output={summary.output_tokens} | "
        f"cache_hit={summary.cache_hit_tokens} ({hit_rate:.1f}%) | "
        f"cache_miss={summary.cache_miss_tokens} | elapsed={summary.elapsed_ms:.1f} ms"
    )
    print(f"- events(folded)={' -> '.join(collapsed)}")
    print(f"- final_text={summary.final_text}")

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Chưa cấu hình DEEPSEEK_API_KEY trong môi trường hoặc .env",
)


@pytest.mark.asyncio
async def test_live_prefix_cache_hit_vs_miss() -> None:
    """Kịch bản 1: Tiền tố dài ổn định (>1.500 token) vs chèn timestamp động ở đầu system prompt."""
    results = await run_live_experiment()
    stable = results["stable"]
    broken = results["broken"]

    assert stable[0]["input_tokens"] > 1500
    # Khi giữ tiền tố ổn định, ít nhất các lượt lặp/đổi cuối (A2, B, C) phải ghi nhận cache hit
    assert stable[1]["cache_hit"] > 0, f"A2 đáng lẽ phải hit cache: {stable}"
    assert stable[2]["cache_hit"] > 0, f"B (đổi cuối) đáng lẽ phải hit cache: {stable}"
    assert stable[3]["cache_hit"] > 0, f"C (đổi cuối) đáng lẽ phải hit cache: {stable}"
    assert stable[2]["hit_ratio_pct"] > 70.0

    # Khi đổi timestamp ngay đầu system prompt, prefix bị phá ngay từ token 0 -> cache_hit == 0
    assert broken[1]["cache_hit"] == 0, f"H2 (timestamp đầu) phải miss cache hoàn toàn: {broken}"


@pytest.mark.asyncio
async def test_live_offload_readback_and_compress_context() -> None:
    """Kịch bản 2: Offload catalog > 12 KB -> read-back mục cuối -> compress_context() vẫn giữ ràng buộc."""
    offload_dir = DEFAULT_OFFLOAD_DIR / "pytest_live"
    shutil.rmtree(offload_dir, ignore_errors=True)
    agent, cache_mw = build_context_agent(
        max_input_tokens=16_000,
        offload_dir=offload_dir,
        tool_result_limit=600,
        session_id="pytest-live-ch03",
    )

    prompt1 = (
        "Hãy ghi nhớ 3 ràng buộc bắt buộc của tôi: ngân sách tối đa 4.500.000 VND, "
        "đi du lịch 1 mình, ngày 3 phải rời trung tâm trước 16:00 ra sân bay Liên Khương. "
        "Hãy gọi `load_hotel_catalog`, đọc lại mục `dalat-p10-42` (Villa Thông Xanh 42) và phụ lục cuối tệp "
        "từ tệp đã offload bằng `read_offloaded_file`, rồi nêu rõ giá phòng, mã ưu đãi trả phòng muộn, "
        "giờ trả phòng muộn và mã xác thực cuối tệp."
    )
    s1 = await collect_agent_trace(agent, UserMsg(name="user", content=prompt1))
    _print_compact_trace(s1, "Live 2 — Turn 1: Offload & Read-back")
    assert "load_hotel_catalog" in s1.tool_calls
    assert "read_offloaded_file" in s1.tool_calls
    assert "DOC-SACH-3N2D" in s1.final_text
    assert "15:30" in s1.final_text
    assert "DALAT-TAIL-VERIFIED-2026" in s1.final_text

    msgs_before = len(agent.state.context)
    await agent.compress_context(
        context_config=ContextConfig(
            trigger_ratio=0.05,
            reserve_ratio=0.02,
            context_buffer_ratio=0.01,
            tool_result_limit=600,
        )
    )
    msgs_after = len(agent.state.context)
    print(
        f"\n[compress_context] messages: {msgs_before} -> {msgs_after}\n"
        f"[summary]\n{agent.state.summary}\n"
    )
    assert msgs_after < msgs_before
    assert agent.state.summary

    prompt2 = (
        "Dựa vào ngữ cảnh hiện tại sau khi nén, hãy nhắc lại chính xác: "
        "(1) ngân sách tối đa, (2) giờ phải rời trung tâm ngày 3, "
        "(3) mã ưu đãi trả phòng muộn của Villa Thông Xanh 42."
    )
    s2 = await collect_agent_trace(agent, UserMsg(name="user", content=prompt2))
    _print_compact_trace(s2, "Live 2 — Turn 2: Post-Compaction Recall")
    print("\n" + cache_mw.format_markdown(title="Live 2 — Cache Metrics"))

    assert "4.500.000" in s2.final_text or "4,500,000" in s2.final_text or "4500000" in s2.final_text
    assert "16:00" in s2.final_text
    assert "DOC-SACH-3N2D" in s2.final_text


@pytest.mark.asyncio
async def test_live_model_router_chat_vs_reasoner() -> None:
    """Kịch bản 3: ModelRouterMiddleware định tuyến câu đơn giản -> deepseek-chat, tối ưu -> deepseek-reasoner."""
    res = await run_router_live()
    records = res["records"]
    simple_summary = res["simple_summary"]
    complex_summary = res["complex_summary"]

    assert len(records) >= 2
    assert records[0].model == "deepseek-chat", f"Câu đơn giản phải đi deepseek-chat, thực tế: {records[0]}"
    assert records[-1].model == "deepseek-reasoner", f"Bài phức tạp phải đi deepseek-reasoner, thực tế: {records[-1]}"
    assert any(ev.startswith("thinking_block") for ev in complex_summary.events), (
        f"deepseek-reasoner phải phát thinking_block_*, thực tế: {complex_summary.events}"
    )
    assert "450" in complex_summary.final_text or "10%" in complex_summary.final_text
    assert simple_summary.final_text
