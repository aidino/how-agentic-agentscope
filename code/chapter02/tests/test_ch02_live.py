"""Kiểm thử live với DeepSeek API cho Chương 2 (3 kịch bản đối chiếu cốt lõi)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import Field

from agentscope.agent import Agent, ModelConfig, ReActConfig
from agentscope.message import TextBlock, ToolCallBlock, ToolResultBlock, UserMsg
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.state import AgentState
from agentscope.tool import ParamsBase, ToolBase, ToolChunk, Toolkit

from chapter02.travel_assistant.harness import (
    DEFAULT_DATA_DIR,
    DEFAULT_SKILLS_DIR,
    RecoveryToolMiddleware,
    build_harness_toolkit,
    build_permission_engine,
    estimate_schema_tokens,
)
from chapter02.travel_assistant.main import (
    create_harness_agent,
    create_weather_mcp_client,
)
from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace, format_trace_markdown

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Chưa cấu hình DEEPSEEK_API_KEY trong môi trường hoặc .env",
)


class _StrictQuoteParams(ParamsBase):
    stay_code: str = Field(
        min_length=1,
        description="Mã định danh phòng (ví dụ 'stay-p4-moc').",
    )
    currency: str = Field(
        min_length=3,
        max_length=12,
        description="Mã tiền tệ thanh toán (ví dụ 'VND').",
    )
    nights: int = Field(ge=1, le=10, description="Số đêm lưu trú.")


class _ControlledFlakyQuoteTool(ToolBase):
    """Công cụ báo giá có lỗi kiểm soát ở lần gọi đầu để kiểm chứng RecoveryToolMiddleware."""

    name: str = "quote_stay_strict"
    description: str = (
        "Báo giá phòng theo mã `stay_code`, đơn vị tiền tệ `currency` và số đêm `nights`."
    )
    input_schema: dict[str, Any] = _StrictQuoteParams.model_json_schema()
    is_concurrency_safe: bool = False
    is_read_only: bool = True

    def __init__(self, middlewares=None) -> None:
        super().__init__(middlewares=middlewares)
        self.attempts: list[dict[str, Any]] = []

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Chỉ đọc báo giá mô phỏng.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = _StrictQuoteParams.model_validate(kwargs)
        self.attempts.append(params.model_dump())
        if len(self.attempts) == 1:
            raise ValueError(
                "Mã tiền tệ hoặc định dạng chưa hợp lệ ở lần thử này. "
                "Vui lòng gọi lại với stay_code='stay-p4-moc' và currency='VND'."
            )
        if params.stay_code != "stay-p4-moc" or params.currency != "VND":
            raise ValueError(
                "Vẫn sai tham số: yêu cầu chính xác stay_code='stay-p4-moc' và currency='VND'."
            )
        total = 620_000 * params.nights
        return ToolChunk(
            content=[
                TextBlock(
                    text=json.dumps(
                        {
                            "ok": True,
                            "simulated": True,
                            "stay_code": params.stay_code,
                            "currency": params.currency,
                            "nights": params.nights,
                            "total": total,
                        },
                        ensure_ascii=False,
                    )
                )
            ],
            is_last=True,
        )


def _dump_tool_records(agent: Agent) -> list[dict[str, Any]]:
    calls_by_id: dict[str, ToolCallBlock] = {}
    records: list[dict[str, Any]] = []
    for msg in agent.state.context:
        for block in msg.content:
            if isinstance(block, ToolCallBlock):
                calls_by_id[block.id] = block
            elif isinstance(block, ToolResultBlock):
                call = calls_by_id.get(block.id)
                raw = "".join(
                    p.text for p in block.output if isinstance(p, TextBlock)
                )
                try:
                    out = json.loads(raw)
                except json.JSONDecodeError:
                    out = raw
                records.append(
                    {
                        "name": call.name if call else block.name,
                        "input": call.input if call else "",
                        "state": str(block.state),
                        "output": out,
                    }
                )
    return records


@pytest.mark.asyncio
async def test_live_error_recovery_self_correction() -> None:
    """Kịch bản 1: Tool lỗi có kiểm soát -> DeepSeek đọc hint từ RecoveryToolMiddleware và tự sửa."""
    quote_tool = _ControlledFlakyQuoteTool(middlewares=[RecoveryToolMiddleware()])
    toolkit = Toolkit(tools=[quote_tool])
    engine = build_permission_engine(auto_approve_readonly=True)
    agent = Agent(
        name="RecoveryDemoAgent",
        system_prompt=(
            "Bạn là trợ lý báo giá. Khi công cụ trả lỗi, đọc kỹ `message` và `hint`, "
            "tự điều chỉnh tham số rồi gọi lại để hoàn tất báo giá."
        ),
        model=create_deepseek_model(temperature=0.0, max_tokens=500),
        toolkit=toolkit,
        state=AgentState(permission_context=engine.context),
        model_config=ModelConfig(max_retries=1),
        react_config=ReActConfig(max_iters=6),
    )

    summary = await collect_agent_trace(
        agent,
        UserMsg(
            name="user",
            content=(
                "Hãy gọi quote_stay_strict để báo giá 2 đêm cho phòng 'Mộc Garden Homestay' "
                "bằng đơn vị 'vnđ'. Nếu công cụ báo lỗi, hãy làm theo hướng dẫn trả về để thử lại."
            ),
        ),
    )
    records = _dump_tool_records(agent)
    print("\n" + format_trace_markdown(summary, title="Live 1: Error Recovery Self-Correction"))
    for idx, rec in enumerate(records, start=1):
        print(f"  Tool {idx}: {rec['name']}({rec['input']}) -> {rec['state']} | {rec['output']}")

    assert len(quote_tool.attempts) >= 2
    assert records[0]["state"].lower() == "error"
    assert records[0]["output"]["error_type"] == "value_error"
    assert records[0]["output"]["hint"]
    assert any(
        isinstance(r["output"], dict) and r["output"].get("ok") is True and r["output"].get("total") == 1_240_000
        for r in records
    )
    assert "1.240.000" in summary.final_text or "1,240,000" in summary.final_text or "1240000" in summary.final_text


@pytest.mark.asyncio
async def test_live_mcp_weather_adjusts_itinerary() -> None:
    """Kịch bản 2: MCPClient StdIO tới mcp_weather_server.py -> DeepSeek tra thời tiết & chỉnh lịch."""
    mcp_client = create_weather_mcp_client(trust_annotations=False)
    await mcp_client.connect()
    try:
        agent = create_harness_agent(
            data_dir=DEFAULT_DATA_DIR,
            skills_dir=DEFAULT_SKILLS_DIR,
            include_groups=True,
            mcp_clients=[mcp_client],
            trusted_mcp_tools=(
                "mcp__dalat_weather__get_weather_forecast",
                "mcp__dalat_weather__get_packing_checklist",
            ),
            max_iters=10,
            max_tokens=1000,
        )
        prompt = (
            "Hãy đọc preferences.md, gọi công cụ MCP dự báo thời tiết Đà Lạt 3 ngày "
            "(`mcp__dalat_weather__get_weather_forecast`), rồi đề xuất lịch trình ngắn gọn "
            "điều chỉnh rõ buổi sáng ngoài trời vs buổi chiều trong nhà cho các ngày có nguy cơ mưa chiều."
        )
        summary = await collect_agent_trace(agent, UserMsg(name="user", content=prompt))
        records = _dump_tool_records(agent)
        print("\n" + format_trace_markdown(summary, title="Live 2: StdIO MCP Weather Adjustment"))
        for idx, rec in enumerate(records, start=1):
            preview = rec["output"]
            if isinstance(preview, dict) and "content" in preview:
                preview = {**preview, "content": f"<{len(preview['content'])} ký tự>"}
            print(f"  Tool {idx}: {rec['name']}({rec['input']}) -> {rec['state']} | {preview}")

        assert "mcp__dalat_weather__get_weather_forecast" in summary.tool_calls
        assert "read_travel_doc" in summary.tool_calls
        text_lower = summary.final_text.lower()
        assert "mưa" in text_lower
        assert "sáng" in text_lower and "chiều" in text_lower
    finally:
        await mcp_client.close()


@pytest.mark.asyncio
async def test_live_skill_loading_and_tool_group_schema_tokens() -> None:
    """Kịch bản 3: Nạp SKILL.md theo nhu cầu + đối chiếu schema tokens & ResetTools với full catalog."""
    full_tk = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        include_groups=False,
    )
    grouped_tk = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        include_groups=True,
    )
    full_schema_tokens = estimate_schema_tokens(await full_tk.get_tool_schemas(groups=[]))
    grouped_basic_tokens = estimate_schema_tokens(await grouped_tk.get_tool_schemas(groups=[]))
    grouped_expanded_tokens = estimate_schema_tokens(
        await grouped_tk.get_tool_schemas(groups=["trip_extras"])
    )
    print(
        f"\n[Schema Tokens cl100k_base] full={full_schema_tokens} | "
        f"grouped_basic={grouped_basic_tokens} | grouped+trip_extras={grouped_expanded_tokens}"
    )
    assert grouped_basic_tokens < full_schema_tokens

    prompt = (
        "Hãy nạp skill 'budget-audit' bằng công cụ Skill, kiểm toán chi phí "
        "(phòng 620.000/đêm x 2 đêm, ăn uống 350.000/ngày x 3 ngày, di chuyển 600.000, "
        "vé 200.000, ngân sách 4.500.000) bằng estimate_budget, và gợi ý 1 quán cà phê yên tĩnh "
        "trong nhà trú mưa chiều tại Đà Lạt (dùng nhóm công cụ mở rộng nếu cần). Trả lời súc tích."
    )

    full_agent = create_harness_agent(
        data_dir=DEFAULT_DATA_DIR,
        skills_dir=DEFAULT_SKILLS_DIR,
        include_groups=False,
        max_iters=10,
        max_tokens=800,
    )
    full_summary = await collect_agent_trace(full_agent, UserMsg(name="user", content=prompt))
    print("\n" + format_trace_markdown(full_summary, title="Live 3A: Skill + Full Catalog"))

    grouped_agent = create_harness_agent(
        data_dir=DEFAULT_DATA_DIR,
        skills_dir=DEFAULT_SKILLS_DIR,
        include_groups=True,
        max_iters=10,
        max_tokens=800,
    )
    grouped_summary = await collect_agent_trace(grouped_agent, UserMsg(name="user", content=prompt))
    print("\n" + format_trace_markdown(grouped_summary, title="Live 3B: Skill + ToolGroup (ResetTools)"))

    for label, summary in (("full", full_summary), ("grouped", grouped_summary)):
        assert "Skill" in summary.tool_calls, f"{label}: phải gọi Skill để nạp budget-audit"
        assert "estimate_budget" in summary.tool_calls, f"{label}: phải gọi estimate_budget"
        assert "lookup_local_cafes" in summary.tool_calls, f"{label}: phải gọi lookup_local_cafes"
    assert "reset_tools" in grouped_summary.tool_calls
    assert "reset_tools" not in full_summary.tool_calls
    assert "trip_extras" in grouped_agent.state.tool_context.activated_groups
