"""Kiểm thử offline (không gọi API) cho travel_assistant v1 và trace_inspector Chương 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import AsyncGenerator

import pytest
from agentscope.agent import Agent
from agentscope.credential import DeepSeekCredential
from agentscope.event import (
    EventType,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyFinishedReason,
    ReplyStartEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
)
from agentscope.message import TextBlock, ToolCallBlock, ToolResultState
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, FinishedReason
from agentscope.state import AgentState
from pydantic import SecretStr

from chapter01 import trace_inspector
from chapter01.trace_inspector import format_event_line
from chapter01.travel_assistant import main as ch01_main
from chapter01.travel_assistant.main import create_travel_agent
from chapter01.travel_assistant.tools import build_travel_toolkit

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class _DummyChatModel(ChatModelBase):
    """Mô hình giả lập tối thiểu để kiểm thử cấu hình Agent offline."""

    async def __call__(
        self,
        messages,
        tools=None,
        tool_choice=None,
        structured_model=None,
        **kwargs,
    ) -> AsyncGenerator[ChatResponse, None]:
        yield ChatResponse(
            content=[TextBlock(text="Xin chào từ mô hình giả lập.")],
            usage=ChatUsage(input_tokens=10, output_tokens=6),
        )


def _extract_result_text(response) -> str:
    return "".join(
        block.text for block in response.content if isinstance(block, TextBlock)
    )


async def _invoke_tool(toolkit, name: str, payload: dict):
    state = AgentState()
    call = ToolCallBlock(
        id=f"call_{name}",
        name=name,
        input=json.dumps(payload, ensure_ascii=False),
    )
    final_response = None
    async for item in toolkit.call_tool(call, state):
        final_response = item
    assert final_response is not None
    return final_response


@pytest.mark.asyncio
async def test_travel_toolkit_registers_expected_tools():
    toolkit = build_travel_toolkit(DATA_DIR)
    schemas = await toolkit.get_tool_schemas()
    tool_names = {schema["function"]["name"] for schema in schemas}
    assert {"read_travel_doc", "search_stays", "estimate_budget"}.issubset(tool_names)

    for name in ("read_travel_doc", "search_stays", "estimate_budget"):
        tool = await toolkit.get_tool(name)
        assert tool is not None
        assert tool.is_read_only is True


@pytest.mark.asyncio
async def test_read_travel_doc_reads_preferences_and_constraints():
    toolkit = build_travel_toolkit(DATA_DIR)

    pref_resp = await _invoke_tool(
        toolkit, "read_travel_doc", {"filename": "preferences.md"}
    )
    assert pref_resp.state == ToolResultState.SUCCESS
    pref_payload = json.loads(_extract_result_text(pref_resp))
    assert pref_payload["ok"] is True
    assert pref_payload["filename"] == "preferences.md"
    assert "Đà Lạt" in pref_payload["content"] or "yên tĩnh" in pref_payload["content"]

    cons_resp = await _invoke_tool(
        toolkit, "read_travel_doc", {"filename": "constraints.md"}
    )
    assert cons_resp.state == ToolResultState.SUCCESS
    cons_payload = json.loads(_extract_result_text(cons_resp))
    assert cons_payload["ok"] is True
    assert "4.500.000" in cons_payload["content"] or "4500000" in cons_payload["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_filename",
    [
        "../README.md",
        "../../pyproject.toml",
        "/etc/passwd",
        "   ",
        "khong_ton_tai.md",
    ],
)
async def test_read_travel_doc_blocks_traversal_and_missing_files(bad_filename: str):
    toolkit = build_travel_toolkit(DATA_DIR)
    resp = await _invoke_tool(
        toolkit, "read_travel_doc", {"filename": bad_filename}
    )
    assert resp.state == ToolResultState.ERROR
    payload = json.loads(_extract_result_text(resp))
    assert payload["ok"] is False
    assert payload["error"]


@pytest.mark.asyncio
async def test_read_travel_doc_blocks_symlink_escape(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("bí mật", encoding="utf-8")
    link = data_dir / "leak.md"
    link.symlink_to(secret)

    toolkit = build_travel_toolkit(data_dir)
    resp = await _invoke_tool(toolkit, "read_travel_doc", {"filename": "leak.md"})
    assert resp.state == ToolResultState.ERROR
    payload = json.loads(_extract_result_text(resp))
    assert payload["ok"] is False
    assert "thư mục dữ liệu" in payload["error"].lower()


@pytest.mark.asyncio
async def test_read_travel_doc_blocks_null_byte():
    toolkit = build_travel_toolkit(DATA_DIR)
    resp = await _invoke_tool(
        toolkit, "read_travel_doc", {"filename": "preferences.md\x00.txt"}
    )
    assert resp.state == ToolResultState.ERROR
    payload = json.loads(_extract_result_text(resp))
    assert payload["ok"] is False
    assert payload["error"]


@pytest.mark.asyncio
async def test_read_travel_doc_handles_non_utf8_file(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    bad_file = data_dir / "binary.md"
    bad_file.write_bytes(b"\x80\x81\xff")

    toolkit = build_travel_toolkit(data_dir)
    resp = await _invoke_tool(toolkit, "read_travel_doc", {"filename": "binary.md"})
    assert resp.state == ToolResultState.ERROR
    payload = json.loads(_extract_result_text(resp))
    assert payload["ok"] is False
    assert "utf-8" in payload["error"].lower()


def test_main_console_awaits_launch_console(monkeypatch: pytest.MonkeyPatch):
    sentinel_agent = object()
    called_with: list[object] = []

    def _fake_create_agent(*, max_iters: int = 8):
        assert max_iters == 5
        return sentinel_agent

    async def _fake_launch_console(agent):
        called_with.append(agent)

    monkeypatch.setattr(ch01_main, "create_travel_agent", _fake_create_agent)
    monkeypatch.setattr(ch01_main, "launch_console", _fake_launch_console)
    monkeypatch.setattr(sys, "argv", ["travel_assistant", "--console", "--max-iters", "5"])

    ch01_main.main()
    assert called_with == [sentinel_agent]


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_main_rejects_non_positive_max_iters(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_value: str,
):
    monkeypatch.setattr(sys, "argv", ["travel_assistant", "--max-iters", bad_value])
    with pytest.raises(SystemExit) as exc_info:
        ch01_main.main()
    assert exc_info.value.code == 2
    assert ">= 1" in capsys.readouterr().err


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_trace_inspector_rejects_non_positive_max_iters(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_value: str,
):
    monkeypatch.setattr(sys, "argv", ["trace_inspector", "--max-iters", bad_value])
    with pytest.raises(SystemExit) as exc_info:
        trace_inspector.main()
    assert exc_info.value.code == 2
    assert ">= 1" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_search_stays_filters_correctly():
    toolkit = build_travel_toolkit(DATA_DIR)
    resp = await _invoke_tool(
        toolkit,
        "search_stays",
        {
            "area": "Hồ Tuyền Lâm",
            "max_price_per_night": 700000,
            "quiet_only": True,
        },
    )
    assert resp.state == ToolResultState.SUCCESS
    payload = json.loads(_extract_result_text(resp))
    assert payload["simulated"] is True
    assert payload["count"] == 0
    assert payload["stays"] == []

    resp_open = await _invoke_tool(
        toolkit,
        "search_stays",
        {"max_price_per_night": 700000, "quiet_only": True},
    )
    assert resp_open.state == ToolResultState.SUCCESS
    open_payload = json.loads(_extract_result_text(resp_open))
    assert open_payload["count"] >= 1
    assert all(s["price_per_night"] <= 700000 for s in open_payload["stays"])
    assert all(s["quiet"] is True for s in open_payload["stays"])


@pytest.mark.asyncio
async def test_estimate_budget_computes_totals_and_validates_inputs():
    toolkit = build_travel_toolkit(DATA_DIR)
    resp = await _invoke_tool(
        toolkit,
        "estimate_budget",
        {
            "nightly_rate": 650000,
            "nights": 2,
            "daily_food": 350000,
            "days": 3,
            "local_transport": 600000,
            "tickets": 400000,
            "budget_limit": 4500000,
        },
    )
    assert resp.state == ToolResultState.SUCCESS
    payload = json.loads(_extract_result_text(resp))
    assert payload["stay_cost"] == 1300000
    assert payload["food_cost"] == 1050000
    assert payload["total_cost"] == 3350000
    assert payload["within_budget"] is True
    assert payload["delta_vnd"] == 1150000

    bad_resp = await _invoke_tool(
        toolkit,
        "estimate_budget",
        {
            "nightly_rate": -100000,
            "nights": 2,
            "daily_food": 300000,
            "days": 3,
            "local_transport": 200000,
            "tickets": 100000,
            "budget_limit": 4500000,
        },
    )
    assert bad_resp.state == ToolResultState.ERROR
    bad_payload = json.loads(_extract_result_text(bad_resp))
    assert bad_payload["ok"] is False


@pytest.mark.asyncio
async def test_create_travel_agent_wires_react_config_and_state():
    dummy_model = _DummyChatModel(
        credential=DeepSeekCredential(api_key=SecretStr("offline-dummy")),
        model="dummy-offline",
        parameters=None,
    )
    agent = create_travel_agent(data_dir=DATA_DIR, max_iters=6, model=dummy_model)
    assert isinstance(agent, Agent)
    assert agent.name == "TravelAssistant"
    assert agent.react_config.max_iters == 6
    schemas = await agent.toolkit.get_tool_schemas()
    assert {s["function"]["name"] for s in schemas} == {
        "read_travel_doc",
        "search_stays",
        "estimate_budget",
    }
    assert agent.state.context == []


def test_format_event_line_handles_core_lifecycle_events():
    assert "REPLY_START" in format_event_line(
        ReplyStartEvent(
            session_id="s1", reply_id="r1", name="TravelAssistant", role="assistant"
        )
    )
    assert "MODEL_CALL_START" in format_event_line(
        ModelCallStartEvent(reply_id="r1", model_name="deepseek-chat")
    )
    end_line = format_event_line(
        ModelCallEndEvent(
            reply_id="r1",
            input_tokens=500,
            output_tokens=120,
            cache_input_tokens=320,
            finished_reason=FinishedReason.COMPLETED,
        )
    )
    assert "in=500" in end_line and "out=120" in end_line and "cache_hit=320" in end_line
    assert "reason=completed" in end_line
    assert "read_travel_doc" in format_event_line(
        ToolCallStartEvent(
            reply_id="r1", tool_call_id="tc1", tool_call_name="read_travel_doc"
        )
    )
    assert "success" in format_event_line(
        ToolResultEndEvent(
            reply_id="r1", tool_call_id="tc1", state=ToolResultState.SUCCESS
        )
    )
    assert "completed" in format_event_line(
        ReplyEndEvent(
            session_id="s1",
            reply_id="r1",
            finished_reason=ReplyFinishedReason.COMPLETED,
        )
    )
    assert EventType.REPLY_START.value == "REPLY_START"
