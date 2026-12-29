"""Kiểm thử offline (0 token) cho Chương 2: Harness, Recovery, MCP, Skills, ToolGroup, Permission."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.message import ToolCallBlock, ToolResultState
from agentscope.permission import PermissionBehavior, PermissionMode
from agentscope.skill import LocalSkillLoader
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ParamsBase, ToolChunk, ToolResponse

from chapter02.mcp_weather_server import get_weather_forecast
from chapter02.travel_assistant.harness import (
    DEFAULT_DATA_DIR,
    DEFAULT_SKILLS_DIR,
    LookupMuseumsTool,
    ReadPlanTool,
    RecoveryToolMiddleware,
    SavePlanTool,
    build_harness_toolkit,
    build_permission_engine,
    estimate_schema_tokens,
)

MCP_SERVER_SCRIPT = Path(__file__).resolve().parents[1] / "mcp_weather_server.py"


class _BrokenParams(ParamsBase):
    destination: str
    nights: int


def _extract_payload(response: ToolResponse) -> dict:
    assert response.content, "ToolResponse không được rỗng."
    return json.loads(response.content[0].text)


async def test_malformed_tool_input_and_error_recovery(tmp_path: Path) -> None:
    """RecoveryToolMiddleware bắt sạch sai kiểu/thiếu trường và runtime exception."""

    def validated_planner(destination: str, nights: int) -> ToolChunk:
        """Lập kế hoạch ngắn với tham số bắt buộc."""
        params = _BrokenParams.model_validate({"destination": destination, "nights": nights})
        if params.nights <= 0:
            raise ValueError("nights phải lớn hơn 0.")
        return ToolChunk(
            content=[],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    def crashing_tool(reason: str) -> ToolChunk:
        """Công cụ cố tình ném lỗi runtime để kiểm tra phục hồi."""
        raise RuntimeError(f"Mất kết nối tới dịch vụ mô phỏng: {reason}")

    middleware = RecoveryToolMiddleware()
    t_validate = FunctionTool(
        validated_planner,
        name="validated_planner",
        is_read_only=True,
        middlewares=[middleware],
    )
    t_crash = FunctionTool(
        crashing_tool,
        name="crashing_tool",
        is_read_only=True,
        middlewares=[middleware],
    )

    # 1) Sai kiểu / thiếu trường trực tiếp qua middleware + tool
    bad_stream = await t_validate(nights="ba")
    chunks_bad = [chunk async for chunk in bad_stream]
    assert chunks_bad[-1].state == ToolResultState.ERROR
    bad_payload = json.loads(chunks_bad[-1].content[0].text)
    assert bad_payload["ok"] is False
    assert bad_payload["error_type"] in {"type_error", "validation_error"}
    assert bad_payload["tool_name"] == "validated_planner"
    assert bad_payload["hint"]

    # 2) Sai điều kiện nghiệp vụ (ValueError)
    val_stream = await t_validate(destination="Đà Lạt", nights=0)
    chunks_val = [chunk async for chunk in val_stream]
    assert chunks_val[-1].state == ToolResultState.ERROR
    val_payload = json.loads(chunks_val[-1].content[0].text)
    assert val_payload["ok"] is False
    assert val_payload["error_type"] == "value_error"
    assert "nights" in val_payload["message"]
    assert val_payload["hint"]

    # 3) Ngoại lệ runtime không làm sập loop và không rò rỉ stack trace
    crash_stream = await t_crash(reason="timeout")
    chunks_crash = [chunk async for chunk in crash_stream]
    assert chunks_crash[-1].state == ToolResultState.ERROR
    crash_payload = json.loads(chunks_crash[-1].content[0].text)
    assert crash_payload["ok"] is False
    assert crash_payload["error_type"] == "runtime_error"
    assert "Traceback" not in crash_payload["message"]
    assert crash_payload["hint"]

    # 4) Đi xuyên qua Toolkit.call_tool để chắc chắn loop nhận ToolResponse ERROR sạch
    toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        plan_dir=tmp_path,
        include_groups=True,
    )
    state = AgentState(session_id="test-recovery")
    call = ToolCallBlock(
        id="call_bad_budget",
        name="estimate_budget",
        input=json.dumps(
            {
                "nightly_rate": -100,
                "nights": 2,
                "daily_food": 300_000,
                "days": 3,
                "local_transport": 500_000,
                "tickets": 200_000,
            }
        ),
    )
    final_response: ToolResponse | None = None
    async for item in toolkit.call_tool(call, state):
        if isinstance(item, ToolResponse):
            final_response = item
    assert final_response is not None
    assert final_response.state == ToolResultState.ERROR
    payload = _extract_payload(final_response)
    assert payload["ok"] is False
    assert payload["hint"]


async def test_local_skill_loader_discovers_skills() -> None:
    """LocalSkillLoader phát hiện đúng 2 SKILL.md (vietnam-itinerary, budget-audit)."""
    loader = LocalSkillLoader(directory=str(DEFAULT_SKILLS_DIR), scan_subdir=True)
    skills = await loader.list_skills()
    by_name = {skill.name: skill for skill in skills}
    assert set(by_name.keys()) == {"vietnam-itinerary", "budget-audit"}
    assert by_name["vietnam-itinerary"].description.strip()
    assert by_name["budget-audit"].description.strip()
    assert by_name["vietnam-itinerary"].markdown.strip()
    assert by_name["budget-audit"].markdown.strip()

    toolkit = build_harness_toolkit(skills_dir=DEFAULT_SKILLS_DIR, include_groups=True)
    instructions = await toolkit.get_skill_instructions([])
    assert instructions is not None
    assert "vietnam-itinerary" in instructions
    assert "budget-audit" in instructions


async def test_tool_group_visibility_toggle(tmp_path: Path) -> None:
    """Bật/tắt ToolGroup làm thay đổi danh sách schema tool và số token ước lượng."""
    toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        plan_dir=tmp_path,
        include_groups=True,
    )
    schemas_basic = await toolkit.get_tool_schemas(groups=[])
    names_basic = {schema["function"]["name"] for schema in schemas_basic}
    assert "read_travel_doc" in names_basic
    assert "reset_tools" in names_basic
    assert "Skill" in names_basic
    assert "book_stay_simulated" not in names_basic
    assert "lookup_local_cafes" not in names_basic

    schemas_expanded = await toolkit.get_tool_schemas(groups=["trip_extras", "booking"])
    names_expanded = {schema["function"]["name"] for schema in schemas_expanded}
    assert "book_stay_simulated" in names_expanded
    assert "lookup_local_cafes" in names_expanded
    assert len(schemas_expanded) > len(schemas_basic)
    assert estimate_schema_tokens(schemas_expanded) > estimate_schema_tokens(schemas_basic)

    # Gọi reset_tools qua Toolkit để xác minh thay đổi state.tool_context.activated_groups
    state = AgentState(session_id="test-groups")
    reset_call = ToolCallBlock(
        id="call_reset_1",
        name="reset_tools",
        input=json.dumps({"trip_extras": True, "booking": False}),
    )
    resp = None
    async for item in toolkit.call_tool(reset_call, state):
        if isinstance(item, ToolResponse):
            resp = item
    assert resp is not None and resp.state == ToolResultState.SUCCESS
    assert state.tool_context.activated_groups == ["trip_extras"]

    # Gọi tool thuộc nhóm chưa bật phải báo ToolGroupInactiveError kèm gợi ý reset_tools
    inactive_call = ToolCallBlock(
        id="call_book_inactive",
        name="book_stay_simulated",
        input=json.dumps(
            {
                "stay_id": "stay-p4-moc",
                "nights": 2,
                "guest_name": "An",
                "idempotency_key": "idem-001",
            }
        ),
    )
    inactive_resp = None
    async for item in toolkit.call_tool(inactive_call, state):
        if isinstance(item, ToolResponse):
            inactive_resp = item
    assert inactive_resp is not None and inactive_resp.state == ToolResultState.ERROR
    assert "ToolGroupInactiveError" in inactive_resp.content[0].text


async def test_permission_engine_blocks_booking_without_confirm(tmp_path: Path) -> None:
    """PermissionEngine cho phép tool read-only và chặn/hỏi xác nhận tool đặt vé ghi dữ liệu."""
    toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        plan_dir=tmp_path,
        include_groups=False,
    )
    read_tool = await toolkit.get_tool("read_travel_doc")
    book_tool = await toolkit.get_tool("book_stay_simulated")
    assert read_tool is not None and book_tool is not None

    # Chế độ DEFAULT: read-only được ALLOW, đặt vé phải ASK
    default_engine = build_permission_engine(auto_approve_readonly=True)
    read_decision = await default_engine.check_permission(read_tool, {"filename": "preferences.md"})
    book_decision = await default_engine.check_permission(
        book_tool,
        {
            "stay_id": "stay-p4-moc",
            "nights": 2,
            "guest_name": "An",
            "idempotency_key": "idem-002",
        },
    )
    assert read_decision.behavior == PermissionBehavior.ALLOW
    assert book_decision.behavior == PermissionBehavior.ASK

    # Chế độ DONT_ASK (không có người xác nhận): ASK chuyển thành DENY
    unattended_engine = build_permission_engine(
        auto_approve_readonly=True,
        mode=PermissionMode.DONT_ASK,
    )
    unattended_read = await unattended_engine.check_permission(read_tool, {"filename": "preferences.md"})
    unattended_book = await unattended_engine.check_permission(
        book_tool,
        {
            "stay_id": "stay-p4-moc",
            "nights": 2,
            "guest_name": "An",
            "idempotency_key": "idem-003",
        },
    )
    assert unattended_read.behavior == PermissionBehavior.ALLOW
    assert unattended_book.behavior == PermissionBehavior.DENY


async def test_stdio_mcp_weather_server_handshake() -> None:
    """MCPClient + StdioMCPConfig kết nối mcp_weather_server.py và gọi tool thời tiết cục bộ."""
    untrusted_client = MCPClient(
        name="dalat_weather",
        is_stateful=True,
        trust_annotations=False,
        mcp_config=StdioMCPConfig(
            command=sys.executable,
            args=[str(MCP_SERVER_SCRIPT)],
        ),
    )
    await untrusted_client.connect()
    try:
        tools = await untrusted_client.list_tools()
        by_name = {tool.name: tool for tool in tools}
        assert "mcp__dalat_weather__get_weather_forecast" in by_name

        weather_tool = by_name["mcp__dalat_weather__get_weather_forecast"]
        # Do trust_annotations=False, readOnlyHint tự khai báo từ server KHÔNG được tin tự động.
        assert weather_tool.is_read_only is False

        engine = build_permission_engine(auto_approve_readonly=True)
        decision_untrusted = await engine.check_permission(
            weather_tool,
            {"city": "Đà Lạt", "days": 3},
        )
        assert decision_untrusted.behavior == PermissionBehavior.ASK

        trusted_engine = build_permission_engine(
            auto_approve_readonly=True,
            trusted_mcp_tools=("mcp__dalat_weather__get_weather_forecast",),
        )
        decision_trusted = await trusted_engine.check_permission(
            weather_tool,
            {"city": "Đà Lạt", "days": 3},
        )
        assert decision_trusted.behavior == PermissionBehavior.ALLOW

        chunk = await weather_tool(city="Đà Lạt", days=3)
        assert chunk.state != ToolResultState.ERROR
        payload = json.loads(chunk.content[0].text)
        assert payload["ok"] is True
        assert payload["simulated"] is True
        assert len(payload["daily_forecast"]) == 3
        assert "Đà Lạt" in payload["city"]
    finally:
        await untrusted_client.close()


async def test_optimistic_lock_and_idempotent_booking(tmp_path: Path) -> None:
    """SavePlanTool chặn ghi đè phiên bản cũ; book_stay_simulated khử trùng lặp theo idempotency_key."""
    save_tool = SavePlanTool(plan_dir=tmp_path, middlewares=[RecoveryToolMiddleware()])
    first = await save_tool(name="itinerary.md", text="# V1\n", expected_version="missing")
    first_chunks = [c async for c in first]
    first_data = json.loads(first_chunks[-1].content[0].text)
    assert first_data["ok"] is True
    v1 = first_data["version"]

    stale = await save_tool(name="itinerary.md", text="# Stale\n", expected_version="missing")
    stale_chunks = [c async for c in stale]
    stale_data = json.loads(stale_chunks[-1].content[0].text)
    assert stale_data["ok"] is False
    assert stale_data["error"] == "version_conflict"
    assert (tmp_path / "itinerary.md").read_text(encoding="utf-8") == "# V1\n"

    updated = await save_tool(name="itinerary.md", text="# V2\n", expected_version=v1)
    updated_chunks = [c async for c in updated]
    updated_data = json.loads(updated_chunks[-1].content[0].text)
    assert updated_data["ok"] is True
    assert updated_data["version"] != v1

    # Idempotency check cho tool đặt phòng mô phỏng
    toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        plan_dir=tmp_path,
        include_groups=False,
    )
    state = AgentState(session_id="test-idem")
    payload_args = json.dumps(
        {
            "stay_id": "stay-p4-moc",
            "nights": 2,
            "guest_name": "Minh",
            "idempotency_key": "req-dalat-001",
        }
    )
    r1 = None
    async for item in toolkit.call_tool(
        ToolCallBlock(id="c1", name="book_stay_simulated", input=payload_args), state
    ):
        if isinstance(item, ToolResponse):
            r1 = item
    r2 = None
    async for item in toolkit.call_tool(
        ToolCallBlock(id="c2", name="book_stay_simulated", input=payload_args), state
    ):
        if isinstance(item, ToolResponse):
            r2 = item
    assert r1 is not None and r2 is not None
    d1 = _extract_payload(r1)
    d2 = _extract_payload(r2)
    assert d1["ok"] is True and d2["ok"] is True
    assert d1["booking_id"] == d2["booking_id"]
    assert d1["deduplicated"] is False
    assert d2["deduplicated"] is True


async def test_default_plan_dir_is_gitignored_outputs() -> None:
    """plan_dir mặc định của build_harness_toolkit phải nằm trong code/chapter02/outputs/."""
    toolkit = build_harness_toolkit(skills_dir=DEFAULT_SKILLS_DIR, include_groups=True)
    read_plan_tool = await toolkit.get_tool("read_plan")
    save_plan_tool = await toolkit.get_tool("save_plan")
    assert read_plan_tool is not None and save_plan_tool is not None
    expected_dir = (DEFAULT_DATA_DIR.parent / "outputs" / "plans").resolve()
    assert read_plan_tool._plan_dir == expected_dir
    assert save_plan_tool._plan_dir == expected_dir


async def test_console_helper_wires_and_closes_mcp(monkeypatch) -> None:
    """`run_harness_console(use_mcp=True)` kết nối MCP, truyền vào agent và đóng sạch kể cả khi lỗi."""
    import pytest

    from chapter02.travel_assistant import main as ch02_main

    captured: dict[str, object] = {}
    sentinel_agent = object()
    real_create_client = ch02_main.create_weather_mcp_client

    def _spy_create_client(*, trust_annotations: bool = False) -> MCPClient:
        client = real_create_client(trust_annotations=trust_annotations)
        captured["client"] = client
        return client

    def _fake_create_harness_agent(**kwargs):
        captured["agent_kwargs"] = kwargs
        return sentinel_agent

    async def _fake_launch_console(agent) -> None:
        captured["console_agent"] = agent
        client: MCPClient = captured["client"]  # type: ignore[assignment]
        captured["connected_during_console"] = client.is_connected
        if captured.get("raise_in_console"):
            raise RuntimeError("simulated console abort")

    monkeypatch.setattr(ch02_main, "create_weather_mcp_client", _spy_create_client)
    monkeypatch.setattr(ch02_main, "create_harness_agent", _fake_create_harness_agent)
    monkeypatch.setattr(ch02_main, "launch_console", _fake_launch_console)

    # 1) Luồng thành công: MCP đang kết nối trong launch_console và đóng sạch sau đó
    await ch02_main.run_harness_console(use_mcp=True, include_groups=False)
    client_ok: MCPClient = captured["client"]  # type: ignore[assignment]
    agent_kwargs = captured["agent_kwargs"]  # type: ignore[assignment]
    assert captured["console_agent"] is sentinel_agent
    assert captured["connected_during_console"] is True
    assert agent_kwargs["mcp_clients"] == [client_ok]
    assert "mcp__dalat_weather__get_weather_forecast" in agent_kwargs["trusted_mcp_tools"]
    assert "mcp__dalat_weather__get_packing_checklist" in agent_kwargs["trusted_mcp_tools"]
    assert agent_kwargs["include_groups"] is False
    assert client_ok.is_connected is False

    # 2) Luồng lỗi: launch_console ném exception vẫn phải đóng MCP client trong finally
    captured["raise_in_console"] = True
    with pytest.raises(RuntimeError, match="simulated console abort"):
        await ch02_main.run_harness_console(use_mcp=True)
    client_err: MCPClient = captured["client"]  # type: ignore[assignment]
    assert client_err.is_connected is False


async def test_plan_tools_reject_directory_null_byte_and_bad_utf8(tmp_path: Path) -> None:
    """ReadPlanTool/SavePlanTool từ chối thư mục ('.'), null byte ('\\x00') và bắt lỗi UTF-8."""
    middlewares = [RecoveryToolMiddleware()]
    read_tool = ReadPlanTool(plan_dir=tmp_path, middlewares=middlewares)
    save_tool = SavePlanTool(plan_dir=tmp_path, middlewares=middlewares)
    (tmp_path / "subdir").mkdir()

    for bad_name in (".", "subdir", "bad\x00name.md"):
        r_chunks = [c async for c in await read_tool(name=bad_name)]
        r_data = json.loads(r_chunks[-1].content[0].text)
        assert r_chunks[-1].state == ToolResultState.ERROR
        assert r_data["ok"] is False
        assert r_data["error"] == "path_rejected"

        s_chunks = [
            c
            async for c in await save_tool(
                name=bad_name,
                text="# Test\n",
                expected_version="missing",
            )
        ]
        s_data = json.loads(s_chunks[-1].content[0].text)
        assert s_chunks[-1].state == ToolResultState.ERROR
        assert s_data["ok"] is False
        assert s_data["error"] == "path_rejected"

    bad_utf8 = tmp_path / "corrupt.md"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid")
    r_bad = [c async for c in await read_tool(name="corrupt.md")]
    r_bad_data = json.loads(r_bad[-1].content[0].text)
    assert r_bad[-1].state == ToolResultState.ERROR
    assert r_bad_data["error"] == "decode_error"

    s_bad = [
        c
        async for c in await save_tool(
            name="corrupt.md",
            text="# Repair\n",
            expected_version="missing",
        )
    ]
    s_bad_data = json.loads(s_bad[-1].content[0].text)
    assert s_bad[-1].state == ToolResultState.ERROR
    assert s_bad_data["error"] == "decode_error"


async def test_lookup_museums_filters_by_area_and_name() -> None:
    """LookupMuseumsTool gắn trường `area` và lọc theo cả `area` lẫn `name`."""
    tool = LookupMuseumsTool(middlewares=[RecoveryToolMiddleware()])

    all_chunks = [c async for c in await tool()]
    all_places = json.loads(all_chunks[-1].content[0].text)["places"]
    assert len(all_places) == 3
    assert all("area" in place and place["area"] for place in all_places)

    p4_chunks = [c async for c in await tool(area="Phường 4")]
    p4_places = json.loads(p4_chunks[-1].content[0].text)["places"]
    assert len(p4_places) == 1
    assert p4_places[0]["area"] == "Phường 4"
    assert "Dinh Bảo Đại" in p4_places[0]["name"]

    name_chunks = [c async for c in await tool(area="ga đà lạt")]
    name_places = json.loads(name_chunks[-1].content[0].text)["places"]
    assert len(name_places) == 1
    assert "Ga Đà Lạt" in name_places[0]["name"]


def test_weather_server_normalizes_city_and_reports_days_returned() -> None:
    """mcp_weather_server chấp nhận biến thể bỏ dấu/không khoảng trắng và trả `days_returned`."""
    for variant, expected_days in (
        ("Dalat", 3),
        ("Đà Lạt", 3),
        ("HaNoi", 3),
        ("Hà Nội", 2),
    ):
        res = get_weather_forecast(city=variant, days=expected_days)
        assert res["ok"] is True
        assert res["days_requested"] == expected_days
        assert res["days_returned"] == expected_days
        assert len(res["daily_forecast"]) == expected_days

    clamped = get_weather_forecast(city="Dalat", days=5)
    assert clamped["ok"] is True
    assert clamped["days_requested"] == 5
    assert clamped["days_returned"] == 3
    assert len(clamped["daily_forecast"]) == 3
