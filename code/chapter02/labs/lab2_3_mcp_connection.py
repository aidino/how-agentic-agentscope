"""Lab 2-3: Kết nối local StdIO MCP Server và so sánh `trust_annotations=True` vs `False`.

Chạy offline (0 token):
    uv run python -m chapter02.labs.lab2_3_mcp_connection
Chạy kèm DeepSeek (live):
    uv run python -m chapter02.labs.lab2_3_mcp_connection --live
"""

from __future__ import annotations

import argparse
import asyncio
import json

from agentscope.message import UserMsg
from agentscope.permission import PermissionBehavior

from chapter02.travel_assistant.harness import build_permission_engine
from chapter02.travel_assistant.main import create_harness_agent, create_weather_mcp_client
from shared.trace_view import collect_agent_trace, format_trace_markdown


async def run_handshake_comparison() -> dict[str, object]:
    # 1) Không tin annotation tự khai báo của MCP server (khuyến nghị production)
    untrusted_client = create_weather_mcp_client(trust_annotations=False)
    await untrusted_client.connect()
    try:
        untrusted_tools = {t.name: t for t in await untrusted_client.list_tools()}
        w_untrusted = untrusted_tools["mcp__dalat_weather__get_weather_forecast"]
        engine_default = build_permission_engine(auto_approve_readonly=True)
        decision_untrusted = await engine_default.check_permission(
            w_untrusted, {"city": "Đà Lạt", "days": 3}
        )
        engine_allowlist = build_permission_engine(
            auto_approve_readonly=True,
            trusted_mcp_tools=("mcp__dalat_weather__get_weather_forecast",),
        )
        decision_allowlisted = await engine_allowlist.check_permission(
            w_untrusted, {"city": "Đà Lạt", "days": 3}
        )
        chunk = await w_untrusted(city="Đà Lạt", days=3)
        forecast = json.loads(chunk.content[0].text)
    finally:
        await untrusted_client.close()

    # 2) Tin annotation tự khai báo (mặc định của MCPClient trong agentscope==2.0.13)
    trusted_client = create_weather_mcp_client(trust_annotations=True)
    await trusted_client.connect()
    try:
        trusted_tools = {t.name: t for t in await trusted_client.list_tools()}
        w_trusted = trusted_tools["mcp__dalat_weather__get_weather_forecast"]
        engine_default = build_permission_engine(auto_approve_readonly=True)
        decision_trusted_hint = await engine_default.check_permission(
            w_trusted, {"city": "Đà Lạt", "days": 3}
        )
    finally:
        await trusted_client.close()

    return {
        "tools_discovered": sorted(untrusted_tools.keys()),
        "trust_annotations_false": {
            "is_read_only": w_untrusted.is_read_only,
            "without_allowlist": decision_untrusted.behavior.value,
            "with_allowlist": decision_allowlisted.behavior.value,
        },
        "trust_annotations_true": {
            "is_read_only": w_trusted.is_read_only,
            "without_allowlist": decision_trusted_hint.behavior.value,
        },
        "sample_forecast": forecast,
    }


async def run_live_mcp_weather_plan() -> None:
    mcp_client = create_weather_mcp_client(trust_annotations=False)
    await mcp_client.connect()
    try:
        agent = create_harness_agent(
            include_groups=True,
            mcp_clients=[mcp_client],
            trusted_mcp_tools=(
                "mcp__dalat_weather__get_weather_forecast",
                "mcp__dalat_weather__get_packing_checklist",
            ),
            max_iters=10,
        )
        prompt = (
            "Hãy gọi công cụ MCP dự báo thời tiết Đà Lạt 3 ngày, kết hợp đọc preferences.md "
            "và điều chỉnh lịch trình để tránh hoạt động ngoài trời vào buổi chiều có nguy cơ mưa."
        )
        summary = await collect_agent_trace(agent, UserMsg(name="user", content=prompt))
        print(format_trace_markdown(summary, title="Lab 2-3 Live: MCP Weather Itinerary"))
    finally:
        await mcp_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2-3: StdIO MCP weather connection.")
    parser.add_argument("--live", action="store_true", help="Chạy kịch bản live với DeepSeek.")
    args = parser.parse_args()

    res = asyncio.run(run_handshake_comparison())
    print("=== Lab 2-3: StdIO MCP Handshake & trust_annotations ===")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    assert res["trust_annotations_false"]["without_allowlist"] == PermissionBehavior.ASK.value
    assert res["trust_annotations_true"]["without_allowlist"] == PermissionBehavior.ALLOW.value

    if args.live:
        asyncio.run(run_live_mcp_weather_plan())


if __name__ == "__main__":
    main()
