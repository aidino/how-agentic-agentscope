"""Lab 2-5: So sánh hiển thị toàn bộ công cụ vs bật/tắt nhóm bằng `ToolGroup` + `ResetTools`.

Chạy offline (0 token):
    uv run python -m chapter02.labs.lab2_5_tool_visibility
Chạy kèm DeepSeek (live):
    uv run python -m chapter02.labs.lab2_5_tool_visibility --live
"""

from __future__ import annotations

import argparse
import asyncio
import json

from agentscope.message import UserMsg

from chapter02.travel_assistant.harness import (
    DEFAULT_DATA_DIR,
    DEFAULT_SKILLS_DIR,
    build_harness_toolkit,
    estimate_schema_tokens,
)
from chapter02.travel_assistant.main import create_harness_agent
from shared.trace_view import collect_agent_trace, format_trace_markdown


async def measure_schema_overhead() -> dict[str, dict[str, object]]:
    full_toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        include_groups=False,
    )
    grouped_toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        include_groups=True,
    )

    full_schemas = await full_toolkit.get_tool_schemas(groups=[])
    basic_only = await grouped_toolkit.get_tool_schemas(groups=[])
    with_extras = await grouped_toolkit.get_tool_schemas(groups=["trip_extras"])
    with_all_groups = await grouped_toolkit.get_tool_schemas(groups=["trip_extras", "booking"])

    def _pack(schemas: list[dict]) -> dict[str, object]:
        return {
            "tool_count": len(schemas),
            "tools": [s["function"]["name"] for s in schemas],
            "schema_tokens_cl100k": estimate_schema_tokens(schemas),
        }

    return {
        "full_catalog_no_groups": _pack(full_schemas),
        "grouped_initial_basic_only": _pack(basic_only),
        "grouped_after_trip_extras": _pack(with_extras),
        "grouped_after_all_groups": _pack(with_all_groups),
    }


async def run_live_comparison() -> None:
    prompt = (
        "Tôi cần gợi ý 1 quán cà phê yên tĩnh trong nhà ở Đà Lạt để trú mưa chiều "
        "và phương án di chuyển từ sân bay Liên Khương về trung tâm. Trả lời thật ngắn gọn."
    )
    full_agent = create_harness_agent(include_groups=False, max_iters=8, max_tokens=600)
    full_trace = await collect_agent_trace(full_agent, UserMsg(name="user", content=prompt))
    print(format_trace_markdown(full_trace, title="Lab 2-5 Live A: Full Catalog"))

    grouped_agent = create_harness_agent(include_groups=True, max_iters=8, max_tokens=600)
    grouped_trace = await collect_agent_trace(grouped_agent, UserMsg(name="user", content=prompt))
    print("\n" + format_trace_markdown(grouped_trace, title="Lab 2-5 Live B: Grouped (ResetTools)"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2-5: ToolGroup visibility & schema tokens.")
    parser.add_argument("--live", action="store_true", help="So sánh trực tiếp trên DeepSeek.")
    args = parser.parse_args()

    stats = asyncio.run(measure_schema_overhead())
    print("=== Lab 2-5: Schema Token Overhead (cl100k_base) ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.live:
        asyncio.run(run_live_comparison())


if __name__ == "__main__":
    main()
