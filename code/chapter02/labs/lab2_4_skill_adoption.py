"""Lab 2-4: Progressive disclosure với `LocalSkillLoader` và công cụ native `Skill`.

Chạy offline (0 token):
    uv run python -m chapter02.labs.lab2_4_skill_adoption
Chạy kèm DeepSeek (live):
    uv run python -m chapter02.labs.lab2_4_skill_adoption --live
"""

from __future__ import annotations

import argparse
import asyncio
import json

from agentscope.message import ToolCallBlock, UserMsg
from agentscope.state import AgentState
from agentscope.tool import ToolResponse

from chapter02.travel_assistant.harness import (
    DEFAULT_DATA_DIR,
    DEFAULT_SKILLS_DIR,
    build_harness_toolkit,
)
from chapter02.travel_assistant.main import create_harness_agent
from shared.trace_view import collect_agent_trace, format_trace_markdown


async def inspect_skill_loading() -> dict[str, object]:
    toolkit = build_harness_toolkit(
        skills_dir=DEFAULT_SKILLS_DIR,
        data_dir=DEFAULT_DATA_DIR,
        include_groups=True,
    )
    summary_prompt = await toolkit.get_skill_instructions([])
    state = AgentState(session_id="lab-2-4")
    skill_call = ToolCallBlock(
        id="call_skill_1",
        name="Skill",
        input=json.dumps({"skill": "budget-audit"}),
    )
    resp: ToolResponse | None = None
    async for item in toolkit.call_tool(skill_call, state):
        if isinstance(item, ToolResponse):
            resp = item
    assert resp is not None
    full_body = resp.content[0].text
    return {
        "summary_prompt_chars": len(summary_prompt or ""),
        "summary_prompt": summary_prompt,
        "loaded_budget_audit_chars": len(full_body),
        "loaded_budget_audit_preview": full_body[:240],
    }


async def run_live_skill_adoption() -> None:
    agent = create_harness_agent(include_groups=True, max_iters=10)
    prompt = (
        "Hãy dùng công cụ Skill để nạp 'budget-audit', đọc constraints.md, rồi kiểm toán "
        "dự toán cho phương án: phòng 980.000 VND/đêm x 2 đêm, ăn uống 400.000 VND/ngày x 3 ngày, "
        "di chuyển 600.000 VND, vé 300.000 VND, trần ngân sách 4.500.000 VND. "
        "Nêu rõ quỹ dự phòng có đạt tối thiểu 10% theo hướng dẫn hay không."
    )
    summary = await collect_agent_trace(agent, UserMsg(name="user", content=prompt))
    print(format_trace_markdown(summary, title="Lab 2-4 Live: Skill Adoption (budget-audit)"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2-4: Progressive disclosure với SKILL.md.")
    parser.add_argument("--live", action="store_true", help="Chạy kiểm chứng live với DeepSeek.")
    args = parser.parse_args()

    info = asyncio.run(inspect_skill_loading())
    print("=== Lab 2-4: Progressive Skill Loading ===")
    print(f"Summary prompt length: {info['summary_prompt_chars']} ký tự")
    print(info["summary_prompt"])
    print(f"\nLoaded `budget-audit` body length: {info['loaded_budget_audit_chars']} ký tự")
    print(info["loaded_budget_audit_preview"] + "...")

    if args.live:
        asyncio.run(run_live_skill_adoption())


if __name__ == "__main__":
    main()
