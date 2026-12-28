"""Lab 2-1: Kiểm chứng schema (`ParamsBase`) vs điều kiện thực thi (`version_conflict`).

Chạy offline (0 token):
    uv run python -m chapter02.labs.lab2_1_validation
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from agentscope.message import ToolCallBlock
from agentscope.state import AgentState
from agentscope.tool import ToolResponse

from chapter02.travel_assistant.harness import (
    DEFAULT_DATA_DIR,
    DEFAULT_SKILLS_DIR,
    build_harness_toolkit,
)


async def _call_json(toolkit, state: AgentState, call_id: str, name: str, args: dict) -> dict:
    call = ToolCallBlock(id=call_id, name=name, input=json.dumps(args, ensure_ascii=False))
    response: ToolResponse | None = None
    async for item in toolkit.call_tool(call, state):
        if isinstance(item, ToolResponse):
            response = item
    assert response is not None
    return json.loads(response.content[0].text)


async def run_lab() -> dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="ch02_lab2_1_") as tmp:
        plan_dir = Path(tmp)
        toolkit = build_harness_toolkit(
            skills_dir=DEFAULT_SKILLS_DIR,
            data_dir=DEFAULT_DATA_DIR,
            plan_dir=plan_dir,
            include_groups=True,
        )
        state = AgentState(session_id="lab-2-1")

        # 1. Tham số hợp lệ về mặt chuỗi nhưng vi phạm phạm vi đường dẫn
        bad_path = await _call_json(
            toolkit, state, "c1", "read_travel_doc", {"filename": "../.env"}
        )
        # 2. Thiếu trường bắt buộc (expected_version) -> RecoveryToolMiddleware bắt ValidationError
        missing_field = await _call_json(
            toolkit, state, "c2", "save_plan", {"name": "itinerary.md", "text": "# Nháp\n"}
        )
        # 3. Đọc lần đầu -> version='missing' rồi lưu bản v1
        snap0 = await _call_json(toolkit, state, "c3", "read_plan", {"name": "itinerary.md"})
        v1 = await _call_json(
            toolkit,
            state,
            "c4",
            "save_plan",
            {
                "name": "itinerary.md",
                "text": "# Đà Lạt 3N2Đ (v1)\n- Ngày 1: Hồ Tuyền Lâm\n",
                "expected_version": snap0["version"],
            },
        )
        # 4. Ghi đè bằng expected_version cũ ('missing') -> version_conflict, file không bị sửa
        conflict = await _call_json(
            toolkit,
            state,
            "c5",
            "save_plan",
            {
                "name": "itinerary.md",
                "text": "# Bản cũ ghi đè mù\n",
                "expected_version": "missing",
            },
        )
        # 5. Đọc lại bản mới nhất rồi hợp nhất thành v2
        snap1 = await _call_json(toolkit, state, "c6", "read_plan", {"name": "itinerary.md"})
        merged_text = snap1["content"] + "- Ngày 3: Rời trung tâm trước 16:00\n"
        v2 = await _call_json(
            toolkit,
            state,
            "c7",
            "save_plan",
            {
                "name": "itinerary.md",
                "text": merged_text,
                "expected_version": snap1["version"],
            },
        )
        snap2 = await _call_json(toolkit, state, "c8", "read_plan", {"name": "itinerary.md"})

        return {
            "bad_path": bad_path,
            "missing_field": missing_field,
            "v1": v1,
            "conflict": conflict,
            "v2": v2,
            "final_snapshot": snap2,
        }


def main() -> None:
    results = asyncio.run(run_lab())
    print("=== Lab 2-1: Schema validation vs Runtime conditions ===")
    for step, data in results.items():
        print(f"\n[{step}] {json.dumps(data, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
