"""Lab 2-2: Khôi phục lỗi, kết quả chưa rõ (unknown outcome) và `idempotency_key`.

Chạy offline (0 token):
    uv run python -m chapter02.labs.lab2_2_error_recovery
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from agentscope.message import ToolCallBlock
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolResponse

from chapter02.travel_assistant.harness import (
    DEFAULT_DATA_DIR,
    DEFAULT_SKILLS_DIR,
    RecoveryToolMiddleware,
    SavePlanTool,
    build_harness_toolkit,
)


async def run_lab() -> dict[str, dict]:
    middleware = RecoveryToolMiddleware()

    with tempfile.TemporaryDirectory(prefix="ch02_lab2_2_") as tmp:
        plan_dir = Path(tmp)
        save_tool = SavePlanTool(plan_dir=plan_dir, middlewares=[middleware])

        # Mô phỏng lỗi mất phản hồi SAU khi đã ghi file (write committed, response lost)
        async def flaky_save_after_write(**kwargs):
            stream = await save_tool(**kwargs)
            async for _chunk in stream:
                pass
            raise TimeoutError("Mất kết nối mạng ngay sau khi máy chủ đã ghi xong file!")

        flaky_after = FunctionTool(
            flaky_save_after_write,
            name="flaky_save_after_write",
            is_read_only=False,
            middlewares=[middleware],
        )
        chunks_after = [
            c
            async for c in await flaky_after(
                name="itinerary.md",
                text="# Đã ghi nhưng mất phản hồi\n",
                expected_version="missing",
            )
        ]
        lost_response_result = json.loads(chunks_after[-1].content[0].text)
        file_actually_exists = (plan_dir / "itinerary.md").is_file()

        # Mô phỏng lỗi TRƯỚC khi ghi file (request never arrived)
        async def flaky_save_before_write(**kwargs):
            raise ConnectionError("Không kết nối được tới máy chủ lưu trữ.")

        flaky_before = FunctionTool(
            flaky_save_before_write,
            name="flaky_save_before_write",
            is_read_only=False,
            middlewares=[middleware],
        )
        chunks_before = [
            c
            async for c in await flaky_before(
                name="never_saved.md",
                text="# Chưa ghi\n",
                expected_version="missing",
            )
        ]
        never_reached_result = json.loads(chunks_before[-1].content[0].text)
        missing_file_exists = (plan_dir / "never_saved.md").is_file()

        # Mô phỏng retry đặt phòng với cùng idempotency_key
        toolkit = build_harness_toolkit(
            skills_dir=DEFAULT_SKILLS_DIR,
            data_dir=DEFAULT_DATA_DIR,
            plan_dir=plan_dir,
            include_groups=False,
        )
        state = AgentState(session_id="lab-2-2")
        booking_input = json.dumps(
            {
                "stay_id": "stay-p4-moc",
                "nights": 2,
                "guest_name": "Lan",
                "idempotency_key": "dalat-trip-2026-01",
            }
        )
        responses: list[dict] = []
        for idx in (1, 2):
            call = ToolCallBlock(id=f"book_{idx}", name="book_stay_simulated", input=booking_input)
            resp: ToolResponse | None = None
            async for item in toolkit.call_tool(call, state):
                if isinstance(item, ToolResponse):
                    resp = item
            assert resp is not None
            responses.append(json.loads(resp.content[0].text))

        return {
            "lost_response_after_write": {
                "tool_feedback": lost_response_result,
                "file_actually_exists_on_disk": file_actually_exists,
            },
            "failed_before_write": {
                "tool_feedback": never_reached_result,
                "file_actually_exists_on_disk": missing_file_exists,
            },
            "idempotent_booking_first": responses[0],
            "idempotent_booking_retry": responses[1],
        }


def main() -> None:
    results = asyncio.run(run_lab())
    print("=== Lab 2-2: Unknown outcome, Read-back recovery & Idempotency ===")
    for step, data in results.items():
        print(f"\n[{step}] {json.dumps(data, ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
