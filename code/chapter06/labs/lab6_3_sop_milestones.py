"""Lab 6-3: Chuỗi milestone `SOPEngine` và vòng phản biện `OpenJudge` Critic.

Chạy trực tiếp:
  uv run python -m chapter06.labs.lab6_3_sop_milestones
"""

from __future__ import annotations

import asyncio
from typing import Any

from agentscope.message import UserMsg
from agentscope.sop import SOP, SOPEngine, SOPPhase

from chapter06.studio.sop_workflow import MilestoneGateStep


async def run_sop_retry_demo() -> dict[str, Any]:
    """Minh họa milestone chặn ở lượt 1 (thiếu code) và chỉ cho qua ở lượt 2 sau khi bổ sung."""
    attempts = {"draft": 0, "publish": 0}

    def produce_draft(inputs: Any, state: Any) -> str:
        attempts["draft"] += 1
        if attempts["draft"] == 1:
            return "Bản nháp v1: Token bucket dùng bucket chứa token (CHƯA có code)."
        return (
            "Bản nháp v2:\n"
            "```python\n"
            "def try_acquire(tokens: float = 1.0) -> bool:\n"
            "    return tokens > 0\n"
            "```\n"
        )

    def check_draft(text: str) -> tuple[bool, str]:
        if "```python" not in text:
            return False, "Thiếu block mã Python minh họa (```python ... ```)."
        return True, "Có đoạn mã hợp lệ."

    def publish(inputs: Any, state: Any) -> str:
        attempts["publish"] += 1
        return f"Đã xuất bản sau khi nhận handover từ bước trước ({len(inputs)} msg)."

    engine = SOPEngine(
        SOP(
            name="demo-milestone-retry",
            steps=[
                MilestoneGateStep(
                    "Draft",
                    "Nộp bài nháp có code Python.",
                    producer=produce_draft,
                    checker=check_draft,
                    max_attempts=2,
                ),
                MilestoneGateStep(
                    "Publish",
                    "Xuất bản bài đã qua kiểm duyệt.",
                    producer=publish,
                    checker=lambda t: (True, "OK"),
                    max_attempts=1,
                ),
            ],
        )
    )
    trace_events: list[dict[str, Any]] = []
    async for evt in engine.reply_stream(UserMsg(name="user", content="Viết bài về token bucket.")):
        name = getattr(evt, "name", None)
        if name in ("SOP_STEP_STARTED", "SOP_STEP_ENDED"):
            trace_events.append({"event": name, **getattr(evt, "value", {})})

    return {
        "final_phase": engine.phase.value,
        "attempts": attempts,
        "draft_verifications": [v.model_dump(exclude={"created_at"}) for v in engine.state.steps[0].verifications],
        "events": trace_events,
    }


def main() -> None:
    res = asyncio.run(run_sop_retry_demo())
    print(f"[SOP DEMO] final_phase={res['final_phase']} attempts={res['attempts']}")
    for ev in res["events"]:
        print(" ", ev)
    for idx, v in enumerate(res["draft_verifications"], start=1):
        print(f"  verdict #{idx}: passed={v['passed']} | {v['message']}")


if __name__ == "__main__":
    main()
