"""Lab 10-3: So sánh max_concurrency=1 vs 2, cô lập lỗi và TaskCreate/TaskUpdate trên AgentState."""

from __future__ import annotations

import asyncio
import json
import time

from agentscope.state import AgentState
from agentscope.tool import TaskCreate, TaskUpdate

from chapter10.workbench.sandbox import DEFAULT_OUTPUTS_DIR
from chapter10.workbench.scheduler import run_concurrent_tasks


def _make_job(name: str, duration_s: float, *, fail: bool = False):
    async def _job() -> dict[str, object]:
        await asyncio.sleep(duration_s)
        if fail:
            raise RuntimeError(f"Simulated transient failure in {name}")
        return {"job": name, "duration_s": duration_s}

    return _job


async def _demo_task_tools() -> list[dict[str, str]]:
    """Dùng trực tiếp `TaskCreate` và `TaskUpdate` của AgentScope 2.0.13 trên `AgentState`."""
    state = AgentState(session_id="scheduler-plan-demo")
    creator = TaskCreate()
    updater = TaskUpdate()

    await creator.call(
        _agent_state=state,
        subject="Tổng hợp orders.csv ngày thường",
        description="Tính tổng đơn đã thanh toán bằng Decimal.",
    )
    await creator.call(
        _agent_state=state,
        subject="Sửa lỗi validate form đặt chỗ",
        description="Chặn gửi form khi bỏ trống email.",
    )
    await updater.call(_agent_state=state, task_id="1", status="completed")
    await updater.call(_agent_state=state, task_id="2", status="in_progress")

    return [
        {"id": t.id, "subject": t.subject, "state": str(t.state)}
        for t in state.tasks_context.tasks
    ]


async def run_lab() -> dict[str, object]:
    """Đo thời gian chờ hàng đợi ở 1 slot vs 2 slot và kiểm tra cô lập lỗi."""
    batch = [
        ("weekday_revenue", _make_job("weekday_revenue", 0.08)),
        ("booking_bugfix", _make_job("booking_bugfix", 0.08)),
        ("weekend_revenue", _make_job("weekend_revenue", 0.08)),
    ]

    t0 = time.perf_counter()
    res_1 = await run_concurrent_tasks(batch, max_concurrency=1)
    wall_1_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    res_2 = await run_concurrent_tasks(batch, max_concurrency=2)
    wall_2_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    isolation_batch = [
        ("ok_1", _make_job("ok_1", 0.04)),
        ("broken", _make_job("broken", 0.04, fail=True)),
        ("ok_2", _make_job("ok_2", 0.04)),
        ("ok_3", _make_job("ok_3", 0.04)),
    ]
    res_iso = await run_concurrent_tasks(isolation_batch, max_concurrency=2)
    agent_tasks = await _demo_task_tools()

    report: dict[str, object] = {
        "max_concurrency_1": {"wall_ms": wall_1_ms, "tasks": res_1},
        "max_concurrency_2": {"wall_ms": wall_2_ms, "tasks": res_2},
        "failure_isolation": {
            k: {"status": v["status"], "error": v["error"]} for k, v in res_iso.items()
        },
        "agent_state_tasks": agent_tasks,
    }
    out_path = DEFAULT_OUTPUTS_DIR / "lab10_3_scheduler.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_lab()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
