"""Lab 10-4: Budget handoff note (4 biên) và kiểm tra FastAPI `create_app`."""

from __future__ import annotations

import asyncio
import json

import httpx

from chapter10.workbench.budget import (
    DurableBudget,
    build_handoff_note,
    compute_file_digest,
)
from chapter10.workbench.sandbox import DEFAULT_OUTPUTS_DIR
from chapter10.workbench.service_app import build_workbench_app


async def run_lab() -> dict[str, object]:
    """Kiểm tra 4 kịch bản ghi chú bàn giao khi dừng + smoke test FastAPI Agent Service."""
    root = DEFAULT_OUTPUTS_DIR / "lab10_4"
    root.mkdir(parents=True, exist_ok=True)

    draft = root / "index.html"
    draft.write_text("<h1>Sự kiện chiếu phim cuối tuần</h1>\n", encoding="utf-8")
    digest_v1 = compute_file_digest(draft)

    budget_exhausted = DurableBudget(task_id="web-budget-01", max_attempts=3, attempts_used=3)

    case_empty = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[],
        last_check=None,
        budget=budget_exhausted,
    )
    case_unchecked = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[draft],
        last_check=None,
        budget=budget_exhausted,
    )
    case_failed = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[draft],
        last_check={
            "passed": False,
            "detail": "Form cho phép gửi khi bỏ trống email",
            "file_digests": {"index.html": digest_v1},
        },
        budget=budget_exhausted,
    )

    # Sửa file sau khi kiểm tra đạt -> bản kiểm tra cũ phải bị đánh dấu lỗi thời
    draft.write_text("<h1>Sự kiện chiếu phim cuối tuần (đã sửa)</h1>\n", encoding="utf-8")
    case_stale = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[draft],
        last_check={
            "passed": True,
            "file_digests": {"index.html": digest_v1},
        },
        budget=budget_exhausted,
        unconfirmed_ops=["publish-webhook-01"],
    )

    # FastAPI service thông qua agentscope.app.create_app
    app = build_workbench_app(
        db_path=root / "service_lab.db",
        work_dir=root / "service_workspaces",
    )
    headers = {"X-User-ID": "hoc-vien-ch10"}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://workbench",
        ) as client:
            health = await client.get("/health", headers=headers)
            bg = await client.get("/background-tasks", headers=headers)
            agents = await client.get("/agent/", headers=headers)
            schedules = await client.get("/schedule/", headers=headers)
            service_smoke = {
                "health_status_code": health.status_code,
                "health": health.json(),
                "background_tasks_status_code": bg.status_code,
                "agents_status_code": agents.status_code,
                "schedules_status_code": schedules.status_code,
            }

    report: dict[str, object] = {
        "handoff_cases": {
            "empty_workspace": case_empty,
            "unchecked_draft": case_unchecked,
            "failed_check": case_failed,
            "modified_after_check": case_stale,
        },
        "service_smoke": service_smoke,
    }
    out_path = DEFAULT_OUTPUTS_DIR / "lab10_4_budget_service.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_lab()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
