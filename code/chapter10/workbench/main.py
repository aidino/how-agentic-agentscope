"""Kịch bản tổng hợp Agent Workbench chạy cả 4 trụ cột Agent Infra cục bộ."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from agentscope.state import AgentState

from chapter10.workbench.budget import DurableBudget, build_handoff_note
from chapter10.workbench.checkpoint import SQLiteStateStore
from chapter10.workbench.sandbox import (
    DEFAULT_OUTPUTS_DIR,
    create_safe_workspace,
    sandbox_backend_context,
)
from chapter10.workbench.scheduler import run_concurrent_tasks
from chapter10.workbench.service_app import build_workbench_app


async def run_workbench_demo(base_dir: Path | None = None) -> dict[str, object]:
    """Chạy kiểm chứng tích hợp cả 4 lớp: sandbox, SQLite checkpoint, scheduler, FastAPI service."""
    root = (base_dir or (DEFAULT_OUTPUTS_DIR / "workbench_demo")).resolve()
    sandbox_dir = root / "sandbox"
    service_dir = root / "service"
    state_db = root / "state.db"
    service_db = root / "service.db"
    root.mkdir(parents=True, exist_ok=True)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    service_dir.mkdir(parents=True, exist_ok=True)

    (sandbox_dir / "input.csv").write_text(
        "item,status,amount\nVe-1,paid,120000\nVe-2,unpaid,80000\nVe-3,paid,150000\n",
        encoding="utf-8",
    )

    # 1. Sandbox workspace (BubblewrapWorkspace nếu có bwrap, else LocalWorkspace)
    ws = create_safe_workspace(sandbox_dir, prefer_bubblewrap=True)
    async with sandbox_backend_context(ws) as backend:
        cwd = await backend.getcwd()
        script = (
            "import csv, pathlib, sys\n"
            "base = pathlib.Path(sys.argv[1])\n"
            "with (base / 'input.csv').open(encoding='utf-8') as f:\n"
            "    rows = list(csv.DictReader(f))\n"
            "total = sum(int(r['amount']) for r in rows if r['status'] == 'paid')\n"
            "with (base / 'summary.txt').open('w', encoding='utf-8') as out:\n"
            "    out.write(f'tong_da_thanh_toan={total}\\n')\n"
            "print(total)\n"
        )
        res = await backend.exec_shell(["python3", "-c", script, cwd])
        assert res.ok(), res.stderr.decode("utf-8", errors="replace")
        sandbox_total = int(res.stdout.decode("utf-8").strip())

    # 2. SQLite durable checkpoint
    store = SQLiteStateStore(state_db)
    try:
        state = AgentState(session_id="demo-ch10", summary=f"Tổng đã thanh toán: {sandbox_total}")
        await store.save_agent_state("demo-ch10", state)
        await store.record_operation(
            "demo-ch10",
            "summarize-orders-01",
            status="completed",
            result={"total": sandbox_total},
        )
        sessions = await store.list_sessions()
    finally:
        await store.close()

    # 3. Concurrent task scheduler
    async def _ok_job(label: str, delay: float) -> str:
        await asyncio.sleep(delay)
        return f"xong:{label}"

    sched_results = await run_concurrent_tasks(
        [
            ("job_a", lambda: _ok_job("A", 0.02)),
            ("job_b", lambda: _ok_job("B", 0.02)),
            ("job_c", lambda: _ok_job("C", 0.02)),
        ],
        max_concurrency=2,
    )

    # 4. Budget handoff note + FastAPI create_app health check
    budget = DurableBudget(task_id="demo-ch10", max_attempts=3, attempts_used=3)
    handoff = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[sandbox_dir / "summary.txt"],
        last_check=None,
        budget=budget,
    )
    app = build_workbench_app(db_path=service_db, work_dir=service_dir)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://workbench",
        ) as client:
            health = await client.get("/health", headers={"X-User-ID": "learner"})
            health_payload = health.json()

    report: dict[str, object] = {
        "workspace_type": type(ws).__name__,
        "sandbox_total": sandbox_total,
        "checkpoint_sessions": sessions,
        "scheduler_statuses": {k: v["status"] for k, v in sched_results.items()},
        "handoff_status": handoff["check_status"],
        "service_health": health_payload["status"],
    }
    (root / "demo_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    report = asyncio.run(run_workbench_demo())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
