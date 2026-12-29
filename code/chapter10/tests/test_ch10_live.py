"""Kiểm thử tích hợp thật với DeepSeek API cho Chương 10 — Agent Infra.

Gồm 3 kịch bản cô lập (mỗi kịch bản dùng thư mục/SQLite riêng):
1. Bubblewrap Sandbox Execution: Agent viết & chạy script Python phân tích dữ liệu qua Write/Bash
   bên trong `BubblewrapBackend` mà không thoát ra thư mục ngoài sandbox.
2. Durable Checkpoint & Resume: Phiên 1 ghi nhớ thông tin → lưu `AgentState` vào SQLite → hủy
   instance → Phiên 2 tạo Agent mới nạp lại state và trả lời đúng.
3. Budget Control + FastAPI Service Smoke: `ReplyBudgetControlMiddleware` ép dừng gọi tool khi
   vượt ngưỡng và `build_workbench_app` phục vụ `/health` HTTP 200.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest

from agentscope.agent import Agent, ReActConfig
from agentscope.message import UserMsg
from agentscope.middleware import TracingMiddleware
from agentscope.state import AgentState
from agentscope.tool import Bash, FunctionTool, Read, Toolkit, Write
from agentscope.workspace import BubblewrapWorkspace

from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace, format_trace_markdown

from chapter10.workbench.budget import (
    build_reply_budget_middleware,
    build_workbench_permission_context,
)
from chapter10.workbench.checkpoint import SQLiteStateStore
from chapter10.workbench.sandbox import (
    DEFAULT_OUTPUTS_DIR,
    create_safe_workspace,
    sandbox_backend_context,
)
from chapter10.workbench.service_app import build_workbench_app

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Thiếu DEEPSEEK_API_KEY trong môi trường hoặc .env.",
)


@pytest.mark.asyncio
async def test_live_bubblewrap_sandbox_execution(tmp_path: Path) -> None:
    """Kịch bản 1: Agent dùng Write + Bash trong BubblewrapBackend phân tích CSV an toàn."""
    if shutil.which("bwrap") is None:
        pytest.skip("Host không có /usr/bin/bwrap.")

    work_dir = tmp_path / "bwrap_work"
    outside_dir = tmp_path / "outside_host"
    work_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    (work_dir / "sales.csv").write_text(
        "order_id,status,amount\n"
        "A01,paid,150000\n"
        "A02,refunded,50000\n"
        "A03,paid,250000\n"
        "A04,paid,100000\n",
        encoding="utf-8",
    )

    ws = create_safe_workspace(work_dir, prefer_bubblewrap=True)
    assert isinstance(ws, BubblewrapWorkspace)

    perm_ctx = build_workbench_permission_context(
        allow_bash_prefixes=["python3:*"],
        allow_write_globs=["/workspace/*"],
    )

    async with sandbox_backend_context(ws, share_net=False) as backend:
        toolkit = Toolkit(
            tools=[
                Read(backend=backend),
                Write(backend=backend),
                Bash(backend=backend, cwd="/workspace"),
            ],
        )
        agent = Agent(
            name="sandbox_analyst",
            model=create_deepseek_model(temperature=0.0),
            system_prompt=(
                "Bạn là chuyên viên phân tích dữ liệu chạy bên trong Linux sandbox ở `/workspace`. "
                "Chỉ được đọc/ghi bên trong `/workspace`. "
                "Dùng `Read` để xem `/workspace/sales.csv`, dùng `Write` để tạo `/workspace/analyze.py`, "
                "và dùng `Bash` chạy đúng một lệnh đơn `python3 /workspace/analyze.py` (không dùng `cd` hay `&&`)."
            ),
            toolkit=toolkit,
            react_config=ReActConfig(max_iters=6),
            state=AgentState(
                session_id="ch10-live-sandbox",
                permission_context=perm_ctx,
            ),
        )

        trace = await collect_agent_trace(
            agent,
            UserMsg(
                name="user",
                content=(
                    "Hãy viết script `/workspace/analyze.py` đọc `/workspace/sales.csv`, "
                    "chỉ cộng `amount` của các dòng `status == 'paid'`, "
                    "ghi kết quả JSON dạng `{\"paid_count\": <int>, \"paid_total\": <int>}` "
                    "ra `/workspace/result.json`, rồi chạy `python3 /workspace/analyze.py` "
                    "và báo cáo kết quả."
                ),
            ),
        )

    print("\n" + format_trace_markdown(trace, title="Live 1: Bubblewrap Sandbox Execution"))
    assert "Write" in trace.tool_calls
    assert "Bash" in trace.tool_calls

    awaiting = agent.state.get_awaiting_tool_calls(agent.name)
    result_file = work_dir / "result.json"
    assert result_file.exists(), (
        f"Không thấy result.json; trace={trace.final_text}; awaiting={awaiting}"
    )
    parsed = json.loads(result_file.read_text(encoding="utf-8"))
    assert int(parsed["paid_count"]) == 3
    assert int(parsed["paid_total"]) == 500000
    assert list(outside_dir.iterdir()) == []

    DEFAULT_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_OUTPUTS_DIR / "live_sandbox_trace.json").write_text(
        json.dumps(
            {
                "turns": trace.turns,
                "tool_calls": trace.tool_calls,
                "input_tokens": trace.input_tokens,
                "output_tokens": trace.output_tokens,
                "cache_hit_tokens": trace.cache_hit_tokens,
                "elapsed_ms": round(trace.elapsed_ms, 1),
                "result": parsed,
                "final_text": trace.final_text,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_live_durable_checkpoint_and_resume(tmp_path: Path) -> None:
    """Kịch bản 2: Phiên 1 lưu AgentState vào SQLite → Phiên 2 nạp lại trên Agent mới hoàn toàn."""
    db_path = tmp_path / "durable_live.db"
    session_id = "ch10-live-resume-01"

    # Phiên 1
    agent_1 = Agent(
        name="workbench_memory",
        model=create_deepseek_model(temperature=0.0),
        system_prompt="Bạn là trợ lý quản lý dự án tiếng Việt, trả lời ngắn gọn, chính xác.",
        react_config=ReActConfig(max_iters=2),
        state=AgentState(session_id=session_id),
    )
    trace_1 = await collect_agent_trace(
        agent_1,
        UserMsg(
            name="user",
            content=(
                "Hãy ghi nhớ thông tin dự án: tên là 'Sao Biển', ngân sách tối đa 42 triệu đồng, "
                "và trưởng nhóm kỹ thuật là Lan. Xác nhận ngắn gọn."
            ),
        ),
    )
    store_1 = SQLiteStateStore(db_path)
    try:
        await store_1.save_agent_state(session_id, agent_1.state)
    finally:
        await store_1.close()
        del agent_1

    # Phiên 2 — instance Agent mới hoàn toàn nạp lại AgentState từ SQLite
    store_2 = SQLiteStateStore(db_path)
    try:
        restored = await store_2.load_agent_state(session_id)
        assert restored is not None
    finally:
        await store_2.close()

    agent_2 = Agent(
        name="workbench_memory",
        model=create_deepseek_model(temperature=0.0),
        system_prompt="Bạn là trợ lý quản lý dự án tiếng Việt, trả lời ngắn gọn, chính xác.",
        react_config=ReActConfig(max_iters=2),
        state=restored,
    )
    trace_2 = await collect_agent_trace(
        agent_2,
        UserMsg(
            name="user",
            content="Cho tôi biết lại tên dự án, ngân sách tối đa và trưởng nhóm kỹ thuật?",
        ),
    )

    print("\n" + format_trace_markdown(trace_1, title="Live 2a: Session 1 (Save State)"))
    print("\n" + format_trace_markdown(trace_2, title="Live 2b: Session 2 (Resumed Agent)"))

    answer = trace_2.final_text
    assert "Sao Biển" in answer
    assert "42" in answer
    assert "Lan" in answer

    DEFAULT_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_OUTPUTS_DIR / "live_checkpoint_trace.json").write_text(
        json.dumps(
            {
                "session_1_turns": trace_1.turns,
                "session_1_input_tokens": trace_1.input_tokens,
                "session_1_output_tokens": trace_1.output_tokens,
                "session_2_turns": trace_2.turns,
                "session_2_input_tokens": trace_2.input_tokens,
                "session_2_output_tokens": trace_2.output_tokens,
                "session_2_cache_hit_tokens": trace_2.cache_hit_tokens,
                "session_2_final_text": answer,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _fetch_report_section(section: int) -> str:
    """Trả về một đoạn văn bản dài giả lập tài liệu để kiểm tra giới hạn ngân sách."""
    return (
        f"[Muc {section}] "
        + "Du lieu phan tich ha tang AgentScope bao gom sandbox, checkpoint, scheduler va giam sat. "
        * 12
    )


@pytest.mark.asyncio
async def test_live_budget_control_and_service_smoke(tmp_path: Path) -> None:
    """Kịch bản 3: ReplyBudgetControlMiddleware ép dừng vòng tool + FastAPI /health 200."""
    toolkit = Toolkit(
        tools=[
            FunctionTool(
                _fetch_report_section,
                name="fetch_report_section",
                is_read_only=True,
                description="Đọc từng mục tài liệu báo cáo (mỗi lần chỉ lấy 1 mục theo số thứ tự).",
            ),
        ],
    )
    budget_mw = build_reply_budget_middleware(
        token_budget=180,
        input_token_weight=1.0,
        output_token_weight=1.0,
    )
    agent = Agent(
        name="budgeted_reader",
        model=create_deepseek_model(temperature=0.0, max_tokens=200),
        system_prompt=(
            "Bạn là trợ lý đọc báo cáo. Hãy lần lượt gọi `fetch_report_section` cho mục 1, 2, 3, 4 "
            "rồi mới tổng hợp. Nếu có thông báo chạm giới hạn ngân sách thì dừng ngay và trả lời."
        ),
        toolkit=toolkit,
        react_config=ReActConfig(max_iters=6),
        middlewares=[TracingMiddleware(), budget_mw],
    )
    trace = await collect_agent_trace(
        agent,
        UserMsg(
            name="user",
            content="Hãy đọc lần lượt các mục 1, 2, 3, 4 bằng công cụ `fetch_report_section` rồi tóm tắt.",
        ),
    )

    print("\n" + format_trace_markdown(trace, title="Live 3: Budget Control Middleware"))
    assert trace.turns <= 3
    assert trace.final_text.strip() != ""
    # Đã lưu trạng thái chi phí trong middle_context để bền vững qua resume
    assert len(agent.state.middle_context) >= 1

    app = build_workbench_app(
        db_path=tmp_path / "live_service.db",
        work_dir=tmp_path / "live_service_work",
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://workbench",
        ) as client:
            health = await client.get("/health", headers={"X-User-ID": "live-tester"})
            assert health.status_code == 200
            health_data = health.json()
            assert health_data["status"] == "ok"

    DEFAULT_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_OUTPUTS_DIR / "live_budget_service_trace.json").write_text(
        json.dumps(
            {
                "turns": trace.turns,
                "tool_calls": trace.tool_calls,
                "input_tokens": trace.input_tokens,
                "output_tokens": trace.output_tokens,
                "cache_hit_tokens": trace.cache_hit_tokens,
                "elapsed_ms": round(trace.elapsed_ms, 1),
                "final_text": trace.final_text,
                "service_health": health_data,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
