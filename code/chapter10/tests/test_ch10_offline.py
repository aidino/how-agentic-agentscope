"""Bộ kiểm thử tất định (offline, 0 LLM token) cho Chương 10 — Agent Infra."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import AsyncGenerator

import aiosqlite
import httpx
import pytest

from agentscope.agent import Agent, ReActConfig
from agentscope.event import ModelCallEndEvent
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.message import AssistantMsg, Msg, TextBlock, ToolCallBlock, UserMsg
from agentscope.middleware import ReplyBudgetControlMiddleware
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, FinishedReason
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit
from agentscope.workspace import BubblewrapWorkspace, LocalWorkspace

from chapter10.workbench.budget import (
    DurableBudget,
    build_handoff_note,
    build_reply_budget_middleware,
    compute_file_digest,
)
from chapter10.workbench.checkpoint import SQLiteStateStore
from chapter10.workbench.sandbox import (
    create_safe_workspace,
    sandbox_backend_context,
)
from chapter10.workbench.scheduler import run_concurrent_tasks
from chapter10.workbench.service_app import build_workbench_app


class _RunawayToolLoopModel(ChatModelBase):
    """Mô hình giả lập luôn đòi gọi tool cho đến khi bị ép tool_choice='none'."""

    def __init__(self) -> None:
        super().__init__(
            credential=None,
            model="mock-runaway",
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
            context_size=8192,
        )
        self.formatter = DeepSeekChatFormatter()
        self.calls = 0
        self.seen_tool_choices: list[str | None] = []
        self.saw_budget_hint = False

    async def _call_api(
        self,
        model_name: str,
        messages: list,
        tools: list | None = None,
        tool_choice: object | None = None,
        **generate_kwargs: object,
    ) -> ChatResponse:
        del model_name, tools, generate_kwargs
        self.calls += 1
        mode = getattr(tool_choice, "mode", None)
        if mode is None and isinstance(tool_choice, dict):
            mode = tool_choice.get("type")
        self.seen_tool_choices.append(mode)

        if "maximum token budget" in str(messages).lower():
            self.saw_budget_hint = True

        usage = ChatUsage(
            input_tokens=40,
            output_tokens=20,
            time=0.01,
        )
        if mode == "none":
            return ChatResponse(
                content=[
                    TextBlock(
                        type="text",
                        text="Đã chạm ngưỡng ngân sách, dừng gọi tool và tổng kết kết quả.",
                    ),
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=usage,
            )

        return ChatResponse(
            content=[
                ToolCallBlock(
                    id=f"tc_{self.calls}",
                    name="noop_step",
                    input=json.dumps({"step": self.calls}),
                ),
            ],
            is_last=True,
            finished_reason=FinishedReason.COMPLETED,
            usage=usage,
        )


def _noop_step(step: int) -> str:
    """Thực hiện một bước mô phỏng không thay đổi trạng thái."""
    return f"completed step {step}"


@pytest.mark.asyncio
async def test_bubblewrap_and_local_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bubblewrap cô lập đọc trong workdir & chặn ghi ngoài sandbox; fallback LocalWorkspace."""
    work_dir = tmp_path / "sandbox_work"
    outside_dir = tmp_path / "outside_host"
    work_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    (work_dir / "orders.csv").write_text("id,amount\n1,120000\n", encoding="utf-8")
    escape_target = outside_dir / "escape.txt"

    # Luôn kiểm chứng fallback sang LocalWorkspace trước khi xét khả năng bwrap của host
    local_ws = create_safe_workspace(work_dir, prefer_bubblewrap=False)
    assert isinstance(local_ws, LocalWorkspace)
    try:
        await local_ws.initialize()
        assert local_ws.is_alive
    finally:
        await local_ws.close()

    with monkeypatch.context() as mp:
        mp.setattr("chapter10.workbench.sandbox.shutil.which", lambda _: None)
        fallback_ws = create_safe_workspace(work_dir, prefer_bubblewrap=True)
    assert isinstance(fallback_ws, LocalWorkspace)
    try:
        await fallback_ws.initialize()
        assert fallback_ws.is_alive
    finally:
        await fallback_ws.close()

    if shutil.which("bwrap") is None:
        pytest.skip("Host không có /usr/bin/bwrap để kiểm chứng BubblewrapWorkspace.")

    ws = create_safe_workspace(work_dir, prefer_bubblewrap=True)
    assert isinstance(ws, BubblewrapWorkspace)
    async with sandbox_backend_context(ws) as backend:
        read_res = await backend.exec_shell(["cat", "/workspace/orders.csv"])
        assert read_res.ok()
        assert b"120000" in read_res.stdout

        write_res = await backend.exec_shell(
            ["sh", "-c", f"echo pwned > '{escape_target}'"],
        )
        assert not write_res.ok()
        assert not escape_target.exists()


@pytest.mark.asyncio
async def test_bubblewrap_network_and_symlink_isolation(tmp_path: Path) -> None:
    """BubblewrapBackend(share_net=False) chặn kết nối loopback host và chặn symlink escape."""
    if shutil.which("bwrap") is None:
        pytest.skip("Host không có /usr/bin/bwrap để kiểm chứng cô lập mạng & symlink.")

    work_dir = tmp_path / "sandbox_work"
    outside_dir = tmp_path / "outside_host"
    work_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    secret_file = outside_dir / "host_secret.txt"
    secret_file.write_text("TOP-SECRET-HOST-TOKEN", encoding="utf-8")
    escape_link = work_dir / "leak_link.txt"
    escape_link.symlink_to(secret_file)

    class _OkHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"host-loopback-ok")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Xác nhận server loopback trên host thật sự phản hồi trước khi kiểm tra trong sandbox
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
            assert resp.read() == b"host-loopback-ok"

        ws = create_safe_workspace(work_dir, prefer_bubblewrap=True)
        assert isinstance(ws, BubblewrapWorkspace)
        async with sandbox_backend_context(ws, share_net=False) as backend:
            net_probe = await backend.exec_shell(
                [
                    "python3",
                    "-c",
                    (
                        "import socket, sys; "
                        "s = socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=1.5); "
                        "s.close()"
                    ),
                    str(port),
                ]
            )
            assert not net_probe.ok(), "Network namespace phải cô lập loopback host!"

            symlink_probe = await backend.exec_shell(
                [
                    "python3",
                    "-c",
                    "print(open('/workspace/leak_link.txt', encoding='utf-8').read())",
                ]
            )
            assert not symlink_probe.ok(), "Symlink trỏ ra ngoài work_dir phải bị chặn!"
            assert b"TOP-SECRET-HOST-TOKEN" not in symlink_probe.stdout
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_sqlite_operation_ledger_monotonic_and_wal(tmp_path: Path) -> None:
    """SQLite dùng WAL, chặn ghi đè `completed`, từ chối fencing_token cũ & chịu được thay DB."""
    db_path = tmp_path / "ledger.db"
    store = SQLiteStateStore(db_path)
    try:
        await store.initialize()
        async with aiosqlite.connect(db_path) as db:
            async with db.execute("PRAGMA journal_mode;") as cursor:
                row = await cursor.fetchone()
        assert row is not None and str(row[0]).lower() == "wal"

        # Ghi nhận started (token=2), từ chối worker cũ (token=1)
        assert await store.record_operation("s1", "pay-01", "started", fencing_token=2) is True
        assert (
            await store.record_operation(
                "s1",
                "pay-01",
                "failed",
                result={"error": "stale"},
                fencing_token=1,
            )
            is False
        )
        op_mid = await store.get_operation("s1", "pay-01")
        assert op_mid is not None and op_mid["status"] == "started"
        assert op_mid["attempt_version"] == 2

        # Hoàn tất với result={"amount": 100}; sau đó mọi cập nhật về started/failed đều bị chặn
        assert (
            await store.record_operation(
                "s1",
                "pay-01",
                "completed",
                result={"amount": 100},
                fencing_token=2,
            )
            is True
        )
        assert await store.record_operation("s1", "pay-01", "started", result=None) is False
        assert (
            await store.record_operation(
                "s1",
                "pay-01",
                "failed",
                result={"error": "late"},
                fencing_token=99,
            )
            is False
        )
        op_final = await store.get_operation("s1", "pay-01")
        assert op_final is not None
        assert op_final["status"] == "completed"
        assert op_final["result"] == {"amount": 100}

        # Giả lập DB bên ngoài bị thay thế bằng tệp rỗng -> store vẫn tự tạo lại schema + WAL
        db_path.unlink()
        db_path.touch()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        assert await store.record_operation("s2", "op-new", "completed", {"ok": True}) is True
        op_new = await store.get_operation("s2", "op-new")
        assert op_new is not None and op_new["result"] == {"ok": True}
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_sandbox_cache_dir_propagation_and_no_stray_cache(tmp_path: Path) -> None:
    """Không tạo `.bwrap-cache` rác; truyền tường minh `host_cache_dir` được kế thừa vào backend."""
    if shutil.which("bwrap") is None:
        pytest.skip("Host không có /usr/bin/bwrap.")

    work_dir = tmp_path / "work"
    explicit_cache = tmp_path / "custom_cache"

    # Không truyền host_cache_dir -> không được sinh thư mục .bwrap-cache rỗng bên cạnh work_dir
    ws_no_cache = create_safe_workspace(work_dir, prefer_bubblewrap=True)
    assert isinstance(ws_no_cache, BubblewrapWorkspace)
    assert not (work_dir.parent / ".bwrap-cache").exists()
    async with sandbox_backend_context(ws_no_cache) as backend:
        res = await backend.exec_shell(["true"])
        assert res.ok()
        assert getattr(backend, "_host_cache_dir", None) is None
    assert not (work_dir.parent / ".bwrap-cache").exists()

    # Truyền tường minh host_cache_dir -> chưa tạo sớm, nhưng được kế thừa khi mở backend
    ws_with_cache = create_safe_workspace(
        work_dir,
        prefer_bubblewrap=True,
        host_cache_dir=explicit_cache,
    )
    assert isinstance(ws_with_cache, BubblewrapWorkspace)
    assert not explicit_cache.exists()
    async with sandbox_backend_context(ws_with_cache) as backend:
        assert explicit_cache.exists()
        assert getattr(backend, "_host_cache_dir", None) == str(explicit_cache.resolve())
        marker_res = await backend.exec_shell(
            ["sh", "-c", "printf 'cached-ok' > /tmp/.agentscope-cache/probe.txt"],
        )
        assert marker_res.ok()
    assert (explicit_cache / "probe.txt").read_text(encoding="utf-8") == "cached-ok"
    assert not (work_dir.parent / ".bwrap-cache").exists()


@pytest.mark.asyncio
async def test_sqlite_checkpoint_vietnamese_roundtrip(tmp_path: Path) -> None:
    """Lưu & khôi phục AgentState tiếng Việt có dấu + sổ cái operation qua SQLite."""
    db_path = tmp_path / "workbench_state.db"
    session_id = "phien-du-lich-hue-01"

    original = AgentState(
        session_id=session_id,
        summary="Tóm tắt: khách yêu cầu lịch trình Huế–Hội An 3 ngày, ưu tiên món chay.",
        context=[
            UserMsg(
                name="nguoi_dung",
                content="Chào bạn, hãy ghi nhớ tôi thích cà phê muối và không ăn hành lá.",
            ),
            AssistantMsg(
                name="tro_ly",
                content="Đã lưu ghi chú: thích cà phê muối, tránh hành lá, ngân sách 5 triệu đồng.",
            ),
        ],
        middle_context={"budget_used": 128, "note": "Giữ nguyên dấu tiếng Việt đầy đủ"},
    )

    store_1 = SQLiteStateStore(db_path)
    try:
        await store_1.save_state(session_id, original.model_dump(mode="json"))
        await store_1.record_operation(
            session_id,
            "write-index-01",
            status="completed",
            result={"path": "output/index.html", "bytes": 1024},
        )
        sessions = await store_1.list_sessions()
        assert session_id in sessions
    finally:
        await store_1.close()
        del store_1

    # Mở instance hoàn toàn mới trỏ vào cùng file SQLite
    store_2 = SQLiteStateStore(db_path)
    try:
        loaded_dict = await store_2.load_state(session_id)
        assert loaded_dict is not None
        restored = AgentState.model_validate(loaded_dict)

        assert restored.session_id == original.session_id
        assert restored.summary == original.summary
        assert len(restored.context) == 2
        assert "cà phê muối" in restored.context[0].get_text_content()
        assert "5 triệu đồng" in restored.context[1].get_text_content()
        assert restored.middle_context == original.middle_context

        op = await store_2.get_operation(session_id, "write-index-01")
        assert op is not None
        assert op["status"] == "completed"
        assert op["result"] == {"path": "output/index.html", "bytes": 1024}
        assert await store_2.load_state("khong-ton-tai") is None
    finally:
        await store_2.close()


@pytest.mark.asyncio
async def test_concurrent_scheduler_respects_limit_and_isolates_failure() -> None:
    """5 tác vụ với max_concurrency=2: đỉnh đồng thời <= 2 và 1 lỗi không làm sập 4 tác vụ khác."""
    active = 0
    peak = 0
    lock = asyncio.Lock()

    def make_task(idx: int, *, should_fail: bool = False):
        async def _run() -> str:
            nonlocal active, peak
            async with lock:
                active += 1
                peak = max(peak, active)
            try:
                await asyncio.sleep(0.03)
                if should_fail:
                    raise RuntimeError(f"boom-{idx}")
                return f"done-{idx}"
            finally:
                async with lock:
                    active -= 1

        return _run

    tasks = [
        ("task_1", make_task(1)),
        ("task_2", make_task(2, should_fail=True)),
        ("task_3", make_task(3)),
        ("task_4", make_task(4)),
        ("task_5", make_task(5)),
    ]

    results = await run_concurrent_tasks(tasks, max_concurrency=2)

    assert peak <= 2
    assert peak == 2
    assert set(results.keys()) == {"task_1", "task_2", "task_3", "task_4", "task_5"}
    assert results["task_2"]["status"] == "error"
    assert "boom-2" in results["task_2"]["error"]
    for ok_key in ("task_1", "task_3", "task_4", "task_5"):
        assert results[ok_key]["status"] == "ok"
        assert results[ok_key]["result"] == f"done-{ok_key.split('_')[1]}"


@pytest.mark.asyncio
async def test_budget_middleware_stops_runaway_reply(tmp_path: Path) -> None:
    """ReplyBudgetControlMiddleware ép tool_choice='none' khi vượt ngưỡng và dừng vòng lặp."""
    mock_model = _RunawayToolLoopModel()
    toolkit = Toolkit(
        tools=[
            FunctionTool(
                _noop_step,
                name="noop_step",
                is_read_only=True,
                description="Một bước mô phỏng vô hại để kiểm tra ngân sách.",
            ),
        ],
    )
    budget_mw = build_reply_budget_middleware(
        token_budget=50,
        input_token_weight=1.0,
        output_token_weight=1.0,
    )
    assert isinstance(budget_mw, ReplyBudgetControlMiddleware)

    agent = Agent(
        name="budget_worker",
        model=mock_model,
        system_prompt="Bạn là trợ lý thử nghiệm kiểm soát ngân sách.",
        toolkit=toolkit,
        react_config=ReActConfig(max_iters=8),
        middlewares=[budget_mw],
    )

    seen_events: list[str] = []
    final_msg: Msg | None = None
    async for item in agent.reply_stream(
        UserMsg(name="user", content="Hãy chạy vòng lặp công cụ cho tới khi dừng."),
        yield_final_msg=True,
    ):
        if isinstance(item, Msg):
            final_msg = item
        elif isinstance(item, ModelCallEndEvent):
            seen_events.append("model_call_end")

    assert mock_model.calls == 2
    assert mock_model.seen_tool_choices[1] == "none"
    assert mock_model.saw_budget_hint is True
    assert len(seen_events) == 2
    assert final_msg is not None
    assert "ngân sách" in final_msg.get_text_content()

    # Kiểm tra thêm DurableBudget + handoff_note xác định (0 token LLM)
    budget = DurableBudget(task_id="web-01", max_attempts=2)
    assert budget.consume_attempt() is True
    assert budget.consume_attempt() is True
    assert budget.consume_attempt() is False
    draft = tmp_path / "index.html"
    draft.write_text("<h1>Bản nháp</h1>", encoding="utf-8")
    note = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[draft],
        last_check=None,
        budget=budget,
    )
    assert note["stop_reason"] == "budget_exhausted"
    assert note["check_status"] == "chưa kiểm tra"
    assert note["remaining_attempts"] == 0


def test_handoff_note_disambiguates_colliding_basenames(tmp_path: Path) -> None:
    """Hai tệp trùng basename ở thư mục con khác nhau không được ghi đè SHA-256 của nhau."""
    weekday_csv = tmp_path / "weekday" / "orders.csv"
    weekend_csv = tmp_path / "weekend" / "orders.csv"
    weekday_csv.parent.mkdir(parents=True)
    weekend_csv.parent.mkdir(parents=True)
    weekday_csv.write_text("id,amount\n1,100\n", encoding="utf-8")
    weekend_csv.write_text("id,amount\n1,500\n", encoding="utf-8")

    digest_weekday = compute_file_digest(weekday_csv)
    digest_weekend = compute_file_digest(weekend_csv)
    assert digest_weekday != digest_weekend

    budget = DurableBudget(task_id="collision-check", max_attempts=2, attempts_used=2)

    # Cả khi truyền base_dir và khi bỏ trống base_dir đều giữ đủ 2 khóa riêng biệt
    note_rel = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[weekday_csv, weekend_csv],
        last_check=None,
        budget=budget,
        base_dir=tmp_path,
    )
    assert set(note_rel["file_digests"].keys()) == {"weekday/orders.csv", "weekend/orders.csv"}
    assert note_rel["file_digests"]["weekday/orders.csv"] == digest_weekday
    assert note_rel["file_digests"]["weekend/orders.csv"] == digest_weekend

    note_auto = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[weekday_csv, weekend_csv],
        last_check={
            "passed": True,
            "file_digests": {
                "weekday/orders.csv": digest_weekday,
                "weekend/orders.csv": digest_weekend,
            },
        },
        budget=budget,
    )
    assert note_auto["check_status"] == "đã đạt kiểm tra (khớp SHA-256)"

    # Sửa riêng tệp thứ nhất -> phát hiện mất khớp SHA-256 ngay
    weekday_csv.write_text("id,amount\n1,999\n", encoding="utf-8")
    note_after_edit_first = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[weekday_csv, weekend_csv],
        last_check={
            "passed": True,
            "file_digests": {
                "weekday/orders.csv": digest_weekday,
                "weekend/orders.csv": digest_weekend,
            },
        },
        budget=budget,
    )
    assert "tệp đã thay đổi" in note_after_edit_first["check_status"]

    # Khôi phục tệp thứ nhất, sửa riêng tệp thứ hai -> vẫn phát hiện mất khớp SHA-256
    weekday_csv.write_text("id,amount\n1,100\n", encoding="utf-8")
    weekend_csv.write_text("id,amount\n1,777\n", encoding="utf-8")
    note_after_edit_second = build_handoff_note(
        stop_reason="budget_exhausted",
        files=[weekday_csv, weekend_csv],
        last_check={
            "passed": True,
            "file_digests": {
                "weekday/orders.csv": digest_weekday,
                "weekend/orders.csv": digest_weekend,
            },
        },
        budget=budget,
        base_dir=tmp_path,
    )
    assert "tệp đã thay đổi" in note_after_edit_second["check_status"]


@pytest.mark.asyncio
async def test_service_app_health_and_routes(tmp_path: Path) -> None:
    """build_workbench_app dùng agentscope.app.create_app và phục vụ /health + routes HTTP 200."""
    db_path = tmp_path / "service.db"
    work_dir = tmp_path / "service_work"
    app = build_workbench_app(db_path=db_path, work_dir=work_dir)
    assert app.state.allowed_stdio_commands == frozenset()

    headers = {"X-User-ID": "hoc-vien-ch10"}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health_res = await client.get("/health", headers=headers)
            assert health_res.status_code == 200
            payload = health_res.json()
            assert payload["status"] == "ok"
            assert payload["components"]["storage"] == "ok"
            assert payload["components"]["workspace_manager"] == "ok"
            assert payload["components"]["background_task_manager"] == "ok"

            # Các router quản lý tác vụ nền & phiên chạy đều sẵn sàng
            bg_res = await client.get("/background-tasks", headers=headers)
            assert bg_res.status_code == 200
            assert bg_res.json()["total"] == 0

            agents_res = await client.get("/agent/", headers=headers)
            assert agents_res.status_code == 200

            sched_res = await client.get("/schedule/", headers=headers)
            assert sched_res.status_code == 200

            # /sessions/ yêu cầu agent_id hợp lệ; agent chưa tồn tại trả 404 rõ ràng
            sess_res = await client.get(
                "/sessions/",
                params={"agent_id": "khong-ton-tai"},
                headers=headers,
            )
            assert sess_res.status_code == 404

            # Thiếu X-User-ID bị từ chối rõ ràng
            unauth_res = await client.get("/health")
            assert unauth_res.status_code in (401, 422)
