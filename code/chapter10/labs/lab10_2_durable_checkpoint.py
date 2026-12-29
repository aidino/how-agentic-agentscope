"""Lab 10-2: Checkpoint/Resume SQLite và mô phỏng sự cố trước/sau khi lưu kết quả."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agentscope.message import AssistantMsg, UserMsg
from agentscope.state import AgentState

from chapter10.workbench.checkpoint import SQLiteStateStore
from chapter10.workbench.sandbox import DEFAULT_OUTPUTS_DIR


def _decide_recovery(operation: dict[str, object] | None) -> str:
    """Quyết định khôi phục theo nguyên lý Chương 10.3.3."""
    if operation is None:
        return "execute_now"
    if operation["status"] == "completed":
        return "reuse_saved_result"
    if operation["status"] == "started":
        return "needs_manual_review"
    return f"handle_status:{operation['status']}"


async def run_lab() -> dict[str, object]:
    """So sánh hai điểm ngắt: sau khi lưu kết quả vs trước khi lưu kết quả."""
    root = DEFAULT_OUTPUTS_DIR / "lab10_2"
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "checkpoint_lab.db"
    target_file = root / "append_log.txt"
    target_file.write_text("line-1: giao dịch đã ghi\n", encoding="utf-8")

    session_a = "case-crash-after-save"
    session_b = "case-crash-before-save"

    store_1 = SQLiteStateStore(db_path)
    try:
        await store_1.save_agent_state(
            session_a,
            AgentState(
                session_id=session_a,
                summary="Đang ở bước kiểm tra trang chủ sau khi ghi log.",
                context=[
                    UserMsg(name="user", content="Ghi dòng báo cáo doanh thu tuần."),
                    AssistantMsg(name="agent", content="Đã ghi tệp, chờ kiểm tra lại."),
                ],
            ),
        )
        await store_1.record_operation(
            session_a,
            "append-row-01",
            status="completed",
            result={"file": str(target_file.name), "lines": 1},
        )

        # Trường hợp B: đã gửi lệnh append (file đã đổi) nhưng crash trước khi lưu kết quả
        await store_1.save_agent_state(
            session_b,
            AgentState(
                session_id=session_b,
                summary="Vừa phát lệnh ghi log nhưng tiến trình tắt trước khi xác nhận.",
                context=[UserMsg(name="user", content="Ghi dòng báo cáo doanh thu tuần.")],
            ),
        )
        await store_1.record_operation(session_b, "append-row-01", status="started", result=None)
    finally:
        await store_1.close()

    # Khởi động lại bằng instance hoàn toàn mới
    store_2 = SQLiteStateStore(db_path)
    try:
        state_a = await store_2.load_agent_state(session_a)
        op_a = await store_2.get_operation(session_a, "append-row-01")
        state_b = await store_2.load_agent_state(session_b)
        op_b = await store_2.get_operation(session_b, "append-row-01")
        sessions = await store_2.list_sessions()
    finally:
        await store_2.close()

    report: dict[str, object] = {
        "sessions_in_db": sessions,
        "crash_after_save": {
            "summary": state_a.summary if state_a else None,
            "op_status": op_a["status"] if op_a else None,
            "recovery_decision": _decide_recovery(op_a),
            "reused_result": op_a["result"] if op_a else None,
        },
        "crash_before_save": {
            "summary": state_b.summary if state_b else None,
            "op_status": op_b["status"] if op_b else None,
            "recovery_decision": _decide_recovery(op_b),
            "reason": "Thao tác không lũy đẳng (append) đã started nhưng chưa xác nhận -> chặn tự retry.",
        },
    }
    out_path = DEFAULT_OUTPUTS_DIR / "lab10_2_checkpoint.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(asyncio.run(run_lab()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
