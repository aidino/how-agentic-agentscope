"""Điều phối quy trình biên tập theo mốc kiểm chứng (`SOP` / `SOPEngine`) của AgentScope 2.0.13."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, AsyncGenerator

from agentscope.event import (
    AgentEvent,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import Msg, TextBlock
from agentscope.model import ChatModelBase
from agentscope.sop import SOP, SOPEngine, SOPPhase, SOPStep, SOPStepBase, SOPStepRunState

from .agents import (
    create_engineer_writer,
    create_researcher,
    create_reviewer,
)
from .reconciler import format_reconciliation_report, reconcile_artifacts


class MilestoneGateStep(SOPStepBase):
    """Bước SOP xác định (tùy biến từ `SOPStepBase`) kiểm chứng bằng hàm Python `checker`.

    Khi `checker` trả `(False, reason)`, `self.record(state, False, reason)` xóa `submission`
    và đưa bước về `PENDING` để thử lại (hoặc `FAILED` khi hết `max_attempts`), chặn đứng
    không cho `SOPEngine` đi sang bước kế tiếp.
    """

    def __init__(
        self,
        subject: str,
        description: str,
        *,
        producer: Callable[[Any, SOPStepRunState], str],
        checker: Callable[[str], tuple[bool, str]],
        verifier_name: str = "deterministic_gate",
        max_attempts: int = 2,
    ) -> None:
        super().__init__(subject=subject, description=description, max_attempts=max_attempts)
        self._producer = producer
        self._checker = checker
        self._verifier_name = verifier_name

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        state.phase = SOPPhase.RUNNING
        output_text = self._producer(inputs, state)
        state.submission = [TextBlock(text=output_text)]
        passed, message = self._checker(output_text)
        self.record(state, passed, message, verifier=self._verifier_name)
        if False:  # pragma: no cover - giữ đúng kiểu AsyncGenerator
            yield TextBlock(text="")


class ReconcileGateStep(SOPStepBase):
    """Chốt kiểm chứng xác định dùng `reconcile_artifacts` ngay trong `SOPEngine`."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        doc_rel_path: str = "article.md",
        code_rel_path: str = "rate_limiter.py",
        max_attempts: int = 1,
    ) -> None:
        super().__init__(
            subject="ReconcileGate",
            description=f"Kiểm tra đồng bộ {doc_rel_path} ↔ {code_rel_path} và chạy thử mã Python.",
            max_attempts=max_attempts,
        )
        self._workspace_dir = Path(workspace_dir).resolve()
        self._doc_rel_path = doc_rel_path
        self._code_rel_path = code_rel_path

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        state.phase = SOPPhase.RUNNING
        report = reconcile_artifacts(
            self._workspace_dir / self._doc_rel_path,
            self._workspace_dir / self._code_rel_path,
            run_code_check=True,
        )
        summary = format_reconciliation_report(report)
        state.submission = [TextBlock(text=summary)]
        reason = "Đạt đồng bộ tài liệu ↔ code." if report["ok"] else "; ".join(report["issues"])
        self.record(state, bool(report["ok"]), reason, verifier="reconciler")
        if False:  # pragma: no cover - giữ đúng kiểu AsyncGenerator
            yield TextBlock(text="")


def build_editorial_sop(
    workspace_dir: Path,
    *,
    model: ChatModelBase | None = None,
    max_attempts: int = 2,
    deterministic_gate: bool = True,
) -> SOPEngine:
    """Xây dựng `SOPEngine` 4 mốc kiểm chứng cho Tech Editorial & Code Studio.

    Chuỗi milestone: Research → DraftAndCode → Review/ReconcileGate → Finalize.
    Lưu ý: `SOPEngine._handover()` chỉ truyền `submission` của bước trước sang bước sau
    (cô lập hoàn toàn tool output và lịch sử trung gian).
    """
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)

    researcher = create_researcher(ws, model=model)
    writer = create_engineer_writer(ws, model=model)
    reviewer = create_reviewer(ws, model=model)

    research_step = SOPStep(
        subject="Research",
        description="Phân tích brief và chốt hợp đồng API, edge-case, cấu trúc article.md.",
        executor=researcher,
        verifier=None,
        max_attempts=max_attempts,
    )
    draft_step = SOPStep(
        subject="DraftAndCode",
        description=(
            "Dùng write_workspace_file ghi rate_limiter.py và article.md khớp 100% API. "
            "Bàn giao tóm tắt đường dẫn tệp và danh sách public symbols."
        ),
        executor=writer,
        verifier=reviewer,
        max_attempts=max_attempts,
    )

    steps: list[SOPStepBase] = [research_step, draft_step]
    if deterministic_gate:
        steps.append(ReconcileGateStep(ws, max_attempts=1))
    else:
        steps.append(
            SOPStep(
                subject="Review",
                description="Kiểm chứng chéo article.md và rate_limiter.py bằng run_reconcile_check.",
                executor=reviewer,
                verifier=None,
                max_attempts=max_attempts,
            )
        )

    def _finalize(inputs: Any, state: SOPStepRunState) -> str:
        doc_exists = (ws / "article.md").is_file()
        code_exists = (ws / "rate_limiter.py").is_file()
        return (
            f"Đã nghiệm thu xuất bản trong {ws}: "
            f"article.md={'OK' if doc_exists else 'MISSING'}, "
            f"rate_limiter.py={'OK' if code_exists else 'MISSING'}."
        )

    def _check_finalize(text: str) -> tuple[bool, str]:
        ok = "article.md=OK" in text and "rate_limiter.py=OK" in text
        return ok, "Xuất bản hoàn tất." if ok else "Thiếu tệp đầu ra bắt buộc."

    steps.append(
        MilestoneGateStep(
            subject="Finalize",
            description="Xác nhận cả 2 tệp sản phẩm đều tồn tại và đã qua kiểm duyệt.",
            producer=_finalize,
            checker=_check_finalize,
            verifier_name="artifact_presence_check",
            max_attempts=1,
        )
    )

    sop = SOP(
        name="tech-editorial-studio",
        description="Quy trình 4 mốc kiểm chứng cho Tech Editorial & Code Studio.",
        steps=steps,
    )
    return SOPEngine(sop=sop)
