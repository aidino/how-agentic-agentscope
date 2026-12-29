"""Lab 6-1: So sánh Ủy quyền (`TeamPipeline` + `TeamAssign`) và Chuyển giao quyền kiểm soát (`HandoffSession`).

Chạy trực tiếp:
  uv run python -m chapter06.labs.lab6_1_team_delegation
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from chapter06.studio.agents import DEFAULT_BRIEF_PATH, DEFAULT_STUDIO_OUTPUT_DIR
from chapter06.studio.team_workflow import build_editorial_team, run_editorial_team
from shared.config import has_deepseek_api_key


@dataclass(frozen=True)
class HandoffPackage:
    """Gói bàn giao gọn khi chuyển quyền xử lý từ một thành viên sang thành viên khác."""

    from_member: str
    to_member: str
    artifact_paths: list[str]
    summary: str
    unresolved_items: list[str] = field(default_factory=list)


class HandoffSession:
    """Quản lý `active_member` cho mô hình Hand-off (đối chiếu upstream how-agentic Mục 6.3).

    Khác với ủy quyền (`TeamAssign` luôn trả kết quả về Leader), `transfer()` đổi hẳn người
    nhận câu hỏi tiếp theo của người dùng và lưu vết gói bàn giao thay vì chuyển nguyên lịch sử.
    """

    def __init__(self, active_member: str) -> None:
        self.active_member = active_member
        self.history: list[HandoffPackage] = []

    @property
    def last_package(self) -> HandoffPackage | None:
        return self.history[-1] if self.history else None

    def transfer(self, package: HandoffPackage) -> None:
        if package.from_member != self.active_member:
            raise ValueError(
                f"Chỉ active_member hiện tại ({self.active_member}) mới được bàn giao, "
                f"nhận từ {package.from_member}."
            )
        if not package.to_member.strip():
            raise ValueError("Thiếu tên thành viên tiếp nhận.")
        if not package.summary.strip():
            raise ValueError("Gói bàn giao bắt buộc có summary ngắn gọn.")
        self.history.append(package)
        self.active_member = package.to_member


def demo_handoff_session() -> None:
    session = HandoffSession(active_member="EditorInChief")
    session.transfer(
        HandoffPackage(
            from_member="EditorInChief",
            to_member="EngineerWriter",
            artifact_paths=["data/briefs/async_rate_limiter.md"],
            summary="Đã chốt API: AsyncTokenBucketRateLimiter(rate, capacity), try_acquire, acquire.",
            unresolved_items=["Kiểm tra edge-case tokens > capacity"],
        )
    )
    session.transfer(
        HandoffPackage(
            from_member="EngineerWriter",
            to_member="Reviewer",
            artifact_paths=["article.md", "rate_limiter.py"],
            summary="Đã tạo đủ 2 tệp trong workspace, nhờ chạy run_reconcile_check.",
        )
    )
    print(f"[HANDOFF] active_member={session.active_member}, steps={len(session.history)}")
    for idx, pkg in enumerate(session.history, start=1):
        print(f"  {idx}. {pkg.from_member} -> {pkg.to_member} | {pkg.summary}")


async def demo_team_delegation(workspace_dir: Path | None = None) -> None:
    ws = workspace_dir or (DEFAULT_STUDIO_OUTPUT_DIR / "lab6_1")
    brief = DEFAULT_BRIEF_PATH.read_text(encoding="utf-8")
    team = build_editorial_team(ws, reset_members=True)
    metrics = await run_editorial_team(team, brief)
    print("[TEAM DELEGATION]", metrics)


def main() -> None:
    demo_handoff_session()
    if has_deepseek_api_key():
        asyncio.run(demo_team_delegation())
    else:
        print("(Thiếu DEEPSEEK_API_KEY nên bỏ qua bước chạy live TeamPipeline.)")


if __name__ == "__main__":
    main()
