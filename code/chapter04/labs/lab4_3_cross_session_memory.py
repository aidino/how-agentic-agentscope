"""Lab 4-3: Ký ức xuyên phiên — SQLite Revisioned Profile (offline) & AgenticMemoryMiddleware (--live)."""

from __future__ import annotations

import argparse
import asyncio
import shutil
from datetime import datetime, timezone
from pathlib import Path

from agentscope.agent import Agent
from agentscope.message import UserMsg
from agentscope.middleware import AgenticMemoryMiddleware
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.permission._context import AdditionalWorkingDirectory
from agentscope.state import AgentState
from agentscope.tool import LocalBackend, Toolkit

from chapter04.travel_assistant.main import (
    DEFAULT_OUTPUTS_DIR,
    JailedMemoryRead,
    JailedMemoryWrite,
    PreferenceMemoryStore,
    RevisionConflict,
)
from shared.config import create_deepseek_model
from shared.trace_view import TraceSummary, collect_agent_trace


def run_offline_sqlite_demo(db_path: Path | None = None) -> None:
    target = db_path or (DEFAULT_OUTPUTS_DIR / "lab4_3_prefs.db")
    if target.exists():
        target.unlink()
    store = PreferenceMemoryStore(target)

    day1 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    day2 = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)
    day3 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)

    print("# Lab 4-3 (Offline): Vòng đời PreferenceMemoryStore (SQLite)\n")
    r_allergy = store.save_preference(
        user_id="traveler-a",
        task_id="dalat-2026",
        field="dietary_allergy",
        value="dị ứng hải sản",
        source="Tôi bị dị ứng hải sản.",
        expected_revision=0,
        effective_at=day1,
    )
    r_walk_d2 = store.save_preference(
        user_id="traveler-a",
        task_id="dalat-2026",
        field="walk_km_per_day",
        value=5,
        source="Ngày 2: giới hạn đi bộ 5 km/ngày.",
        expected_revision=0,
        effective_at=day2,
    )
    print(f"1. Ghi ban đầu: allergy rev={r_allergy}, walk(day2=5km) rev={r_walk_d2}")

    try:
        store.save_preference(
            user_id="traveler-a",
            task_id="dalat-2026",
            field="walk_km_per_day",
            value=99,
            source="Ghi đè sai phiên bản.",
            expected_revision=0,
            effective_at=day2,
        )
    except RevisionConflict as exc:
        print(f"2. Chặn xung đột revision lạc quan: {exc}")

    r_backfill = store.save_preference(
        user_id="traveler-a",
        task_id="dalat-2026",
        field="walk_km_per_day",
        value=8,
        source="Ngày 1 (bổ sung muộn ở ngày 3): 8 km/ngày.",
        expected_revision=1,
        effective_at=day1,
    )
    del store

    # Mở lại store mới hoàn toàn để mô phỏng khởi động lại phiên 2
    store_restarted = PreferenceMemoryStore(target)
    cur_after_backfill = store_restarted.get_current_preferences(
        user_id="traveler-a",
        task_id="dalat-2026",
    )
    print(
        f"3. Sau backfill day1=8km (rev={r_backfill}) & khởi động lại -> "
        f"walk_km_per_day vẫn là {cur_after_backfill['walk_km_per_day'].value} km "
        f"(nhờ effective_at day2 > day1)."
    )

    store_restarted.retract_preference(
        user_id="traveler-a",
        task_id="dalat-2026",
        field="walk_km_per_day",
        source="Ngày 3: hủy giới hạn đi bộ.",
        expected_revision=2,
        effective_at=day3,
    )
    snap = store_restarted.format_snapshot(user_id="traveler-a", task_id="dalat-2026")
    print("4. Sau rút lại `walk_km_per_day` (value=None, KHÔNG xóa dòng cũ):\n")
    print(snap)


async def run_live_agentic_memory(workdir: Path | None = None) -> dict[str, object]:
    root = workdir or (DEFAULT_OUTPUTS_DIR / "lab4_3_memory_demo")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    memory_subdir = "Memory"

    def _build_session_agent(session_id: str) -> Agent:
        resolved_mem_dir = (root / memory_subdir).resolve()
        resolved_mem_dir.mkdir(parents=True, exist_ok=True)
        mem_backend = LocalBackend(workdir=str(resolved_mem_dir))
        mem_mw = AgenticMemoryMiddleware(
            workdir=str(resolved_mem_dir.parent),
            memory_dir=resolved_mem_dir.name,
            parameters=AgenticMemoryMiddleware.Parameters(
                # Tắt async selector để việc đọc `MEMORY.md` qua system prompt mang tính quyết định
                retrieval_async=False,
            ),
            backend=mem_backend,
        )
        return Agent(
            name="travel-memory-agent",
            system_prompt=(
                "Bạn là trợ lý du lịch cá nhân. Khi người dùng chia sẻ sở thích lâu dài, "
                "dị ứng thực phẩm hoặc tiêu chí lưu trú, hãy dùng công cụ `Write` để lưu "
                "vào hệ thống bộ nhớ Markdown (cập nhật tệp chủ đề và `MEMORY.md`) ngay trong lượt đó."
            ),
            model=create_deepseek_model(
                model="deepseek-chat",
                temperature=0.0,
                thinking_enable=False,
                max_tokens=1500,
            ),
            toolkit=Toolkit(
                tools=[
                    JailedMemoryRead(resolved_mem_dir, backend=mem_backend),
                    JailedMemoryWrite(resolved_mem_dir, backend=mem_backend),
                ]
            ),
            middlewares=[mem_mw],
            state=AgentState(
                session_id=session_id,
                permission_context=PermissionContext(
                    mode=PermissionMode.ACCEPT_EDITS,
                    working_directories={
                        str(resolved_mem_dir): AdditionalWorkingDirectory(
                            path=str(resolved_mem_dir),
                            source="session",
                        ),
                    },
                ),
            ),
        )

    # Phiên 1: Khai báo dị ứng & sở thích lưu trú
    agent_s1 = _build_session_agent("session-1-declare")
    s1 = await collect_agent_trace(
        agent_s1,
        UserMsg(
            name="user",
            content=(
                "Hãy ghi nhớ lâu dài hai yêu cầu cá nhân của tôi cho mọi chuyến du lịch sau này: "
                "(1) Tôi bị dị ứng hải sản (tôm, cua, mực, mắm ruốc/mắm nêm từ hải sản). "
                "(2) Tôi thích khách sạn yên tĩnh để đọc sách. "
                "Hãy lưu cả hai vào thư mục bộ nhớ và cập nhật `MEMORY.md`."
            ),
        ),
    )

    # Đọc lại các tệp đã được lưu trên đĩa
    mem_dir = root / memory_subdir
    saved_files = sorted(p.name for p in mem_dir.glob("*.md")) if mem_dir.is_dir() else []
    memory_md = (mem_dir / "MEMORY.md").read_text(encoding="utf-8") if (mem_dir / "MEMORY.md").is_file() else ""

    # Phiên 2: Khởi tạo Agent + AgentState HOÀN TOÀN MỚI, không nhắc lại sở thích
    agent_s2 = _build_session_agent("session-2-recall")
    s2 = await collect_agent_trace(
        agent_s2,
        UserMsg(
            name="user",
            content="Gợi ý giúp tôi món ăn tối và kiểu nơi lưu trú phù hợp cho chuyến đi Đà Lạt cuối tuần.",
        ),
    )
    return {
        "session1": s1,
        "session2": s2,
        "saved_files": saved_files,
        "memory_md": memory_md,
        "memory_dir": str(mem_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4-3: Cross-Session Memory")
    parser.add_argument("--live", action="store_true", help="Chạy 2 phiên AgenticMemoryMiddleware với DeepSeek API.")
    args = parser.parse_args()
    run_offline_sqlite_demo()
    if args.live:
        print("\n---\n# Lab 4-3 (Live): 2 phiên tách biệt với `AgenticMemoryMiddleware`\n")
        res = asyncio.run(run_live_agentic_memory())
        s1: TraceSummary = res["session1"]  # type: ignore[assignment]
        s2: TraceSummary = res["session2"]  # type: ignore[assignment]
        print(f"Tệp đã lưu tại `{res['memory_dir']}`: {res['saved_files']}")
        print(f"\n`MEMORY.md`:\n```markdown\n{res['memory_md']}\n```")
        print(f"\n### Phiên 1 (turns={s1.turns}, tools={s1.tool_calls})\n{s1.final_text}")
        print(f"\n### Phiên 2 (turns={s2.turns}, tools={s2.tool_calls})\n{s2.final_text}")


if __name__ == "__main__":
    main()
