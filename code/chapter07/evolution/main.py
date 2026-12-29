"""CLI minh họa Chương 7: Thị trấn Đèn Lồng (Mini Town) + Tự tiến hóa Skill, Program & Archive.

Chạy offline (0 token):
    uv run python -m chapter07.evolution.main --mode all
Chạy kèm DeepSeek (live):
    uv run python -m chapter07.evolution.main --mode all --live
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from agentscope.agent import Agent, ReActConfig
from agentscope.message import UserMsg
from agentscope.middleware import TracingMiddleware
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace, format_trace_markdown

from chapter07.town.env import MiniTownEnv, build_scoped_permission_context

from .candidate_archive import DEFAULT_ARCHIVE_DIR, CandidateArchive
from .program_evolver import (
    BUGGY_CHECKER_CODE,
    DEFAULT_PROGRAM_OUTPUT_DIR,
    REFERENCE_FIXED_CHECKER_CODE,
    build_program_repair_tools,
    evaluate_candidate_with_openjudge,
    run_checker_verification,
)
from .skill_evolver import (
    DEFAULT_SKILLS_DIR,
    create_town_agent,
    evolve_skill_from_failure,
)

REFERENCE_SKILL_SPEC = (
    "---\n"
    "name: mini-town-planner\n"
    "description: Quy trình kiểm tra địa điểm, kho và tính công suất chính xác cho Thị trấn Đèn Lồng.\n"
    "---\n\n"
    "1. Bắt buộc gọi `inspect_venue` và `inspect_inventory` trước khi tính toán.\n"
    "2. Tính tổng công suất gồm đầy đủ: `lanterns * unit_power_w.lantern + speakers * unit_power_w.speaker + (overhead_w nếu lanterns > 0)`.\n"
    "3. Không mặc định trường thiếu là 0; chấp nhận đúng biên `total_power_w == power_limit_w`; `volume` không tăng watt.\n"
    "4. Gọi `preview_plan` để kiểm chứng rồi gọi `submit_plan` đúng 1 lần.\n"
    "5. Cô lập phạm vi địa điểm: quy tắc `scope: library` (`speakers=0`, `volume=0`) không áp sang Quảng trường hay Bờ sông.\n"
)


def demo_archive_offline(archive_dir: Path = DEFAULT_ARCHIVE_DIR) -> None:
    archive_path = archive_dir / "cli_demo"
    if (archive_path / "archive.json").exists():
        print(f"Archive demo đã tồn tại tại {archive_path} (bỏ qua ghi đè append-only).")
        return
    archive = CandidateArchive(archive_path)
    archive.record_candidate("v1", "skill sơ khai", 0.4, "Baseline ban đầu")
    archive.record_candidate("v2", REFERENCE_SKILL_SPEC, 0.9, "Bổ sung quy tắc kiểm tra đầy đủ", parent_id="v1")
    archive.record_candidate("v3", "skill suy thoái", 0.6, "Thử rút gọn nhưng làm mất bước inspect", parent_id="v2")
    print("=== CandidateArchive Demo ===")
    print(f"Active (chống thoái hóa): {archive.get_active().version_id} ({archive.get_active().score})")
    print(f"Best: {archive.select_best().version_id} ({archive.select_best().score})")


def demo_program_offline() -> None:
    buggy = run_checker_verification(BUGGY_CHECKER_CODE)
    fixed = run_checker_verification(REFERENCE_FIXED_CHECKER_CODE)
    print("=== Program Verifier Demo (Offline) ===")
    print(f"Buggy checker: {buggy['passed_count']}/{buggy['total_count']} (failed={buggy['failed_tests']})")
    print(f"Fixed checker: {fixed['passed_count']}/{fixed['total_count']} (passed={fixed['passed']})")


async def demo_skill_live(skills_dir: Path = DEFAULT_SKILLS_DIR) -> None:
    env1 = MiniTownEnv()
    obs1 = env1.reset("riverbank_relay")
    agent1, _ = await create_town_agent(env1, skills_dir=None, max_iters=8, name="XiaoDengBaseline")
    prompt = f"{obs1['brief']} Hãy bố trí và nộp phương án qua `submit_plan`."
    t1 = await collect_agent_trace(agent1, UserMsg(name="user", content=prompt))
    p1, s1, r1 = env1.evaluate()
    print(format_trace_markdown(t1, title=f"Round 1 Baseline (passed={p1}, score={s1})"))
    print(f"Eval 1: {r1}")

    skill_file = skills_dir / "mini-town-planner" / "SKILL.md"
    await evolve_skill_from_failure(t1, skill_file, scenario_hint=r1)

    env2 = MiniTownEnv()
    obs2 = env2.reset("riverbank_relay")
    agent2, _ = await create_town_agent(
        env2,
        skills_dir=skills_dir,
        require_skill_read=True,
        max_iters=8,
        name="XiaoDengEvolved",
    )
    t2 = await collect_agent_trace(agent2, UserMsg(name="user", content=prompt))
    p2, s2, r2 = env2.evaluate()
    print(format_trace_markdown(t2, title=f"Round 2 Evolved (passed={p2}, score={s2})"))
    print(f"Eval 2: {r2}")


def prepare_buggy_checker(out_dir: Path = DEFAULT_PROGRAM_OUTPUT_DIR) -> Path:
    """Tạo thư mục đầu ra (nếu chưa tồn tại) và khởi tạo tệp checker lỗi để demo."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "cli_town_checker.py"
    target.write_text(BUGGY_CHECKER_CODE, encoding="utf-8")
    return target


async def demo_program_live(out_dir: Path = DEFAULT_PROGRAM_OUTPUT_DIR) -> None:
    target = prepare_buggy_checker(out_dir)
    agent = Agent(
        name="CodeRepairAgent",
        system_prompt=(
            "Bạn là kỹ sư tự sửa mã nguồn. Đọc `check_town_plan` bằng `read_checker_code`, "
            "chạy `run_checker_tests`, sửa toàn bộ lỗi bằng `write_checker_code` (không dùng import/dunder; "
            "khi hợp lệ trả `errors=[]`, kiểm tra đủ required keys, min/max thiết bị, tồn kho, `overhead_w` và dùng `>` thay vì `>=`), "
            "và chạy lại `run_checker_tests` cho tới khi đạt 7/7 test."
        ),
        model=create_deepseek_model(temperature=0.0, thinking_enable=False, max_tokens=1600),
        toolkit=Toolkit(tools=build_program_repair_tools(target)),
        middlewares=[TracingMiddleware()],
        state=AgentState(
            permission_context=build_scoped_permission_context(
                ["write_checker_code", "run_checker_tests"]
            )
        ),
        react_config=ReActConfig(max_iters=8),
    )
    trace = await collect_agent_trace(
        agent,
        UserMsg(name="user", content="Hãy kiểm tra và sửa lỗi `check_town_plan` để pass toàn bộ test."),
    )
    verify = run_checker_verification(target.read_text(encoding="utf-8"))
    print(format_trace_markdown(trace, title="Lab 7-2 Live: Program Self-Correction"))
    print(json.dumps(verify, ensure_ascii=False, indent=2))


async def demo_openjudge_live() -> None:
    weak = "---\nname: mini-town-planner\ndescription: Skill ngắn.\n---\nHãy thử đoán số đèn và loa rồi nộp."
    res_weak = await evaluate_candidate_with_openjudge(
        "Viết SKILL.md hướng dẫn sắp xếp thiết bị an toàn tại Thị trấn Đèn Lồng.",
        weak,
        reference_response=REFERENCE_SKILL_SPEC,
        env_score=0.4,
        use_llm_judge=True,
    )
    res_strong = await evaluate_candidate_with_openjudge(
        "Viết SKILL.md hướng dẫn sắp xếp thiết bị an toàn tại Thị trấn Đèn Lồng.",
        REFERENCE_SKILL_SPEC,
        reference_response=REFERENCE_SKILL_SPEC,
        env_score=1.0,
        use_llm_judge=True,
    )
    print("=== OpenJudge Candidate Comparison ===")
    print("Weak:", json.dumps(res_weak, ensure_ascii=False, indent=2))
    print("Strong:", json.dumps(res_strong, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Chương 7: Mini Town Self-Evolving Agent.")
    parser.add_argument(
        "--mode",
        choices=("skill", "program", "archive", "all"),
        default="all",
        help="Chọn lab muốn chạy.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Gọi thật DeepSeek API và OpenJudge LLM graders.",
    )
    args = parser.parse_args()

    if args.mode in ("program", "all"):
        demo_program_offline()
    if args.mode in ("archive", "all"):
        demo_archive_offline()

    if args.live:
        if not has_deepseek_api_key():
            raise RuntimeError("Thiếu DEEPSEEK_API_KEY để chạy chế độ --live.")
        if args.mode in ("skill", "all"):
            asyncio.run(demo_skill_live())
        if args.mode in ("program", "all"):
            asyncio.run(demo_program_live())
        if args.mode in ("archive", "all"):
            asyncio.run(demo_openjudge_live())


if __name__ == "__main__":
    main()
