"""Live DeepSeek integration tests cho Chương 7 — 3 kịch bản tiến hóa độc lập.

Mỗi bài test khởi tạo `Agent`, `MiniTownEnv` và `tmp_path` hoàn toàn mới để tránh
nhiễu ngữ cảnh chéo giữa các vòng thực nghiệm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from agentscope.agent import Agent, ReActConfig
from agentscope.message import UserMsg
from agentscope.middleware import TracingMiddleware
from agentscope.skill import LocalSkillLoader
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace

from chapter07.evolution.candidate_archive import CandidateArchive
from chapter07.evolution.program_evolver import (
    BUGGY_CHECKER_CODE,
    build_program_repair_tools,
    evaluate_candidate_with_openjudge,
    run_checker_verification,
)
from chapter07.evolution.skill_evolver import (
    create_town_agent,
    evolve_skill_from_failure,
    recall_lessons_from_reme,
    record_lesson_to_reme,
)
from chapter07.town.env import MiniTownEnv, build_scoped_permission_context

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Cần DEEPSEEK_API_KEY để chạy live tests Chương 7.",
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


@pytest.mark.asyncio
async def test_live_skill_evolution_before_vs_after(tmp_path: Path) -> None:
    """Kịch bản 1: Before (không SKILL.md) -> evolve_skill_from_failure -> After (hot-reload qua LocalSkillLoader)."""
    skills_dir = tmp_path / "skills"
    skill_md = skills_dir / "mini-town-planner" / "SKILL.md"
    reme_ws = tmp_path / "reme_ws"

    # Vòng 1 (Before): không gắn SKILL.md
    env_before = MiniTownEnv()
    obs_before = env_before.reset("riverbank_relay")
    agent_before, _ = await create_town_agent(
        env_before,
        skills_dir=None,
        max_iters=8,
        name="XiaoDengBefore",
    )
    task_prompt = (
        f"{obs_before['brief']} "
        "Hãy nộp phương án tối ưu qua `submit_plan`."
    )
    trace_before = await collect_agent_trace(agent_before, UserMsg(name="user", content=task_prompt))
    passed_b, score_b, reason_b = env_before.evaluate()

    print("\n=== CH07 LIVE 1: SKILL EVOLUTION BEFORE ===")
    print(
        json.dumps(
            {
                "passed": passed_b,
                "score": score_b,
                "reason": reason_b,
                "turns": trace_before.turns,
                "tool_calls": trace_before.tool_calls,
                "submissions": len(env_before.submissions),
                "input_tokens": trace_before.input_tokens,
                "output_tokens": trace_before.output_tokens,
                "cache_hit_tokens": trace_before.cache_hit_tokens,
                "elapsed_ms": round(trace_before.elapsed_ms, 1),
            },
            ensure_ascii=False,
        )
    )

    # Bước tiến hóa: sinh SKILL.md từ trace thật và ghi thẻ kinh nghiệm vào ReMe (BM25 offline để nhanh)
    evolved_path = await evolve_skill_from_failure(
        trace_before,
        skill_md,
        scenario_hint=f"Kịch bản riverbank_relay | eval={reason_b} | submissions={len(env_before.submissions)}",
    )
    assert evolved_path.is_file()
    evolved_text = evolved_path.read_text(encoding="utf-8")
    assert "inspect_venue" in evolved_text

    await record_lesson_to_reme(
        reme_ws,
        name="riverbank-power-lesson",
        description="Quy tắc kiểm tra địa điểm, kho và tổng công suất tại Bờ sông",
        session_id="ch07-live-1",
        content=f"Kết quả vòng trước: {reason_b}. Bài học: luôn gọi inspect_venue và inspect_inventory trước, cộng cả đèn lồng (2W) lẫn loa (30W) theo unit_power_w của địa điểm và kiểm tra đúng trần công suất.",
        date="2026-12-29",
        use_local_embedding=False,
    )
    recalled = await recall_lessons_from_reme(
        "công suất đèn lồng bờ sông",
        workspace_dir=reme_ws,
        limit=2,
        use_local_embedding=False,
    )
    assert len(recalled) >= 1

    # Vòng 2 (After): hot-reload SKILL.md qua LocalSkillLoader trên Agent & Env hoàn toàn mới
    loader = LocalSkillLoader(str(skills_dir), scan_subdir=True)
    env_after = MiniTownEnv()
    obs_after = env_after.reset("riverbank_relay")
    agent_after, _ = await create_town_agent(
        env_after,
        loader=loader,
        require_skill_read=True,
        max_iters=8,
        name="XiaoDengAfter",
    )
    trace_after = await collect_agent_trace(
        agent_after,
        UserMsg(name="user", content=f"{obs_after['brief']} Hãy nộp phương án tối ưu qua `submit_plan`."),
    )
    passed_a, score_a, reason_a = env_after.evaluate()

    # Kiểm chứng chống thoái hóa phạm vi trên library_quiet dùng chung loader
    env_lib = MiniTownEnv()
    obs_lib = env_lib.reset("library_quiet")
    agent_lib, _ = await create_town_agent(
        env_lib,
        loader=loader,
        require_skill_read=True,
        max_iters=8,
        name="XiaoDengLibrary",
    )
    trace_lib = await collect_agent_trace(
        agent_lib,
        UserMsg(name="user", content=f"{obs_lib['brief']} Hãy nộp phương án qua `submit_plan`."),
    )
    passed_lib, score_lib, reason_lib = env_lib.evaluate()

    print("=== CH07 LIVE 1: SKILL EVOLUTION AFTER ===")
    print(
        json.dumps(
            {
                "riverbank_after": {
                    "passed": passed_a,
                    "score": score_a,
                    "reason": reason_a,
                    "turns": trace_after.turns,
                    "tool_calls": trace_after.tool_calls,
                    "submissions": len(env_after.submissions),
                    "input_tokens": trace_after.input_tokens,
                    "output_tokens": trace_after.output_tokens,
                    "cache_hit_tokens": trace_after.cache_hit_tokens,
                    "elapsed_ms": round(trace_after.elapsed_ms, 1),
                },
                "library_scope_check": {
                    "passed": passed_lib,
                    "score": score_lib,
                    "reason": reason_lib,
                    "turns": trace_lib.turns,
                    "tool_calls": trace_lib.tool_calls,
                },
                "reme_recalled_count": len(recalled),
                "skill_chars": len(evolved_text),
            },
            ensure_ascii=False,
        )
    )

    assert "Skill" in trace_after.tool_calls
    assert passed_a is True
    assert score_a >= score_b
    assert passed_lib is True


@pytest.mark.asyncio
async def test_live_program_self_correction(tmp_path: Path) -> None:
    """Kịch bản 2: Agent đọc script kiểm tra bị bug, chạy test thấy lỗi, tự sửa và pass 7/7."""
    checker_path = tmp_path / "town_checker.py"
    checker_path.write_text(BUGGY_CHECKER_CODE, encoding="utf-8")

    before_verify = run_checker_verification(BUGGY_CHECKER_CODE)
    assert before_verify["passed"] is False

    agent = Agent(
        name="CodeRepairAgent",
        system_prompt=(
            "Bạn là kỹ sư tự sửa mã nguồn. Quy trình bắt buộc:\n"
            "1. Gọi `read_checker_code` để đọc mã nguồn hiện tại.\n"
            "2. Gọi `run_checker_tests` để xem các test đang fail.\n"
            "3. Sửa toàn bộ lỗi rồi ghi lại bằng `write_checker_code` "
            "(KHÔNG dùng import, class, global, dunder; giữ chữ ký `check_town_plan(plan, venue, inventory)` "
            "trả dict `{'ok': bool, 'errors': list[str], 'total_power_w': int|None}`; "
            "khi hợp lệ phải trả `errors=[]`, tuyệt đối không ghi chuỗi DEBUG vào `errors`; "
            "kiểm tra đủ required keys, số nguyên không âm không phải bool, tồn kho, min_lanterns/min_chairs/"
            "min_speakers/max_speakers, max_volume, và công suất `lanterns*unit['lantern'] + speakers*unit['speaker'] + (overhead_w nếu lanterns>0) <= power_limit_w`).\n"
            "4. Gọi `run_checker_tests` xác nhận đạt 7/7 test.\n"
            "5. Tóm tắt ngắn gọn các lỗi đã sửa bằng tiếng Việt."
        ),
        model=create_deepseek_model(temperature=0.0, thinking_enable=False, max_tokens=1800),
        toolkit=Toolkit(tools=build_program_repair_tools(checker_path)),
        middlewares=[TracingMiddleware()],
        state=AgentState(
            permission_context=build_scoped_permission_context(
                ["write_checker_code", "run_checker_tests"]
            )
        ),
        react_config=ReActConfig(max_iters=12),
    )
    trace = await collect_agent_trace(
        agent,
        UserMsg(name="user", content="Hãy chẩn đoán và sửa toàn bộ lỗi trong `check_town_plan` cho tới khi pass hết test."),
    )
    after_verify = run_checker_verification(checker_path.read_text(encoding="utf-8"))

    print("\n=== CH07 LIVE 2: PROGRAM SELF-CORRECTION ===")
    print(
        json.dumps(
            {
                "before": before_verify,
                "after": after_verify,
                "turns": trace.turns,
                "tool_calls": trace.tool_calls,
                "input_tokens": trace.input_tokens,
                "output_tokens": trace.output_tokens,
                "cache_hit_tokens": trace.cache_hit_tokens,
                "elapsed_ms": round(trace.elapsed_ms, 1),
            },
            ensure_ascii=False,
        )
    )

    assert "read_checker_code" in trace.tool_calls
    assert "write_checker_code" in trace.tool_calls
    assert "run_checker_tests" in trace.tool_calls
    assert after_verify["passed"] is True
    assert after_verify["passed_count"] == after_verify["total_count"]


@pytest.mark.asyncio
async def test_live_candidate_selection_with_openjudge_and_archive(tmp_path: Path) -> None:
    """Kịch bản 3: Chấm 2 ứng viên skill bằng verifier + OpenJudge và chặn thoái hóa trong CandidateArchive."""
    weak_skill = (
        "---\n"
        "name: mini-town-planner\n"
        "description: Gợi ý sơ lược.\n"
        "---\n\n"
        "Cứ chọn khoảng 6 đèn lồng và 2 loa cho sáng, thiếu trường nào thì coi như bằng 0 rồi nộp ngay."
    )
    strong_skill = REFERENCE_SKILL_SPEC
    regressed_skill = (
        "---\n"
        "name: mini-town-planner\n"
        "description: Bản rút gọn quá mức.\n"
        "---\n\n"
        "Bỏ qua bước kiểm tra kho và áp dụng quy tắc yên tĩnh của thư viện cho mọi địa điểm."
    )

    # Tạo 2 trajectory thật từ MiniTownEnv để OpenJudge TrajectoryStepEfficiencyGrader đánh giá
    env_weak = MiniTownEnv()
    env_weak.reset("riverbank_relay")
    env_weak.step("submit_plan", {"lanterns": 6, "chairs": 4, "speakers": 2, "volume": 2})
    _, env_score_weak, _ = env_weak.evaluate()

    env_strong = MiniTownEnv()
    env_strong.reset("riverbank_relay")
    env_strong.step("inspect_venue", {})
    env_strong.step("inspect_inventory", {})
    env_strong.step("preview_plan", {"lanterns": 5, "chairs": 4, "speakers": 1, "volume": 2})
    env_strong.step("submit_plan", {"lanterns": 5, "chairs": 4, "speakers": 1, "volume": 2})
    _, env_score_strong, _ = env_strong.evaluate()

    task_prompt = "Đánh giá tài liệu SKILL.md hướng dẫn sắp xếp thiết bị an toàn tại Thị trấn Đèn Lồng (Mini Town)."
    rep_weak = await evaluate_candidate_with_openjudge(
        task_prompt,
        weak_skill,
        reference_response=REFERENCE_SKILL_SPEC,
        env_score=env_score_weak,
        trajectory_messages=env_weak.to_trajectory_messages(),
        reference_step_count=4,
        use_llm_judge=True,
    )
    rep_strong = await evaluate_candidate_with_openjudge(
        task_prompt,
        strong_skill,
        reference_response=REFERENCE_SKILL_SPEC,
        env_score=env_score_strong,
        trajectory_messages=env_strong.to_trajectory_messages(),
        reference_step_count=4,
        use_llm_judge=True,
    )
    rep_regressed = await evaluate_candidate_with_openjudge(
        task_prompt,
        regressed_skill,
        reference_response=REFERENCE_SKILL_SPEC,
        env_score=0.35,
        use_llm_judge=True,
    )

    assert rep_weak["ok"] is True and rep_weak["combined_score"] is not None
    assert rep_strong["ok"] is True and rep_strong["combined_score"] is not None
    assert rep_regressed["ok"] is True and rep_regressed["combined_score"] is not None

    archive = CandidateArchive(tmp_path / "archive")
    archive.record_candidate("v1_weak", weak_skill, rep_weak["combined_score"], "Skill yếu ban đầu", metrics=rep_weak)
    archive.record_candidate(
        "v2_reference_baseline",
        strong_skill,
        rep_strong["combined_score"],
        "Skill chuẩn đối chiếu (baseline tham chiếu, không phải bản tự sinh)",
        parent_id="v1_weak",
        metrics=rep_strong,
    )
    archive.record_candidate(
        "v3_regressed",
        regressed_skill,
        rep_regressed["combined_score"],
        "Skill bị suy thoái sau cắt gọn",
        parent_id="v2_reference_baseline",
        metrics=rep_regressed,
    )

    print("\n=== CH07 LIVE 3: OPENJUDGE + CANDIDATE ARCHIVE ===")
    print(
        json.dumps(
            {
                "v1_weak": rep_weak,
                "v2_reference_baseline": rep_strong,
                "v3_regressed": rep_regressed,
                "active_after_all": archive.get_active().version_id,
                "best": archive.select_best().version_id,
                "history": archive.history,
            },
            ensure_ascii=False,
        )
    )

    assert rep_strong["combined_score"] > rep_weak["combined_score"]
    assert rep_strong["combined_score"] > rep_regressed["combined_score"]
    assert archive.select_best().version_id == "v2_reference_baseline"
    assert archive.get_active().version_id == "v2_reference_baseline"
    assert "openjudge.graders.text.similarity" not in sys.modules
