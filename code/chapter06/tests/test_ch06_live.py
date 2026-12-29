"""Kiểm thử live DeepSeek + OpenJudge (3 kịch bản cốt lõi) cho Chương 6."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentscope.message import UserMsg

from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace

from chapter06.labs.lab6_2_subagent_isolation import compare_isolated_vs_stuffed
from chapter06.studio.agents import DEFAULT_BRIEF_PATH, create_engineer_writer
from chapter06.studio.critic import evaluate_editorial_draft, format_critic_report
from chapter06.studio.reconciler import format_reconciliation_report, reconcile_artifacts
from chapter06.studio.team_workflow import build_editorial_team, run_editorial_team

pytestmark = [
    pytest.mark.skipif(
        not has_deepseek_api_key(),
        reason="Cần DEEPSEEK_API_KEY trong .env để chạy kiểm thử live Chương 6.",
    ),
]


@pytest.mark.asyncio
async def test_live_team_pipeline_produces_reconciled_studio_artifacts(tmp_path: Path) -> None:
    """Kịch bản 1: TeamPipeline trọn vòng từ async_rate_limiter.md -> article.md + rate_limiter.py -> PASS reconciler."""
    brief = DEFAULT_BRIEF_PATH.read_text(encoding="utf-8")
    ws = tmp_path / "team_ws"
    team = build_editorial_team(ws, reset_members=True, max_iters=10)

    metrics = await run_editorial_team(team, brief)
    print(
        "\n[CH06-LIVE-1] TEAM METRICS:",
        {k: v for k, v in metrics.items() if k != "final_text"},
    )
    print("[CH06-LIVE-1] LEADER SUMMARY:", metrics["final_text"][:400])

    doc_path = ws / "article.md"
    code_path = ws / "rate_limiter.py"
    assert doc_path.is_file(), f"Thiếu article.md trong {list(ws.iterdir())}"
    assert code_path.is_file(), f"Thiếu rate_limiter.py trong {list(ws.iterdir())}"

    report = reconcile_artifacts(doc_path, code_path, run_code_check=True)
    print("[CH06-LIVE-1] RECONCILE:\n" + format_reconciliation_report(report))

    assert metrics["team_assign_count"] >= 2
    assert report["ok"] is True, f"Reconciliation failed: {report['issues']}"
    assert report["runtime_ok"] is True
    # Xác nhận reset_members=True dọn sạch context sau khi Leader trả lời xong
    for name, member in team.members.items():
        assert member.agent.state.context == [], f"Member {name} chưa được reset context!"


@pytest.mark.asyncio
async def test_live_subagent_isolation_vs_stuffed_history() -> None:
    """Kịch bản 2: So sánh sub-agent cô lập vs agent đơn bị nhồi log nháp nhiễu."""
    res = await compare_isolated_vs_stuffed()
    print("\n[CH06-LIVE-2] STUFFED:", res["stuffed"])
    print("[CH06-LIVE-2] ISOLATED:", res["isolated"])

    assert res["isolated"]["input_tokens"] < res["stuffed"]["input_tokens"]
    assert res["isolated"]["leaked_deprecated_terms"] == 0
    assert "AsyncTokenBucketRateLimiter" in res["isolated"]["text"]
    assert "try_acquire" in res["isolated"]["text"]
    assert "acquire" in res["isolated"]["text"]


@pytest.mark.asyncio
async def test_live_openjudge_critic_revision_loop_improves_score(tmp_path: Path) -> None:
    """Kịch bản 3: Vòng phản biện OpenJudge Critic — bản nháp thiếu ví dụ bị điểm thấp, sửa ở vòng 2 tăng điểm."""
    brief = DEFAULT_BRIEF_PATH.read_text(encoding="utf-8")
    ws = tmp_path / "critic_ws"
    ws.mkdir(parents=True, exist_ok=True)

    weak_draft = (
        "# Rate Limiter bất đồng bộ\n\n"
        "Token bucket là thuật toán phổ biến để giới hạn tốc độ gọi API trong Python. "
        "Bucket giữ số token nhất định và nạp lại theo thời gian. "
        "Khi có request mới, hệ thống kiểm tra token trước khi xử lý.\n"
    )
    eval_v1 = await evaluate_editorial_draft(brief, weak_draft, use_llm_judge=True)
    print("\n[CH06-LIVE-3] ROUND 1 CRITIC:\n" + format_critic_report(eval_v1))
    assert eval_v1["ok"] is True, f"OpenJudge v1 lỗi: {eval_v1['error']}"
    assert eval_v1["overall_score"] is not None

    # Agent độc lập (fresh context) sửa bản nháp theo đúng góp ý của OpenJudge Critic
    writer = create_engineer_writer(
        ws,
        model=create_deepseek_model(temperature=0.0, thinking_enable=False, max_tokens=4096),
    )
    feedback_text = "\n".join(f"- {fb}" for fb in eval_v1["feedback"])
    revise_prompt = (
        f"Đây là brief gốc:\n{brief}\n\n"
        f"Đây là bản nháp vòng 1 bị đánh điểm thấp ({eval_v1['overall_score']}/5):\n{weak_draft}\n\n"
        f"Góp ý từ OpenJudge Critic:\n{feedback_text}\n\n"
        "Hãy viết lại `article.md` và `rate_limiter.py` đầy đủ, đồng bộ bằng `write_workspace_file`."
    )
    trace = await collect_agent_trace(writer, UserMsg(name="user", content=revise_prompt))
    print(
        "[CH06-LIVE-3] REVISE TRACE:",
        {
            "turns": trace.turns,
            "tools": trace.tool_calls,
            "input_tokens": trace.input_tokens,
            "output_tokens": trace.output_tokens,
            "elapsed_ms": round(trace.elapsed_ms, 1),
        },
    )

    revised_doc = (ws / "article.md").read_text(encoding="utf-8")
    revised_code = (ws / "rate_limiter.py").read_text(encoding="utf-8")
    eval_v2 = await evaluate_editorial_draft(
        brief,
        revised_doc,
        code_text=revised_code,
        use_llm_judge=True,
    )
    print("\n[CH06-LIVE-3] ROUND 2 CRITIC:\n" + format_critic_report(eval_v2))

    rec = reconcile_artifacts(ws / "article.md", ws / "rate_limiter.py", run_code_check=True)
    print("[CH06-LIVE-3] ROUND 2 RECONCILE:\n" + format_reconciliation_report(rec))

    assert eval_v2["ok"] is True, f"OpenJudge v2 lỗi: {eval_v2['error']}"
    assert eval_v2["overall_score"] is not None
    assert eval_v2["overall_score"] > eval_v1["overall_score"]
    assert rec["ok"] is True
