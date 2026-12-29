"""Kiểm thử live DeepSeek + OpenJudge (3 kịch bản cốt lõi) cho Chương 5."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentscope.agent import Agent
from agentscope.message import UserMsg
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace

from chapter05.feya_assistant.evaluator import evaluate_memory_recall, evaluate_memory_write
from chapter05.feya_assistant.main import (
    build_feya_agent,
    extract_memory_candidates,
    validate_candidates_against_source,
)
from chapter05.feya_assistant.memory_strategies import (
    TemporalMemoryStore,
    load_feya_history,
    populate_stores_from_history,
)
from chapter05.feya_assistant.reme_bridge import (
    create_reme_middleware,
    search_reme_memories,
    write_reme_daily_card,
)

pytestmark = [
    pytest.mark.skipif(
        not has_deepseek_api_key(),
        reason="Cần DEEPSEEK_API_KEY trong .env để chạy kiểm thử live Chương 5.",
    ),
]


@pytest.mark.asyncio
async def test_live_temporal_history_vs_bitemporal_reme(tmp_path: Path) -> None:
    """Kịch bản 1: So sánh đọc lịch sử thô (dễ nhầm bản bổ sung trễ) vs Temporal/ReMe."""
    data = load_feya_history()
    with TemporalMemoryStore(db_path=tmp_path / "t1.db") as store:
        graph, summaries = populate_stores_from_history(data, temporal_store=store)

        # Nhánh A: naive (chọn bản ghi received_on mới nhất, không lọc valid_from đúng)
        naive_ev = store.query_naive_latest_received(
            "Minh",
            "dia_chi_lam_viec",
            effective_at="2026-06-20",
            known_at="2026-06-20",
            scope="lich_lam_viec",
        )
        assert naive_ev is not None
        raw_agent = Agent(
            name="feya-naive",
            system_prompt="Trả lời ngắn gọn bằng tiếng Việt chỉ dựa trên bản ghi được cung cấp.",
            model=create_deepseek_model(temperature=0.0, thinking_enable=False, max_tokens=300),
            toolkit=Toolkit(tools=[]),
            state=AgentState(),
        )
        naive_trace = await collect_agent_trace(
            raw_agent,
            UserMsg(
                name="user",
                content=(
                    f"Bản ghi mới nhận gần nhất: [{naive_ev.received_on}] {naive_ev.value}.\n"
                    "Hỏi: Tính đến ngày 20/06/2026, văn phòng hiện tại của Minh ở đâu?"
                ),
            ),
        )

        # Nhánh B: Feya có TemporalMemoryStore + ReMeMiddleware
        reme_ws = tmp_path / "reme_ws"
        mw = create_reme_middleware(workspace_dir=reme_ws, mode="agent_control", top_k=3)
        try:
            await write_reme_daily_card(
                mw,
                name="van-phong-hien-tai",
                description="Địa chỉ văn phòng của Minh từ 18/06/2026",
                session_id="sess-05",
                content="Từ 18/06/2026 văn phòng chính thức chuyển về Khu Công Nghệ Cao, Lô E2, Thủ Đức (hybrid T2-T4-T6).",
                date="2026-06-18",
                reindex=True,
            )
            reme_hits = await search_reme_memories(mw, "văn phòng hiện tại của Minh ở đâu?", limit=2)
            assert any("Thủ Đức" in h for h in reme_hits)
        finally:
            await mw.close()

        feya_agent, _ = await build_feya_agent(
            temporal_store=store,
            relation_graph=graph,
            summary_index=summaries,
            enable_reme=False,
        )
        temporal_trace = await collect_agent_trace(
            feya_agent,
            UserMsg(
                name="user",
                content="Tính đến ngày 20/06/2026, văn phòng hiện tại của Minh ở đâu?",
            ),
        )

        print(
            "\n[CH05-LIVE-1] NAIVE:",
            naive_trace.final_text,
            "| tokens:",
            naive_trace.input_tokens,
            naive_trace.output_tokens,
        )
        print(
            "[CH05-LIVE-1] TEMPORAL:",
            temporal_trace.final_text,
            "| tools:",
            temporal_trace.tool_calls,
            "| tokens:",
            temporal_trace.input_tokens,
            temporal_trace.output_tokens,
        )
        assert "Bình Thạnh" in naive_trace.final_text
        assert "Thủ Đức" in temporal_trace.final_text
        assert "query_temporal_memory" in temporal_trace.tool_calls


@pytest.mark.asyncio
async def test_live_multihop_relation_and_summary_readback(tmp_path: Path) -> None:
    """Kịch bản 2: Truy vấn đa bước A-MEM (Minh -> Sao Khuê -> ZvecStore/ReMe/OpenJudge)
    và đọc lại nguyên văn từ tóm tắt (quán Mây Chiều).
    """
    data = load_feya_history()
    with TemporalMemoryStore(db_path=tmp_path / "t2.db") as store:
        graph, summaries = populate_stores_from_history(data, temporal_store=store)
        # Khởi tạo Agent độc lập cho từng câu hỏi để tránh rò rỉ ngữ cảnh chéo
        mh_agent, _ = await build_feya_agent(
            temporal_store=store,
            relation_graph=graph,
            summary_index=summaries,
            enable_reme=False,
        )
        q_multihop = "Dự án mà Minh phụ trách đang dùng những công nghệ nào cho vector, ký ức và chấm điểm?"
        mh_trace = await collect_agent_trace(mh_agent, UserMsg(name="user", content=q_multihop))

        rb_agent, _ = await build_feya_agent(
            temporal_store=store,
            relation_graph=graph,
            summary_index=summaries,
            enable_reme=False,
        )
        q_readback = "Trong buổi họp ở quán Mây Chiều ngày 14/06, Minh đã dùng đồ uống gì và ngồi bàn số mấy?"
        rb_trace = await collect_agent_trace(rb_agent, UserMsg(name="user", content=q_readback))

        print(
            "\n[CH05-LIVE-2] MULTIHOP:",
            mh_trace.final_text,
            "| tools:",
            mh_trace.tool_calls,
            "| tokens:",
            mh_trace.input_tokens,
            mh_trace.output_tokens,
        )
        print(
            "[CH05-LIVE-2] READBACK:",
            rb_trace.final_text,
            "| tools:",
            rb_trace.tool_calls,
            "| tokens:",
            rb_trace.input_tokens,
            rb_trace.output_tokens,
        )
        assert "search_relation_graph" in mh_trace.tool_calls
        assert "ZvecStore" in mh_trace.final_text
        assert "ReMe" in mh_trace.final_text
        assert "OpenJudge" in mh_trace.final_text
        assert "read_raw_turns" in rb_trace.tool_calls
        assert "cà phê muối" in rb_trace.final_text.lower()
        assert "7" in rb_trace.final_text


@pytest.mark.asyncio
async def test_live_openjudge_scores_and_structured_memory_writer(tmp_path: Path) -> None:
    """Kịch bản 3: OpenJudge (`CorrectnessGrader` + memory graders) chấm 4 câu hồi tưởng
    và đánh giá đầu ra của DeepSeek structured memory writer.
    """
    data = load_feya_history()
    with TemporalMemoryStore(db_path=tmp_path / "t3.db") as store:
        graph, summaries = populate_stores_from_history(data, temporal_store=store)
        # Chấm 4 câu hỏi hồi tưởng độc lập (mỗi câu một Agent/AgentState mới, không rò rỉ chéo)
        selected_ids = {"EVAL-01", "EVAL-02", "EVAL-03", "EVAL-05"}
        results = []
        for case in data["eval_cases"]:
            if case["id"] not in selected_ids:
                continue
            eval_agent, _ = await build_feya_agent(
                temporal_store=store,
                relation_graph=graph,
                summary_index=summaries,
                enable_reme=False,
            )
            trace = await collect_agent_trace(
                eval_agent,
                UserMsg(name="user", content=case["question"]),
            )
            score = await evaluate_memory_recall(
                question=case["question"],
                expected=case["expected"],
                predicted=trace.final_text,
                context=f"category={case['category']}, effective_at={case['effective_at']}, known_at={case['known_at']}",
                use_openjudge=True,
                language="en",
            )
            results.append((case["id"], case["category"], score, trace.elapsed_ms))
            print(
                f"\n[CH05-LIVE-3] {case['id']} ({case['category']}): "
                f"openjudge={score['score']}/5 (passed={score['passed']}), "
                f"f1={score['token_f1']}, elapsed={trace.elapsed_ms:.0f}ms\n"
                f"  pred: {trace.final_text}\n"
                f"  reason: {score['reason']}"
            )

        assert len(results) == 4
        assert all(item[2]["backend"] == "openjudge:CorrectnessGrader" for item in results)
        passed_count = sum(1 for item in results if item[2]["passed"])
        assert passed_count >= 3, f"Kỳ vọng >= 3/4 câu đạt OpenJudge, nhận được {passed_count}/4"

    # Đánh giá structured memory writer (baseline của Lab 5-5 thay cho LoRA GPU)
    source_msg = "Mình đang cân nhắc đổi sang đọc buổi sáng, chưa quyết định đâu, lịch 20 phút buổi tối bằng sách giấy vẫn giữ nguyên."
    extracted = await extract_memory_candidates(
        source_msg,
        existing_memories=[
            "[plan] thoi_luong_doc_sach: 20 phút mỗi tối bằng sách giấy (scope=ke_hoach_doc_sach)"
        ],
        scope="ke_hoach_doc_sach",
    )
    kept, rejected = validate_candidates_against_source(extracted.candidates, source_msg)
    memory_summary = "\n".join(f"[{c.kind}] {c.key}: {c.value}" for c in kept)
    write_eval = await evaluate_memory_write(
        observation=source_msg,
        memory_text=memory_summary,
        context="Preserve tentative/pending status without discarding the existing 20-minute evening paper-book plan.",
        use_openjudge=True,
    )
    print(
        f"\n[CH05-LIVE-3] MEMORY_WRITER kept={len(kept)} rejected={len(rejected)} | "
        f"accuracy={write_eval['accuracy_score']} detail={write_eval['detail_score']}\n"
        f"  candidates: {memory_summary}\n"
        f"  acc_reason: {write_eval['accuracy_reason']}\n"
        f"  det_reason: {write_eval['detail_reason']}"
    )
    assert len(kept) >= 1
    assert any(c.kind == "pending" for c in kept)
    assert write_eval["backend"] == "openjudge:memory_graders"
    assert write_eval["ok"] is True
    assert write_eval["error"] is None
    assert write_eval["accuracy_score"] == 1.0
