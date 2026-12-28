"""Lab 4-2 (--live): So sánh Không RAG vs RAGMiddleware (agentic) và Kiểm chứng Abstention."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentscope.agent import Agent
from agentscope.message import UserMsg

from chapter04.travel_assistant.main import build_travel_assistant_v4
from chapter04.travel_assistant.rag_setup import (
    DEFAULT_GUIDES_DIR,
    DEFAULT_OUTPUTS_DIR,
    build_travel_knowledge_base,
)
from shared.config import create_deepseek_model
from shared.embeddings import LocalEmbeddingModel
from shared.trace_view import TraceSummary, collect_agent_trace

INTERNAL_QUESTION = (
    "Chỉ dựa vào cẩm nang du lịch được cung cấp: "
    "(1) Giá vé khứ hồi tuyến tàu cổ Đà Lạt – Trại Mát (mã DL-TR-07) là bao nhiêu? "
    "(2) Villa Thông Xanh (`DL-VT-42`) có mã ưu đãi nào để được trả phòng muộn và tới mấy giờ? "
    "(3) Đại Nội Huế mở cửa khung giờ mùa đông ra sao? "
    "Hãy ghi rõ tên tệp nguồn."
)

ABSENT_QUESTION = (
    "Chỉ dựa vào cẩm nang du lịch được cung cấp: "
    "Sáng mai ở Đại Nội Huế sẽ phải xếp hàng chờ bao nhiêu phút, và sân bay Liên Khương "
    "sẽ mở chính xác cổng kiểm soát an ninh số mấy? Nếu tài liệu không có dữ liệu, hãy nói rõ."
)


async def run_no_rag_vs_rag(*, db_dir: Path | None = None) -> dict[str, TraceSummary]:
    target_db = db_dir or (DEFAULT_OUTPUTS_DIR / "lab4_2_zvec")
    emb = LocalEmbeddingModel()

    no_rag_agent = Agent(
        name="baseline-no-rag",
        system_prompt=(
            "Bạn là trợ lý du lịch. Nếu không có tài liệu nội bộ để xác minh mã nội bộ "
            "hay chính sách mô phỏng riêng, hãy nói rõ bạn không có thông tin đó."
        ),
        model=create_deepseek_model(model="deepseek-chat", temperature=0.0, thinking_enable=False, max_tokens=600),
    )
    no_rag_summary = await collect_agent_trace(
        no_rag_agent,
        UserMsg(name="user", content=INTERNAL_QUESTION),
    )

    kb = await build_travel_knowledge_base(
        docs_dir=DEFAULT_GUIDES_DIR,
        db_dir=target_db,
        embedding_model=emb,
    )
    try:
        rag_agent, _, _ = await build_travel_assistant_v4(
            kb=kb,
            rag_mode="agentic",
            rag_top_k=5,
            memory_backend="sqlite",
            prefs_db_path=DEFAULT_OUTPUTS_DIR / "lab4_2_prefs.db",
            workspace_dir=DEFAULT_OUTPUTS_DIR / "lab4_2_workspace",
            user_id="lab4-2",
            task_id="grounding",
        )
        rag_summary = await collect_agent_trace(
            rag_agent,
            UserMsg(name="user", content=INTERNAL_QUESTION),
        )
    finally:
        await kb.vector_store.__aexit__(None, None, None)

    return {"no_rag": no_rag_summary, "with_rag": rag_summary}


async def run_abstention(*, db_dir: Path | None = None) -> TraceSummary:
    target_db = db_dir or (DEFAULT_OUTPUTS_DIR / "lab4_2_zvec")
    emb = LocalEmbeddingModel()
    kb = await build_travel_knowledge_base(
        docs_dir=DEFAULT_GUIDES_DIR,
        db_dir=target_db,
        embedding_model=emb,
    )
    try:
        abstain_agent, _, _ = await build_travel_assistant_v4(
            kb=kb,
            rag_mode="agentic",
            rag_top_k=4,
            memory_backend="sqlite",
            prefs_db_path=DEFAULT_OUTPUTS_DIR / "lab4_2_prefs.db",
            workspace_dir=DEFAULT_OUTPUTS_DIR / "lab4_2_workspace",
            user_id="lab4-2",
            task_id="abstention",
        )
        return await collect_agent_trace(
            abstain_agent,
            UserMsg(name="user", content=ABSENT_QUESTION),
        )
    finally:
        await kb.vector_store.__aexit__(None, None, None)


async def run_live(*, db_dir: Path | None = None) -> dict[str, TraceSummary]:
    target_db = db_dir or (DEFAULT_OUTPUTS_DIR / "lab4_2_zvec")
    compare = await run_no_rag_vs_rag(db_dir=target_db)
    abstention = await run_abstention(db_dir=target_db)
    return {**compare, "abstention": abstention}


def _print_summary(title: str, s: TraceSummary) -> None:
    print(f"\n### {title}")
    print(
        f"- turns={s.turns} | tools={s.tool_calls} | in={s.input_tokens} | out={s.output_tokens} | "
        f"cache_hit={s.cache_hit_tokens} | elapsed={s.elapsed_ms:.1f} ms"
    )
    print(f"\n{s.final_text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4-2: Grounded Answers & Abstention")
    parser.add_argument("--live", action="store_true", help="Gọi DeepSeek API thật.")
    args = parser.parse_args()
    if not args.live:
        print("Thêm cờ `--live` để chạy đối chiếu Không RAG vs RAGMiddleware với DeepSeek API.")
        print("Ví dụ: uv run python -m chapter04.labs.lab4_2_grounded_answers --live")
        return
    results = asyncio.run(run_live())
    _print_summary("1. Không RAG (baseline)", results["no_rag"])
    _print_summary("2. Có RAGMiddleware (agentic + ZvecStore)", results["with_rag"])
    _print_summary("3. Kiểm chứng Abstention (ngoài tài liệu)", results["abstention"])


if __name__ == "__main__":
    main()
