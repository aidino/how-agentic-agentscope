"""Kiểm thử live với DeepSeek API cho Chương 4 (3 kịch bản: Grounding, Abstention & Cross-Session Memory)."""

from __future__ import annotations

from pathlib import Path

import pytest

from chapter04.labs.lab4_2_grounded_answers import run_abstention, run_no_rag_vs_rag
from chapter04.labs.lab4_3_cross_session_memory import run_live_agentic_memory
from shared.config import has_deepseek_api_key
from shared.trace_view import TraceSummary

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Chưa cấu hình DEEPSEEK_API_KEY trong môi trường hoặc .env",
)


def _print_compact(title: str, s: TraceSummary) -> None:
    hit_rate = (s.cache_hit_tokens / s.input_tokens * 100.0) if s.input_tokens > 0 else 0.0
    print(f"\n### {title}")
    print(
        f"- turns={s.turns} | tools={s.tool_calls} | input={s.input_tokens} | output={s.output_tokens} | "
        f"cache_hit={s.cache_hit_tokens} ({hit_rate:.1f}%) | elapsed={s.elapsed_ms:.1f} ms"
    )
    print(f"- final_text={s.final_text}")


@pytest.mark.asyncio
async def test_live_no_rag_vs_rag_grounded_citation(tmp_path: Path) -> None:
    """Kịch bản 1: Đối chiếu Không RAG vs RAGMiddleware có trích dẫn nguồn."""
    results = await run_no_rag_vs_rag(db_dir=tmp_path / "zvec_live")
    no_rag = results["no_rag"]
    with_rag = results["with_rag"]

    _print_compact("Live 1 — Không RAG (Baseline)", no_rag)
    _print_compact("Live 1 — Có RAGMiddleware (agentic + ZvecStore)", with_rag)

    # Không RAG không được tự bịa đúng mã ưu đãi nội bộ DOC-SACH-3N2D
    assert "DOC-SACH-3N2D" not in no_rag.final_text

    # Có RAGMiddleware phải gọi search_knowledge, trả đúng dữ liệu nội bộ & trích dẫn nguồn
    assert "search_knowledge" in with_rag.tool_calls
    assert "150.000" in with_rag.final_text
    assert "DOC-SACH-3N2D" in with_rag.final_text
    assert "15:30" in with_rag.final_text
    assert "da_lat_guide.md" in with_rag.final_text
    assert "hue_guide.md" in with_rag.final_text
    assert "07:30" in with_rag.final_text and "17:00" in with_rag.final_text


@pytest.mark.asyncio
async def test_live_abstention_on_absent_fact(tmp_path: Path) -> None:
    """Kịch bản 2: Hỏi chi tiết thời gian thực không có trong cẩm nang -> agent phải từ chối bịa."""
    abstention = await run_abstention(db_dir=tmp_path / "zvec_abstain")
    _print_compact("Live 2 — Abstention", abstention)

    assert "search_knowledge" in abstention.tool_calls
    lowered = abstention.final_text.lower()
    abstention_markers = (
        "không cung cấp",
        "không có thông tin",
        "không có dữ liệu",
        "không nêu",
        "không đề cập",
        "không ghi rõ",
    )
    assert any(marker in lowered for marker in abstention_markers), (
        f"Agent không thể hiện từ chối bịa đặt rõ ràng: {abstention.final_text}"
    )


@pytest.mark.asyncio
async def test_live_cross_session_preference_recall(tmp_path: Path) -> None:
    """Kịch bản 3: 2 phiên tách biệt qua AgenticMemoryMiddleware -> nhớ dị ứng hải sản & lưu trú yên tĩnh."""
    res = await run_live_agentic_memory(workdir=tmp_path / "agentic_mem")
    s1: TraceSummary = res["session1"]  # type: ignore[assignment]
    s2: TraceSummary = res["session2"]  # type: ignore[assignment]
    saved_files: list[str] = res["saved_files"]  # type: ignore[assignment]
    memory_md: str = res["memory_md"]  # type: ignore[assignment]

    print(f"\n[saved_files] {saved_files}")
    print(f"[MEMORY.md]\n{memory_md}")
    _print_compact("Live 3 — Phiên 1 (ghi nhớ sở thích)", s1)
    _print_compact("Live 3 — Phiên 2 (Agent mới hoàn toàn)", s2)

    assert "Write" in s1.tool_calls
    assert "MEMORY.md" in saved_files
    assert memory_md.strip()

    lowered_s2 = s2.final_text.lower()
    assert "hải sản" in lowered_s2, f"Phiên 2 không nhắc tới ràng buộc dị ứng hải sản: {s2.final_text}"
    assert "yên tĩnh" in lowered_s2, f"Phiên 2 không nhớ sở thích lưu trú yên tĩnh: {s2.final_text}"
