"""Lab 4-1 (offline, 0 LLM token): So sánh Dense vs BM25 vs RRF vs Hybrid Rerank trên ZvecStore."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agentscope.message import TextBlock
from agentscope.rag import Chunk, VectorSearchResult

from chapter04.travel_assistant.rag_setup import (
    DEFAULT_GUIDES_DIR,
    DEFAULT_OUTPUTS_DIR,
    build_travel_knowledge_base,
    compute_bm25_scores,
    expand_chunk_neighbors,
    hybrid_rerank_details,
    merge_candidate_union,
    reciprocal_rank_fusion,
)
from shared.embeddings import LocalEmbeddingModel

LAB_QUERIES: list[dict[str, Any]] = [
    {
        "label": "Mã thực thể tàu Đà Lạt",
        "query": "Giá vé khứ hồi tàu lửa Đà Lạt đi Trại Mát DL-TR-07",
        "expected_source": "da_lat_guide.md",
        "expected_keyword": "150.000",
    },
    {
        "label": "Câu hỏi tự nhiên (Đại Nội Huế)",
        "query": "Giờ mở cửa mùa hè và mùa đông Đại Nội Huế",
        "expected_source": "hue_guide.md",
        "expected_keyword": "07:00",
    },
    {
        "label": "Mã vé Hội An",
        "query": "Giá vé tham quan Phố cổ Hội An HA-PC-05",
        "expected_source": "hoi_an_guide.md",
        "expected_keyword": "80.000",
    },
    {
        "label": "Mã xe buýt sân bay",
        "query": "Chuyến cuối và giá vé xe buýt sân bay Liên Khương LK-BUS-01",
        "expected_source": "transport_rules_2026.md",
        "expected_keyword": "19:00",
    },
    {
        "label": "Diễn đạt đời thường (không mã)",
        "query": "muốn tìm nhà gỗ yên tĩnh giữa rừng thông tự nhận phòng và trả phòng muộn",
        "expected_source": "da_lat_guide.md",
        "expected_keyword": "DOC-SACH-3N2D",
    },
    {
        "label": "Ngữ nghĩa paraphrase (hoàn hủy sát giờ)",
        "query": "hủy chỗ sát ngày khởi hành bị phạt bao nhiêu phần trăm",
        "expected_source": "transport_rules_2026.md",
        "expected_keyword": "15%",
    },
    {
        "label": "Ngữ nghĩa paraphrase (cấm xe phố đi bộ)",
        "query": "buổi tối mấy giờ hạn chế ô tô xe máy đi vào khu trung tâm cổ",
        "expected_source": "hoi_an_guide.md",
        "expected_keyword": "21:30",
    },
]


def _chunk_matches(result: VectorSearchResult, source: str, keyword: str) -> bool:
    text = result.chunk.content.text if isinstance(result.chunk.content, TextBlock) else ""
    return result.chunk.source == source and keyword in text


def _metrics_at_k(
    results: list[VectorSearchResult],
    source: str,
    keyword: str,
    k: int = 3,
) -> tuple[bool, float, float, float]:
    top = results[:k]
    hit_at_1 = bool(top and _chunk_matches(top[0], source, keyword))
    relevant_hits = 1 if any(_chunk_matches(r, source, keyword) for r in top) else 0
    rr = 0.0
    for rank, r in enumerate(results, start=1):
        if _chunk_matches(r, source, keyword):
            rr = 1.0 / rank
            break
    return hit_at_1, relevant_hits / k, float(relevant_hits), rr


async def run_lab(*, db_dir: Path | None = None, top_k: int = 6) -> dict[str, Any]:
    target_db = db_dir or (DEFAULT_OUTPUTS_DIR / "lab4_1_zvec")
    emb = LocalEmbeddingModel()
    kb = await build_travel_knowledge_base(
        docs_dir=DEFAULT_GUIDES_DIR,
        db_dir=target_db,
        embedding_model=emb,
        chunk_size=220,
        overlap=40,
    )
    try:
        all_chunks: list[tuple[str, Chunk]] = []
        for doc in await kb.list_documents():
            for ch in await kb.list_chunks(doc.document_id, offset=0, limit=50):
                all_chunks.append((doc.document_id, ch))
        all_texts = [
            ch.content.text if isinstance(ch.content, TextBlock) else ""
            for _, ch in all_chunks
        ]

        rows: list[dict[str, Any]] = []
        summary_counts = {
            name: {"hit1": 0, "p3_sum": 0.0, "r3_sum": 0.0, "rr_sum": 0.0}
            for name in ("dense", "bm25", "rrf", "hybrid")
        }

        for item in LAB_QUERIES:
            q = item["query"]
            src = item["expected_source"]
            kw = item["expected_keyword"]

            dense_hits = await kb.search([q], top_k=top_k)

            bm25_vals = compute_bm25_scores(q, all_texts)
            bm25_all = [
                VectorSearchResult(score=score, document_id=doc_id, chunk=ch)
                for (doc_id, ch), score in zip(all_chunks, bm25_vals)
            ]
            bm25_all.sort(key=lambda r: r.score, reverse=True)
            bm25_hits = bm25_all[:top_k]

            rrf_hits = reciprocal_rank_fusion([dense_hits, bm25_hits], k=60)[:top_k]
            # Hợp nhất ứng viên (dense top-K ∪ BM25 top-K) trước khi tái xếp hạng hybrid
            union_candidates = merge_candidate_union(dense_hits, bm25_hits)
            hybrid_details = hybrid_rerank_details(q, union_candidates, alpha=0.7)
            hybrid_hits = [d["result"] for d in hybrid_details][:top_k]

            row: dict[str, Any] = {
                "label": item["label"],
                "query": q,
                "expected": f"{src} ({kw})",
                "methods": {},
            }
            for name, ranked in (
                ("dense", dense_hits),
                ("bm25", bm25_hits),
                ("rrf", rrf_hits),
                ("hybrid", hybrid_hits),
            ):
                hit1, p3, r3, rr = _metrics_at_k(ranked, src, kw, k=3)
                summary_counts[name]["hit1"] += int(hit1)
                summary_counts[name]["p3_sum"] += p3
                summary_counts[name]["r3_sum"] += r3
                summary_counts[name]["rr_sum"] += rr
                row["methods"][name] = {
                    "top1": f"{ranked[0].chunk.source}#{ranked[0].chunk.chunk_index}" if ranked else "-",
                    "top1_score": round(ranked[0].score, 3) if ranked else 0.0,
                    "hit1": hit1,
                    "p3": round(p3, 3),
                    "r3": round(r3, 3),
                    "rr": round(rr, 3),
                }
            row["dl_neighbor_preview"] = None
            if item["label"] == "Mã thực thể tàu Đà Lạt" and hybrid_hits:
                neighbors = await expand_chunk_neighbors(kb, hybrid_hits[0], window=1)
                row["dl_neighbor_preview"] = [
                    (c.source, c.chunk_index, len(c.content.text) if isinstance(c.content, TextBlock) else 0)
                    for c in neighbors
                ]
            rows.append(row)

        n = len(LAB_QUERIES)
        aggregates = {
            name: {
                "hit1": f"{vals['hit1']}/{n}",
                "mean_p3": round(vals["p3_sum"] / n, 3),
                "mean_r3": round(vals["r3_sum"] / n, 3),
                "mrr": round(vals["rr_sum"] / n, 3),
            }
            for name, vals in summary_counts.items()
        }
        return {"rows": rows, "aggregates": aggregates, "total_chunks": len(all_chunks)}
    finally:
        await kb.vector_store.__aexit__(None, None, None)


def main() -> None:
    report = asyncio.run(run_lab())
    print(f"# Lab 4-1: So sánh Dense vs BM25 vs RRF vs Hybrid Rerank ({report['total_chunks']} chunks)\n")
    print("| Truy vấn | Dense #1 (score) | BM25 #1 (score) | RRF #1 (score) | Hybrid #1 (score) | Đúng mong đợi |")
    print("| --- | --- | --- | --- | --- | --- |")
    for row in report["rows"]:
        m = row["methods"]
        print(
            f"| {row['label']} "
            f"| `{m['dense']['top1']}` ({m['dense']['top1_score']:.3f}, {'✅' if m['dense']['hit1'] else '❌'}) "
            f"| `{m['bm25']['top1']}` ({m['bm25']['top1_score']:.3f}, {'✅' if m['bm25']['hit1'] else '❌'}) "
            f"| `{m['rrf']['top1']}` ({m['rrf']['top1_score']:.3f}, {'✅' if m['rrf']['hit1'] else '❌'}) "
            f"| `{m['hybrid']['top1']}` ({m['hybrid']['top1_score']:.3f}, {'✅' if m['hybrid']['hit1'] else '❌'}) "
            f"| `{row['expected']}` |"
        )
    print("\n## Tổng hợp (lưu ý: truy vấn đơn mục tiêu có trần Precision@3 <= 1/3 ≈ 0.333)")
    for name, agg in report["aggregates"].items():
        print(
            f"- **{name}**: Hit@1={agg['hit1']} | Precision@3={agg['mean_p3']:.3f} "
            f"| Recall@3={agg['mean_r3']:.3f} | MRR={agg['mrr']:.3f}"
        )
    for row in report["rows"]:
        if row["dl_neighbor_preview"]:
            print(f"\n**Context expansion (window=1) quanh `{row['methods']['hybrid']['top1']}`:** {row['dl_neighbor_preview']}")


if __name__ == "__main__":
    main()
