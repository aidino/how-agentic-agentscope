"""Thiết lập KnowledgeBase (ZvecStore + TextParser + ApproxTokenChunker) và Hybrid Rerank cho Chương 4."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentscope.message import TextBlock
from agentscope.rag import (
    ApproxTokenChunker,
    Chunk,
    KnowledgeBase,
    TextParser,
    VectorSearchResult,
    ZvecStore,
)

from shared.embeddings import LocalEmbeddingModel

_CHAPTER_DIR = Path(__file__).resolve().parents[1]
DEFAULT_GUIDES_DIR = _CHAPTER_DIR / "data" / "guides"
DEFAULT_OUTPUTS_DIR = _CHAPTER_DIR / "outputs"
DEFAULT_ZVEC_DB_DIR = DEFAULT_OUTPUTS_DIR / "zvec_db"
DEFAULT_COLLECTION_NAME = "vietnam_travel_guides"

_ENTITY_CODE_RE = re.compile(r"\b[A-Za-z]{2,}(?:[-_][A-Za-z0-9]+)+\b")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+|\d+(?:[.,]\d+)+|[^\W_]+", re.UNICODE)


def _strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (kể cả đ/Đ) để hỗ trợ đối chiếu từ khóa không dấu."""
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def tokenize_lexical(text: str, *, fold_accents: bool = False) -> list[str]:
    """Tách token bảo toàn mã thực thể (vd `DL-TR-07`) và con số định dạng tiền tệ."""
    raw = _strip_accents(text) if fold_accents else text
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(raw.lower()):
        tok = match.group(0)
        tokens.append(tok)
        # Bổ sung dạng bỏ dấu chấm/phẩy cho số tiền như `150.000` -> `150000`
        if any(ch.isdigit() for ch in tok) and ("." in tok or "," in tok):
            digits = re.sub(r"[.,]", "", tok)
            if digits:
                tokens.append(digits)
    return tokens


def extract_entity_codes(text: str) -> list[str]:
    """Trích xuất mã định danh/mã tuyến dạng `DL-TR-07`, `HUE-KD-02`, `DOC-SACH-3N2D`."""
    return [m.group(0).lower() for m in _ENTITY_CODE_RE.finditer(text)]


def compute_bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Tính điểm Okapi BM25 (IDF không âm kiểu Lucene) cho tập tài liệu tiếng Việt."""
    if not documents:
        return []
    q_tokens = tokenize_lexical(query, fold_accents=True)
    if not q_tokens:
        return [0.0] * len(documents)

    tokenized_docs = [tokenize_lexical(doc, fold_accents=True) for doc in documents]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)
    if avgdl == 0:
        return [0.0] * n_docs

    df: Counter[str] = Counter()
    for tokens in tokenized_docs:
        for term in set(tokens):
            df[term] += 1

    scores: list[float] = []
    for tokens in tokenized_docs:
        dl = len(tokens)
        tf = Counter(tokens)
        score = 0.0
        for term in set(q_tokens):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            doc_freq = df.get(term, 0)
            # IDF không âm giúp các tập tài liệu nhỏ không bị điểm âm khi term phổ biến
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def _chunk_text(result: VectorSearchResult) -> str:
    content = result.chunk.content
    return content.text if isinstance(content, TextBlock) else ""


def merge_candidate_union(
    dense_results: Sequence[VectorSearchResult],
    bm25_results: Sequence[VectorSearchResult],
) -> list[VectorSearchResult]:
    """Hợp nhất ứng viên (union) từ nhánh dense và nhánh BM25 theo ``(document_id, chunk_index)``.

    Giữ nguyên điểm cosine thật của nhánh dense nếu ứng viên có mặt trong ``dense_results``;
    các ứng viên chỉ có ở nhánh BM25 được gán ``score=0.0`` để không bịa điểm dense nhưng
    vẫn đi qua bước tái xếp hạng từ vựng / mã thực thể.
    """
    merged: dict[tuple[str, int], VectorSearchResult] = {}
    for result in dense_results:
        key = (result.document_id, result.chunk.chunk_index)
        existing = merged.get(key)
        if existing is None or result.score > existing.score:
            merged[key] = result
    for result in bm25_results:
        key = (result.document_id, result.chunk.chunk_index)
        if key not in merged:
            merged[key] = result.model_copy(update={"score": 0.0})
    return list(merged.values())


def hybrid_rerank_details(
    query: str,
    vector_results: list[VectorSearchResult],
    *,
    alpha: float = 0.7,
    bm25_results: Sequence[VectorSearchResult] | None = None,
) -> list[dict[str, Any]]:
    """Chấm điểm chi tiết hybrid (dense + BM25 + khớp mã thực thể) để phục vụ lab và phân tích."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha phải nằm trong [0.0, 1.0], nhận được: {alpha}")
    candidates = (
        merge_candidate_union(vector_results, bm25_results)
        if bm25_results is not None
        else list(vector_results)
    )
    if not candidates:
        return []

    texts = [_chunk_text(r) for r in candidates]
    bm25_raw = compute_bm25_scores(query, texts)
    max_bm25 = max(bm25_raw) if bm25_raw else 0.0

    entity_codes = extract_entity_codes(query)
    details: list[dict[str, Any]] = []
    for result, text, bm25_val in zip(candidates, texts, bm25_raw):
        dense_clamped = max(0.0, min(1.0, float(result.score)))
        bm25_norm = (bm25_val / max_bm25) if max_bm25 > 0.0 else 0.0

        if entity_codes:
            lowered = text.lower()
            code_hits = sum(1 for code in entity_codes if code in lowered)
            code_ratio = code_hits / len(entity_codes)
            lex_norm = 0.6 * bm25_norm + 0.4 * code_ratio
        else:
            code_ratio = 0.0
            lex_norm = bm25_norm

        hybrid_score = alpha * dense_clamped + (1.0 - alpha) * lex_norm
        details.append(
            {
                "result": result.model_copy(update={"score": round(hybrid_score, 6)}),
                "dense_score": float(result.score),
                "bm25_raw": bm25_val,
                "bm25_norm": bm25_norm,
                "entity_hit_ratio": code_ratio,
                "lexical_score": lex_norm,
                "hybrid_score": hybrid_score,
            }
        )

    details.sort(key=lambda item: item["hybrid_score"], reverse=True)
    return details


def hybrid_rerank(
    query: str,
    vector_results: list[VectorSearchResult],
    *,
    alpha: float = 0.7,
    bm25_results: Sequence[VectorSearchResult] | None = None,
) -> list[VectorSearchResult]:
    """Kết hợp dense score từ ZvecStore với lexical BM25/entity overlap.

    Công thức: ``score = alpha * dense_clamped + (1 - alpha) * lexical_norm``.
    Khi truyền thêm ``bm25_results``, hàm lấy hợp (union) hai nhánh trước khi rerank.
    Không làm thay đổi danh sách đầu vào.
    """
    return [
        item["result"]
        for item in hybrid_rerank_details(
            query,
            vector_results,
            alpha=alpha,
            bm25_results=bm25_results,
        )
    ]


async def hybrid_search_union(
    kb: KnowledgeBase,
    query: str,
    *,
    top_k: int = 5,
    candidate_k: int | None = None,
    alpha: float = 0.7,
) -> list[VectorSearchResult]:
    """Tìm kiếm lai union (dense top-K ∪ BM25 top-K) rồi tái xếp hạng bằng ``hybrid_rerank``."""
    pool_k = max(candidate_k or (top_k * 2), top_k)
    dense_hits = await kb.search([query], top_k=pool_k)

    all_chunks: list[tuple[str, Chunk]] = []
    for doc in await kb.list_documents():
        for ch in await kb.list_chunks(doc.document_id, offset=0, limit=200):
            all_chunks.append((doc.document_id, ch))
    if not all_chunks:
        return dense_hits[:top_k]

    all_texts = [
        ch.content.text if isinstance(ch.content, TextBlock) else ""
        for _, ch in all_chunks
    ]
    bm25_vals = compute_bm25_scores(query, all_texts)
    bm25_ranked = [
        VectorSearchResult(score=score, document_id=doc_id, chunk=ch)
        for (doc_id, ch), score in zip(all_chunks, bm25_vals)
        if score > 0.0
    ]
    bm25_ranked.sort(key=lambda r: r.score, reverse=True)
    bm25_hits = bm25_ranked[:pool_k]

    effective_alpha = min(alpha, 0.5) if extract_entity_codes(query) else alpha
    return hybrid_rerank(query, dense_hits, alpha=effective_alpha, bm25_results=bm25_hits)[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[VectorSearchResult]],
    *,
    k: int = 60,
) -> list[VectorSearchResult]:
    """Hợp nhất nhiều danh sách xếp hạng theo Reciprocal Rank Fusion (RRF).

    Mỗi ứng viên được định danh duy nhất bằng ``(document_id, chunk.chunk_index)``
    và chỉ đóng góp tối đa 1 lần cho mỗi nhánh xếp hạng.
    """
    if k <= 0:
        raise ValueError(f"k phải dương, nhận được: {k}")

    scores: dict[tuple[str, int], float] = {}
    items: dict[tuple[str, int], VectorSearchResult] = {}
    for ranking in rankings:
        seen: set[tuple[str, int]] = set()
        for rank, result in enumerate(ranking, start=1):
            key = (result.document_id, result.chunk.chunk_index)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            items[key] = result

    merged = [
        items[key].model_copy(update={"score": round(score, 6)})
        for key, score in scores.items()
    ]
    merged.sort(key=lambda r: r.score, reverse=True)
    return merged


async def build_travel_knowledge_base(
    docs_dir: Path,
    db_dir: Path,
    embedding_model: LocalEmbeddingModel,
    *,
    collection: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = 220,
    overlap: int = 40,
    reset: bool = True,
) -> KnowledgeBase:
    """Đọc Markdown tiếng Việt, cắt đoạn UTF-8 an toàn và nạp vào ZvecStore + KnowledgeBase.

    Lưu ý vòng đời: người gọi chịu trách nhiệm đóng ``kb.vector_store`` bằng
    ``await kb.vector_store.__aexit__(None, None, None)`` để giải phóng lock thư mục Zvec.
    """
    md_files = sorted(docs_dir.glob("*.md"))
    if not md_files:
        raise ValueError(f"Không tìm thấy tài liệu *.md nào trong {docs_dir}")

    db_dir.mkdir(parents=True, exist_ok=True)
    store = ZvecStore(path=str(db_dir), metric_type="COSINE")
    await store.__aenter__()
    try:
        if reset and await store.has_collection(collection):
            await store.delete_collection(collection)

        kb = KnowledgeBase(
            name="vietnam-travel-guides",
            description=(
                "Cẩm nang du lịch tiếng Việt (Đà Lạt, Huế, Hội An) và quy định di chuyển mô phỏng "
                "gồm giá vé, giờ mở cửa, mã tuyến và chính sách hoàn đổi."
            ),
            embedding_model=embedding_model,
            vector_store=store,
            collection=collection,
        )

        parser = TextParser(encoding="utf-8")
        chunker = ApproxTokenChunker(
            ApproxTokenChunker.Parameters(chunk_size=chunk_size, overlap=overlap)
        )

        for path in md_files:
            raw_bytes = path.read_bytes()
            version_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            sections = await parser.parse(raw_bytes, filename=path.name)
            chunks = await chunker.chunk(sections)
            await kb.insert_document(
                chunks,
                document_id=path.stem,
                document_metadata={
                    "filename": path.name,
                    "version": version_sha256,
                },
            )

        await kb.ensure_collection()
        return kb
    except BaseException:
        await store.__aexit__(None, None, None)
        raise


async def expand_chunk_neighbors(
    kb: KnowledgeBase,
    hit: VectorSearchResult,
    *,
    window: int = 1,
) -> list[Chunk]:
    """Đọc mở rộng các chunk lân cận quanh một kết quả hit bằng ``KnowledgeBase.list_chunks``."""
    start = max(0, hit.chunk.chunk_index - window)
    limit = 2 * window + 1
    return await kb.list_chunks(hit.document_id, offset=start, limit=limit)


def verify_source_version(docs_dir: Path, chunk: Chunk) -> bool:
    """So khớp SHA-256 trong metadata của chunk với tệp nguồn nằm trong ``docs_dir``."""
    expected = chunk.metadata.get("version")
    if not expected or not chunk.source:
        return False
    base_dir = docs_dir.resolve()
    source_path = (base_dir / chunk.source).resolve()
    if not source_path.is_relative_to(base_dir) or not source_path.is_file():
        return False
    actual = hashlib.sha256(source_path.read_bytes()).hexdigest()
    return actual == expected
