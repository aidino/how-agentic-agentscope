"""Kiểm thử offline (0 LLM token) cho Chương 4: ZvecStore RAG, Hybrid Rerank & Cross-Session Memory."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from agentscope.agent import Agent
from agentscope.event import HintBlockEvent
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.middleware import RAGMiddleware
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, FinishedReason
from agentscope.rag import ApproxTokenChunker, Chunk, TextParser, VectorSearchResult

from chapter04.travel_assistant.main import (
    DEFAULT_MEMORY_DIR,
    DEFAULT_PREFS_DB_PATH,
    PreferenceMemoryStore,
    RevisionConflict,
    build_travel_assistant_v4,
)
from chapter04.travel_assistant.rag_setup import (
    DEFAULT_GUIDES_DIR,
    DEFAULT_ZVEC_DB_DIR,
    build_travel_knowledge_base,
    expand_chunk_neighbors,
    hybrid_rerank,
    reciprocal_rank_fusion,
)
from shared.embeddings import LocalEmbeddingModel


class _DummyChatModel(ChatModelBase):
    """Model giả lập deterministic phục vụ kiểm thử RAGMiddleware và tool permission offline."""

    def __init__(
        self,
        reply_text: str = "ok",
        *,
        responses: list[ChatResponse] | None = None,
    ) -> None:
        super().__init__(
            credential=None,
            model="dummy-chat",
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
            context_size=8192,
        )
        self._reply_text = reply_text
        self._responses = list(responses or [])
        self._idx = 0
        self.calls: list[dict[str, Any]] = []
        self.formatter = DeepSeekChatFormatter()

    async def _call_api(
        self,
        model_name: str,
        messages: list[Any],
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        **generate_kwargs: Any,
    ) -> ChatResponse:
        # Snapshot chuỗi messages tại thời điểm gọi LLM vì RAGMiddleware(persist_hint=False)
        # sẽ gỡ HintBlock tạm ngay trong block `finally` sau khi bước reasoning kết thúc.
        self.calls.append(
            {
                "model_name": model_name,
                "messages": messages,
                "messages_snapshot": str(messages),
                "tools": tools,
            }
        )
        if self._idx < len(self._responses):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp
        return ChatResponse(
            content=[TextBlock(text=self._reply_text)],
            is_last=True,
            finished_reason=FinishedReason.COMPLETED,
            usage=ChatUsage(input_tokens=50, output_tokens=10, time=0.01),
        )


def test_default_runtime_dirs_are_under_outputs() -> None:
    """Mọi thư mục runtime mặc định (ZvecStore, Memory, SQLite) phải nằm trong outputs/, không nằm trong data/."""
    for path in (DEFAULT_ZVEC_DB_DIR, DEFAULT_MEMORY_DIR, DEFAULT_PREFS_DB_PATH):
        assert "outputs" in path.parts, f"Đường dẫn runtime thiếu 'outputs': {path}"
        assert "data" not in path.parts, f"Đường dẫn runtime không được nằm trong 'data': {path}"


@pytest.mark.asyncio
async def test_vietnamese_rag_roundtrip(tmp_path: Path) -> None:
    """Nạp cẩm nang tiếng Việt qua TextParser + ApproxTokenChunker -> KnowledgeBase (ZvecStore + LocalEmbeddingModel)."""
    emb = LocalEmbeddingModel()
    db_dir = tmp_path / "zvec_roundtrip"
    kb = await build_travel_knowledge_base(
        docs_dir=DEFAULT_GUIDES_DIR,
        db_dir=db_dir,
        embedding_model=emb,
        chunk_size=180,
        overlap=35,
    )
    try:
        docs = await kb.list_documents()
        assert len(docs) >= 3

        # Kiểm chứng 2 truy vấn tiếng Việt có dấu tách bạch (giá vé + giờ mở cửa)
        dl_hits = await kb.search(
            ["Giá vé khứ hồi tàu lửa Đà Lạt đi Trại Mát DL-TR-07"],
            top_k=6,
        )
        assert dl_hits
        dl_reranked = hybrid_rerank(
            "Giá vé khứ hồi tàu lửa Đà Lạt đi Trại Mát DL-TR-07",
            dl_hits,
            alpha=0.7,
        )
        top_dl = dl_reranked[0]
        assert top_dl.chunk.source == "da_lat_guide.md"
        assert isinstance(top_dl.chunk.content, TextBlock)
        assert "150.000" in top_dl.chunk.content.text
        assert "DL-TR-07" in top_dl.chunk.content.text

        hue_hits = await kb.search(["Giờ mở cửa mùa hè và mùa đông Đại Nội Huế"], top_k=4)
        assert hue_hits
        hue_combined = "\n".join(
            r.chunk.content.text for r in hue_hits if isinstance(r.chunk.content, TextBlock)
        )
        assert "200.000" in hue_combined
        assert "07:00" in hue_combined and "17:30" in hue_combined

        # Kiểm chứng context expansion qua list_chunks + metadata version SHA-256
        assert "version" in top_dl.chunk.metadata
        assert len(top_dl.chunk.metadata["version"]) == 64
        neighbors = await expand_chunk_neighbors(kb, top_dl, window=1)
        assert len(neighbors) >= 2
        assert any(c.chunk_index == top_dl.chunk.chunk_index for c in neighbors)
    finally:
        await kb.vector_store.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_vietnamese_chunker_preserves_utf8_boundaries() -> None:
    """ApproxTokenChunker chia nhỏ văn bản tiếng Việt có dấu mà không cắt hỏng ký tự UTF-8."""
    text = (
        "Đà Lạt, Huế và Hội An là ba điểm đến có di sản văn hóa đặc sắc. "
        "Du khách nên xác nhận lại giờ mở cửa, giá vé và quy định tham quan trước khi khởi hành. "
    ) * 20
    parser = TextParser(encoding="utf-8")
    sections = await parser.parse(text, filename="sample.md")
    chunker = ApproxTokenChunker(
        ApproxTokenChunker.Parameters(chunk_size=120, overlap=25)
    )
    chunks = await chunker.chunk(sections)
    assert len(chunks) > 2
    assert all(isinstance(c.content, TextBlock) and c.content.text.strip() for c in chunks)
    assert all("\ufffd" not in c.content.text for c in chunks if isinstance(c.content, TextBlock))
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.total_chunks == len(chunks) for c in chunks)


def test_hybrid_rerank_boosts_exact_entity() -> None:
    """Truy vấn chứa mã/tên riêng cụ thể: dense-only xếp sai #1, hybrid_rerank đẩy kết quả chính xác lên #1."""
    distractor = VectorSearchResult(
        score=0.84,
        document_id="da_lat_guide",
        chunk=Chunk(
            content=TextBlock(
                text="Tuyến tham quan hồ và đồi thông buổi sáng tại Đà Lạt rất thoáng mát, phù hợp đi chậm."
            ),
            source="da_lat_guide.md",
            chunk_index=0,
            total_chunks=4,
        ),
    )
    exact_match = VectorSearchResult(
        score=0.78,
        document_id="da_lat_guide",
        chunk=Chunk(
            content=TextBlock(
                text="Tuyến tàu hỏa cổ Ga Đà Lạt đi Trại Mát (mã DL-TR-07): vé khứ hồi 150.000 VND/người lớn."
            ),
            source="da_lat_guide.md",
            chunk_index=1,
            total_chunks=4,
        ),
    )
    candidates = [distractor, exact_match]
    query = "Giá vé tuyến DL-TR-07 đi Trại Mát"

    # Dense-only giữ distractor ở hạng 1
    assert candidates[0].chunk.chunk_index == 0

    reranked = hybrid_rerank(query, candidates, alpha=0.7)
    assert reranked[0].chunk.chunk_index == 1
    assert "DL-TR-07" in reranked[0].chunk.content.text
    assert reranked[0].score > reranked[1].score
    # Không mutate list đầu vào
    assert candidates[0].score == 0.84
    assert hybrid_rerank(query, [], alpha=0.7) == []
    with pytest.raises(ValueError):
        hybrid_rerank(query, candidates, alpha=1.5)


def test_rrf_fusion_combines_rankings() -> None:
    """Ví dụ RRF k=2 từ how-agentic: ứng viên đứng #2 ở cả 2 nhánh (1/2) thắng #1 ở 1 nhánh (1/3)."""

    def _hit(doc_id: str, idx: int, score: float) -> VectorSearchResult:
        return VectorSearchResult(
            score=score,
            document_id=doc_id,
            chunk=Chunk(
                content=TextBlock(text=f"{doc_id}-{idx}"),
                source=f"{doc_id}.md",
                chunk_index=idx,
                total_chunks=3,
            ),
        )

    a = _hit("doc_a", 0, 0.9)
    b = _hit("doc_b", 1, 0.8)
    c = _hit("doc_c", 2, 0.7)
    # Trong nhánh 1 có lặp b để đảm bảo dedup trong cùng 1 nhánh
    fused = reciprocal_rank_fusion([[a, b, b], [c, b]], k=2)
    assert fused[0].document_id == "doc_b"
    assert fused[0].score == pytest.approx(0.5)
    assert fused[1].document_id == "doc_a"
    assert fused[1].score == pytest.approx(1.0 / 3.0)


def test_cross_session_memory_store_persistence(tmp_path: Path) -> None:
    """Lưu sở thích ở phiên 1 ra SQLite, khởi tạo mới hoàn toàn ở phiên 2 và truy hồi đúng theo scope."""
    db_path = tmp_path / "prefs.db"

    store_s1 = PreferenceMemoryStore(db_path)
    rev1 = store_s1.save_preference(
        user_id="traveler-a",
        task_id="dalat-2026",
        field="dietary_allergy",
        value="dị ứng hải sản",
        source="Tôi bị dị ứng hải sản, vui lòng ghi nhớ.",
        expected_revision=0,
    )
    rev2 = store_s1.save_preference(
        user_id="traveler-a",
        task_id="dalat-2026",
        field="lodging_style",
        value="khách sạn yên tĩnh",
        source="Tôi thích khách sạn yên tĩnh để đọc sách.",
        expected_revision=0,
    )
    assert rev1 == 1
    assert rev2 == 1
    del store_s1

    # Phiên 2: instance mới hoàn toàn đọc lại từ đĩa
    store_s2 = PreferenceMemoryStore(db_path)
    prefs = store_s2.get_current_preferences(user_id="traveler-a", task_id="dalat-2026")
    assert prefs["dietary_allergy"].value == "dị ứng hải sản"
    assert prefs["lodging_style"].value == "khách sạn yên tĩnh"
    assert "dị ứng hải sản" in prefs["dietary_allergy"].source

    # Cô lập scope: người dùng khác / chuyến đi khác không đọc lẫn
    assert store_s2.get_current_preferences(user_id="traveler-b", task_id="dalat-2026") == {}
    assert store_s2.get_current_preferences(user_id="traveler-a", task_id="hue-2026") == {}


def test_preference_store_revision_conflict_backfill_and_retraction(tmp_path: Path) -> None:
    """Kiểm chứng RevisionConflict, effective_at khi backfill quá khứ và rút lại bằng value=None."""
    db_path = tmp_path / "prefs_lifecycle.db"
    store = PreferenceMemoryStore(db_path)
    day1 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    day2 = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)

    # Ngày 2 ghi 5 km trước
    r1 = store.save_preference(
        user_id="u1",
        task_id="trip-1",
        field="walk_km_per_day",
        value=5,
        source="Ngày 2: đổi xuống 5 km/ngày.",
        expected_revision=0,
        effective_at=day2,
    )
    assert r1 == 1

    # Optimistic concurrency: dùng expected_revision=0 cũ -> phải raise RevisionConflict
    with pytest.raises(RevisionConflict):
        store.save_preference(
            user_id="u1",
            task_id="trip-1",
            field="walk_km_per_day",
            value=99,
            source="Ghi đè lỗi thời.",
            expected_revision=0,
            effective_at=day2,
        )

    # Ngày 3 bổ sung bản ghi cũ từ Ngày 1 (8 km) -> revision tăng nhưng effective_at cũ hơn nên KHÔNG ghi đè 5 km
    r2 = store.save_preference(
        user_id="u1",
        task_id="trip-1",
        field="walk_km_per_day",
        value=8,
        source="Ngày 1 (bổ sung sau): 8 km/ngày.",
        expected_revision=1,
        effective_at=day1,
    )
    assert r2 == 2
    current = store.get_current_preferences(user_id="u1", task_id="trip-1")
    assert current["walk_km_per_day"].value == 5

    # Rút lại bằng value=None -> KHÔNG được làm sống lại giá trị cũ 8 km hay 5 km
    day3 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    store.retract_preference(
        user_id="u1",
        task_id="trip-1",
        field="walk_km_per_day",
        source="Ngày 3: hủy giới hạn đi bộ.",
        expected_revision=2,
        effective_at=day3,
    )
    assert "walk_km_per_day" not in store.get_current_preferences(user_id="u1", task_id="trip-1")
    with_retracted = store.get_current_preferences(
        user_id="u1",
        task_id="trip-1",
        include_retracted=True,
    )
    assert with_retracted["walk_km_per_day"].value is None
    assert with_retracted["walk_km_per_day"].retracted is True


@pytest.mark.asyncio
async def test_rag_middleware_static_mode_and_agent_list_tools(tmp_path: Path) -> None:
    """RAGMiddleware: agentic exposes search_knowledge qua list_tools(); static emits HintBlockEvent."""
    emb = LocalEmbeddingModel()
    kb = await build_travel_knowledge_base(
        docs_dir=DEFAULT_GUIDES_DIR,
        db_dir=tmp_path / "zvec_mw",
        embedding_model=emb,
    )
    try:
        agentic_mw = RAGMiddleware(
            knowledge_bases=[kb],
            parameters=RAGMiddleware.Parameters(mode="agentic", top_k=3),
        )
        tools = await agentic_mw.list_tools()
        assert [t.name for t in tools] == ["search_knowledge"]

        static_mw = RAGMiddleware(
            knowledge_bases=[kb],
            parameters=RAGMiddleware.Parameters(
                mode="static",
                top_k=2,
                emit_hint_event=True,
            ),
        )
        assert await static_mw.list_tools() == []

        dummy = _DummyChatModel(reply_text="Đã tra cứu.")
        agent = Agent(
            name="travel-test",
            system_prompt="Bạn là trợ lý du lịch.",
            model=dummy,
            middlewares=[static_mw],
        )
        events = []
        async for ev in agent.reply_stream(
            UserMsg(name="user", content="Giá vé tham quan Phố cổ Hội An HA-PC-05 là bao nhiêu?"),
            yield_final_msg=False,
        ):
            events.append(ev)

        # Agent mặc định phát 1 HintBlockEvent System (Runtime State),
        # còn RAGMiddleware phát thêm 1 HintBlockEvent có source chứa "KnowledgeBase".
        kb_hints = [
            e
            for e in events
            if isinstance(e, HintBlockEvent) and "KnowledgeBase" in e.source
        ]
        assert len(kb_hints) == 1
        assert "hoi_an_guide.md" in str(kb_hints[0].hint)
        assert dummy.calls
        serialized_msgs = dummy.calls[0]["messages_snapshot"]
        assert "80.000" in serialized_msgs and "HA-PC-05" in serialized_msgs
        # Xác nhận persist_hint=False đã dọn HintBlock của KnowledgeBase khỏi state.context sau lượt trả lời
        remaining_kb_hints = [
            b
            for m in agent.state.context
            for b in m.content
            if getattr(b, "type", None) == "hint" and "KnowledgeBase" in getattr(b, "source", "")
        ]
        assert remaining_kb_hints == []
    finally:
        await kb.vector_store.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_sqlite_save_travel_preference_executes_without_ask(tmp_path: Path) -> None:
    """Backend mặc định sqlite cấp ALLOW rule cho save_travel_preference để không treo ASK."""
    emb = LocalEmbeddingModel()
    kb = await build_travel_knowledge_base(
        docs_dir=DEFAULT_GUIDES_DIR,
        db_dir=tmp_path / "zvec_pref_perm",
        embedding_model=emb,
    )
    prefs_db = tmp_path / "prefs.db"
    dummy = _DummyChatModel(
        responses=[
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="call_save_pref_1",
                        name="save_travel_preference",
                        input=json.dumps(
                            {
                                "field": "dietary_allergy",
                                "value": "dị ứng hải sản",
                                "source": "Tôi bị dị ứng hải sản.",
                            },
                            ensure_ascii=False,
                        ),
                    )
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=60, output_tokens=20, time=0.01),
            ),
            ChatResponse(
                content=[TextBlock(text="Đã lưu sở thích dị ứng hải sản.")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=80, output_tokens=15, time=0.01),
            ),
        ]
    )
    try:
        agent, _, _ = await build_travel_assistant_v4(
            kb=kb,
            model=dummy,
            memory_backend="sqlite",
            prefs_db_path=prefs_db,
            workspace_dir=tmp_path / "ws",
            user_id="traveler-perm",
            task_id="dalat-perm",
        )
        events = []
        final_msg = None
        async for item in agent.reply_stream(
            UserMsg(name="user", content="Hãy nhớ tôi bị dị ứng hải sản."),
            yield_final_msg=True,
        ):
            if hasattr(item, "get_text_content"):
                final_msg = item
            else:
                events.append(item)

        assert not any(
            str(getattr(getattr(ev, "type", None), "value", "")).lower() == "require_user_confirm"
            for ev in events
        ), f"save_travel_preference không được treo ở require_user_confirm: {events}"
        assert final_msg is not None
        assert "Đã lưu sở thích" in final_msg.get_text_content()

        reloaded = PreferenceMemoryStore(prefs_db)
        prefs = reloaded.get_current_preferences(
            user_id="traveler-perm",
            task_id="dalat-perm",
        )
        assert prefs["dietary_allergy"].value == "dị ứng hải sản"
        assert prefs["dietary_allergy"].source == "Tôi bị dị ứng hải sản."
    finally:
        await kb.vector_store.__aexit__(None, None, None)
