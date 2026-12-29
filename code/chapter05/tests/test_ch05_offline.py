"""Kiểm thử offline (0 LLM token) cho Chương 5 — Ký ức của Agent (feya_assistant)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

CHAPTER05_DIR = Path(__file__).resolve().parents[1]
TUFT_CONFIG_PATH = CHAPTER05_DIR / "configs" / "tuft_memory_writer.yaml"
HISTORY_DATA_PATH = CHAPTER05_DIR / "data" / "feya_history.json"


def test_temporal_memory_resolves_latest_version(tmp_path: Path) -> None:
    """Cùng 1 thực thể đổi địa chỉ qua 3 mốc (có bản ghi bổ sung trễ):
    truy vấn hiện tại trả bản mới nhất theo valid_from, truy vấn mốc cũ trả bản lịch sử,
    và truy vấn theo known_at không làm lộ bản ghi chưa nhận được.
    """
    from chapter05.feya_assistant.memory_strategies import TemporalMemoryStore

    store = TemporalMemoryStore(db_path=tmp_path / "temporal.db")
    try:
        ev1 = store.record_event(
            entity="Minh",
            attribute="dia_chi_lam_viec",
            value="Tòa nhà Marina, 12 Lê Lợi, Q.1",
            scope="lich_lam_viec",
            valid_from="2026-06-02",
            received_on="2026-06-02",
            status="fact",
            source_turn_id="T-01-01",
            quote="Từ 02/06 mình làm ở Tòa nhà Marina, 12 Lê Lợi, Q.1.",
        )
        store.record_event(
            entity="Minh",
            attribute="dia_chi_lam_viec",
            value="Khu Công Nghệ Cao, Lô E2, Thủ Đức",
            scope="lich_lam_viec",
            valid_from="2026-06-18",
            received_on="2026-06-16",
            status="fact",
            source_turn_id="T-05-01",
            quote="Từ 18/06 văn phòng chuyển về Khu Công Nghệ Cao, Lô E2, Thủ Đức.",
        )
        # Bản ghi bổ sung trễ: nhận ngày 19/06 nhưng mô tả giai đoạn 10/06 -> 17/06
        store.record_event(
            entity="Minh",
            attribute="dia_chi_lam_viec",
            value="Co-working Bình Thạnh, 45 Điện Biên Phủ",
            scope="lich_lam_viec",
            valid_from="2026-06-10",
            received_on="2026-06-19",
            status="fact",
            source_turn_id="T-06-01",
            quote="Bổ sung nhé, từ 10/06 mình từng tạm làm ở Co-working Bình Thạnh, 45 Điện Biên Phủ.",
        )

        # Hiện tại (20/06, biết mọi bản ghi đến 20/06) -> phải trả Thủ Đức (valid_from=18/06)
        current = store.query_applicable(
            "Minh",
            "dia_chi_lam_viec",
            effective_at="2026-06-20",
            known_at="2026-06-20",
            scope="lich_lam_viec",
        )
        assert current is not None
        assert "Thủ Đức" in current.value

        # Ngây thơ lấy bản received_on mới nhất sẽ trả SAI (Bình Thạnh)
        naive = store.query_naive_latest_received(
            "Minh",
            "dia_chi_lam_viec",
            effective_at="2026-06-20",
            known_at="2026-06-20",
            scope="lich_lam_viec",
        )
        assert naive is not None
        assert "Bình Thạnh" in naive.value

        # Nhìn lại ngày 12/06 từ thời điểm 20/06 (đã nhận bản bổ sung trễ) -> Bình Thạnh
        retro = store.query_applicable(
            "Minh",
            "dia_chi_lam_viec",
            effective_at="2026-06-12",
            known_at="2026-06-20",
            scope="lich_lam_viec",
        )
        assert retro is not None
        assert "Bình Thạnh" in retro.value

        # Đứng tại đúng ngày 12/06 (chưa nhận bản 19/06) -> Quận 1
        as_of_past = store.query_applicable(
            "Minh",
            "dia_chi_lam_viec",
            effective_at="2026-06-12",
            known_at="2026-06-12",
            scope="lich_lam_viec",
        )
        assert as_of_past is not None
        assert "Lê Lợi" in as_of_past.value

        # Kiểm tra khóa phiên bản lạc quan append-only (không va chạm version, không sửa dòng cũ)
        ev_late = store.list_all_events("Minh", "dia_chi_lam_viec", scope="lich_lam_viec")[-1]
        ok_wrong_v, _ = store.commit_if_unchanged(
            ev_late.event_id,
            expected_version=ev_late.version + 99,
            new_value="Ghi đè cũ sai phiên bản",
        )
        assert ok_wrong_v is False

        # Đọc bản cũ ev1 (v1) khi đã có bản v2, v3 -> phải báo xung đột, KHÔNG va chạm v2 hay sửa ev1
        ok_stale_row, _ = store.commit_if_unchanged(
            ev1.event_id,
            expected_version=ev1.version,
            new_value="Thử sửa dòng cũ ev1",
        )
        assert ok_stale_row is False

        # Commit trên bản mới nhất -> append dòng mới (v4), giữ nguyên lịch sử ev1..ev3 không trùng version
        ok_latest, _ = store.commit_if_unchanged(
            ev_late.event_id,
            expected_version=ev_late.version,
            new_value="Co-working Bình Thạnh, 45 Điện Biên Phủ (đã xác nhận)",
        )
        assert ok_latest is True
        all_rows = store.list_all_events("Minh", "dia_chi_lam_viec", scope="lich_lam_viec")
        versions = [r.version for r in all_rows]
        assert len(all_rows) == 4
        assert versions == sorted(set(versions)) == [1, 2, 3, 4]
        assert all_rows[0].value == "Tòa nhà Marina, 12 Lê Lợi, Q.1"
        assert "(đã xác nhận)" in all_rows[-1].value
    finally:
        store.close()


def test_relation_graph_memory_multihop() -> None:
    """Truy hồi 2-hop (người -> dự án -> công nghệ) trên đồ thị quan hệ A-MEM nhẹ."""
    from chapter05.feya_assistant.memory_strategies import RelationGraphMemory

    graph = RelationGraphMemory()
    n1 = graph.add_note(
        content="Minh phụ trách dự án Sao Khuê, ứng dụng trợ lý học tập cá nhân.",
        keywords=["Minh", "Sao Khuê", "trợ lý học tập"],
        tags=["dự án"],
        context="Phân công vai trò kỹ thuật trong nhóm.",
        timestamp="2026-06-03",
        source_turn_id="T-02-01",
    )
    n2 = graph.add_note(
        content="Dự án Sao Khuê dùng ZvecStore cho tìm kiếm vector và ReMe cho ký ức dài hạn.",
        keywords=["Sao Khuê", "ZvecStore", "ReMe"],
        tags=["kiến trúc"],
        context="Ngăn xếp công nghệ cốt lõi của Sao Khuê.",
        timestamp="2026-06-08",
        source_turn_id="T-03-01",
    )
    n_unrelated = graph.add_note(
        content="Cuối tuần Minh định đi uống cà phê với bạn ở quận 3.",
        keywords=["cà phê", "cuối tuần"],
        tags=["đời sống"],
        context="Ghi chú sinh hoạt cá nhân không liên quan kiến trúc.",
        timestamp="2026-06-09",
        source_turn_id="T-03-03",
    )
    graph.link_entities("Minh", "phu_trach", "DuAn_SaoKhue", source_turn_id="T-02-01")
    graph.link_entities(
        "DuAn_SaoKhue", "su_dung_cong_nghe", "ZvecStore", source_turn_id="T-03-01"
    )
    graph.link_entities(
        "DuAn_SaoKhue", "su_dung_cong_nghe", "ReMe", source_turn_id="T-03-01"
    )
    graph.link_notes(n1.note_id, n2.note_id, reason="cùng dự án Sao Khuê")
    graph.link_notes(n1.note_id, n_unrelated.note_id, reason="liên kết nhiễu thử ngân sách")

    results = graph.find_multihop("Minh", max_hops=2)
    by_entity = {r["entity"]: r for r in results}
    assert "DuAn_SaoKhue" in by_entity
    assert by_entity["DuAn_SaoKhue"]["hops"] == 1
    assert "ZvecStore" in by_entity
    assert by_entity["ZvecStore"]["hops"] == 2
    assert by_entity["ZvecStore"]["path"] == ["Minh", "DuAn_SaoKhue", "ZvecStore"]
    assert "ReMe" in by_entity
    assert by_entity["ReMe"]["hops"] == 2

    # A-MEM evolve_note giữ nguyên content gốc nhưng mở rộng context/keywords
    original_content = n1.content
    evolved = graph.evolve_note(
        n1.note_id,
        add_keywords=["OpenJudge"],
        new_context="Phân công vai trò kỹ thuật; đánh giá chất lượng bằng OpenJudge.",
    )
    assert evolved.content == original_content
    assert "OpenJudge" in evolved.keywords
    assert "OpenJudge" in evolved.context

    # Kiểm soát ngân sách mở rộng láng giềng (mô phỏng ý tưởng bài 5-3)
    expanded = graph.expand_evidence([n1.note_id], max_neighbors=1, max_chars=220)
    assert n1.note_id in expanded["included_ids"]
    assert expanded["used_chars"] <= 220
    assert len(expanded["included_ids"]) <= 2


def test_summary_readback_links_to_raw_turn() -> None:
    """Tóm tắt lưu kèm turn_id cho phép đọc lại nguyên văn bản gốc khi thiếu chi tiết."""
    from chapter05.feya_assistant.memory_strategies import SummaryReadbackIndex

    idx = SummaryReadbackIndex()
    idx.add_raw_turn(
        "T-04-01",
        session_id="sess-04",
        timestamp="2026-06-14T15:00:00",
        speaker="user",
        text="Chiều nay nhóm họp tổng kết ở quán Mây Chiều nhé.",
    )
    idx.add_raw_turn(
        "T-04-02",
        session_id="sess-04",
        timestamp="2026-06-14T15:05:00",
        speaker="user",
        text="Chủ quán còn pha thêm cà phê muối ít đường và trà ô long rang nhài cho mình, ngồi bàn số 7 sát cửa sổ.",
    )
    idx.add_raw_turn(
        "T-04-03",
        session_id="sess-04",
        timestamp="2026-06-14T15:10:00",
        speaker="assistant",
        text="Mình đã ghi nhận địa điểm họp tại quán Mây Chiều.",
    )
    idx.add_summary(
        "SUM-04",
        text="Nhóm họp tổng kết tại quán Mây Chiều vào chiều 14/06.",
        turn_ids=["T-04-01"],
        scope="cong_viec",
        tags=["họp nhóm", "Mây Chiều"],
    )

    hits = idx.search_summaries("họp nhóm ở quán Mây Chiều", top_k=2)
    assert hits and hits[0].summary_id == "SUM-04"
    # Tóm tắt bị lược mất chi tiết đồ uống & số bàn
    assert "cà phê muối" not in hits[0].text
    assert "bàn số 7" not in hits[0].text

    # Readback theo đúng turn_id gốc
    raw_only = idx.readback_raw_turns("SUM-04", neighbor_window=0)
    assert [t["turn_id"] for t in raw_only] == ["T-04-01"]

    # Readback kèm láng giềng cùng phiên để khôi phục chi tiết bị cắt
    raw_with_neighbor = idx.readback_raw_turns("SUM-04", neighbor_window=1)
    texts = "\n".join(t["text"] for t in raw_with_neighbor)
    assert "cà phê muối ít đường" in texts
    assert "bàn số 7 sát cửa sổ" in texts


def test_user_profile_and_history_fixture_integrity(tmp_path: Path) -> None:
    """Fixture feya_history.json đầy đủ và UserProfileMemory tách bạch plan/pending/scope."""
    from chapter05.feya_assistant.memory_strategies import (
        TemporalMemoryStore,
        UserProfileMemory,
        load_feya_history,
        populate_stores_from_history,
    )

    data = load_feya_history(HISTORY_DATA_PATH)
    assert len(data["sessions"]) >= 5
    assert len(data["eval_cases"]) >= 4

    store = TemporalMemoryStore(db_path=tmp_path / "profile.db")
    try:
        graph, summaries = populate_stores_from_history(data, temporal_store=store)
        profile = UserProfileMemory(store)
        rendered_reading = profile.render_profile(
            "Minh",
            scope="ke_hoach_doc_sach",
            effective_at="2026-06-22",
            known_at="2026-06-22",
        )
        assert "10 phút" in rendered_reading
        assert "sách giấy" in rendered_reading
        assert "pending" in rendered_reading.lower() or "chưa quyết định" in rendered_reading.lower()
        assert "30 phút" not in rendered_reading  # không rò rỉ scope chạy bộ

        rendered_fitness = profile.render_profile(
            "Minh",
            scope="ke_hoach_tap_luyen",
            effective_at="2026-06-22",
            known_at="2026-06-22",
        )
        assert "30 phút" in rendered_fitness
        assert graph.find_multihop("Minh", max_hops=2)
        assert summaries.search_summaries("Mây Chiều", top_k=1)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_reme_memory_offline_or_local_shim(tmp_path: Path) -> None:
    """Xác nhận reme_bridge khởi tạo ReMeMiddleware sạch với LocalEmbeddingModel,
    ghi thẻ ký ức tiếng Việt và tìm lại được bằng vector + BM25 hoàn toàn offline.
    """
    from agentscope.middleware import ReMeMiddleware

    from chapter05.feya_assistant.reme_bridge import (
        DEFAULT_REME_WORKSPACE_DIR,
        create_reme_middleware,
        search_reme_memories,
        write_reme_daily_card,
    )

    assert "outputs" in DEFAULT_REME_WORKSPACE_DIR.parts
    assert "data" not in DEFAULT_REME_WORKSPACE_DIR.parts

    ws = tmp_path / "reme_ws"
    mw = create_reme_middleware(
        workspace_dir=ws,
        mode="both",
        top_k=3,
        use_local_embedding=True,
    )
    assert isinstance(mw, ReMeMiddleware)
    try:
        res = await write_reme_daily_card(
            mw,
            name="doc-sach-buoi-toi",
            description="Sở thích và kế hoạch đọc sách của Minh",
            session_id="sess-offline-01",
            content="Minh chốt đọc sách giấy 10 phút mỗi tối trước khi đi ngủ, lịch chạy bộ vẫn giữ 30 phút.",
            date="2026-06-20",
            reindex=True,
        )
        assert getattr(res, "success", True) is True

        hits = await search_reme_memories(mw, "mỗi tối Minh đọc sách bao lâu?", limit=3)
        joined = "\n".join(hits)
        assert "10 phút" in joined
        assert "sách giấy" in joined

        # Đảm bảo file Markdown bền vững được tạo trên đĩa
        cards = list((ws / "daily").rglob("*.md"))
        assert cards
    finally:
        await mw.close()


@pytest.mark.asyncio
async def test_offline_evaluator_and_evidence_recall() -> None:
    """Bộ chấm điểm offline tính đúng Token F1 và Evidence Recall R_e = |E ∩ S| / |E|."""
    from chapter05.feya_assistant.evaluator import (
        compute_evidence_recall,
        evaluate_memory_recall,
    )

    assert compute_evidence_recall(["T-01", "T-02", "T-03"], ["T-01", "T-03", "T-99"]) == pytest.approx(
        2 / 3
    )
    assert compute_evidence_recall([], ["T-01"]) == 1.0

    good = await evaluate_memory_recall(
        question="Hiện tại Minh đọc sách bao lâu mỗi tối?",
        expected="10 phút mỗi tối bằng sách giấy",
        predicted="Minh đọc sách giấy 10 phút mỗi tối.",
        use_openjudge=False,
    )
    bad = await evaluate_memory_recall(
        question="Hiện tại Minh đọc sách bao lâu mỗi tối?",
        expected="10 phút mỗi tối bằng sách giấy",
        predicted="Văn phòng ở quận 1.",
        use_openjudge=False,
    )
    assert good["backend"] == "offline:token_f1"
    assert good["token_f1"] > bad["token_f1"]
    assert good["passed"] is True
    assert bad["passed"] is False


def test_tuft_memory_writer_yaml_schema() -> None:
    """Kiểm tra file cấu hình mẫu TuFT khớp schema chính thức agentscope-ai/TuFT."""
    assert TUFT_CONFIG_PATH.is_file()
    cfg = yaml.safe_load(TUFT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    for key in ("checkpoint_dir", "model_owner", "supported_models", "persistence", "telemetry"):
        assert key in cfg, f"Thiếu khóa TuFT bắt buộc: {key}"

    models = cfg["supported_models"]
    assert isinstance(models, list) and len(models) >= 1
    m0 = models[0]
    for key in ("model_name", "model_path", "max_model_len", "max_lora_rank", "lora_alpha_ratio"):
        assert key in m0, f"Thiếu trường supported_models[0].{key}"
    assert m0.get("capabilities") == ["training"]
    assert m0["max_lora_rank"] >= 8
    assert cfg["persistence"]["mode"] in {"DISABLE", "REDIS", "FILE"}


def test_runtime_defaults_use_outputs_and_quote_validation() -> None:
    """Kiểm tra mặc định runtime nằm trong outputs/ và bộ kiểm chứng quote."""
    from chapter05.feya_assistant.main import (
        DEFAULT_TEMPORAL_DB_PATH,
        MemoryCandidate,
        validate_candidates_against_source,
    )

    assert "outputs" in DEFAULT_TEMPORAL_DB_PATH.parts
    assert "data" not in DEFAULT_TEMPORAL_DB_PATH.parts

    valid_c = MemoryCandidate(
        key="thoi_luong_doc_sach",
        value="Dự định đọc sách 20 phút mỗi tối",
        scope="ke_hoach_doc_sach",
        kind="plan",
        valid_from="2026-06-05",
        quote="dự định đọc sách 20 phút mỗi tối",
    )
    bad_c = MemoryCandidate(
        key="thoi_luong_chay_bo",
        value="Chạy bộ 60 phút mỗi sáng",
        scope="ke_hoach_tap_luyen",
        kind="fact",
        valid_from="2026-06-05",
        quote="chạy bộ 60 phút mỗi sáng",
    )
    kept, rejected = validate_candidates_against_source(
        [valid_c, bad_c],
        "Mình dự định đọc sách 20 phút mỗi tối bằng sách giấy.",
    )
    assert len(kept) == 1 and kept[0].key == "thoi_luong_doc_sach"
    assert len(rejected) == 1 and rejected[0].key == "thoi_luong_chay_bo"


def test_history_fixture_quotes_and_session_dates_grounded() -> None:
    """Mọi quote trong feya_history.json phải là chuỗi con thật của source_turn_id,
    và mọi turn timestamp phải khớp đúng ngày `date` của phiên chứa nó.
    """
    from chapter05.feya_assistant.memory_strategies import load_feya_history

    data = load_feya_history(HISTORY_DATA_PATH)
    turns_by_id: dict[str, dict[str, str]] = {}
    for sess in data["sessions"]:
        sess_date = sess["date"]
        for turn in sess["turns"]:
            assert turn["timestamp"].startswith(sess_date), (
                f"Turn {turn['turn_id']} có timestamp {turn['timestamp']} "
                f"không khớp ngày phiên {sess['session_id']} ({sess_date})"
            )
            turns_by_id[turn["turn_id"]] = turn

    for ev in data["temporal_events"]:
        tid = ev["source_turn_id"]
        assert tid in turns_by_id, f"Thiếu source_turn_id={tid}"
        norm_quote = " ".join(ev["quote"].lower().split())
        norm_turn = " ".join(turns_by_id[tid]["text"].lower().split())
        assert norm_quote in norm_turn, (
            f"Quote của {ev['attribute']} không có trong {tid}: {ev['quote']!r}"
        )


def test_populate_stores_from_history_is_idempotent(tmp_path: Path) -> None:
    """Gọi populate_stores_from_history() nhiều lần trên cùng DB không nhân đôi dòng."""
    from chapter05.feya_assistant.memory_strategies import (
        TemporalMemoryStore,
        load_feya_history,
        populate_stores_from_history,
    )

    data = load_feya_history(HISTORY_DATA_PATH)
    with TemporalMemoryStore(db_path=tmp_path / "idem.db") as store:
        populate_stores_from_history(data, temporal_store=store)
        count_first = store.count_events()
        populate_stores_from_history(data, temporal_store=store)
        count_second = store.count_events()
        assert count_first == len(data["temporal_events"])
        assert count_second == count_first


@pytest.mark.asyncio
async def test_evaluate_memory_write_surfaces_grader_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phát hiện lỗi 'Evaluation error: ...' từ OpenJudge thay vì âm thầm coi là điểm 0.0."""
    from openjudge.graders.agent.memory import memory_accuracy, memory_detail_preservation
    from openjudge.graders.base_grader import GraderScore

    import chapter05.feya_assistant.evaluator as ev_mod

    class _FakeErrAccGrader:
        def __init__(self, model: object) -> None:
            pass

        async def aevaluate(self, **kwargs: object) -> GraderScore:
            return GraderScore(
                name="memory_accuracy",
                score=0.0,
                reason="Evaluation error: simulated API timeout",
            )

    class _FakeOkDetGrader:
        def __init__(self, model: object) -> None:
            pass

        async def aevaluate(self, **kwargs: object) -> GraderScore:
            return GraderScore(
                name="memory_detail_preservation",
                score=1.0,
                reason="All details preserved.",
            )

    monkeypatch.setattr(ev_mod, "create_openjudge_deepseek_model", lambda **kwargs: object())
    monkeypatch.setattr(memory_accuracy, "MemoryAccuracyGrader", _FakeErrAccGrader)
    monkeypatch.setattr(memory_detail_preservation, "MemoryDetailPreservationGrader", _FakeOkDetGrader)

    result = await ev_mod.evaluate_memory_write(
        observation="Đang cân nhắc đọc sáng.",
        memory_text="[pending] Đang cân nhắc đọc sáng.",
        use_openjudge=True,
    )
    assert result["ok"] is False
    assert result["error"] is not None
    assert "simulated API timeout" in result["error"]
    assert result["accuracy_score"] is None
    assert result["detail_score"] == 1.0


def test_temporal_valid_to_iso_validation_and_commit_received_on(tmp_path: Path) -> None:
    """Xác thực ngày ISO YYYY-MM-DD, hết hạn khoảng tạm thời `valid_to`, và cập nhật `received_on`."""
    import datetime

    from chapter05.feya_assistant.memory_strategies import TemporalMemoryStore

    with TemporalMemoryStore(db_path=tmp_path / "bitemporal_ext.db") as store:
        for bad_date in ("2026-6-2", "20260602", "2026-02-30"):
            with pytest.raises(ValueError, match="YYYY-MM-DD"):
                store.record_event(
                    entity="Minh",
                    attribute="dia_chi_lam_viec",
                    value="Địa chỉ lỗi ngày",
                    scope="lich_lam_viec",
                    valid_from=bad_date,
                    received_on="2026-06-02",
                )
            with pytest.raises(ValueError, match="YYYY-MM-DD"):
                store.query_applicable(
                    "Minh",
                    "dia_chi_lam_viec",
                    effective_at=bad_date,
                    known_at="2026-06-20",
                )

        with pytest.raises(ValueError, match="valid_to"):
            store.record_event(
                entity="Minh",
                attribute="dia_chi_lam_viec",
                value="Khoảng ngược ngày",
                scope="lich_lam_viec",
                valid_from="2026-06-15",
                valid_to="2026-06-10",
                received_on="2026-06-15",
            )

        base_ev = store.record_event(
            entity="Minh",
            attribute="dia_chi_lam_viec",
            value="Tòa nhà Marina, Q.1",
            scope="lich_lam_viec",
            valid_from="2026-06-02",
            received_on="2026-06-02",
            source_turn_id="T-01-01",
        )
        temp_ev = store.record_event(
            entity="Minh",
            attribute="dia_chi_lam_viec",
            value="Co-working Bình Thạnh (tạm)",
            scope="lich_lam_viec",
            valid_from="2026-06-10",
            valid_to="2026-06-15",
            received_on="2026-06-10",
            source_turn_id="T-06-01",
        )

        # Đúng trong khoảng tạm thời (gồm cả ngày kết thúc valid_to)
        assert store.query_applicable(
            "Minh", "dia_chi_lam_viec", effective_at="2026-06-12", known_at="2026-06-20"
        ).value == temp_ev.value
        assert store.query_applicable(
            "Minh", "dia_chi_lam_viec", effective_at="2026-06-15", known_at="2026-06-20"
        ).value == temp_ev.value

        # Sau valid_to -> bản tạm hết hiệu lực, quay về bản gốc không giới hạn
        after = store.query_applicable(
            "Minh", "dia_chi_lam_viec", effective_at="2026-06-16", known_at="2026-06-20"
        )
        assert after is not None and after.value == base_ev.value

        # list_events_for_scope cũng lọc valid_to và kiểm tra ISO date
        scoped = store.list_events_for_scope(
            "Minh", scopes={"lich_lam_viec"}, effective_at="2026-06-16", known_at="2026-06-20"
        )
        assert len(scoped) == 1 and scoped[0].value == base_ev.value
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            store.list_events_for_scope(
                "Minh", scopes={"lich_lam_viec"}, effective_at="2026-6-16", known_at="2026-06-20"
            )

        # commit_if_unchanged kiểm tra received_on ISO và cập nhật transaction time mới
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            store.commit_if_unchanged(
                temp_ev.event_id,
                expected_version=temp_ev.version,
                new_value="Sai ngày",
                received_on="2026-6-21",
            )
        ok_default, _ = store.commit_if_unchanged(
            temp_ev.event_id,
            expected_version=temp_ev.version,
            new_value="Co-working Bình Thạnh (xác nhận)",
        )
        assert ok_default is True
        v3 = store.list_all_events("Minh", "dia_chi_lam_viec", scope="lich_lam_viec")[-1]
        expected_today = max(datetime.date.today().isoformat(), temp_ev.received_on)
        assert v3.received_on == expected_today
        assert v3.received_on >= temp_ev.received_on
        assert v3.valid_to == "2026-06-15"

        ok_explicit, _ = store.commit_if_unchanged(
            v3.event_id,
            expected_version=v3.version,
            new_value="Co-working Bình Thạnh (ghi nhận thủ công)",
            received_on="2026-06-21",
        )
        assert ok_explicit is True
        v4 = store.list_all_events("Minh", "dia_chi_lam_viec", scope="lich_lam_viec")[-1]
        assert v4.received_on == "2026-06-21"


def test_user_profile_pending_never_overwrites_confirmed(tmp_path: Path) -> None:
    """`status='pending'` (kể cả ở scope cụ thể hơn) không được ghi đè `fact`/`plan` đã chốt."""
    from chapter05.feya_assistant.memory_strategies import TemporalMemoryStore, UserProfileMemory

    with TemporalMemoryStore(db_path=tmp_path / "profile_pending.db") as store:
        store.record_event(
            entity="Minh",
            attribute="gio_doc",
            value="20:00 mỗi tối",
            scope="general",
            valid_from="2026-06-01",
            received_on="2026-06-01",
            status="fact",
            source_turn_id="T-01-01",
        )
        store.record_event(
            entity="Minh",
            attribute="gio_doc",
            value="Cân nhắc 06:30 sáng",
            scope="ke_hoach_doc_sach",
            valid_from="2026-06-16",
            received_on="2026-06-16",
            status="pending",
            source_turn_id="T-05-02",
        )
        store.record_event(
            entity="Minh",
            attribute="ghi_chu_phu",
            value="Ý tưởng chung",
            scope="general",
            valid_from="2026-06-10",
            received_on="2026-06-10",
            status="pending",
            source_turn_id="T-02-01",
        )
        store.record_event(
            entity="Minh",
            attribute="ghi_chu_phu",
            value="Ý tưởng đọc ban công",
            scope="ke_hoach_doc_sach",
            valid_from="2026-06-11",
            received_on="2026-06-11",
            status="pending",
            source_turn_id="T-02-02",
        )

        grouped = UserProfileMemory(store).build_profile(
            "Minh",
            scope="ke_hoach_doc_sach",
            effective_at="2026-06-20",
            known_at="2026-06-20",
        )
        assert [(e.scope, e.attribute, e.value) for e in grouped["confirmed"]] == [
            ("general", "gio_doc", "20:00 mỗi tối")
        ]
        pending_keys = {(e.scope, e.attribute) for e in grouped["pending"]}
        assert pending_keys == {
            ("ke_hoach_doc_sach", "gio_doc"),
            ("general", "ghi_chu_phu"),
            ("ke_hoach_doc_sach", "ghi_chu_phu"),
        }


@pytest.mark.asyncio
async def test_evaluate_memory_recall_surfaces_grader_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """`evaluate_memory_recall()` phải báo `ok=False, score=None` khi OpenJudge trả lỗi."""
    from openjudge.graders.base_grader import GraderScore
    from openjudge.graders.common import correctness

    import chapter05.feya_assistant.evaluator as ev_mod

    offline_res = await ev_mod.evaluate_memory_recall(
        question="Văn phòng?",
        expected="Thủ Đức",
        predicted="Thủ Đức",
        use_openjudge=False,
    )
    assert offline_res["ok"] is True
    assert offline_res["error"] is None

    class _FakeErrCorrectnessGrader:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def aevaluate(self, **kwargs: object) -> GraderScore:
            return GraderScore(
                name="correctness",
                score=0.0,
                reason="Evaluation error: simulated recall timeout",
            )

    monkeypatch.setattr(ev_mod, "create_openjudge_deepseek_model", lambda **kwargs: object())
    monkeypatch.setattr(correctness, "CorrectnessGrader", _FakeErrCorrectnessGrader)

    err_res = await ev_mod.evaluate_memory_recall(
        question="Văn phòng?",
        expected="Thủ Đức",
        predicted="Thủ Đức",
        use_openjudge=True,
    )
    assert err_res["ok"] is False
    assert err_res["score"] is None
    assert err_res["normalized_score"] is None
    assert err_res["passed"] is False
    assert err_res["error"] is not None
    assert "simulated recall timeout" in err_res["error"]

    class _FakeOkCorrectnessGrader:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def aevaluate(self, **kwargs: object) -> GraderScore:
            return GraderScore(name="correctness", score=4.0, reason="Matches reference.")

    monkeypatch.setattr(correctness, "CorrectnessGrader", _FakeOkCorrectnessGrader)
    ok_res = await ev_mod.evaluate_memory_recall(
        question="Văn phòng?",
        expected="Thủ Đức",
        predicted="Thủ Đức",
        use_openjudge=True,
    )
    assert ok_res["ok"] is True
    assert ok_res["error"] is None
    assert ok_res["score"] == 4.0
    assert ok_res["passed"] is True


def test_expand_evidence_excludes_included_nodes_from_dropped() -> None:
    """Node đã được đưa vào `included_ids` không bao giờ được xuất hiện trong `dropped_ids`."""
    from chapter05.feya_assistant.memory_strategies import RelationGraphMemory

    graph = RelationGraphMemory()
    n1 = graph.add_note(content="Ghi chú hạt giống 1", note_id="N-01")
    n2 = graph.add_note(content="Ghi chú láng giềng 2", note_id="N-02")
    n3 = graph.add_note(content="Ghi chú láng giềng 3", note_id="N-03")
    graph.link_notes(n1.note_id, n2.note_id, reason="seed-to-neighbor")
    graph.link_notes(n1.note_id, n3.note_id, reason="extra-neighbor")

    expanded = graph.expand_evidence([n1.note_id, n2.note_id], max_neighbors=0, max_chars=500)
    assert expanded["included_ids"] == ["N-01", "N-02"]
    assert expanded["dropped_ids"] == ["N-03"]
    assert set(expanded["included_ids"]).isdisjoint(expanded["dropped_ids"])


def test_feya_system_prompt_matches_enable_reme() -> None:
    """Chỉ nhắc `memory_search` của ReMe trong system prompt khi `enable_reme=True`."""
    from chapter05.feya_assistant.main import build_feya_system_prompt

    without_reme = build_feya_system_prompt(enable_reme=False)
    with_reme = build_feya_system_prompt(enable_reme=True)
    assert "memory_search" not in without_reme
    assert "query_temporal_memory" in without_reme
    assert "memory_search" in with_reme
