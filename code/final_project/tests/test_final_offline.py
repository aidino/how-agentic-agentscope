from __future__ import annotations

import json
import os
from pathlib import Path

import aiosqlite
import pytest
from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse, EmbeddingUsage
from agentscope.message import ToolCallBlock, ToolResultState
from agentscope.model import DeepSeekChatModel, OpenAIChatModel
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
)
from agentscope.skill import LocalSkillLoader
from agentscope.state import AgentState
from agentscope.tool import ToolResponse

from final_project.consultant.config import (
    DEFAULT_DEEPSEEK_CONTEXT_SIZE,
    LOCAL_PROFILES,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
    strip_gemma_thought_channels,
    strip_python_thought_channels,
)
from final_project.consultant.indexer import (
    BANNED_LEGACY_APIS,
    DEFAULT_SKILLS_DIR,
    ApiSymbolIndex,
    CourseIndexer,
    build_api_symbol_index,
    detect_relevant_chapters,
)
from shared.embeddings import LocalEmbeddingCredential


class _FakeEmbed(EmbeddingModelBase[str]):
    """Embedding giả lập tất định để kiểm thử offline không cần tải ONNX."""

    def __init__(self) -> None:
        super().__init__(
            credential=LocalEmbeddingCredential(),
            model="fake",
            dimensions=8,
            parameters=None,
            context_size=512,
            batch_size=32,
            max_retries=1,
            retry_delay=0.0,
        )

    async def _call_api(
        self, inputs: list[object], **kwargs: object
    ) -> EmbeddingResponse:
        vecs = [
            [float((sum(ord(c) for c in str(t)) + i) % 17 + 1) / 17.0 for i in range(8)]
            for t in inputs
        ]
        return EmbeddingResponse(
            embeddings=vecs,
            usage=EmbeddingUsage(time=0.0, tokens=None),
            source="api",
        )


def _make_fake_embed() -> EmbeddingModelBase[str]:
    """Tạo EmbeddingModelBase giả lập dùng chung cho test Task 2, 5 và 6."""
    return _FakeEmbed()


def test_resolve_backend_defaults_to_vllm_e4b_and_supports_e2b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CONSULTANT_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_PROFILE", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_CONTEXT_SIZE", raising=False)

    cfg = resolve_backend_config(env_path=tmp_path / "empty.env")
    assert cfg.backend == "vllm"
    assert cfg.profile == "e4b"
    assert cfg.model == LOCAL_PROFILES["e4b"]["vllm_model"]
    assert cfg.base_url == "http://127.0.0.1:8000/v1"
    assert cfg.context_size == 8192
    assert cfg.parallel_tool_calls is False

    cfg_e2b = resolve_backend_config(profile="e2b", env_path=tmp_path / "empty.env")
    assert cfg_e2b.model == LOCAL_PROFILES["e2b"]["vllm_model"]


def test_model_factory_switches_vllm_and_deepseek(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake-key\n", encoding="utf-8")

    local_model = create_consultant_model(
        backend="vllm", profile="e4b", max_tokens=1200, env_path=env_file
    )
    assert isinstance(local_model, OpenAIChatModel)
    assert local_model.parameters is not None
    assert local_model.parameters.parallel_tool_calls is False
    assert local_model.parameters.max_tokens == 1200

    cloud_model = create_consultant_model(
        backend="deepseek", max_tokens=1500, env_path=env_file
    )
    assert isinstance(cloud_model, DeepSeekChatModel)


def test_strip_gemma_thought_channels_preserves_code_and_removes_raw_tags() -> None:
    raw = (
        "<|channel>thought\nPlan imports first.\n<channel|>"
        "```python\nx = '<|channel>literal'\n```\nAnswer."
    )
    cleaned = strip_gemma_thought_channels(raw)
    assert "Plan imports first." not in cleaned
    assert "<|channel>thought" not in cleaned
    assert "x = '<|channel>literal'" in cleaned
    assert cleaned.endswith("Answer.")

    nested_and_tilde = (
        "<|channel>thought\n```python\nsecret = 1\n```\n<channel|>"
        "~~~python\ny = '<|channel>thought\nhi\n<channel|>'\n~~~\nDone."
    )
    cleaned_tilde = strip_gemma_thought_channels(nested_and_tilde)
    assert "secret = 1" not in cleaned_tilde
    assert "y = '<|channel>thought\nhi\n<channel|>'" in cleaned_tilde
    assert cleaned_tilde.endswith("Done.")


def test_format_local_backend_error_gives_actionable_commands(tmp_path: Path) -> None:
    cfg = resolve_backend_config(
        backend="vllm", profile="e4b", env_path=tmp_path / "empty.env"
    )
    msg = format_local_backend_error(ConnectionRefusedError("refused"), cfg)
    assert "serve_vllm.sh" in msg
    assert "serve_llama_gguf.sh" in msg
    assert "--backend deepseek" in msg


def test_resolve_backend_accepts_local_alias_and_validates_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CONSULTANT_BACKEND", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CONSULTANT_BACKEND=local\nLOCAL_LLM_CONTEXT_SIZE=4096\n",
        encoding="utf-8",
    )
    before_env = dict(os.environ)

    cfg = resolve_backend_config(env_path=env_file)
    assert cfg.backend == "vllm"
    assert cfg.context_size == 4096
    assert dict(os.environ) == before_env

    with pytest.raises(ValueError, match="context_size"):
        resolve_backend_config(context_size=0, env_path=env_file)
    with pytest.raises(ValueError, match="max_tokens"):
        resolve_backend_config(max_tokens=-5, env_path=env_file)
    with pytest.raises(ValueError, match="backend"):
        resolve_backend_config(backend="unknown", env_path=env_file)
    with pytest.raises(ValueError, match="profile"):
        resolve_backend_config(profile="e99b", env_path=env_file)


def test_strip_gemma_thought_channels_edge_cases_fences_and_crlf() -> None:
    # Empty fenced block followed by a thought marker must still strip the thought marker.
    empty_fence = "```python\n```\n<|channel>thought\nsecret\n<channel|>\nOk."
    cleaned_empty = strip_gemma_thought_channels(empty_fence)
    assert "secret" not in cleaned_empty
    assert cleaned_empty.startswith("```python\n```\n")
    assert cleaned_empty.endswith("Ok.")

    # Mid-line backticks before a thought marker must not open a fenced code block.
    midline_ticks = "Prefix ```midline\n<|channel>thought\nhidden\n<channel|>\nVisible."
    cleaned_midline = strip_gemma_thought_channels(midline_ticks)
    assert "hidden" not in cleaned_midline
    assert cleaned_midline.startswith("Prefix ```midline\n")
    assert cleaned_midline.endswith("Visible.")

    # Inline backtick code at start-of-line has backticks in info-string so must not open a fence.
    inline_code = "```code``` inline.\n<|channel>thought\nhidden\n<channel|>\nEnd."
    cleaned_inline = strip_gemma_thought_channels(inline_code)
    assert "hidden" not in cleaned_inline
    assert cleaned_inline.startswith("```code``` inline.\n")
    assert cleaned_inline.endswith("End.")

    # CRLF fenced blocks keep literal markers inside and strip thought channels outside.
    crlf_text = (
        "```python\r\nx = '<|channel>thought\\nkeep\\n<channel|>'\r\n```\r\n"
        "<|channel>thought\r\nremove me\r\n<channel|>\r\nAfter."
    )
    cleaned_crlf = strip_gemma_thought_channels(crlf_text)
    assert "x = '<|channel>thought\\nkeep\\n<channel|>'" in cleaned_crlf
    assert "remove me" not in cleaned_crlf
    assert cleaned_crlf.endswith("After.")

    # Empty CRLF fence followed by a thought block.
    empty_crlf = "```python\r\n```\r\n<|channel>thought\r\nhidden\r\n<channel|>\r\nDone."
    cleaned_empty_crlf = strip_gemma_thought_channels(empty_crlf)
    assert "hidden" not in cleaned_empty_crlf
    assert cleaned_empty_crlf.endswith("Done.")


def test_strip_python_thought_channels_protects_string_literals_and_comments() -> None:
    raw_python = (
        "<|channel>thought\nPlan imports.\n<channel|>\n"
        "# Comment <|channel>thought keep comment <channel|>\n"
        "SINGLE = 'escaped \\' <|channel>thought keep single <channel|>'\n"
        'PATTERN = "<|channel>thought\\nkeep double\\n<channel|>"\n'
        "DOC = '''<|channel>thought\nkeep triple\n<channel|>'''\n"
        "def ok():\n    return PATTERN\n"
    )
    cleaned = strip_python_thought_channels(raw_python)
    assert "Plan imports." not in cleaned
    assert "# Comment <|channel>thought keep comment <channel|>" in cleaned
    assert "SINGLE = 'escaped \\' <|channel>thought keep single <channel|>'" in cleaned
    assert 'PATTERN = "<|channel>thought\\nkeep double\\n<channel|>"' in cleaned
    assert "DOC = '''<|channel>thought\nkeep triple\n<channel|>'''" in cleaned
    assert "def ok():" in cleaned


def test_create_consultant_model_cross_backend_switches_do_not_leak_model_or_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_CONTEXT_SIZE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake-key\n", encoding="utf-8")

    # vllm -> deepseek must not leak Gemma model or vLLM context_size/base_url.
    vllm_cfg = resolve_backend_config(
        backend="vllm", profile="e4b", context_size=4096, env_path=env_file
    )
    switched_ds = create_consultant_model(
        vllm_cfg, backend="deepseek", env_path=env_file
    )
    assert isinstance(switched_ds, DeepSeekChatModel)
    assert switched_ds.model == "deepseek-chat"
    assert switched_ds.context_size == DEFAULT_DEEPSEEK_CONTEXT_SIZE

    # deepseek -> vllm must not leak deepseek-chat model, https://api.deepseek.com, or 65536 context.
    ds_cfg = resolve_backend_config(backend="deepseek", env_path=env_file)
    switched_vllm = create_consultant_model(
        ds_cfg, backend="vllm", profile="e2b", env_path=env_file
    )
    assert isinstance(switched_vllm, OpenAIChatModel)
    assert switched_vllm.model == LOCAL_PROFILES["e2b"]["vllm_model"]
    assert switched_vllm.context_size == LOCAL_PROFILES["e2b"]["context_size"]
    assert str(switched_vllm.credential.base_url).rstrip("/") == "http://127.0.0.1:8000/v1"


def test_api_symbol_index_captures_real_2013_symbols_and_excludes_openaichatformatter_from_ban(
    tmp_path: Path,
) -> None:
    index = build_api_symbol_index()
    assert "OpenAIChatFormatter" not in BANNED_LEGACY_APIS
    assert "agentscope.agents" in BANNED_LEGACY_APIS
    assert index.has_agentscope_symbol("agentscope.agent", "Agent")
    assert index.has_agentscope_symbol("agentscope.sop", "SOPEngine")
    assert index.has_agentscope_symbol("agentscope.app", "create_app")
    assert index.has_agentscope_symbol("agentscope.formatter", "OpenAIChatFormatter")
    # Allowlist for codegen must never contain repo-internal shared.* or chapter*.*
    assert all(e.module.startswith("agentscope") for e in index.agentscope_api.values())
    assert len(index.course_patterns) >= 10

    saved_path = tmp_path / "symbols.json"
    index.save(saved_path)
    reloaded = ApiSymbolIndex.load(saved_path)
    assert reloaded.has_agentscope_symbol("agentscope.agent", "Agent")
    assert reloaded.banned_apis == index.banned_apis
    matches = reloaded.lookup("SOPEngine", limit=5)
    assert matches and matches[0].symbol == "SOPEngine"
    compact = reloaded.format_compact(chapters=["ch06", "ch10"], max_chars=1200)
    assert len(compact) <= 1200
    assert "agentscope." in compact
    assert "[ch06" in compact
    assert "[ch10" in compact
    assert "Cam API cu:" in compact

    default_compact = reloaded.format_compact()
    assert len(default_compact) <= 3600
    assert "Cam API cu:" in default_compact
    for banned in reloaded.banned_apis:
        assert banned in default_compact


def test_detect_relevant_chapters_for_server_monitoring_agent() -> None:
    chapters = detect_relevant_chapters(
        "Tôi muốn tạo AI Agent kết nối và theo dõi server của tôi bằng sandbox và cảnh báo"
    )
    assert "ch02" in chapters  # ToolBase / PermissionEngine / MCP
    assert "ch03" in chapters  # Offloader / context budget for long logs
    assert "ch10" in chapters  # Sandbox / SQLite / FastAPI service

    rag_chapters = detect_relevant_chapters("Xây chatbot RAG tra cứu tài liệu PDF và nhớ sở thích")
    assert "ch04" in rag_chapters
    assert "ch05" in rag_chapters


@pytest.mark.asyncio
async def test_course_indexer_hybrid_search_and_jailed_excerpt(tmp_path: Path) -> None:
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    stats = await indexer.build(force=True)
    assert stats["total_chunks"] >= 100
    assert stats["files_indexed"] >= 50
    assert stats["rebuilt"] is True

    # Cached rebuild check when force=False
    cached_stats = await indexer.build(force=False)
    assert cached_stats["rebuilt"] is False
    assert cached_stats["total_chunks"] == stats["total_chunks"]

    hits = await indexer.search_hybrid("BubblewrapBackend share_net sandbox", top_k=5)
    assert any(h["chapter"] == "ch10" for h in hits)
    assert all("source_path" in h and "line_start" in h and "line_end" in h for h in hits)

    filtered_doc_hits = await indexer.search_hybrid(
        "BubblewrapBackend sandbox", chapter="ch10", kind="doc", top_k=3
    )
    assert filtered_doc_hits
    assert all(h["chapter"] == "ch10" and h["kind"] == "doc" for h in filtered_doc_hits)

    excerpt = indexer.read_excerpt("docs/guide/agentscope-stack-map.md", start_line=1, end_line=25)
    assert "AgentScope" in excerpt
    eof_excerpt = indexer.read_excerpt(
        "docs/guide/agentscope-stack-map.md", start_line=9999, end_line=10010
    )
    assert eof_excerpt == "docs/guide/agentscope-stack-map.md:9999-9999\n"

    with pytest.raises(ValueError):
        indexer.read_excerpt(".env")
    with pytest.raises(ValueError):
        indexer.read_excerpt("../pyproject.toml")
    with pytest.raises(ValueError):
        indexer.read_excerpt("docs/guide/agentscope-stack-map.md\x00.txt")
    with pytest.raises(ValueError):
        indexer.read_excerpt("pyproject.toml")

    # Symlink escape and invalid UTF-8 checks on an isolated fake repo root
    fake_repo = tmp_path / "repo"
    (fake_repo / "docs").mkdir(parents=True)
    (fake_repo / "code").mkdir(parents=True)
    secret_file = tmp_path / "outside_secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    (fake_repo / "docs" / "escape.md").symlink_to(secret_file)
    (fake_repo / "docs" / "bad_utf8.md").write_bytes(b"\xff\xfe\x00\x80")
    jail_indexer = CourseIndexer(
        repo_root=fake_repo,
        index_dir=tmp_path / "jail_idx",
        embedding_model=_make_fake_embed(),
    )
    with pytest.raises(ValueError):
        jail_indexer.read_excerpt("docs/escape.md")
    with pytest.raises(ValueError):
        jail_indexer.read_excerpt("docs/bad_utf8.md")


@pytest.mark.asyncio
async def test_skills_directory_has_three_valid_skill_markdowns() -> None:
    skill_files = sorted(DEFAULT_SKILLS_DIR.glob("*/SKILL.md"))
    assert len(skill_files) == 3
    for sf in skill_files:
        text = sf.read_text(encoding="utf-8")
        assert text.startswith("---\n") and "name:" in text and "description:" in text

    loader = LocalSkillLoader(directory=str(DEFAULT_SKILLS_DIR), scan_subdir=True)
    loaded = await loader.list_skills()
    assert {s.name for s in loaded} == {
        "architecture_advisor",
        "agentscope_codegen",
        "small_model_ops",
    }


@pytest.mark.asyncio
async def test_consultation_store_monotonic_and_user_scoped(tmp_path: Path) -> None:
    from final_project.consultant.memory import VALID_SESSION_STATUSES, ConsultationStore

    assert VALID_SESSION_STATUSES == frozenset(
        {"pending", "running", "completed", "verified", "failed"}
    )

    db_path = tmp_path / "consultant.db"
    store = ConsultationStore(db_path)
    await store.initialize()

    async with aiosqlite.connect(db_path) as db:
        async with db.execute("PRAGMA journal_mode;") as cur:
            mode_row = await cur.fetchone()
    assert mode_row is not None and str(mode_row[0]).lower() == "wal"

    # Idempotent same-state non-terminal upserts are allowed.
    row1 = await store.upsert_session(
        session_id="s1",
        user_id="alice",
        mode="blueprint",
        prompt="Server monitor",
        backend="vllm",
        model="gemma4",
        status="pending",
    )
    row2 = await store.upsert_session(
        session_id="s1",
        user_id="alice",
        mode="blueprint",
        prompt="Server monitor",
        backend="vllm",
        model="gemma4",
        status="pending",
    )
    assert row2["attempt_version"] > row1["attempt_version"]

    await store.upsert_session(
        session_id="s1",
        user_id="alice",
        mode="blueprint",
        prompt="Server monitor",
        backend="vllm",
        model="gemma4",
        status="running",
        output_dir=str(tmp_path / "out"),
    )
    running_again = await store.upsert_session(
        session_id="s1",
        user_id="alice",
        mode="blueprint",
        prompt="Server monitor",
        backend="vllm",
        model="gemma4",
        status="running",
    )
    assert running_again["output_dir"] == str(tmp_path / "out")

    # Regression running -> pending must fail.
    with pytest.raises(ValueError):
        await store.upsert_session(
            session_id="s1",
            user_id="alice",
            mode="blueprint",
            prompt="Server monitor",
            backend="vllm",
            model="gemma4",
            status="pending",
        )

    # Cross-user session_id collision must fail.
    with pytest.raises(ValueError):
        await store.upsert_session(
            session_id="s1",
            user_id="bob",
            mode="blueprint",
            prompt="Hijack",
            backend="vllm",
            model="gemma4",
            status="running",
        )

    # Invalid status rejected.
    with pytest.raises(ValueError):
        await store.upsert_session(
            session_id="s_bad",
            user_id="alice",
            mode="blueprint",
            prompt="Bad",
            backend="vllm",
            model="gemma4",
            status="unknown",
        )

    verified = await store.upsert_session(
        session_id="s1",
        user_id="alice",
        mode="blueprint",
        prompt="Server monitor",
        backend="vllm",
        model="gemma4",
        status="verified",
        result={"ok": True, "note": "Hoàn tất"},
    )
    assert verified["status"] == "verified"
    assert verified["result"] == {"ok": True, "note": "Hoàn tất"}

    # Terminal statuses are strictly immutable (no transition to any status, even same/other terminal).
    for target_status in ("pending", "running", "completed", "failed", "verified"):
        with pytest.raises(ValueError):
            await store.upsert_session(
                session_id="s1",
                user_id="alice",
                mode="blueprint",
                prompt="Server monitor",
                backend="vllm",
                model="gemma4",
                status=target_status,
            )

    for term_sid, term_status in (("s_completed", "completed"), ("s_failed", "failed")):
        await store.upsert_session(
            session_id=term_sid,
            user_id="alice",
            mode="consult",
            prompt="Test",
            backend="vllm",
            model="gemma4",
            status=term_status,
        )
        with pytest.raises(ValueError):
            await store.upsert_session(
                session_id=term_sid,
                user_id="alice",
                mode="consult",
                prompt="Test",
                backend="vllm",
                model="gemma4",
                status="running",
            )

    # Cross-user isolation on reads/lists.
    assert await store.get_session("s1", user_id="bob") is None
    assert (await store.get_session("s1", user_id="alice"))["status"] == "verified"
    assert await store.list_sessions(user_id="bob") == []
    alice_sessions = await store.list_sessions(user_id="alice", limit=10)
    assert {s["session_id"] for s in alice_sessions} == {"s1", "s_completed", "s_failed"}


@pytest.mark.asyncio
async def test_memory_manager_zero_llm_card_and_trajectory(tmp_path: Path) -> None:
    from agentscope.middleware import ReMeMiddleware

    from final_project.consultant.memory import ConsultantMemoryManager

    mgr = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    try:
        card_path = await mgr.record_card(
            user_id="alice",
            session_id="s1",
            title="Server Monitor Agent",
            summary="Dùng Ch 2 PermissionEngine + Ch 10 Bubblewrap cho giám sát server.",
            chapters=["ch02", "ch10"],
            status="VERIFIED",
        )
        assert card_path.is_file()
        assert "Server Monitor Agent" in card_path.read_text(encoding="utf-8")

        hits = await mgr.search("giám sát server PermissionEngine", user_id="alice", top_k=3)
        assert any("Server Monitor" in h["text"] or "PermissionEngine" in h["text"] for h in hits)
        assert await mgr.search("PermissionEngine", user_id="bob", top_k=3) == []

        # Distinct user IDs that would collide under naive slugification remain isolated.
        await mgr.record_card(
            user_id="alice/1",
            session_id="s_slash",
            title="Slash User Card",
            summary="UniqueAlphaToken for slash user only.",
            chapters=["ch01"],
            status="VERIFIED",
        )
        assert await mgr.search("UniqueAlphaToken", user_id="alice_1", top_k=3) == []
        slash_hits = await mgr.search("UniqueAlphaToken", user_id="alice/1", top_k=3)
        assert any("UniqueAlphaToken" in h["text"] for h in slash_hits)

        # Safe local markdown fallback when a daily note exists outside ReMe index.
        fallback_dir = tmp_path / "mem" / "reme"
        carol_mgr = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
        try:
            carol_ws = carol_mgr._workspace_for_user("carol")
            assert carol_ws.is_relative_to(fallback_dir.resolve())
            daily_note = carol_ws / "daily" / "2026-12-30" / "manual.md"
            daily_note.parent.mkdir(parents=True, exist_ok=True)
            daily_note.write_text("Ghi chú ngoại tuyến về ZvecStore fallback.", encoding="utf-8")
            fb_hits = await carol_mgr.search("ZvecStore fallback", user_id="carol", top_k=3)
            assert any("ZvecStore" in h["text"] for h in fb_hits)
        finally:
            await carol_mgr.close()

        # Opt-in auto-memory middleware is returned as native ReMeMiddleware and tracked for close().
        env_file = tmp_path / "dummy.env"
        env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake\n", encoding="utf-8")
        dummy_model = create_consultant_model(backend="vllm", profile="e2b", env_path=env_file)
        auto_mw = mgr.create_auto_memory_middleware(dummy_model, user_id="alice")
        assert isinstance(auto_mw, ReMeMiddleware)

        record = {"session_id": "s1", "reward": 1.0, "status": "VERIFIED", "note": "Tiếng Việt"}
        traj_path = mgr.append_trajectory(record)
        assert traj_path == (tmp_path / "mem" / "trajectories" / "consultant_trajectories.jsonl").resolve()
        assert traj_path.is_file()
        assert "recorded_at" not in record
        parsed_line = json.loads(traj_path.read_text(encoding="utf-8").splitlines()[-1])
        assert parsed_line["session_id"] == "s1"
        assert parsed_line["reward"] == 1.0
        assert parsed_line["note"] == "Tiếng Việt"
        assert "recorded_at" in parsed_line
    finally:
        await mgr.close()


@pytest.mark.asyncio
async def test_jailed_tools_block_traversal_symlink_and_env(tmp_path: Path) -> None:
    from final_project.consultant.memory import ConsultantMemoryManager
    from final_project.consultant.tools import (
        LookupAgentScopeApiTool,
        ReadCourseExcerptTool,
        SearchCourseHybridTool,
        SearchMemoryTool,
        WriteBlueprintFileTool,
        build_builder_permission_context,
        build_builder_toolkit,
        build_consult_permission_context,
        build_consult_toolkit,
    )

    out_dir = tmp_path / "bp"
    out_dir.mkdir()
    other_dir = tmp_path / "other_bp"
    other_dir.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET=1", encoding="utf-8")
    (out_dir / "link.py").symlink_to(outside)

    writer = WriteBlueprintFileTool(out_dir)
    assert writer.is_read_only is False

    # Valid writes inside jail, with thought-channel stripping (Python-safe vs Markdown-safe).
    ok_py = await writer.call(
        filename="agent.py",
        content=(
            "<|channel>thought\nsecret plan\n<channel|>\n"
            "MSG = '<|channel>thought keep <channel|>'\nx = 1\n"
        ),
    )
    assert ok_py.state == ToolResultState.SUCCESS
    written_py = (out_dir / "agent.py").read_text(encoding="utf-8")
    assert "secret plan" not in written_py
    assert "MSG = '<|channel>thought keep <channel|>'" in written_py
    assert "x = 1\n" in written_py

    ok_md = await writer.call(
        filename="BLUEPRINT.md",
        content=(
            "<|channel>thought\nhidden\n<channel|>\n"
            "```python\ncode = '<|channel>thought keep <channel|>'\n```\n# Plan\n"
        ),
    )
    assert ok_md.state == ToolResultState.SUCCESS
    written_md = (out_dir / "BLUEPRINT.md").read_text(encoding="utf-8")
    assert "hidden" not in written_md
    assert "code = '<|channel>thought keep <channel|>'" in written_md

    for allowed_name in ("README.md", "pyproject.toml"):
        res = await writer.call(filename=allowed_name, content=f"# {allowed_name}\n")
        assert res.state == ToolResultState.SUCCESS

    # Reject path traversal, .env, symlinks, absolute paths, null bytes, subdirs, non-allowlisted names.
    for bad in (
        "../escape.py",
        ".env",
        ".env.local",
        "link.py",
        "/tmp/evil.py",
        "bad\x00.py",
        "sub/agent.py",
        "evil.sh",
        "notes.txt",
        "a..b.py",
        "agent.py ",
    ):
        chunk = await writer.call(filename=bad, content="bad")
        assert chunk.state == ToolResultState.ERROR, f"Expected ERROR for {bad!r}"

    # ReadCourseExcerptTool blocks .env, traversal, null bytes, and files outside docs/ and code/.
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    reader = ReadCourseExcerptTool(indexer)
    assert reader.is_read_only is True
    good_excerpt = await reader.call(rel_path="docs/guide/agentscope-stack-map.md", start_line=1, end_line=10)
    assert good_excerpt.state == ToolResultState.SUCCESS
    assert "AgentScope" in good_excerpt.content[0].text
    for bad_read in (".env", "../pyproject.toml", "pyproject.toml", "docs/guide/agentscope-stack-map.md\x00.md"):
        err_chunk = await reader.call(rel_path=bad_read, start_line=1, end_line=10)
        assert err_chunk.state == ToolResultState.ERROR, f"Expected ERROR reading {bad_read!r}"

    # Remaining read-only tools execute cleanly.
    mgr = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    try:
        await mgr.record_card(
            user_id="alice",
            session_id="s_tool",
            title="Tool Card",
            summary="PermissionEngine note for search tool.",
            chapters=["ch02"],
            status="VERIFIED",
        )
        await indexer.build(force=True)
        search_tool = SearchCourseHybridTool(indexer)
        lookup_tool = LookupAgentScopeApiTool(indexer)
        mem_tool = SearchMemoryTool(mgr, user_id="alice")
        assert search_tool.is_read_only is True
        assert lookup_tool.is_read_only is True
        assert mem_tool.is_read_only is True

        s_res = await search_tool.call(query="BubblewrapBackend sandbox", chapter="ch10", top_k=3)
        assert s_res.state == ToolResultState.SUCCESS
        assert json.loads(s_res.content[0].text)["results"]

        l_res = await lookup_tool.call(query="SOPEngine", limit=3)
        assert l_res.state == ToolResultState.SUCCESS
        assert any(item["symbol"] == "SOPEngine" for item in json.loads(l_res.content[0].text)["results"])

        m_res = await mem_tool.call(query="PermissionEngine", top_k=3)
        assert m_res.state == ToolResultState.SUCCESS
        assert json.loads(m_res.content[0].text)["results"]

        # PermissionEngine checks (agentscope==2.0.13 signature: PermissionEngine(context)).
        consult_ctx = build_consult_permission_context()
        consult_engine = PermissionEngine(consult_ctx)
        assert (
            await consult_engine.check_permission(writer, {"filename": "agent.py", "content": "x=1"})
        ).behavior == PermissionBehavior.DENY
        assert (
            await consult_engine.check_permission(reader, {"rel_path": "docs/guide/agentscope-stack-map.md"})
        ).behavior == PermissionBehavior.ALLOW

        builder_ctx = build_builder_permission_context(out_dir)
        builder_engine = PermissionEngine(builder_ctx)
        assert (
            await builder_engine.check_permission(writer, {"filename": "agent.py", "content": "x=1"})
        ).behavior == PermissionBehavior.ALLOW
        assert (
            await builder_engine.check_permission(writer, {"filename": "../escape.py", "content": "x=1"})
        ).behavior == PermissionBehavior.DENY
        assert (
            await builder_engine.check_permission(writer, {"filename": "link.py", "content": "x=1"})
        ).behavior == PermissionBehavior.DENY
        assert (
            await builder_engine.check_permission(writer, {"filename": None, "content": "x=1"})
        ).behavior == PermissionBehavior.DENY
        other_writer = WriteBlueprintFileTool(other_dir)
        assert (
            await builder_engine.check_permission(other_writer, {"filename": "agent.py", "content": "x=1"})
        ).behavior == PermissionBehavior.DENY

        default_engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        assert (
            await default_engine.check_permission(writer, {"filename": "agent.py", "content": "x=1"})
        ).behavior == PermissionBehavior.ASK

        # Native Toolkit builders wire tools + LocalSkillLoader cleanly.
        consult_tk = build_consult_toolkit(indexer, mgr, user_id="alice")
        builder_tk = build_builder_toolkit(out_dir)
        assert {s["function"]["name"] for s in await consult_tk.get_tool_schemas()} >= {
            "search_course_hybrid",
            "read_course_excerpt",
            "lookup_agentscope_api",
            "search_memory",
        }
        assert {s["function"]["name"] for s in await builder_tk.get_tool_schemas()} >= {
            "write_blueprint_file",
        }
        skill_text = await consult_tk.get_skill_instructions()
        assert "architecture_advisor" in skill_text
        assert "agentscope_codegen" in skill_text
        assert "small_model_ops" in skill_text

        # End-to-end call through Toolkit.call_tool.
        call_block = ToolCallBlock(
            id="tc_1",
            name="write_blueprint_file",
            input=json.dumps({"filename": "tk_ok.py", "content": "y = 2\n"}),
        )
        events = [ev async for ev in builder_tk.call_tool(call_block, AgentState())]
        final_resp = next(ev for ev in reversed(events) if isinstance(ev, ToolResponse))
        assert final_resp.state == ToolResultState.SUCCESS
        assert (out_dir / "tk_ok.py").read_text(encoding="utf-8") == "y = 2\n"
    finally:
        await mgr.close()


def _write_valid_standalone_blueprint(bp: Path, *, extra_test_code: str = "") -> None:
    """Tạo blueprint Standalone hợp lệ dùng API thật của `agentscope==2.0.13`."""
    bp.mkdir(parents=True, exist_ok=True)
    (bp / "BLUEPRINT.md").write_text(
        "# Blueprint\nUses `create_monitor_agent` and `PingTool`.\n",
        encoding="utf-8",
    )
    (bp / "tools.py").write_text(
        "from typing import Any\n"
        "from agentscope.message import TextBlock, ToolResultState\n"
        "from agentscope.permission import PermissionBehavior, PermissionContext, PermissionDecision\n"
        "from agentscope.tool import ParamsBase, ToolBase, ToolChunk\n"
        "\n"
        "class PingParams(ParamsBase):\n"
        "    host: str\n"
        "\n"
        "class PingTool(ToolBase):\n"
        "    name = 'ping_host'\n"
        "    description = 'Read-only ping'\n"
        "    input_schema: dict[str, Any] = PingParams.model_json_schema()\n"
        "    is_concurrency_safe = True\n"
        "    is_read_only = True\n"
        "\n"
        "    async def check_permissions(self, tool_input: dict[str, Any], context: PermissionContext) -> PermissionDecision:\n"
        "        return PermissionDecision(behavior=PermissionBehavior.ALLOW, message='read-only')\n"
        "\n"
        "    async def call(self, host: str):\n"
        "        yield ToolChunk(\n"
        "            content=[TextBlock(text=f'ok:{host}')],\n"
        "            state=ToolResultState.SUCCESS,\n"
        "            is_last=True,\n"
        "        )\n",
        encoding="utf-8",
    )
    (bp / "agent.py").write_text(
        "from agentscope.agent import Agent, ReActConfig\n"
        "from agentscope.model import ChatModelBase\n"
        "from agentscope.tool import Toolkit\n"
        "from tools import PingTool\n"
        "\n"
        "def create_monitor_agent(model: ChatModelBase) -> Agent:\n"
        "    return Agent(\n"
        "        name='Monitor',\n"
        "        system_prompt='Check server',\n"
        "        model=model,\n"
        "        toolkit=Toolkit(tools=[PingTool()]),\n"
        "        react_config=ReActConfig(max_iters=4),\n"
        "    )\n",
        encoding="utf-8",
    )
    (bp / "test_offline.py").write_text(
        "import importlib.util\n"
        "import os\n"
        "from pydantic import BaseModel\n"
        "from agentscope.credential import OpenAICredential\n"
        "from agentscope.formatter import OpenAIChatFormatter\n"
        "from agentscope.message import TextBlock\n"
        "from agentscope.model import ChatModelBase, ChatResponse\n"
        "from agent import create_monitor_agent\n"
        "\n"
        "class _MockParams(BaseModel):\n"
        "    temperature: float = 0.0\n"
        "\n"
        "class _Mock(ChatModelBase):\n"
        "    def __init__(self):\n"
        "        super().__init__(\n"
        "            credential=OpenAICredential(api_key='mock-key'),\n"
        "            model='mock',\n"
        "            parameters=_MockParams(),\n"
        "            stream=False,\n"
        "        )\n"
        "        self.formatter = OpenAIChatFormatter()\n"
        "\n"
        "    async def __call__(self, *a, **kw):\n"
        "        return ChatResponse(content=[TextBlock(text='healthy')], is_last=True)\n"
        "\n"
        "def test_standalone_and_no_secret_leak():\n"
        "    assert os.environ.get('DEEPSEEK_API_KEY') is None\n"
        "    assert importlib.util.find_spec('shared') is None\n"
        "    assert importlib.util.find_spec('final_project') is None\n"
        "    a = create_monitor_agent(_Mock())\n"
        "    assert a.name == 'Monitor'\n"
        + extra_test_code,
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_verifier_passes_valid_standalone_blueprint_in_bwrap_without_host_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from final_project.consultant.verifier import verify_blueprint

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-super-secret-must-not-leak")
    bp = tmp_path / "good_bp"
    _write_valid_standalone_blueprint(bp)

    idx = build_api_symbol_index()
    report = await verify_blueprint(bp, idx)
    assert report.ok is True
    assert report.status == "VERIFIED"
    assert report.layer1_ok is True
    assert report.layer2_ok is True
    assert report.sandbox_mode == "bwrap"
    assert report.pytest_returncode == 0
    assert set(report.files_checked) >= {
        "BLUEPRINT.md",
        "agent.py",
        "tools.py",
        "test_offline.py",
    }
    data = report.to_dict()
    assert data["status"] == "VERIFIED"
    assert data["sandbox_mode"] == "bwrap"


def test_verifier_layer1_rejects_standalone_violation_and_legacy_apis(
    tmp_path: Path,
) -> None:
    from final_project.consultant.verifier import verify_blueprint_static

    bp = tmp_path / "bad_bp"
    bp.mkdir()
    (bp / "BLUEPRINT.md").write_text("# Blueprint\n", encoding="utf-8")
    (bp / "agent.py").write_text(
        "from shared.config import create_deepseek_model\n"
        "import chapter01.console_agent\n"
        "from final_project.consultant.config import resolve_backend_config\n"
        "from agentscope.agents import ReActAgent\n"
        "from agentscope.formatter import OpenAIChatFormatter\n",
        encoding="utf-8",
    )
    (bp / "tools.py").write_text("x = 1\n", encoding="utf-8")
    (bp / "test_offline.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")

    ok, issues, _ = verify_blueprint_static(bp, build_api_symbol_index())
    assert ok is False
    codes = {i.code for i in issues}
    assert "STANDALONE_VIOLATION" in codes
    assert "BANNED_LEGACY_API" in codes
    # OpenAIChatFormatter is valid in agentscope==2.0.13 and must not be flagged.
    assert not any("OpenAIChatFormatter" in i.message for i in issues)
    standalone_msgs = [i.message for i in issues if i.code == "STANDALONE_VIOLATION"]
    assert any("shared" in m for m in standalone_msgs)
    assert any("chapter01" in m for m in standalone_msgs)
    assert any("final_project" in m for m in standalone_msgs)


@pytest.mark.asyncio
async def test_verifier_layer1_checks_symbols_unsafe_patterns_reconcile_and_repair_prompt(
    tmp_path: Path,
) -> None:
    from final_project.consultant.verifier import verify_blueprint

    bp = tmp_path / "broken_bp"
    bp.mkdir()
    (bp / "BLUEPRINT.md").write_text(
        "# Blueprint\n"
        "Calls `missing_ghost_fn()` and function `also_missing_helper`.\n"
        "```python\n"
        "from agent import nonexistent_builder\n"
        "```\n",
        encoding="utf-8",
    )
    (bp / "agent.py").write_text(
        "import subprocess\n"
        "from pathlib import Path\n"
        "from agentscope.agent import AgentFakeXYZ\n"
        "def run_cmd():\n"
        "    subprocess.run('ls', shell=True)\n"
        "    return Path('.env').read_text(encoding='utf-8')\n",
        encoding="utf-8",
    )
    (bp / "tools.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (bp / "test_offline.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    idx = build_api_symbol_index()
    report = await verify_blueprint(bp, idx)
    assert report.ok is False
    assert report.status == "UNVERIFIED"
    assert report.layer1_ok is False
    codes = {i.code for i in report.issues}
    assert "UNKNOWN_AGENTSCOPE_SYMBOL" in codes
    assert "UNSAFE_CODE_PATTERN" in codes
    assert "SYNTAX_ERROR" in codes
    assert "DOC_CODE_MISMATCH" in codes

    repair_prompt = report.format_compact_repair_prompt(idx, max_chars=2200)
    assert len(repair_prompt) <= 2200
    assert "agent.py" in repair_prompt
    assert "tools.py" in repair_prompt
    assert "AgentFakeXYZ" in repair_prompt
    assert "agentscope.agent.Agent" in repair_prompt


def test_verifier_layer1_rejects_missing_required_files_and_symlinks(
    tmp_path: Path,
) -> None:
    from final_project.consultant.verifier import verify_blueprint_static

    empty_bp = tmp_path / "empty_bp"
    empty_bp.mkdir()
    ok, issues, _ = verify_blueprint_static(empty_bp, build_api_symbol_index())
    assert ok is False
    missing_files = {i.file for i in issues if i.code == "MISSING_FILE"}
    assert missing_files == {"BLUEPRINT.md", "agent.py", "tools.py", "test_offline.py"}

    sym_bp = tmp_path / "sym_bp"
    _write_valid_standalone_blueprint(sym_bp)
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    (sym_bp / "tools.py").unlink()
    (sym_bp / "tools.py").symlink_to(outside)
    ok_sym, issues_sym, _ = verify_blueprint_static(sym_bp, build_api_symbol_index())
    assert ok_sym is False
    assert any(i.code == "UNSAFE_CODE_PATTERN" and i.file == "tools.py" for i in issues_sym)


@pytest.mark.asyncio
async def test_verifier_layer2_local_fallback_isolates_secrets_and_repo_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from final_project.consultant.verifier import verify_blueprint_sandbox

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-host-secret-fallback-test")
    bp = tmp_path / "fallback_bp"
    _write_valid_standalone_blueprint(bp)

    ok, mode, stdout, rc, issues = await verify_blueprint_sandbox(
        bp, prefer_bwrap=False
    )
    assert ok is True, f"stdout={stdout!r}, issues={issues!r}"
    assert mode == "local_fallback"
    assert rc == 0
    assert issues == []


@pytest.mark.asyncio
async def test_verifier_layer2_bwrap_isolates_network_and_reports_pytest_failure(
    tmp_path: Path,
) -> None:
    import socket
    from final_project.consultant.verifier import verify_blueprint_sandbox

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        bp_net = tmp_path / "net_bp"
        _write_valid_standalone_blueprint(
            bp_net,
            extra_test_code=(
                "\nimport socket, pytest\n"
                "def test_network_blocked():\n"
                "    with pytest.raises(OSError):\n"
                f"        s = socket.create_connection(('127.0.0.1', {port}), timeout=1.0)\n"
                "        s.close()\n"
            ),
        )
        ok_net, mode_net, stdout_net, rc_net, issues_net = await verify_blueprint_sandbox(
            bp_net, prefer_bwrap=True
        )
        assert mode_net == "bwrap"
        assert ok_net is True, f"network was not isolated! stdout={stdout_net!r}"
        assert rc_net == 0
        assert issues_net == []

    bp_fail = tmp_path / "fail_bp"
    _write_valid_standalone_blueprint(
        bp_fail,
        extra_test_code="\ndef test_boom():\n    assert 1 == 2\n",
    )
    ok_fail, mode_fail, stdout_fail, rc_fail, issues_fail = await verify_blueprint_sandbox(
        bp_fail, prefer_bwrap=True
    )
    assert mode_fail == "bwrap"
    assert ok_fail is False
    assert rc_fail != 0
    assert "failed" in stdout_fail.lower() or "assertionerror" in stdout_fail.lower()
    assert any(i.layer == "layer2_sandbox" for i in issues_fail)


def test_verifier_reconcile_flags_wrong_module_and_allows_reexports_and_dotted_packages(
    tmp_path: Path,
) -> None:
    from final_project.consultant.verifier import verify_blueprint_static

    idx = build_api_symbol_index()

    # Valid re-export (`from agent import PingTool`) and dotted external package (`somepkg.tools`).
    bp_ok = tmp_path / "reexport_bp"
    _write_valid_standalone_blueprint(bp_ok)
    (bp_ok / "agent.py").write_text(
        (bp_ok / "agent.py").read_text(encoding="utf-8")
        + "\ndef _local_helper() -> str:\n    import os\n    return os.name\n",
        encoding="utf-8",
    )
    (bp_ok / "BLUEPRINT.md").write_text(
        "# Blueprint\n"
        "Uses `create_monitor_agent` and `PingTool`.\n"
        "```python\n"
        "from agent import PingTool\n"
        "from somepkg.tools import HelperThing\n"
        "```\n",
        encoding="utf-8",
    )
    ok_reexport, issues_reexport, _ = verify_blueprint_static(bp_ok, idx)
    assert ok_reexport is True, f"unexpected issues: {issues_reexport}"

    # Wrong-module import (`from tools import create_monitor_agent`) and stdlib (`from agent import os`).
    bp_wrong = tmp_path / "wrong_mod_bp"
    _write_valid_standalone_blueprint(bp_wrong)
    (bp_wrong / "agent.py").write_text(
        (bp_wrong / "agent.py").read_text(encoding="utf-8")
        + "\ndef _local_helper() -> str:\n    import os\n    return os.name\n",
        encoding="utf-8",
    )
    (bp_wrong / "BLUEPRINT.md").write_text(
        "# Blueprint\n"
        "```python\n"
        "from tools import create_monitor_agent\n"
        "from agent import os\n"
        "```\n",
        encoding="utf-8",
    )
    ok_wrong, issues_wrong, summary_wrong = verify_blueprint_static(bp_wrong, idx)
    assert ok_wrong is False
    mismatch_msgs = [i.message for i in issues_wrong if i.code == "DOC_CODE_MISMATCH"]
    assert any("tools.create_monitor_agent" in m for m in mismatch_msgs)
    assert any("agent.os" in m for m in mismatch_msgs)
    assert "tools.create_monitor_agent" in summary_wrong["missing_in_code"]
    assert "agent.os" in summary_wrong["missing_in_code"]


def test_verifier_layer1_blocks_env_div_join_file_kwarg_and_truthy_shell_int(
    tmp_path: Path,
) -> None:
    from final_project.consultant.verifier import verify_blueprint_static

    idx = build_api_symbol_index()

    cases = [
        ("env_div", "from pathlib import Path\np = Path('.') / '.env'\n", ".env"),
        ("env_file_kw", "def f():\n    return open(file='.env')\n", "file='.env'"),
        ("env_path_kw", "from pathlib import Path\np = Path(path='.env')\n", "path='.env'"),
        ("shell_int", "import subprocess\ndef f():\n    subprocess.run('ls', shell=1)\n", "shell=1"),
    ]
    for name, snippet, expected in cases:
        bp = tmp_path / f"unsafe_{name}"
        _write_valid_standalone_blueprint(bp)
        (bp / "tools.py").write_text(snippet, encoding="utf-8")
        ok, issues, _ = verify_blueprint_static(bp, idx)
        assert ok is False, f"{name} should be blocked"
        unsafe_msgs = [i.message for i in issues if i.code == "UNSAFE_CODE_PATTERN"]
        assert any(expected in m for m in unsafe_msgs), f"{name}: {issues}"

    # Safe contrast: shell=0 and non-.env path join remain allowed.
    bp_safe = tmp_path / "safe_contrast"
    _write_valid_standalone_blueprint(bp_safe)
    (bp_safe / "agent.py").write_text(
        (bp_safe / "agent.py").read_text(encoding="utf-8")
        + "\nimport subprocess\nfrom pathlib import Path\n"
        "def _safe_cfg():\n"
        "    subprocess.run(['echo', 'ok'], shell=0)\n"
        "    return Path('.') / 'config.json'\n",
        encoding="utf-8",
    )
    ok_safe, issues_safe, _ = verify_blueprint_static(bp_safe, idx)
    assert ok_safe is True, f"unexpected issues: {issues_safe}"


from agentscope.model import ChatModelBase, ChatResponse  # noqa: E402


class _ScriptedModel(ChatModelBase):
    """ChatModelBase giả lập tất định ở mức module để dùng chung cho test Task 5 và 6."""

    def __init__(self, responses: list[str]) -> None:
        from pydantic import BaseModel

        from agentscope.credential import OpenAICredential
        from agentscope.formatter import OpenAIChatFormatter

        class _MockParams(BaseModel):
            temperature: float = 0.0

        super().__init__(
            credential=OpenAICredential(api_key="mock-key"),
            model="scripted-mock",
            parameters=_MockParams(),
            stream=False,
            context_size=64000,
        )
        self.formatter = OpenAIChatFormatter()
        self._responses = list(responses)
        self.calls = 0

    async def __call__(self, *args: object, **kwargs: object) -> ChatResponse:
        from agentscope.message import TextBlock

        text = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return ChatResponse(content=[TextBlock(text=text)], is_last=True, usage=None)

    async def _call_api(self, *args: object, **kwargs: object) -> ChatResponse:
        return await self(*args, **kwargs)

    async def generate_structured_output(
        self, *args: object, **kwargs: object
    ) -> ChatResponse:
        return await self(*args, **kwargs)


@pytest.mark.asyncio
async def test_fast_consult_returns_citations_and_optional_remember(
    tmp_path: Path,
) -> None:
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore
    from final_project.consultant.pipeline import run_fast_consult

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    model = _ScriptedModel(
        [
            "<|channel>thought\ncheck ch02\n<channel|>"
            "Dùng `PermissionEngine` (xem `docs/part01/chapter02.md` và "
            "`code/chapter02/travel_assistant/harness.py`)."
        ]
    )
    try:
        res = await run_fast_consult(
            "Cách phân quyền tool đọc và ghi?",
            model=model,
            indexer=indexer,
            store=store,
            memory_manager=mem,
            user_id="alice",
            remember=True,
        )
        assert "<|channel>thought" not in res.answer
        assert "docs/part01/chapter02.md" in res.citations
        assert "code/chapter02/travel_assistant/harness.py" in res.citations
        assert res.remembered is True
        assert model.calls == 1  # Confirms 0 extra auto_memory LLM calls!
        rec = await store.get_session(res.session_id, user_id="alice")
        assert rec is not None and rec["status"] == "completed"
        mem_hits = await mem.search("PermissionEngine", user_id="alice", top_k=3)
        assert mem_hits
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_deep_blueprint_self_repairs_broken_code_and_verifies_in_bwrap(
    tmp_path: Path,
) -> None:
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore
    from final_project.consultant.pipeline import run_deep_blueprint

    architect_out = (
        "<|channel>thought\nplan sections\n<channel|>\n"
        "# Server Monitoring Agent Blueprint\n\n"
        "## Ánh xạ chương\n"
        "- Ch 2 (`docs/part01/chapter02.md`): `PermissionEngine`, `ToolBase`\n"
        "- Ch 10 (`docs/part02/chapter10.md`): `ReplyBudgetControlMiddleware`\n\n"
        "## Kiến trúc\n```mermaid\nflowchart LR\n  U-->A[create_server_agent]\n```\n"
        "Uses `CheckHealthTool`.\n\n"
        "## Checklist Production\n- Tách tool `is_read_only=True`.\n"
    )
    broken_builder = (
        "=== FILE: tools.py ===\nfrom shared.config import create_deepseek_model\n=== END FILE ===\n"
        "=== FILE: agent.py ===\nfrom agentscope.agents import ReActAgent\n=== END FILE ===\n"
        "=== FILE: test_offline.py ===\ndef test_x(): assert True\n=== END FILE ===\n"
    )
    fixed_builder = (
        "<|channel>thought\nFix imports to standalone 2.0.13\n"
        "=== FILE: ghost_in_thought.py ===\nGHOST = 1\n=== END FILE ===\n<channel|>\n"
        "=== FILE: ../evil_escape.py ===\nPWNED = True\n=== END FILE ===\n"
        "=== FILE: tools.py ===\n"
        "from typing import Any\n"
        "from agentscope.message import TextBlock, ToolResultState\n"
        "from agentscope.permission import PermissionBehavior, PermissionContext, PermissionDecision\n"
        "from agentscope.tool import ParamsBase, ToolBase, ToolChunk\n"
        "TAG = '<|channel>thought keep literal <channel|>'\n"
        "class MetricParams(ParamsBase):\n    host: str\n"
        "class CheckHealthTool(ToolBase):\n"
        "    name = 'check_health'\n"
        "    description = 'Read-only health check'\n"
        "    input_schema: dict[str, Any] = MetricParams.model_json_schema()\n"
        "    is_concurrency_safe = True\n"
        "    is_read_only = True\n"
        "    async def check_permissions(self, tool_input: dict[str, Any], context: PermissionContext) -> PermissionDecision:\n"
        "        return PermissionDecision(behavior=PermissionBehavior.ALLOW, message='read-only')\n"
        "    async def call(self, host: str):\n"
        "        yield ToolChunk(content=[TextBlock(text=f'{host}:OK')], state=ToolResultState.SUCCESS, is_last=True)\n"
        "=== END FILE ===\n"
        "=== FILE: agent.py ===\n"
        "from agentscope.agent import Agent, ReActConfig\n"
        "from agentscope.middleware import ReplyBudgetControlMiddleware\n"
        "from agentscope.model import ChatModelBase\n"
        "from agentscope.tool import Toolkit\n"
        "from tools import CheckHealthTool\n"
        "def create_server_agent(model: ChatModelBase) -> Agent:\n"
        "    return Agent(name='ServerMonitor', system_prompt='Monitor safely', model=model, "
        "toolkit=Toolkit(tools=[CheckHealthTool()]), "
        "middlewares=[ReplyBudgetControlMiddleware(token_budget=8000)], "
        "react_config=ReActConfig(max_iters=4))\n"
        "=== END FILE ===\n"
        "=== FILE: test_offline.py ===\n"
        "from pydantic import BaseModel\n"
        "from agentscope.credential import OpenAICredential\n"
        "from agentscope.formatter import OpenAIChatFormatter\n"
        "from agentscope.message import TextBlock\n"
        "from agentscope.model import ChatModelBase, ChatResponse\n"
        "from agent import create_server_agent\n"
        "class _P(BaseModel):\n    temperature: float = 0.0\n"
        "class _M(ChatModelBase):\n"
        "    def __init__(self):\n"
        "        super().__init__(credential=OpenAICredential(api_key='mock'), model='m', parameters=_P(), stream=False)\n"
        "        self.formatter = OpenAIChatFormatter()\n"
        "    async def __call__(self, *a, **kw):\n"
        "        return ChatResponse(content=[TextBlock(text='ok')], is_last=True)\n"
        "def test_create():\n    assert create_server_agent(_M()).name == 'ServerMonitor'\n"
        "=== END FILE ===\n"
    )
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    await store.upsert_session(
        session_id="bp-pending-1",
        user_id="alice",
        mode="blueprint",
        prompt="Tạo Agent theo dõi server",
        backend="custom",
        model="scripted-mock",
        status="pending",
    )
    events: list[dict] = []
    model = _ScriptedModel([architect_out, broken_builder, fixed_builder])
    try:
        res = await run_deep_blueprint(
            "Tạo Agent theo dõi server",
            output_dir=tmp_path / "bp_ok",
            model=model,
            indexer=indexer,
            store=store,
            memory_manager=mem,
            user_id="alice",
            session_id="bp-pending-1",
            on_event=lambda ev: events.append(ev),
        )
        assert res.status == "VERIFIED"
        assert res.session_id == "bp-pending-1"
        assert res.attempts_used == 2
        assert not (tmp_path / "evil_escape.py").exists()
        assert not (Path(res.output_dir) / "ghost_in_thought.py").exists()
        assert "<|channel>thought" not in res.blueprint_markdown
        tools_src = (Path(res.output_dir) / "tools.py").read_text(encoding="utf-8")
        assert "TAG = '<|channel>thought keep literal <channel|>'" in tools_src
        assert (Path(res.output_dir) / "verification_report.json").is_file()
        rec = await store.get_session("bp-pending-1", user_id="alice")
        assert rec is not None and rec["status"] == "verified"
        assert any(ev.get("type") == "SOP_STEP_STARTED" for ev in events)
        traj = (tmp_path / "mem" / "trajectories" / "consultant_trajectories.jsonl").read_text(
            encoding="utf-8"
        )
        assert "bp-pending-1" in traj
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_deep_blueprint_exhausted_retries_persists_unverified_honestly(
    tmp_path: Path,
) -> None:
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore
    from final_project.consultant.pipeline import run_deep_blueprint

    architect_out = (
        "# Blueprint\n## Ánh xạ chương\n- Ch 2\n"
        "## Kiến trúc\n`x`\n## Checklist Production\n- ok\n"
    )
    always_broken = "=== FILE: agent.py ===\ndef broken(:\n=== END FILE ===\n"
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    model = _ScriptedModel([architect_out, always_broken, always_broken, always_broken])
    try:
        res = await run_deep_blueprint(
            "Tạo Agent lỗi",
            output_dir=tmp_path / "bp_fail",
            model=model,
            indexer=indexer,
            store=store,
            memory_manager=mem,
            user_id="alice",
            max_repair_rounds=2,
        )
        assert res.status == "UNVERIFIED"
        assert res.sop_phase.lower() == "failed"
        assert res.attempts_used == 3
        assert (Path(res.output_dir) / "agent.py").is_file()
        report_data = json.loads(
            (Path(res.output_dir) / "verification_report.json").read_text(encoding="utf-8")
        )
        assert report_data["status"] == "UNVERIFIED"
        rec = await store.get_session(res.session_id, user_id="alice")
        assert rec is not None and rec["status"] == "failed"
        traj_lines = (
            tmp_path / "mem" / "trajectories" / "consultant_trajectories.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        last_traj = json.loads(traj_lines[-1])
        assert last_traj["status"] == "UNVERIFIED"
        assert last_traj["reward"] == 0.0
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_deep_blueprint_openjudge_detects_swallowed_error_and_closes_client(
    tmp_path: Path,
) -> None:
    from final_project.consultant.memory import ConsultantMemoryManager
    from final_project.consultant.pipeline import build_blueprint_sop

    class _FakeJudgeClient:
        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    class _FakeJudgeModel:
        def __init__(self) -> None:
            self.client = _FakeJudgeClient()

        async def achat(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("boom api down")

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    fake_judge = _FakeJudgeModel()
    try:
        bp_dir = tmp_path / "bp_judge"
        _write_valid_standalone_blueprint(bp_dir)
        (bp_dir / "BLUEPRINT.md").write_text(
            "# Blueprint\n## Ánh xạ chương\n- Ch 2\n"
            "## Kiến trúc\n`create_monitor_agent` `PingTool`\n"
            "## Checklist Production\n- ok\n",
            encoding="utf-8",
        )
        engine, run_ctx = build_blueprint_sop(
            "Monitor server",
            bp_dir,
            model=_ScriptedModel([]),
            indexer=indexer,
            memory_manager=mem,
            enable_judge=True,
            judge_model=fake_judge,
        )
        # Execute FinalizeStep directly to verify OpenJudge error handling and client close.
        from agentscope.sop import SOPStepRunState

        from final_project.consultant.verifier import verify_blueprint

        run_ctx["verification_report"] = await verify_blueprint(
            bp_dir, indexer.get_symbol_index()
        )
        finalize_step = engine.sop.steps[-1]
        state = SOPStepRunState()
        async for _ in finalize_step.reply_stream(None, state):
            pass
        assert fake_judge.client.closed is True
        judge_report = run_ctx["judge_report"]
        assert judge_report is not None
        assert judge_report["ok"] is False
        assert judge_report["overall_score"] is None
        assert judge_report["error"] and "boom api down" in judge_report["error"]
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_deep_blueprint_guarded_finally_closes_owned_memory_and_preserves_outcome_on_event_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from final_project.consultant import pipeline as pipeline_mod
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore

    spy_instances: list[_SpyMemoryManager] = []

    class _SpyMemoryManager(ConsultantMemoryManager):
        def __init__(self, base_dir: Path, **kwargs: object) -> None:
            super().__init__(tmp_path / f"owned_mem_{len(spy_instances)}", use_local_embedding=False)
            self.closed = False
            spy_instances.append(self)

        async def close(self) -> None:
            self.closed = True
            await super().close()

    monkeypatch.setattr(pipeline_mod, "ConsultantMemoryManager", _SpyMemoryManager)

    architect_out = (
        "# Blueprint\n## Ánh xạ chương\n- Ch 2\n"
        "## Kiến trúc\n`create_monitor_agent` `PingTool`\n"
        "## Checklist Production\n- ok\n"
    )
    bp_src = tmp_path / "template_bp"
    _write_valid_standalone_blueprint(bp_src)
    valid_builder = (
        "=== FILE: tools.py ===\n"
        + (bp_src / "tools.py").read_text(encoding="utf-8")
        + "\n=== END FILE ===\n"
        "=== FILE: agent.py ===\n"
        + (bp_src / "agent.py").read_text(encoding="utf-8")
        + "\n=== END FILE ===\n"
        "=== FILE: test_offline.py ===\n"
        + (bp_src / "test_offline.py").read_text(encoding="utf-8")
        + "\n=== END FILE ===\n"
    )

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")

    # (a) on_event raises on BLUEPRINT_FINISHED: must preserve VERIFIED outcome & close owned memory.
    def _raise_on_finish(ev: dict) -> None:
        if ev.get("type") == "BLUEPRINT_FINISHED":
            raise RuntimeError("client disconnected on finish")

    res = await pipeline_mod.run_deep_blueprint(
        "Monitor server finish err",
        output_dir=tmp_path / "bp_finish_err",
        model=_ScriptedModel([architect_out, valid_builder]),
        indexer=indexer,
        store=store,
        user_id="alice",
        on_event=_raise_on_finish,
    )
    assert res.status == "VERIFIED"
    assert spy_instances[-1].closed is True
    assert (
        json.loads((Path(res.output_dir) / "verification_report.json").read_text(encoding="utf-8"))[
            "status"
        ]
        == "VERIFIED"
    )
    rec_ok = await store.get_session(res.session_id, user_id="alice")
    assert rec_ok is not None and rec_ok["status"] == "verified"

    # (b) on_event raises mid-run AND on BLUEPRINT_FINISHED: original error propagates & owned memory closes.
    def _raise_mid_and_finish(ev: dict) -> None:
        if ev.get("type") == "SOP_STEP_STARTED":
            raise RuntimeError("sse dropped mid-run")
        if ev.get("type") == "BLUEPRINT_FINISHED":
            raise RuntimeError("secondary callback boom")

    with pytest.raises(RuntimeError, match="sse dropped mid-run"):
        await pipeline_mod.run_deep_blueprint(
            "Monitor server mid err",
            output_dir=tmp_path / "bp_mid_err",
            model=_ScriptedModel([architect_out, valid_builder]),
            indexer=indexer,
            store=store,
            user_id="alice",
            session_id="bp-mid-err",
            on_event=_raise_mid_and_finish,
        )
    assert spy_instances[-1].closed is True
    rec_fail = await store.get_session("bp-mid-err", user_id="alice")
    assert rec_fail is not None and rec_fail["status"] == "failed"

    # (c) _atomic_write_text raises OSError during outcome persistence: owned memory still closes.
    real_atomic_write = pipeline_mod._atomic_write_text

    def _fail_report_write(target: Path, content: str) -> None:
        if target.name == "verification_report.json":
            raise OSError("disk full")
        real_atomic_write(target, content)

    monkeypatch.setattr(pipeline_mod, "_atomic_write_text", _fail_report_write)
    res_io = await pipeline_mod.run_deep_blueprint(
        "Monitor server io err",
        output_dir=tmp_path / "bp_io_err",
        model=_ScriptedModel([architect_out, valid_builder]),
        indexer=indexer,
        store=store,
        user_id="alice",
    )
    assert res_io.status == "VERIFIED"
    assert spy_instances[-1].closed is True


@pytest.mark.asyncio
async def test_deep_blueprint_rejected_preflight_does_not_clobber_existing_report(
    tmp_path: Path,
) -> None:
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore
    from final_project.consultant.pipeline import run_deep_blueprint

    bp_dir = tmp_path / "existing_bp"
    bp_dir.mkdir()
    sentinel_path = bp_dir / "verification_report.json"
    sentinel_payload = {"status": "VERIFIED", "sentinel": "keep-me"}
    sentinel_path.write_text(json.dumps(sentinel_payload), encoding="utf-8")

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    await store.upsert_session(
        session_id="term-1",
        user_id="alice",
        mode="blueprint",
        prompt="Existing verified run",
        backend="custom",
        model="scripted-mock",
        status="verified",
        output_dir=str(bp_dir),
    )

    try:
        with pytest.raises(ValueError, match="max_repair_rounds"):
            await run_deep_blueprint(
                "Invalid rounds",
                output_dir=bp_dir,
                model=_ScriptedModel([]),
                indexer=indexer,
                store=store,
                memory_manager=mem,
                user_id="alice",
                max_repair_rounds=-1,
            )
        assert json.loads(sentinel_path.read_text(encoding="utf-8")) == sentinel_payload

        with pytest.raises(ValueError, match="terminal"):
            await run_deep_blueprint(
                "Colliding terminal session",
                output_dir=bp_dir,
                model=_ScriptedModel([]),
                indexer=indexer,
                store=store,
                memory_manager=mem,
                user_id="alice",
                session_id="term-1",
            )
        assert json.loads(sentinel_path.read_text(encoding="utf-8")) == sentinel_payload
        rec = await store.get_session("term-1", user_id="alice")
        assert rec is not None and rec["status"] == "verified"
        traj_path = tmp_path / "mem" / "trajectories" / "consultant_trajectories.jsonl"
        assert not traj_path.exists()
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_deep_blueprint_openjudge_grader_or_close_failure_keeps_verified_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentscope.sop import SOPPhase, SOPStepRunState
    from openjudge.graders.code.syntax_checker import SyntaxCheckGrader

    from final_project.consultant.memory import ConsultantMemoryManager
    from final_project.consultant.pipeline import build_blueprint_sop
    from final_project.consultant.verifier import verify_blueprint

    class _TrackedClient:
        def __init__(self, *, fail_close: bool = False) -> None:
            self.closed = False
            self._fail_close = fail_close

        async def close(self) -> None:
            self.closed = True
            if self._fail_close:
                raise RuntimeError("close boom")

    class _NoopJudgeModel:
        def __init__(self, *, fail_close: bool = False) -> None:
            self.client = _TrackedClient(fail_close=fail_close)

        async def achat(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("llm grader skipped")

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    try:
        bp_dir = tmp_path / "bp_judge_resilient"
        _write_valid_standalone_blueprint(bp_dir)
        (bp_dir / "BLUEPRINT.md").write_text(
            "# Blueprint\n## Ánh xạ chương\n- Ch 2\n"
            "## Kiến trúc\n`create_monitor_agent` `PingTool`\n"
            "## Checklist Production\n- ok\n",
            encoding="utf-8",
        )
        ver_report = await verify_blueprint(bp_dir, indexer.get_symbol_index())
        assert ver_report.ok is True

        # (a) Deterministic SyntaxCheckGrader raises -> FinalizeStep stays COMPLETED & client still closes.
        async def _boom_syntax(self: object, **kwargs: object) -> object:
            raise RuntimeError("syntax grader crashed")

        monkeypatch.setattr(SyntaxCheckGrader, "aevaluate", _boom_syntax)
        judge_a = _NoopJudgeModel(fail_close=False)
        engine_a, ctx_a = build_blueprint_sop(
            "Monitor server",
            bp_dir,
            model=_ScriptedModel([]),
            indexer=indexer,
            memory_manager=mem,
            enable_judge=True,
            judge_model=judge_a,
        )
        ctx_a["verification_report"] = ver_report
        state_a = SOPStepRunState()
        async for _ in engine_a.sop.steps[-1].reply_stream(None, state_a):
            pass
        assert state_a.phase is SOPPhase.COMPLETED
        assert judge_a.client.closed is True
        assert ctx_a["judge_report"]["ok"] is False
        assert ctx_a["judge_report"]["overall_score"] is None
        assert "syntax grader crashed" in ctx_a["judge_report"]["error"]

        # (b) client.close() raises -> FinalizeStep still stays COMPLETED & error recorded in judge_report.
        judge_b = _NoopJudgeModel(fail_close=True)
        engine_b, ctx_b = build_blueprint_sop(
            "Monitor server",
            bp_dir,
            model=_ScriptedModel([]),
            indexer=indexer,
            memory_manager=mem,
            enable_judge=True,
            judge_model=judge_b,
        )
        ctx_b["verification_report"] = ver_report
        state_b = SOPStepRunState()
        async for _ in engine_b.sop.steps[-1].reply_stream(None, state_b):
            pass
        assert state_b.phase is SOPPhase.COMPLETED
        assert judge_b.client.closed is True
        assert ctx_b["judge_report"]["ok"] is False
        assert ctx_b["judge_report"]["overall_score"] is None
        assert "close boom" in ctx_b["judge_report"]["error"]
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_fastapi_service_healthz_async_blueprint_and_user_isolation(
    tmp_path: Path,
) -> None:
    import asyncio

    import httpx

    from final_project.consultant.service import create_consultant_app

    def _factory(_cfg: object) -> _ScriptedModel:
        return _ScriptedModel(["Tư vấn từ `docs/part01/chapter01.md`."])

    evil_dir = Path("/tmp/evil_escape")
    assert not evil_dir.exists()

    app = create_consultant_app(
        db_path=tmp_path / "svc.db",
        work_dir=tmp_path / "work",
        index_dir=tmp_path / "idx",
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=_factory,
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            # 1. /healthz needs NO X-User-ID (unlike create_app /health which needs X-User-ID)
            hz = await client.get("/healthz")
            assert hz.status_code == 200
            hz_data = hz.json()
            assert hz_data["status"] == "ok"
            assert hz_data["backend"] == "vllm"
            assert hz_data["model"] == LOCAL_PROFILES["e4b"]["vllm_model"]
            assert isinstance(hz_data["bwrap_available"], bool)
            assert hz_data["index_ready"] is False

            # 2. Consult scoped to alice
            r = await client.post(
                "/api/v1/consult",
                json={"question": "Agent là gì?"},
                headers={"X-User-ID": "alice"},
            )
            assert r.status_code == 200
            r_data = r.json()
            sid = r_data["session_id"]
            assert "docs/part01/chapter01.md" in r_data["citations"]

            # 3. Bob cannot view Alice's session, list, or SSE events
            r_bob = await client.get(
                f"/api/v1/sessions/{sid}", headers={"X-User-ID": "bob"}
            )
            assert r_bob.status_code == 404
            r_bob_ev = await client.get(
                f"/api/v1/sessions/{sid}/events", headers={"X-User-ID": "bob"}
            )
            assert r_bob_ev.status_code == 404
            r_bob_list = await client.get(
                "/api/v1/sessions", headers={"X-User-ID": "bob"}
            )
            assert r_bob_list.status_code == 200
            assert r_bob_list.json()["sessions"] == []

            r_alice = await client.get(
                f"/api/v1/sessions/{sid}", headers={"X-User-ID": "alice"}
            )
            assert r_alice.status_code == 200
            r_alice_list = await client.get(
                "/api/v1/sessions", headers={"X-User-ID": "alice"}
            )
            assert r_alice_list.status_code == 200
            assert any(
                s["session_id"] == sid for s in r_alice_list.json()["sessions"]
            )

            # 4. Async blueprint returns 202 and ignores any injected out_dir field
            r_bp = await client.post(
                "/api/v1/blueprint",
                json={"request": "Tạo agent", "out_dir": str(evil_dir)},
                headers={"X-User-ID": "alice"},
            )
            assert r_bp.status_code == 202
            bp_body = r_bp.json()
            bp_sid = bp_body["session_id"]
            assert bp_body["status"] == "pending"

            st: dict = {}
            for _ in range(100):
                st = (
                    await client.get(
                        f"/api/v1/sessions/{bp_sid}", headers={"X-User-ID": "alice"}
                    )
                ).json()
                if st["status"] in ("verified", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert st["status"] in ("verified", "failed")
            assert st["output_dir"].startswith(str((tmp_path / "work").resolve()))
            assert not evil_dir.exists()

            # 5. SSE events endpoint delivers step events + terminal event for Alice
            ev_resp = await client.get(
                f"/api/v1/sessions/{bp_sid}/events", headers={"X-User-ID": "alice"}
            )
            assert ev_resp.status_code == 200
            assert "text/event-stream" in ev_resp.headers.get("content-type", "")
            sse_events = [
                json.loads(line[len("data: ") :])
                for line in ev_resp.text.splitlines()
                if line.startswith("data: ")
            ]
            assert any(
                e.get("type") in ("BLUEPRINT_FINISHED", "BLUEPRINT_FAILED")
                for e in sse_events
            )


@pytest.mark.asyncio
async def test_fastapi_service_wait_blueprint_returns_200_and_isolates_out_dir(
    tmp_path: Path,
) -> None:
    import httpx

    from final_project.consultant.service import create_consultant_app

    architect_out = (
        "# Blueprint\n## Ánh xạ chương\n- Ch 2\n"
        "## Kiến trúc\n`create_monitor_agent` `PingTool`\n"
        "## Checklist Production\n- ok\n"
    )
    bp_src = tmp_path / "template_bp"
    _write_valid_standalone_blueprint(bp_src)
    valid_builder = (
        "=== FILE: tools.py ===\n"
        + (bp_src / "tools.py").read_text(encoding="utf-8")
        + "\n=== END FILE ===\n"
        "=== FILE: agent.py ===\n"
        + (bp_src / "agent.py").read_text(encoding="utf-8")
        + "\n=== END FILE ===\n"
        "=== FILE: test_offline.py ===\n"
        + (bp_src / "test_offline.py").read_text(encoding="utf-8")
        + "\n=== END FILE ===\n"
    )

    app = create_consultant_app(
        db_path=tmp_path / "svc_wait.db",
        work_dir=tmp_path / "work_wait",
        index_dir=tmp_path / "idx_wait",
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=lambda _c: _ScriptedModel([architect_out, valid_builder]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r = await client.post(
                "/api/v1/blueprint?wait=true",
                json={
                    "request": "Monitor server",
                    "out_dir": "/tmp/should_be_ignored_wait",
                },
                headers={"X-User-ID": "alice"},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "VERIFIED"
            assert data["output_dir"].startswith(
                str((tmp_path / "work_wait" / "blueprints").resolve())
            )
            assert set(data["generated_files"]) >= {
                "BLUEPRINT.md",
                "agent.py",
                "tools.py",
                "test_offline.py",
                "verification_report.json",
            }
            # Default X-User-ID ("default") cannot read Alice's session
            r_def = await client.get(f"/api/v1/sessions/{data['session_id']}")
            assert r_def.status_code == 404


@pytest.mark.asyncio
async def test_fastapi_service_serializes_concurrent_local_gpu_requests(
    tmp_path: Path,
) -> None:
    import asyncio

    import httpx
    from agentscope.message import TextBlock

    from final_project.consultant.service import create_consultant_app

    active = 0
    max_active = 0

    class _SlowModel(_ScriptedModel):
        async def __call__(self, *a: object, **kw: object) -> ChatResponse:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.08)
            active -= 1
            return ChatResponse(
                content=[TextBlock(text="ok `docs/part01/chapter01.md`")],
                is_last=True,
            )

    app = create_consultant_app(
        db_path=tmp_path / "svc_conc.db",
        work_dir=tmp_path / "work_conc",
        index_dir=tmp_path / "idx_conc",
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=lambda _c: _SlowModel([]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r1, r2 = await asyncio.gather(
                client.post("/api/v1/consult", json={"question": "q1"}),
                client.post("/api/v1/consult", json={"question": "q2"}),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            assert max_active == 1


@pytest.mark.asyncio
async def test_fastapi_service_returns_503_actionable_message_when_vllm_offline(
    tmp_path: Path,
) -> None:
    import httpx
    import openai

    from final_project.consultant.service import create_consultant_app

    def _make_down_model(exc_factory: object) -> _ScriptedModel:
        class _DownModel(_ScriptedModel):
            async def __call__(self, *a: object, **kw: object) -> ChatResponse:
                raise exc_factory()  # type: ignore[operator]

        return _DownModel([])

    for exc_factory in (
        lambda: ConnectionRefusedError("Connection refused 127.0.0.1:8000"),
        lambda: httpx.ConnectError("Cannot connect 127.0.0.1:8000"),
        lambda: openai.APIConnectionError(
            request=httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        ),
    ):
        app = create_consultant_app(
            db_path=tmp_path / f"svc_{abs(hash(exc_factory))}.db",
            work_dir=tmp_path / f"work_{abs(hash(exc_factory))}",
            index_dir=tmp_path / f"idx_{abs(hash(exc_factory))}",
            config=resolve_backend_config(
                backend="vllm", env_path=tmp_path / "empty.env"
            ),
            model_factory=lambda _c, ef=exc_factory: _make_down_model(ef),
            embedding_model=_make_fake_embed(),
            use_local_embedding_reme=False,
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                r = await client.post("/api/v1/consult", json={"question": "test"})
                assert r.status_code == 503
                assert "serve_vllm.sh" in r.json()["detail"]


def test_cli_parser_supports_all_subcommands_and_backend_flags() -> None:
    from final_project.consultant.cli import build_parser

    p = build_parser()
    for argv in (
        ["index"],
        ["probe", "--backend", "vllm", "--profile", "e2b"],
        ["consult", "ReAct là gì?", "--backend", "deepseek"],
        ["blueprint", "Server monitor", "--judge", "--out-dir", "/tmp/x"],
        ["console", "--backend", "vllm"],
        ["serve", "--port", "8080"],
    ):
        ns = p.parse_args(argv)
        assert ns.command == argv[0]


@pytest.mark.asyncio
async def test_fastapi_service_deepseek_connection_error_does_not_suggest_vllm(
    tmp_path: Path,
) -> None:
    import httpx

    from final_project.consultant.service import create_consultant_app

    env_file = tmp_path / "ds.env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake\n", encoding="utf-8")

    class _DownCloudModel(_ScriptedModel):
        async def __call__(self, *a: object, **kw: object) -> ChatResponse:
            raise httpx.ConnectError("Cannot reach api.deepseek.com")

    app = create_consultant_app(
        db_path=tmp_path / "svc_ds.db",
        work_dir=tmp_path / "work_ds",
        index_dir=tmp_path / "idx_ds",
        config=resolve_backend_config(backend="deepseek", env_path=env_file),
        model_factory=lambda _c: _DownCloudModel([]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r_consult = await client.post("/api/v1/consult", json={"question": "test"})
            assert r_consult.status_code == 503
            detail_consult = r_consult.json()["detail"]
            assert "serve_vllm.sh" not in detail_consult
            assert "DEEPSEEK_API_KEY" in detail_consult
            assert "--backend vllm" in detail_consult

            r_bp = await client.post(
                "/api/v1/blueprint?wait=true", json={"request": "Monitor server"}
            )
            assert r_bp.status_code == 503
            detail_bp = r_bp.json()["detail"]
            assert "serve_vllm.sh" not in detail_bp
            assert "DEEPSEEK_API_KEY" in detail_bp
            assert "--backend vllm" in detail_bp


@pytest.mark.asyncio
async def test_fastapi_service_shutdown_cancels_queued_blueprint_and_restart_events_do_not_hang(
    tmp_path: Path,
) -> None:
    import asyncio

    import httpx
    from agentscope.message import TextBlock

    from final_project.consultant.memory import ConsultationStore
    from final_project.consultant.service import create_consultant_app

    db_path = tmp_path / "svc_cancel.db"
    work_dir = tmp_path / "work_cancel"
    index_dir = tmp_path / "idx_cancel"

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_count = 0

    class _BlockingModel(_ScriptedModel):
        async def __call__(self, *a: object, **kw: object) -> ChatResponse:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_started.set()
                await release_first.wait()
            return ChatResponse(
                content=[TextBlock(text="ok `docs/part01/chapter01.md`")],
                is_last=True,
            )

    app = create_consultant_app(
        db_path=db_path,
        work_dir=work_dir,
        index_dir=index_dir,
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=lambda _c: _BlockingModel([]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    store = ConsultationStore(db_path)

    lifespan_cm = app.router.lifespan_context(app)
    await lifespan_cm.__aenter__()
    exited_lifespan = False
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Hold local GPU semaphore with consult request.
            holder = asyncio.create_task(
                client.post(
                    "/api/v1/consult",
                    json={"question": "hold lock"},
                    headers={"X-User-ID": "alice"},
                )
            )
            try:
                await asyncio.wait_for(first_started.wait(), timeout=15.0)

                # 2. Queue a ?wait=true blueprint behind the semaphore and cancel it.
                wait_task = asyncio.create_task(
                    client.post(
                        "/api/v1/blueprint?wait=true",
                        json={"request": "wait cancel"},
                        headers={"X-User-ID": "alice"},
                    )
                )
                wait_sid: str | None = None
                for _ in range(40):
                    rows = await store.list_sessions(user_id="alice", limit=20)
                    pending_bps = [
                        r
                        for r in rows
                        if r["mode"] == "blueprint" and r["status"] == "pending"
                    ]
                    if pending_bps:
                        wait_sid = pending_bps[0]["session_id"]
                        break
                    await asyncio.sleep(0.02)
                assert wait_sid is not None
                await asyncio.sleep(0.02)
                wait_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_task
                wait_row = await store.get_session(wait_sid, user_id="alice")
                assert wait_row is not None
                assert wait_row["status"] == "failed"
                assert wait_row["result"]["error"] == "cancelled"

                # 3. Queue an async 202 blueprint behind the semaphore and trigger shutdown
                # while holder still owns the GPU semaphore (guaranteed queued in "pending").
                r_bp = await client.post(
                    "/api/v1/blueprint",
                    json={"request": "queued shutdown"},
                    headers={"X-User-ID": "alice"},
                )
                assert r_bp.status_code == 202
                queued_sid = r_bp.json()["session_id"]
                await asyncio.sleep(0.05)
                pre_exit_row = await store.get_session(queued_sid, user_id="alice")
                assert pre_exit_row is not None and pre_exit_row["status"] == "pending"

                exited_lifespan = True
                await lifespan_cm.__aexit__(None, None, None)
            finally:
                release_first.set()
                holder.cancel()
                try:
                    await holder
                except asyncio.CancelledError:
                    pass
    finally:
        if not exited_lifespan:
            await lifespan_cm.__aexit__(None, None, None)

    queued_row = await store.get_session(queued_sid, user_id="alice")
    assert queued_row is not None
    assert queued_row["status"] == "failed"
    assert queued_row["result"]["error"] == "cancelled"

    # 4. Simulate a hard-crash orphan still marked "pending" in SQLite after restart.
    await store.upsert_session(
        session_id="orphan-pending-1",
        user_id="alice",
        mode="blueprint",
        prompt="crashed mid-queue",
        backend="vllm",
        model="mock",
        status="pending",
    )
    restarted_app = create_consultant_app(
        db_path=db_path,
        work_dir=work_dir,
        index_dir=index_dir,
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=lambda _c: _ScriptedModel(["ok"]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with restarted_app.router.lifespan_context(restarted_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restarted_app), base_url="http://test"
        ) as client:
            ev_resp = await asyncio.wait_for(
                client.get(
                    "/api/v1/sessions/orphan-pending-1/events",
                    headers={"X-User-ID": "alice"},
                ),
                timeout=2.0,
            )
            assert ev_resp.status_code == 200
            assert "text/event-stream" in ev_resp.headers.get("content-type", "")
            events = [
                json.loads(line[len("data: ") :])
                for line in ev_resp.text.splitlines()
                if line.startswith("data: ")
            ]
            assert events
            assert events[-1]["type"] == "SESSION_TERMINAL"
            assert "orphaned" in events[-1]["error"]


def test_local_serving_scripts_syntax_and_probe_cli_help() -> None:
    """Kiểm tra cú pháp bash -n, quyền thực thi và CLI --help của bộ script local."""
    import subprocess
    import sys

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("install_vllm.sh", "serve_vllm.sh", "serve_llama_gguf.sh"):
        script = scripts_dir / name
        assert script.is_file(), f"Missing script: {script}"
        assert os.access(script, os.X_OK), f"Script must be executable: {script}"
        syntax = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed for {name}: {syntax.stderr}"
        help_res = subprocess.run(
            ["bash", str(script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert help_res.returncode == 0, f"--help failed for {name}: {help_res.stderr}"

    probe_script = scripts_dir / "probe_vllm.py"
    assert probe_script.is_file(), f"Missing probe script: {probe_script}"
    probe_help = subprocess.run(
        [sys.executable, str(probe_script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_help.returncode == 0, f"probe_vllm.py --help failed: {probe_help.stderr}"
    assert "--base-url" in probe_help.stdout
    assert "--model" in probe_help.stdout


def test_default_max_tokens_per_backend_and_cross_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake-key\n", encoding="utf-8")

    vllm_cfg = resolve_backend_config(backend="vllm", profile="e4b", env_path=env_file)
    ds_cfg = resolve_backend_config(backend="deepseek", env_path=env_file)
    assert vllm_cfg.max_tokens == 4096
    assert vllm_cfg.context_size == 8192
    assert ds_cfg.max_tokens == 8192

    switched_ds = create_consultant_model(vllm_cfg, backend="deepseek", env_path=env_file)
    assert isinstance(switched_ds, DeepSeekChatModel)
    assert switched_ds.parameters is not None
    assert switched_ds.parameters.max_tokens == 8192

    switched_vllm = create_consultant_model(ds_cfg, backend="vllm", env_path=env_file)
    assert isinstance(switched_vllm, OpenAIChatModel)
    assert switched_vllm.parameters is not None
    assert switched_vllm.parameters.max_tokens == 4096


def test_extract_delimited_files_strips_outer_markdown_fence_for_python() -> None:
    from final_project.consultant.pipeline import _extract_delimited_files

    raw = (
        "=== FILE: test_offline.py ===\n"
        "```python\n"
        "def test_ok():\n"
        "    assert True\n"
        "```\n"
        "=== END FILE ===\n"
        "=== FILE: agent.py ===\n"
        "~~~python\n"
        "MSG = '```keep inner```'\n"
        "~~~\n"
        "=== END FILE ===\n"
    )
    extracted = dict(_extract_delimited_files(raw))
    assert extracted["test_offline.py"].startswith("def test_ok():\n")
    assert "```" not in extracted["test_offline.py"]
    assert extracted["agent.py"] == "MSG = '```keep inner```'\n"


def test_verifier_cross_module_relocation_hint_and_test_helper_reconcile(
    tmp_path: Path,
) -> None:
    from final_project.consultant.verifier import verify_blueprint_static

    index = build_api_symbol_index()
    bp = tmp_path / "bp_reloc"
    bp.mkdir()
    (bp / "BLUEPRINT.md").write_text(
        "# Blueprint\nUses `build_agent`, `PingTool`, and test helper `MockChatModel`.\n",
        encoding="utf-8",
    )
    (bp / "tools.py").write_text(
        "from agentscope.message import ToolChunk\n"
        "from agentscope.tool import ToolResultState\n"
        "from agentscope.tool.params import ParamsBase\n"
        "class PingTool:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (bp / "agent.py").write_text(
        "def build_agent():\n"
        "    return None\n",
        encoding="utf-8",
    )
    (bp / "test_offline.py").write_text(
        "class MockChatModel:\n"
        "    pass\n"
        "def test_stub():\n"
        "    assert MockChatModel() is not None\n",
        encoding="utf-8",
    )

    ok, issues, reconcile = verify_blueprint_static(bp, index)
    assert ok is False
    hints_by_msg = {i.message: i.hint for i in issues if i.code == "UNKNOWN_AGENTSCOPE_SYMBOL"}
    assert any(
        "ToolChunk" in msg and hint.startswith("Use exact import: from agentscope.tool import ToolChunk")
        for msg, hint in hints_by_msg.items()
    ), hints_by_msg
    assert any(
        "ToolResultState" in msg and hint.startswith("Use exact import: from agentscope.message import ToolResultState")
        for msg, hint in hints_by_msg.items()
    ), hints_by_msg
    assert any(
        "ParamsBase" in msg and hint.startswith("Use exact import: from agentscope.tool import ParamsBase")
        for msg, hint in hints_by_msg.items()
    ), hints_by_msg
    assert not any(i.code == "DOC_CODE_MISMATCH" for i in issues), issues
    assert reconcile["ok"] is True


def test_fix_round1_verified_imports_clamped_pytest_trap_probe_and_trigger_ratio(
    tmp_path: Path,
) -> None:
    import importlib.util
    from types import SimpleNamespace

    from final_project.consultant.memory import ConsultantMemoryManager
    from final_project.consultant.pipeline import (
        _build_verified_import_block,
        _compute_trigger_ratio,
        create_fast_consult_agent,
    )
    from final_project.consultant.verifier import VerificationIssue, VerificationReport

    # 1. PermissionDecision must be included in _build_verified_import_block.
    idx = build_api_symbol_index()
    import_block = _build_verified_import_block(idx)
    perm_lines = [ln for ln in import_block.splitlines() if "from agentscope.permission import" in ln]
    assert perm_lines and "PermissionDecision" in perm_lines[0], import_block

    # 2. Clamped pytest_output tail must survive tight repair prompt budget.
    long_pytest = ("line of traceback noise " * 80) + "\nFINAL_ASSERTION_MARKER: 1 failed in 0.5s"
    report = VerificationReport(
        ok=False,
        status="UNVERIFIED",
        layer1_ok=True,
        layer2_ok=False,
        sandbox_mode="bwrap",
        issues=[
            VerificationIssue(
                layer="layer2_sandbox",
                file="test_offline.py",
                line=None,
                code="SANDBOX_TEST_FAILURE",
                message="Standalone pytest failed (exit 1): 1 failed",
                hint="Inspect pytest output and fix failing assertions.",
            )
        ],
        pytest_stdout=long_pytest,
        pytest_returncode=1,
        files_checked=["test_offline.py"],
        reconcile_summary={"ok": True},
    )
    repair = report.format_compact_repair_prompt(idx, max_chars=900)
    assert len(repair) <= 900
    assert "pytest_output:" in repair, repair
    assert "FINAL_ASSERTION_MARKER: 1 failed in 0.5s" in repair, repair

    # 3. serve_llama_gguf.sh uses EXIT trap (not RETURN) with explicit cleanup/reset.
    serve_gguf = (Path(__file__).resolve().parents[1] / "scripts" / "serve_llama_gguf.sh").read_text(
        encoding="utf-8"
    )
    trap_lines = [ln.strip() for ln in serve_gguf.splitlines() if ln.strip().startswith("trap ")]
    assert any("EXIT" in ln for ln in trap_lines), trap_lines
    assert any(ln == "trap - EXIT" for ln in trap_lines), trap_lines
    assert not any("RETURN" in ln for ln in trap_lines), trap_lines

    # 4. probe_vllm.py overall_ok includes reasoning_check.ok.
    probe_path = Path(__file__).resolve().parents[1] / "scripts" / "probe_vllm.py"
    spec = importlib.util.spec_from_file_location("probe_vllm_mod", probe_path)
    assert spec is not None and spec.loader is not None
    probe_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe_mod)
    base_rep = {
        "models_endpoint": {"ok": True},
        "plain_completion": {"ok": True},
        "reasoning_check": {"ok": False},
        "tool_call_check": {"ok": True},
    }
    assert probe_mod._compute_overall_ok(base_rep) is False
    base_rep["reasoning_check"]["ok"] = True
    assert probe_mod._compute_overall_ok(base_rep) is True

    # 5. _compute_trigger_ratio always stays in [0.55, 0.75] and preserves headroom.
    assert _compute_trigger_ratio(SimpleNamespace(context_size=8192, parameters=SimpleNamespace(max_tokens=4096))) == 0.55
    assert _compute_trigger_ratio(SimpleNamespace(context_size=12288, parameters=SimpleNamespace(max_tokens=4096))) == 0.667
    assert _compute_trigger_ratio(SimpleNamespace(context_size=65536, parameters=SimpleNamespace(max_tokens=8192))) == 0.75
    assert _compute_trigger_ratio(SimpleNamespace()) == 0.70

    env_file = tmp_path / "empty.env"
    env_file.write_text("", encoding="utf-8")
    local_model = create_consultant_model(backend="vllm", profile="e4b", env_path=env_file)
    agent = create_fast_consult_agent(
        local_model,
        CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed()),
        ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False),
        offload_dir=tmp_path / "offload",
    )
    assert agent.context_config is not None
    assert 0.55 <= agent.context_config.trigger_ratio <= 0.75


@pytest.mark.asyncio
async def test_deep_blueprint_setup_failure_marks_session_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from final_project.consultant import pipeline as pipeline_mod
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)

    transitions: list[str] = []
    real_upsert = store.upsert_session

    async def _recording_upsert(*args: object, **kwargs: object) -> dict:
        if "status" in kwargs:
            transitions.append(str(kwargs["status"]))
        return await real_upsert(*args, **kwargs)

    monkeypatch.setattr(store, "upsert_session", _recording_upsert)

    def _boom_build_sop(*args: object, **kwargs: object) -> tuple:
        raise RuntimeError("sop boom")

    monkeypatch.setattr(pipeline_mod, "build_blueprint_sop", _boom_build_sop)

    try:
        bp_dir = tmp_path / "bp_setup_fail"
        with pytest.raises(RuntimeError, match="sop boom"):
            await pipeline_mod.run_deep_blueprint(
                "Trigger setup failure",
                output_dir=bp_dir,
                model=_ScriptedModel([]),
                indexer=indexer,
                store=store,
                memory_manager=mem,
                user_id="alice",
                session_id="setup-fail-1",
            )
        assert transitions == ["running", "failed"]
        rec = await store.get_session("setup-fail-1", user_id="alice")
        assert rec is not None and rec["status"] == "failed"
        assert "sop boom" in str(rec["result"].get("error", ""))
        report = json.loads((bp_dir / "verification_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "UNVERIFIED"
        assert report["ok"] is False

        # Also verify mkdir failure after claiming the session transitions cleanly to failed.
        transitions.clear()
        mkdir_dir = tmp_path / "bp_mkdir_fail"
        real_mkdir = Path.mkdir

        def _failing_mkdir(self: Path, *args: object, **kwargs: object) -> None:
            if self == mkdir_dir.resolve():
                raise OSError("disk full")
            real_mkdir(self, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", _failing_mkdir)
        with pytest.raises(OSError, match="disk full"):
            await pipeline_mod.run_deep_blueprint(
                "Trigger mkdir failure",
                output_dir=mkdir_dir,
                model=_ScriptedModel([]),
                indexer=indexer,
                store=store,
                memory_manager=mem,
                user_id="alice",
                session_id="mkdir-fail-1",
            )
        assert transitions == ["running", "failed"]
        rec2 = await store.get_session("mkdir-fail-1", user_id="alice")
        assert rec2 is not None and rec2["status"] == "failed"
        assert "disk full" in str(rec2["result"].get("error", ""))
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_deep_blueprint_repair_refreshes_blueprint_markdown_for_result_and_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from final_project.consultant import pipeline as pipeline_mod
    from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore

    architect_out = (
        "# Server Blueprint STALE_MARKER_V1\n\n"
        "## Ánh xạ chương\n"
        "- Ch 2 (`docs/part01/chapter02.md`): `ToolBase`\n\n"
        "## Kiến trúc\n"
        "Uses `create_server_agent`, `CheckHealthTool`, and calls `missing_ghost_fn()`.\n\n"
        "## Checklist Production\n- Read-only tool.\n"
    )
    attempt1_builder = (
        "=== FILE: tools.py ===\n"
        "from typing import Any\n"
        "from agentscope.message import TextBlock, ToolResultState\n"
        "from agentscope.permission import PermissionBehavior, PermissionContext, PermissionDecision\n"
        "from agentscope.tool import ParamsBase, ToolBase, ToolChunk\n"
        "class MetricParams(ParamsBase):\n    host: str\n"
        "class CheckHealthTool(ToolBase):\n"
        "    name = 'check_health'\n"
        "    description = 'Read-only health check'\n"
        "    input_schema: dict[str, Any] = MetricParams.model_json_schema()\n"
        "    is_concurrency_safe = True\n"
        "    is_read_only = True\n"
        "    async def check_permissions(self, tool_input: dict[str, Any], context: PermissionContext) -> PermissionDecision:\n"
        "        return PermissionDecision(behavior=PermissionBehavior.ALLOW, message='read-only')\n"
        "    async def call(self, host: str):\n"
        "        yield ToolChunk(content=[TextBlock(text=f'{host}:OK')], state=ToolResultState.SUCCESS, is_last=True)\n"
        "=== END FILE ===\n"
        "=== FILE: agent.py ===\n"
        "from agentscope.agent import Agent, ReActConfig\n"
        "from agentscope.model import ChatModelBase\n"
        "from agentscope.tool import Toolkit\n"
        "from tools import CheckHealthTool\n"
        "def create_server_agent(model: ChatModelBase) -> Agent:\n"
        "    return Agent(name='ServerMonitor', system_prompt='Monitor safely', model=model, "
        "toolkit=Toolkit(tools=[CheckHealthTool()]), react_config=ReActConfig(max_iters=4))\n"
        "=== END FILE ===\n"
        "=== FILE: test_offline.py ===\n"
        "from pydantic import BaseModel\n"
        "from agentscope.credential import OpenAICredential\n"
        "from agentscope.formatter import OpenAIChatFormatter\n"
        "from agentscope.message import TextBlock\n"
        "from agentscope.model import ChatModelBase, ChatResponse\n"
        "from agent import create_server_agent\n"
        "class _P(BaseModel):\n    temperature: float = 0.0\n"
        "class _M(ChatModelBase):\n"
        "    def __init__(self):\n"
        "        super().__init__(credential=OpenAICredential(api_key='mock'), model='m', parameters=_P(), stream=False)\n"
        "        self.formatter = OpenAIChatFormatter()\n"
        "    async def __call__(self, *a, **kw):\n"
        "        return ChatResponse(content=[TextBlock(text='ok')], is_last=True)\n"
        "def test_create():\n    assert create_server_agent(_M()).name == 'ServerMonitor'\n"
        "=== END FILE ===\n"
    )
    attempt2_repair_doc = (
        "=== FILE: BLUEPRINT.md ===\n"
        "# Server Blueprint REPAIRED_MARKER_V2\n\n"
        "## Ánh xạ chương\n"
        "- Ch 2 (`docs/part01/chapter02.md`): `ToolBase`\n\n"
        "## Kiến trúc\n"
        "Uses `create_server_agent` and `CheckHealthTool`.\n\n"
        "## Checklist Production\n- Read-only tool.\n"
        "=== END FILE ===\n"
    )

    captured_judge: dict[str, str] = {}

    async def _fake_judge(
        *,
        request_text: str,
        output_dir: Path,
        blueprint_markdown: str,
        judge_model: object | None = None,
    ) -> dict[str, object]:
        captured_judge["blueprint_markdown"] = blueprint_markdown
        return {"ok": True, "overall_score": 5.0, "summary": "mock ok"}

    monkeypatch.setattr(pipeline_mod, "_evaluate_with_openjudge", _fake_judge)

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    try:
        res = await pipeline_mod.run_deep_blueprint(
            "Build server monitor",
            output_dir=tmp_path / "bp_repaired",
            model=_ScriptedModel([architect_out, attempt1_builder, attempt2_repair_doc]),
            indexer=indexer,
            store=store,
            memory_manager=mem,
            user_id="alice",
            enable_judge=True,
        )
        assert res.status == "VERIFIED"
        assert res.attempts_used == 2
        assert "REPAIRED_MARKER_V2" in res.blueprint_markdown
        assert "STALE_MARKER_V1" not in res.blueprint_markdown
        assert "REPAIRED_MARKER_V2" in captured_judge["blueprint_markdown"]
        assert "STALE_MARKER_V1" not in captured_judge["blueprint_markdown"]
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_probe_backend_empty_models_returns_not_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from final_project.consultant import cli as cli_mod

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": []})
    )

    def _mock_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(cli_mod.httpx, "AsyncClient", _mock_client)
    cfg = resolve_backend_config(backend="vllm", profile="e4b")
    report = await cli_mod.probe_backend(cfg, skip_tool_check=True)
    assert report["models_available"] == []
    assert report["model_found"] is False
    assert report["ok"] is False
    assert report["error"] and cfg.model in report["error"]


@pytest.mark.asyncio
async def test_final_review_polish_rejected_filenames_indexer_and_probe_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import sys
    from types import ModuleType, SimpleNamespace

    import httpx
    from agentscope.sop import SOPStepRunState

    from final_project.consultant import pipeline as pipeline_mod
    from final_project.consultant.verifier import VerificationIssue, VerificationReport

    # 1. Rejected filenames survive 3200-char repair prompt budget.
    bp_dir = tmp_path / "bp_rej"
    bp_dir.mkdir()
    (bp_dir / "BLUEPRINT.md").write_text("# BP\n## Ánh xạ chương\n## Kiến trúc\n## Checklist Production\n", encoding="utf-8")
    huge_report = VerificationReport(
        ok=False,
        status="UNVERIFIED",
        layer1_ok=True,
        layer2_ok=False,
        sandbox_mode="bwrap",
        issues=[
            VerificationIssue(
                layer="layer2_sandbox",
                file="test_offline.py",
                line=1,
                code="SANDBOX_TEST_FAILURE",
                message="x" * 4000,
                hint="y" * 2000,
            )
        ],
        pytest_stdout="noise\n" * 600,
        pytest_returncode=1,
        files_checked=["test_offline.py"],
        reconcile_summary={"ok": True},
    )

    async def _fake_verify(*args: object, **kwargs: object) -> VerificationReport:
        return huge_report

    monkeypatch.setattr(pipeline_mod, "verify_blueprint", _fake_verify)
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    step = pipeline_mod.BuildAndVerifyStep(
        bp_dir,
        model=_ScriptedModel(["=== FILE: ../bad_escape_name.py ===\nX=1\n=== END FILE ===\n"]),
        indexer=indexer,
        run_ctx={"blueprint_markdown": "# BP"},
        max_attempts=2,
    )
    state = SOPStepRunState()
    async for _ in step.reply_stream(None, state):
        pass
    msg = state.verifications[-1].message
    assert len(msg) <= 3200
    assert "Rejected filenames:" in msg
    assert "bad_escape_name.py" in msg

    # 2. Indexer recovers from corrupt symbols.json and unlinks stale fallback_vectors.json.
    indexer.symbols_path.write_text("{corrupt json", encoding="utf-8")
    indexer._symbol_index = None
    recovered_idx = indexer.get_symbol_index()
    assert len(recovered_idx.agentscope_api) > 0

    indexer.symbols_path.write_text("{corrupt json", encoding="utf-8")
    indexer.fallback_vectors_path.write_text("[[0.0]]", encoding="utf-8")
    rebuild_meta = await indexer.build(force=False)
    assert rebuild_meta["rebuilt"] is True
    if rebuild_meta["backend_mode"] == "zvec":
        assert not indexer.fallback_vectors_path.exists()

    # 3. probe_vllm.py uses word-boundary regex for "9" and closes OpenAI client via context manager.
    probe_path = Path(__file__).resolve().parents[1] / "scripts" / "probe_vllm.py"
    spec = importlib.util.spec_from_file_location("probe_vllm_polish_mod", probe_path)
    assert spec is not None and spec.loader is not None
    probe_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe_mod)

    closed_flags: list[bool] = []
    reasoning_replies = iter(["19 workers total", "Maximum is 9 workers."])

    class _FakeCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            prompt = str(kwargs["messages"][-1]["content"])  # type: ignore[index]
            if "maximum integer number of workers" in prompt:
                content = next(reasoning_replies)
            else:
                content = "ok"
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=content, tool_calls=[]),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

        def __enter__(self) -> _FakeOpenAI:
            return self

        def __exit__(self, *args: object) -> None:
            closed_flags.append(True)

    fake_openai_mod = ModuleType("openai")
    fake_openai_mod.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai_mod)

    real_client = httpx.Client
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"id": "mock-model"}]})
    )

    def _mock_sync_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _mock_sync_client)
    rep_19 = probe_mod.run_probe(
        base_url="http://127.0.0.1:8000/v1",
        api_key="k",
        model_override=None,
        timeout=5.0,
        max_tokens=64,
    )
    rep_9 = probe_mod.run_probe(
        base_url="http://127.0.0.1:8000/v1",
        api_key="k",
        model_override=None,
        timeout=5.0,
        max_tokens=64,
    )
    assert rep_19["reasoning_check"]["ok"] is False
    assert rep_9["reasoning_check"]["ok"] is True
    assert closed_flags == [True, True]




