from __future__ import annotations

import os
from pathlib import Path

import pytest
from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse, EmbeddingUsage
from agentscope.model import DeepSeekChatModel, OpenAIChatModel
from agentscope.skill import LocalSkillLoader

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
