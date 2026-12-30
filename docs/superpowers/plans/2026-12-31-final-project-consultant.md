# Final Project — AI-Agent Consultant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade **AI-Agent Consultant** (`code/final_project/`) grounded 100% in the 10-chapter `how-agentic-agentscope` course and `agentscope==2.0.13`, running locally on **Gemma 4 E4B** (fallback **E2B** via `vLLM` + **2B** fallback `llama-server` GGUF) with 1-config switching to **DeepSeek Cloud**, exposing both CLI and FastAPI Service (`create_app`), and exporting **100% Standalone** sandbox-verified (`bwrap`) agent code blueprints.

**Architecture:** Hybrid **Hướng B** combining a lean 4-tool `FastConsultAgent` (1–2 LLM turns, 0-LLM ReMe retrieval) with a native 4-step linear `agentscope.sop.SOPEngine` Deep Blueprint pipeline (`CourseGroundStep` → `ArchitectStep` → `BuildAndVerifyStep(max_attempts=3)` → `FinalizeStep`, wrapped in `try/finally` persistence so `SOPPhase.FAILED` always persists `UNVERIFIED` diagnostics, SQLite WAL state, and Ch 8 trajectory JSONL). All local LLM inference runs over OpenAI-compatible `http://127.0.0.1:8000/v1` from an isolated `.venv-vllm` (never mutating `.venv`), keeping `OpenAIChatModel` ↔ `DeepSeekChatModel` swappable via `ModelFactory`.

**Tech Stack:** Python 3.12 (`uv`), `agentscope==2.0.13`, `zvec==0.9.0`, `fastembed==0.10.0` (`shared.embeddings.LocalEmbeddingModel`), `reme-ai==0.4.2.3`, `py-openjudge==0.2.5`, `fastapi`, `aiosqlite`, `httpx`, `/usr/bin/bwrap`, isolated `.venv-vllm` (`vllm`), optional `llama-server` GGUF fallback, `pytest` / `pytest-asyncio`.

**Spec:** [`docs/superpowers/specs/2026-12-31-final-project-consultant-design.md`](../specs/2026-12-31-final-project-consultant-design.md)

## Global Constraints

- Pin `agentscope==2.0.13` on Python 3.12 inside repo `.venv`; NEVER install `vllm` or PyTorch CUDA into `.venv` (use `.venv-vllm` only).
- NEVER create `code/__init__.py` (shadows Python stdlib `code`); all repo imports use `final_project.*`, `shared.*`, `chapterNN.*`.
- NEVER wrap/hide `Agent`, `Toolkit`, `SOPEngine`, `WorkspaceBase`, or `ChatModelBase` behind opaque framework-hiding base classes.
- Exported blueprints (`BLUEPRINT.md`, `agent.py`, `tools.py`, `test_offline.py`) MUST be **100% Standalone (1A)**: only `agentscope==2.0.13` + stdlib/PyPI, zero imports of `shared.*` or `chapter*.*`.
- Keep `HF_HUB_DISABLE_XET=1` for local HuggingFace/fastembed downloads.
- NEVER ban `agentscope.formatter.OpenAIChatFormatter` (valid in `2.0.13`, required for mock `ChatModelBase` tests); ban only truly absent v0/v1 APIs: `agentscope.agents`, `InMemoryMemory`, `agentscope.init`, `ReActAgent`, `DialogAgent`, `ServiceToolkit`, `ModelWrapperBase`, `agentscope.pipelines`.
- NEVER leak `.env` / `DEEPSEEK_API_KEY` into sandbox verification subprocesses; NEVER commit `.env`, `.venv-vllm/`, weights, SQLite DBs, or `code/final_project/outputs/`.
- Commit and `git push origin main` immediately after each completed, test-verified task.

## Review Focus

1. **Gemma 4 leaked `<|channel>thought...<channel|>` markers in code/markdown output:** Stripped cleanly before AST parsing or file writing without mangling legitimate Python strings or fenced code blocks (pinned in Task 1 & Task 5 tests).
2. **Generated blueprint importing `shared.*` or `chapter*.*` (violating Standalone 1A):** Layer 1 static verifier MUST reject with `STANDALONE_VIOLATION` + repair hint, and Layer 2 `bwrap` (without mounting `code/`) MUST prove generated blueprints pass `pytest` standalone (pinned in Task 4 tests).
3. **Path traversal, symlink escape, and host secret leakage (`.env` / `DEEPSEEK_API_KEY`):** `ReadCourseExcerptTool` blocks reads outside `docs/`/`code/` and `.env`; `WriteBlueprintFileTool` blocks writes outside blueprint dir; Layer 2 `bwrap` runs under `env -i` so `DEEPSEEK_API_KEY` is absent inside the sandbox even when set on host (pinned in Task 3 & Task 4 tests).
4. **Exhausted repair retries (`max_attempts=3` → `SOPPhase.FAILED`) losing work or faking `VERIFIED`:** `run_deep_blueprint` MUST preserve generated files, write `verification_report.json` with `status="UNVERIFIED"`, commit SQLite WAL status `failed`, and append trajectory JSONL inside `try/finally` (pinned in Task 5 tests).
5. **Concurrent local GPU HTTP calls, cross-user `X-User-ID` isolation, and unreachable local vLLM server:** FastAPI serializes local GPU blueprints via `Semaphore(1)`, strictly partitions `/api/v1/sessions` by `X-User-ID`, ignores caller-supplied filesystem paths on HTTP, and returns actionable 503 diagnostics when local vLLM is offline (pinned in Task 1 & Task 6 tests).

---

## File Map

| File | Responsibility |
|---|---|
| `.gitignore`, `.env.example` | Ignore `.venv-vllm/` and document `CONSULTANT_BACKEND` / `LOCAL_LLM_*` / `VLLM_*` vars |
| `code/final_project/consultant/config.py` | `BackendConfig`, `LOCAL_PROFILES`, `ModelFactory` (`vllm` ↔ `deepseek`), Gemma 4 thought-channel sanitizer, actionable offline-server error formatter |
| `code/final_project/consultant/indexer.py` | Hybrid RAG (`ZvecStore` ∪ BM25 + RRF) over 129 course files (`docs/` + `code/`) + deterministic `ApiSymbolIndex` (Standalone `agentscope==2.0.13` allowlist vs course pattern refs) + chapter detector |
| `code/final_project/consultant/skills/*/SKILL.md` | 3 concise playbooks (`architecture_advisor`, `agentscope_codegen`, `small_model_ops`) loaded via `LocalSkillLoader` |
| `code/final_project/consultant/tools.py` | Jailed `ToolBase` tools (`search_course_hybrid`, `read_course_excerpt`, `lookup_agentscope_api`, `memory_search`, `write_blueprint_file`) + `PermissionContext` + `Toolkit` builders |
| `code/final_project/consultant/memory.py` | Monotonic WAL `ConsultationStore` (SQLite, `user_id`-scoped), `ConsultantMemoryManager` (0-LLM ReMe retrieval & deterministic cards + opt-in `--auto-memory`), Ch 8 trajectory JSONL logger |
| `code/final_project/consultant/verifier.py` | 2-layer verifier: Layer 1 static AST/API/Standalone/safety/reconcile + Layer 2 `bwrap --unshare-all` `pytest` (no `code/` mount, `env -i`, `RLIMIT`) with `LocalWorkspace` fallback |
| `code/final_project/consultant/pipeline.py` | `FastConsultAgent`, 4-step native `SOPEngine` (`CourseGroundStep` → `ArchitectStep` → `BuildAndVerifyStep` → `FinalizeStep`) + `try/finally` persistence + optional `OpenJudge` |
| `code/final_project/consultant/service.py` | FastAPI `create_app` + `/healthz` + `/api/v1/consult`, async `202` `/api/v1/blueprint` (+ `?wait=true`, `Semaphore(1)`), `/api/v1/sessions`, SSE `/events` |
| `code/final_project/consultant/cli.py` | CLI entry (`index`, `probe`, `consult`, `blueprint`, `console`, `serve`) |
| `code/final_project/scripts/{install_vllm.sh,serve_vllm.sh,serve_llama_gguf.sh,probe_vllm.py}` | Isolated `.venv-vllm` installer, RTX 3070 `e4b`/`e2b` vLLM launcher, **2B** `llama-server` GGUF 4.8 GiB launcher, live tool/reasoning/tok-s probe |
| `code/final_project/tests/{test_final_offline.py,test_final_live.py}` | Comprehensive offline unit/integration suite + live local Gemma 4 & DeepSeek suite (including *Server Monitoring Agent*) |
| `docs/final_project/{architecture.md,vllm-gemma4-guide.md}`, `code/final_project/README.md`, `README.md`, `code/README.md` | Vietnamese production architecture guide with real captured traces, vLLM/GGUF RTX 3070 setup & benchmark guide, and repo-level navigation updates |

---

### Task 1: Project Scaffold, Configuration & Dual-Backend `ModelFactory`

**Files:**
- Modify: `.gitignore` (add `.venv-vllm/` under `# Environments`)
- Modify: `.env.example` (add commented `CONSULTANT_BACKEND`, `VLLM_PROFILE`, `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_API_KEY`, `LOCAL_LLM_CONTEXT_SIZE`)
- Create: `code/final_project/__init__.py`
- Create: `code/final_project/consultant/__init__.py`
- Create: `code/final_project/consultant/config.py`
- Create: `code/final_project/tests/__init__.py`
- Test: `code/final_project/tests/test_final_offline.py`

**Interfaces:**
- Consumes: `shared.config.read_env_value`, `shared.config.create_deepseek_model`, `agentscope.model.OpenAIChatModel`, `agentscope.credential.OpenAICredential`, `agentscope.model.DeepSeekChatModel`, `agentscope.model.ChatModelBase`
- Produces in `final_project.consultant.config`:
  - `REPO_ROOT: Path`, `FINAL_PROJECT_DIR: Path`, `DEFAULT_OUTPUTS_DIR: Path`
  - `LOCAL_PROFILES: dict[str, dict[str, Any]]` (keys `"e4b"`, `"e2b"` with `vllm_model`, `gguf_repo`, `gguf_file`, `context_size=8192`, `cpu_offload_gb`)
  - `@dataclass(frozen=True) class BackendConfig`: `backend: Literal["vllm", "deepseek"]`, `profile: Literal["e4b", "e2b"]`, `model: str`, `base_url: str`, `api_key: str`, `context_size: int`, `max_tokens: int`, `temperature: float`, `parallel_tool_calls: bool`
  - `resolve_backend_config(*, backend: str | None = None, profile: str | None = None, model: str | None = None, base_url: str | None = None, context_size: int | None = None, max_tokens: int | None = None, temperature: float | None = None, env_path: Path | None = None) -> BackendConfig`
  - `create_consultant_model(config: BackendConfig | None = None, *, backend: str | None = None, profile: str | None = None, model: str | None = None, max_tokens: int | None = None, temperature: float | None = None, env_path: Path | None = None) -> ChatModelBase`
  - `strip_gemma_thought_channels(text: str) -> str`
  - `format_local_backend_error(exc: Exception, config: BackendConfig) -> str`

- [ ] **Step 1: Update `.gitignore` and `.env.example`, and create package `__init__.py` files**

Add `.venv-vllm/` to `.gitignore` (under `# Environments`), add commented `CONSULTANT_BACKEND=vllm`, `VLLM_PROFILE=e4b`, `LOCAL_LLM_BASE_URL=http://127.0.0.1:8000/v1`, `LOCAL_LLM_MODEL=google/gemma-4-E4B-it-qat-w4a16-ct`, `LOCAL_LLM_API_KEY=local-vllm`, `LOCAL_LLM_CONTEXT_SIZE=8192` to `.env.example`, and create minimal `__init__.py` files in `code/final_project/`, `code/final_project/consultant/`, and `code/final_project/tests/`. (Do NOT create `code/__init__.py`.)

- [ ] **Step 2: Write failing tests in `code/final_project/tests/test_final_offline.py`**

```python
from pathlib import Path
import pytest
from agentscope.model import DeepSeekChatModel, OpenAIChatModel
from final_project.consultant.config import (
    LOCAL_PROFILES,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
    strip_gemma_thought_channels,
)

def test_resolve_backend_defaults_to_vllm_e4b_and_supports_e2b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONSULTANT_BACKEND", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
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

    local_model = create_consultant_model(backend="vllm", profile="e4b", max_tokens=1200, env_path=env_file)
    assert isinstance(local_model, OpenAIChatModel)
    assert local_model.parameters is not None
    assert local_model.parameters.parallel_tool_calls is False
    assert local_model.parameters.max_tokens == 1200

    cloud_model = create_consultant_model(backend="deepseek", max_tokens=1500, env_path=env_file)
    assert isinstance(cloud_model, DeepSeekChatModel)

def test_strip_gemma_thought_channels_preserves_code_and_removes_raw_tags() -> None:
    raw = "<|channel>thought\nPlan imports first.\n<channel|>```python\nx = '<|channel>literal'\n```\nAnswer."
    cleaned = strip_gemma_thought_channels(raw)
    assert "Plan imports first." not in cleaned
    assert "<|channel>thought" not in cleaned
    assert "x = '<|channel>literal'" in cleaned
    assert cleaned.endswith("Answer.")

def test_format_local_backend_error_gives_actionable_commands(tmp_path: Path) -> None:
    cfg = resolve_backend_config(backend="vllm", profile="e4b", env_path=tmp_path / "empty.env")
    msg = format_local_backend_error(ConnectionRefusedError("refused"), cfg)
    assert "serve_vllm.sh" in msg
    assert "serve_llama_gguf.sh" in msg
    assert "--backend deepseek" in msg
```

- [ ] **Step 3: Run tests to verify failure**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'final_project.consultant.config'`)

- [ ] **Step 4: Implement `code/final_project/consultant/config.py`**

Implement `LOCAL_PROFILES` (`e4b`: `google/gemma-4-E4B-it-qat-w4a16-ct` / `google/gemma-4-E4B-it-qat-q4_0-gguf` / `gemma-4-E4B_q4_0-it.gguf` / `cpu_offload_gb=5`; `e2b`: `google/gemma-4-E2B-it-qat-w4a16-ct` / `google/gemma-4-E2B-it-qat-q4_0-gguf` / `gemma-4-E2B_q4_0-it.gguf` / `cpu_offload_gb=2`), `BackendConfig`, `resolve_backend_config` (accepting `"local"` as alias for `"vllm"`, reading env overrides via `shared.config.read_env_value` without mutating `os.environ`, validating `context_size > 0` and `max_tokens > 0`), `create_consultant_model`, `strip_gemma_thought_channels` (only stripping `<|channel>thought.*?<channel|>` outside fenced code blocks), and `format_local_backend_error`.

- [ ] **Step 5: Run tests to verify pass**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: `4 passed`

- [ ] **Step 6: Commit and push**

```bash
git add .gitignore .env.example code/final_project/
git commit -m "feat(final-project): add config scaffold and vllm/deepseek model factory"
git push origin main
```

---

### Task 2: Course Hybrid RAG Indexer (`ZvecStore ∪ BM25`), Standalone `ApiSymbolIndex` & Skills

**Files:**
- Create: `code/final_project/consultant/indexer.py`
- Create: `code/final_project/consultant/skills/architecture_advisor/SKILL.md`
- Create: `code/final_project/consultant/skills/agentscope_codegen/SKILL.md`
- Create: `code/final_project/consultant/skills/small_model_ops/SKILL.md`
- Test: `code/final_project/tests/test_final_offline.py`

**Interfaces:**
- Consumes: `shared.embeddings.LocalEmbeddingModel`, `chapter04.travel_assistant.rag_setup.compute_bm25_scores`, `agentscope.rag.{KnowledgeBase, ZvecStore, Chunk, VectorSearchResult}`, `agentscope.message.TextBlock`, `final_project.consultant.config.{REPO_ROOT, DEFAULT_OUTPUTS_DIR}`
- Produces in `final_project.consultant.indexer`:
  - `DEFAULT_SKILLS_DIR: Path`
  - `BANNED_LEGACY_APIS: frozenset[str]` = `frozenset({"agentscope.agents", "InMemoryMemory", "agentscope.init", "ReActAgent", "DialogAgent", "ServiceToolkit", "ModelWrapperBase", "agentscope.pipelines"})`
  - `@dataclass class CourseChunk`: `chunk_id: str`, `source_path: str`, `chapter: str`, `section_title: str`, `line_start: int`, `line_end: int`, `kind: Literal["doc", "code"]`, `text: str`
  - `@dataclass class ApiSymbolEntry`: `module: str`, `symbol: str`, `signature: str`, `chapters: list[str]`, `kind: str`, `doc_summary: str`
  - `@dataclass class ApiSymbolIndex`: `agentscope_api: dict[str, ApiSymbolEntry]`, `course_patterns: dict[str, list[str]]`, `banned_apis: list[str]` with methods `save(path: Path) -> None`, `@classmethod load(path: Path) -> ApiSymbolIndex`, `lookup(query: str, *, limit: int = 10) -> list[ApiSymbolEntry]`, `format_compact(chapters: list[str] | None = None, *, max_chars: int = 3600) -> str`, `has_agentscope_symbol(module: str, symbol: str) -> bool`
  - `build_api_symbol_index(repo_root: Path | None = None) -> ApiSymbolIndex`
  - `detect_relevant_chapters(request_text: str) -> list[str]`
  - `class CourseIndexer`:
    - `__init__(self, repo_root: Path = REPO_ROOT, index_dir: Path | None = None, embedding_model: EmbeddingModelBase | None = None)`
    - `async def build(self, *, force: bool = False) -> dict[str, Any]`
    - `async def search_hybrid(self, query: str, *, chapter: str | None = None, kind: str | None = None, top_k: int = 5) -> list[dict[str, Any]]`
    - `def read_excerpt(self, rel_path: str, *, start_line: int = 1, end_line: int = 120) -> str`
    - `def get_symbol_index(self) -> ApiSymbolIndex`

- [ ] **Step 1: Write failing tests in `code/final_project/tests/test_final_offline.py`**

```python
import asyncio
from pathlib import Path
import pytest
from final_project.consultant.indexer import (
    BANNED_LEGACY_APIS,
    DEFAULT_SKILLS_DIR,
    CourseIndexer,
    build_api_symbol_index,
    detect_relevant_chapters,
)

def test_api_symbol_index_captures_real_2013_symbols_and_excludes_openaichatformatter_from_ban() -> None:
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

def test_detect_relevant_chapters_for_server_monitoring_agent() -> None:
    chapters = detect_relevant_chapters("Tôi muốn tạo AI Agent kết nối và theo dõi server của tôi bằng sandbox và cảnh báo")
    assert "ch02" in chapters  # ToolBase / PermissionEngine / MCP
    assert "ch03" in chapters  # Offloader / context budget for long logs
    assert "ch10" in chapters  # Sandbox / SQLite / FastAPI service

@pytest.mark.asyncio
async def test_course_indexer_hybrid_search_and_jailed_excerpt(tmp_path: Path) -> None:
    from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse, EmbeddingUsage
    from shared.embeddings import LocalEmbeddingCredential

    class _FakeEmbed(EmbeddingModelBase[str]):
        def __init__(self) -> None:
            super().__init__(credential=LocalEmbeddingCredential(), model="fake", dimensions=8, parameters=None)

        async def _call_api(self, inputs: list[object], **kwargs: object) -> EmbeddingResponse:
            vecs = [[float((sum(ord(c) for c in str(t)) + i) % 17 + 1) / 17.0 for i in range(8)] for t in inputs]
            return EmbeddingResponse(embeddings=vecs, usage=EmbeddingUsage(time=0.0, tokens=None), source="api")

    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_FakeEmbed())
    stats = await indexer.build(force=True)
    assert stats["total_chunks"] >= 100
    assert stats["files_indexed"] >= 50

    hits = await indexer.search_hybrid("BubblewrapBackend share_net sandbox", top_k=5)
    assert any(h["chapter"] == "ch10" for h in hits)
    assert all("source_path" in h and "line_start" in h for h in hits)

    excerpt = indexer.read_excerpt("docs/guide/agentscope-stack-map.md", start_line=1, end_line=25)
    assert "AgentScope" in excerpt

    with pytest.raises(ValueError):
        indexer.read_excerpt(".env")
    with pytest.raises(ValueError):
        indexer.read_excerpt("../pyproject.toml")

def test_skills_directory_has_three_valid_skill_markdowns() -> None:
    skill_files = sorted(DEFAULT_SKILLS_DIR.glob("*/SKILL.md"))
    assert len(skill_files) == 3
    for sf in skill_files:
        text = sf.read_text(encoding="utf-8")
        assert text.startswith("---\n") and "name:" in text and "description:" in text
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -k "indexer or symbol or chapters or skills" -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `code/final_project/consultant/indexer.py` and the 3 `SKILL.md` files**

Implement:
- `build_api_symbol_index(repo_root)`: AST-scans `code/chapter01`–`code/chapter10` (skipping `tests/` and `outputs/`), records every imported `agentscope.*` module/symbol + chapter membership, resolves exact signatures via `importlib` + `inspect.signature` from installed `agentscope==2.0.13` (also seeding `OpenAIChatFormatter` and `OpenAIChatModel`/`OpenAICredential`), separates `course_patterns` (chapter files/symbols for doc citations only), and enforces `BANNED_LEGACY_APIS`.
- `CourseIndexer`: scans `README.md`, `docs/guide/*.md`, `docs/part01/*.md`, `docs/part02/*.md`, and non-test `code/chapter*/*.py` + `code/shared/*.py` (skipping `outputs/`, `.tmp/`, `final_project/`). Chunks Markdown by `##`/`###` headings and Python by top-level `class`/`def` ranges (max ~1,200 chars/chunk with exact `line_start`/`line_end`). Stores metadata JSON cache + dense embeddings in `ZvecStore` (reusing `LocalEmbeddingModel` when `embedding_model is None` and closing/reusing cleanly; fallback gracefully to BM25+cosine in-memory if `ZvecStore` path locked). `search_hybrid` runs union dense ∪ BM25 (`compute_bm25_scores`) fused via RRF (`k=60`) with optional `chapter` / `kind` filters. `read_excerpt` strictly jails `rel_path` inside `docs/` or `code/` (blocking `..`, symlinks escaping root, `.env`, null bytes, invalid UTF-8).
- 3 concise Vietnamese/English `SKILL.md` files with valid YAML frontmatter (`name`, `description`) compatible with `LocalSkillLoader(scan_subdir=True)`: `architecture_advisor/SKILL.md`, `agentscope_codegen/SKILL.md` (explicitly enforcing Standalone 1A rules + `agentscope==2.0.13` idioms), and `small_model_ops/SKILL.md`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: `8 passed`

- [ ] **Step 5: Commit and push**

```bash
git add code/final_project/consultant/indexer.py code/final_project/consultant/skills/ code/final_project/tests/test_final_offline.py
git commit -m "feat(final-project): add hybrid course indexer, standalone API symbol index, and skills"
git push origin main
```

---

### Task 3: Jailed Tools, `PermissionEngine`, Monotonic SQLite Ledger, 0-LLM ReMe & Trajectory Logger

**Files:**
- Create: `code/final_project/consultant/memory.py`
- Create: `code/final_project/consultant/tools.py`
- Test: `code/final_project/tests/test_final_offline.py`

**Interfaces:**
- Consumes: `final_project.consultant.indexer.{CourseIndexer, DEFAULT_SKILLS_DIR}`, `chapter05.feya_assistant.reme_bridge.{create_reme_middleware, write_reme_daily_card, search_reme_memories}`, `agentscope.tool.{ToolBase, ParamsBase, ToolChunk, Toolkit}`, `agentscope.permission.{PermissionBehavior, PermissionContext, PermissionMode, PermissionRule}`, `agentscope.skill.LocalSkillLoader`, `aiosqlite`
- Produces in `final_project.consultant.memory`:
  - `VALID_SESSION_STATUSES = frozenset({"pending", "running", "completed", "verified", "failed"})`
  - `class ConsultationStore`:
    - `__init__(self, db_path: Path)`
    - `async def initialize(self) -> None` (SQLite `PRAGMA journal_mode=WAL`, `busy_timeout=5000`, table `consult_sessions` with `session_id`, `user_id`, `mode`, `prompt`, `backend`, `model`, `status`, `output_dir`, `result_json`, `attempt_version`, `created_at`, `updated_at`)
    - `async def upsert_session(self, *, session_id: str, user_id: str, mode: str, prompt: str, backend: str, model: str, status: str, output_dir: str | None = None, result: dict[str, Any] | None = None) -> dict[str, Any]` (enforces monotonic transitions: terminal statuses `verified`/`failed`/`completed` cannot regress to `pending`/`running` or overwrite each other!)
    - `async def get_session(self, session_id: str, *, user_id: str) -> dict[str, Any] | None`
    - `async def list_sessions(self, *, user_id: str, limit: int = 20) -> list[dict[str, Any]]`
  - `class ConsultantMemoryManager`:
    - `__init__(self, base_dir: Path, *, use_local_embedding: bool = True, embedding_model: Any | None = None)`
    - `async def search(self, query: str, *, user_id: str = "default", top_k: int = 4) -> list[dict[str, Any]]` (0-LLM retrieval via ReMe per `user_id` workspace, with safe local-markdown fallback if workspace empty)
    - `async def record_card(self, *, user_id: str, session_id: str, title: str, summary: str, chapters: list[str], status: str) -> Path` (0-LLM deterministic card via `write_reme_daily_card` + reindex, properly closing ReMe middleware!)
    - `def create_auto_memory_middleware(self, chat_model: ChatModelBase, *, user_id: str = "default") -> ReMeMiddleware` (opt-in `--auto-memory`)
    - `def append_trajectory(self, record: dict[str, Any]) -> Path` (Ch 8-compatible JSONL under `base_dir / "trajectories" / "consultant_trajectories.jsonl"`)
    - `async def close(self) -> None`
- Produces in `final_project.consultant.tools`:
  - `SearchCourseHybridTool(ToolBase)`, `ReadCourseExcerptTool(ToolBase)`, `LookupAgentScopeApiTool(ToolBase)`, `SearchMemoryTool(ToolBase)` (all `is_read_only=True`)
  - `WriteBlueprintFileTool(ToolBase)` (`is_read_only=False`, jailed to `output_dir`, allowed filenames only: `BLUEPRINT.md`, `README.md`, `pyproject.toml`, or `*.py` without path traversal / symlinks / null bytes)
  - `build_consult_permission_context() -> PermissionContext`
  - `build_builder_permission_context(output_dir: Path) -> PermissionContext`
  - `build_consult_toolkit(indexer: CourseIndexer, memory_manager: ConsultantMemoryManager, *, user_id: str = "default", skills_dir: Path = DEFAULT_SKILLS_DIR) -> Toolkit`
  - `build_builder_toolkit(output_dir: Path, *, skills_dir: Path = DEFAULT_SKILLS_DIR) -> Toolkit`

- [ ] **Step 1: Write failing tests in `code/final_project/tests/test_final_offline.py`**

```python
import pytest
from pathlib import Path
from agentscope.permission import PermissionBehavior, PermissionEngine
from final_project.consultant.memory import ConsultationStore, ConsultantMemoryManager
from final_project.consultant.tools import (
    ReadCourseExcerptTool,
    WriteBlueprintFileTool,
    build_builder_permission_context,
    build_consult_permission_context,
)

@pytest.mark.asyncio
async def test_consultation_store_monotonic_and_user_scoped(tmp_path: Path) -> None:
    store = ConsultationStore(tmp_path / "consultant.db")
    await store.upsert_session(
        session_id="s1", user_id="alice", mode="blueprint",
        prompt="Server monitor", backend="vllm", model="gemma4", status="pending",
    )
    await store.upsert_session(
        session_id="s1", user_id="alice", mode="blueprint",
        prompt="Server monitor", backend="vllm", model="gemma4", status="running",
    )
    await store.upsert_session(
        session_id="s1", user_id="alice", mode="blueprint",
        prompt="Server monitor", backend="vllm", model="gemma4", status="verified",
        result={"ok": True},
    )
    # Terminal status must be immutable (no regression to running/failed)
    with pytest.raises(ValueError):
        await store.upsert_session(
            session_id="s1", user_id="alice", mode="blueprint",
            prompt="Server monitor", backend="vllm", model="gemma4", status="running",
        )
    # Cross-user isolation
    assert await store.get_session("s1", user_id="bob") is None
    assert (await store.get_session("s1", user_id="alice"))["status"] == "verified"

@pytest.mark.asyncio
async def test_memory_manager_zero_llm_card_and_trajectory(tmp_path: Path) -> None:
    mgr = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    try:
        await mgr.record_card(
            user_id="alice", session_id="s1", title="Server Monitor Agent",
            summary="Dùng Ch 2 PermissionEngine + Ch 10 Bubblewrap cho giám sát server.",
            chapters=["ch02", "ch10"], status="VERIFIED",
        )
        hits = await mgr.search("giám sát server PermissionEngine", user_id="alice", top_k=3)
        assert any("Server Monitor" in h["text"] or "PermissionEngine" in h["text"] for h in hits)
        assert await mgr.search("PermissionEngine", user_id="bob", top_k=3) == []
        traj_path = mgr.append_trajectory({"session_id": "s1", "reward": 1.0, "status": "VERIFIED"})
        assert traj_path.is_file()
    finally:
        await mgr.close()

@pytest.mark.asyncio
async def test_jailed_tools_block_traversal_symlink_and_env(tmp_path: Path) -> None:
    out_dir = tmp_path / "bp"
    out_dir.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET=1", encoding="utf-8")
    (out_dir / "link.py").symlink_to(outside)

    writer = WriteBlueprintFileTool(out_dir)
    # Valid write inside jail
    ok_chunks = [c async for c in writer.call(writer.input_schema(filename="agent.py", content="x = 1\n"))]
    assert (out_dir / "agent.py").read_text(encoding="utf-8") == "x = 1\n"

    # Reject path traversal, .env, and symlink escape
    for bad in ("../escape.py", ".env", "link.py", "/tmp/evil.py", "bad\x00.py"):
        chunks = [c async for c in writer.call(writer.input_schema(filename=bad, content="bad"))]
        assert any(c.state.value == "error" for c in chunks)

    # PermissionEngine allows write_blueprint_file only under builder context, denies under consult
    consult_engine = PermissionEngine()
    decision = await consult_engine.check_permission(
        writer, {"filename": "agent.py", "content": "x=1"}, build_consult_permission_context()
    )
    assert decision.behavior == PermissionBehavior.DENY
    builder_decision = await consult_engine.check_permission(
        writer, {"filename": "agent.py", "content": "x=1"}, build_builder_permission_context(out_dir)
    )
    assert builder_decision.behavior == PermissionBehavior.ALLOW
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -k "consultation_store or memory_manager or jailed_tools" -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `code/final_project/consultant/memory.py` and `code/final_project/consultant/tools.py`**

Implement `ConsultationStore` (strictly monotonic transitions, `user_id` scoping on every query, sanitized safe user-id slug for filesystem paths), `ConsultantMemoryManager` (partitions ReMe workspace per sanitized `user_id`, reuses `chapter05.feya_assistant.reme_bridge`, caches active middleware handles and cleanly awaits `.close()` on shutdown, logs Ch 8 trajectory JSONL), and all 5 jailed `ToolBase` subclasses + `PermissionContext`/`Toolkit` builders. Note: `ReadCourseExcerptTool` delegates to `CourseIndexer.read_excerpt` and returns `ToolResultState.ERROR` on `ValueError`; `WriteBlueprintFileTool` validates filename regex `^[A-Za-z0-9_.-]+$`, rejects symlinks/escapes, strips leaked Gemma thought channels before atomic write.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: `11 passed`

- [ ] **Step 5: Commit and push**

```bash
git add code/final_project/consultant/memory.py code/final_project/consultant/tools.py code/final_project/tests/test_final_offline.py
git commit -m "feat(final-project): add jailed tools, SQLite WAL store, 0-LLM ReMe, and trajectory logger"
git push origin main
```

---

### Task 4: Two-Layer Standalone Sandbox Verifier (`AST/API/Standalone/Reconcile` + `bwrap --unshare-all pytest`)

**Files:**
- Create: `code/final_project/consultant/verifier.py`
- Test: `code/final_project/tests/test_final_offline.py`

**Interfaces:**
- Consumes: `final_project.consultant.indexer.{ApiSymbolIndex, BANNED_LEGACY_APIS}`, `chapter06.studio.reconciler.reconcile_artifacts`, `chapter10.workbench.sandbox.{is_bubblewrap_available, create_safe_workspace, sandbox_backend_context}`
- Produces in `final_project.consultant.verifier`:
  - `@dataclass class VerificationIssue`: `layer: Literal["layer1_static", "layer2_sandbox"]`, `file: str`, `line: int | None`, `code: str`, `message: str`, `hint: str`
  - `@dataclass class VerificationReport`: `ok: bool`, `status: Literal["VERIFIED", "UNVERIFIED"]`, `layer1_ok: bool`, `layer2_ok: bool`, `sandbox_mode: Literal["bwrap", "local_fallback"]`, `issues: list[VerificationIssue]`, `pytest_stdout: str`, `pytest_returncode: int`, `files_checked: list[str]`, `reconcile_summary: dict[str, Any]` with methods `to_dict() -> dict[str, Any]` and `format_compact_repair_prompt(symbol_index: ApiSymbolIndex, *, max_chars: int = 2200) -> str`
  - `verify_blueprint_static(blueprint_dir: Path, symbol_index: ApiSymbolIndex) -> tuple[bool, list[VerificationIssue], dict[str, Any]]`
  - `async def verify_blueprint_sandbox(blueprint_dir: Path, *, timeout_s: int = 20, prefer_bwrap: bool = True) -> tuple[bool, Literal["bwrap", "local_fallback"], str, int, list[VerificationIssue]]`
  - `async def verify_blueprint(blueprint_dir: Path, symbol_index: ApiSymbolIndex, *, timeout_s: int = 20, prefer_bwrap: bool = True) -> VerificationReport`

- [ ] **Step 1: Write failing tests in `code/final_project/tests/test_final_offline.py`**

```python
import pytest
from pathlib import Path
from final_project.consultant.indexer import build_api_symbol_index
from final_project.consultant.verifier import verify_blueprint, verify_blueprint_static

@pytest.mark.asyncio
async def test_verifier_passes_valid_standalone_blueprint_in_bwrap_without_host_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-super-secret-must-not-leak")
    bp = tmp_path / "good_bp"
    bp.mkdir()
    (bp / "BLUEPRINT.md").write_text("# Blueprint\nUses `create_monitor_agent`.\n", encoding="utf-8")
    (bp / "tools.py").write_text(
        "from agentscope.tool import ToolBase, ParamsBase, ToolChunk\n"
        "from agentscope.message import TextBlock\n"
        "class PingParams(ParamsBase):\n    host: str\n"
        "class PingTool(ToolBase):\n"
        "    name = 'ping_host'\n    description = 'Read-only ping'\n"
        "    input_schema = PingParams\n    is_read_only = True\n"
        "    async def call(self, params: PingParams):\n"
        "        yield ToolChunk(content=[TextBlock(text=f'ok:{params.host}')])\n",
        encoding="utf-8",
    )
    (bp / "agent.py").write_text(
        "from agentscope.agent import Agent, ReActConfig\n"
        "from agentscope.model import ChatModelBase\n"
        "from agentscope.tool import Toolkit\n"
        "from tools import PingTool\n"
        "def create_monitor_agent(model: ChatModelBase) -> Agent:\n"
        "    return Agent(name='Monitor', system_prompt='Check server', model=model, "
        "toolkit=Toolkit(tools=[PingTool()]), react_config=ReActConfig(max_iters=4))\n",
        encoding="utf-8",
    )
    (bp / "test_offline.py").write_text(
        "import os, pytest\n"
        "from agentscope.formatter import OpenAIChatFormatter\n"
        "from agentscope.model import ChatModelBase, ChatResponse\n"
        "from agentscope.message import TextBlock\n"
        "from agent import create_monitor_agent\n"
        "class _Mock(ChatModelBase):\n"
        "    def __init__(self):\n        super().__init__(model='mock', stream=False)\n        self.formatter = OpenAIChatFormatter()\n"
        "    async def __call__(self, *a, **kw):\n        return ChatResponse(content=[TextBlock(text='healthy')])\n"
        "def test_standalone_and_no_secret_leak():\n"
        "    assert os.environ.get('DEEPSEEK_API_KEY') is None\n"
        "    a = create_monitor_agent(_Mock())\n"
        "    assert a.name == 'Monitor'\n",
        encoding="utf-8",
    )
    idx = build_api_symbol_index()
    report = await verify_blueprint(bp, idx)
    assert report.ok is True
    assert report.status == "VERIFIED"
    assert report.layer1_ok is True and report.layer2_ok is True
    assert report.sandbox_mode == "bwrap"

def test_verifier_layer1_rejects_standalone_violation_and_legacy_apis(tmp_path: Path) -> None:
    bp = tmp_path / "bad_bp"
    bp.mkdir()
    (bp / "BLUEPRINT.md").write_text("# Blueprint\n", encoding="utf-8")
    (bp / "agent.py").write_text(
        "from shared.config import create_deepseek_model\n"
        "from agentscope.agents import ReActAgent\n",
        encoding="utf-8",
    )
    (bp / "tools.py").write_text("x = 1\n", encoding="utf-8")
    (bp / "test_offline.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")

    ok, issues, _ = verify_blueprint_static(bp, build_api_symbol_index())
    assert ok is False
    codes = {i.code for i in issues}
    assert "STANDALONE_VIOLATION" in codes
    assert "BANNED_LEGACY_API" in codes
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -k "verifier" -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `code/final_project/consultant/verifier.py`**

Implement:
- `verify_blueprint_static`: requires `BLUEPRINT.md`, `agent.py`, `tools.py`, `test_offline.py`; runs `ast.parse` on each `.py`; checks every `import`/`from ... import ...`:
  - Rejects top-level `shared`, `chapter01`–`chapter10`, `final_project` with code `STANDALONE_VIOLATION`.
  - Rejects `BANNED_LEGACY_APIS` with code `BANNED_LEGACY_API`.
  - Validates every `agentscope.*` module/symbol via `importlib` + `symbol_index.has_agentscope_symbol` (rejecting nonexistent symbols with `UNKNOWN_AGENTSCOPE_SYMBOL` + closest valid symbols in hint).
  - Flags `shell=True` subprocess calls or `.env` file reads (`UNSAFE_CODE_PATTERN`).
  - Checks `BLUEPRINT.md` fenced Python/inline symbol references against `agent.py` + `tools.py` public definitions (lightweight AST reconciliation matching Ch 6 `reconciler.py`).
- `verify_blueprint_sandbox`:
  - When `prefer_bwrap and is_bubblewrap_available()`:
    - Runs a quick isolation probe via `BubblewrapBackend(..., share_net=False)` confirming `--unshare-all`, then executes `bwrap --unshare-all --new-session --die-with-parent` mounting `/usr`, `/lib`, `/lib64`, `/bin`, `/sbin`, `/etc/alternatives` (those existing), `.venv`, and resolved `uv` CPython prefix (`Path(sys.executable).resolve().parents[1]`) **`--ro-bind`**, mounting ONLY `blueprint_dir` to `/workspace` (`--bind`, `--chdir /workspace`), `--tmpfs /tmp`, **explicitly NOT mounting `<repo>/code`**, running `env -i PATH=/usr/bin:/bin HOME=/tmp TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace <venv_python> -I -m pytest -q test_offline.py` with `preexec_fn` setting `RLIMIT_AS=1 GiB` and `RLIMIT_CPU=15s` and `asyncio.wait_for(..., timeout=timeout_s)`.
  - Note on `.venv` editable `.pth`: because `.venv/lib/python3.12/site-packages/__editable__.how_agentic_agentscope-*.pth` points to `<repo>/code` (which is NOT mounted inside `bwrap`), `<repo>/code` does not exist inside the sandbox so any `shared.*` import physically fails even at Layer 2! Also unset `PYTHONPATH` leaks in fallback mode by passing `-I` + explicit `sys.path.insert(0, '/workspace')` (via `-c` invoking `pytest.main(['-q', 'test_offline.py'])` with `sys.path` filtered to exclude `<repo>/code`) so both `bwrap` AND `local_fallback` enforce 100% Standalone!
- `VerificationReport.format_compact_repair_prompt`: formats ≤ 2,200 chars (~550 tokens) listing only failing files, exact line/error, and verified `ApiSymbolIndex` signatures for the broken symbols.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: `13 passed`

- [ ] **Step 5: Commit and push**

```bash
git add code/final_project/consultant/verifier.py code/final_project/tests/test_final_offline.py
git commit -m "feat(final-project): add two-layer standalone AST/API and bwrap sandbox verifier"
git push origin main
```

---

### Task 5: Hybrid Consultant Core — `FastConsultAgent`, 4-Step Native `SOPEngine` Deep Blueprint & Optional `OpenJudge`

**Files:**
- Create: `code/final_project/consultant/pipeline.py`
- Test: `code/final_project/tests/test_final_offline.py`

**Interfaces:**
- Consumes: `config.{BackendConfig, create_consultant_model, resolve_backend_config, strip_gemma_thought_channels}`, `indexer.{CourseIndexer, ApiSymbolIndex, detect_relevant_chapters}`, `tools.{build_consult_toolkit, build_builder_toolkit, build_consult_permission_context, build_builder_permission_context}`, `memory.{ConsultationStore, ConsultantMemoryManager}`, `verifier.{VerificationReport, verify_blueprint}`, `agentscope.agent.{Agent, ContextConfig, ReActConfig}`, `agentscope.sop.{SOP, SOPEngine, SOPPhase, SOPStepBase, SOPStepRunState}`, `agentscope.middleware.{ReplyBudgetControlMiddleware, TracingMiddleware}`, `agentscope.workspace.LocalWorkspace`, `chapter06.studio.critic.{create_openjudge_deepseek_model, parse_openjudge_score}`
- Produces in `final_project.consultant.pipeline`:
  - `@dataclass class FastConsultResult`: `session_id: str`, `answer: str`, `citations: list[str]`, `backend: str`, `model: str`, `latency_s: float`, `remembered: bool`
  - `@dataclass class BlueprintResult`: `session_id: str`, `status: Literal["VERIFIED", "UNVERIFIED"]`, `sop_phase: str`, `output_dir: str`, `blueprint_markdown: str`, `generated_files: list[str]`, `attempts_used: int`, `verification_report: dict[str, Any]`, `judge_report: dict[str, Any] | None`, `backend: str`, `model: str`, `latency_s: float`
  - `create_fast_consult_agent(model: ChatModelBase, indexer: CourseIndexer, memory_manager: ConsultantMemoryManager, *, user_id: str = "default", offload_dir: Path, auto_memory: bool = False, token_budget: float = 16000.0) -> Agent`
  - `async def run_fast_consult(question: str, *, config: BackendConfig | None = None, model: ChatModelBase | None = None, indexer: CourseIndexer | None = None, store: ConsultationStore | None = None, memory_manager: ConsultantMemoryManager | None = None, user_id: str = "default", session_id: str | None = None, remember: bool = False, auto_memory: bool = False, on_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None) -> FastConsultResult`
  - `CourseGroundStep(SOPStepBase)`, `ArchitectStep(SOPStepBase)`, `BuildAndVerifyStep(SOPStepBase)`, `FinalizeStep(SOPStepBase)`
  - `build_blueprint_sop(request_text: str, output_dir: Path, *, model: ChatModelBase, indexer: CourseIndexer, memory_manager: ConsultantMemoryManager, user_id: str = "default", max_repair_rounds: int = 2, prefer_bwrap: bool = True, enable_judge: bool = False, judge_model: Any | None = None, on_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None) -> tuple[SOPEngine, dict[str, Any]]`
  - `async def run_deep_blueprint(request_text: str, *, output_dir: Path | None = None, config: BackendConfig | None = None, model: ChatModelBase | None = None, indexer: CourseIndexer | None = None, store: ConsultationStore | None = None, memory_manager: ConsultantMemoryManager | None = None, user_id: str = "default", session_id: str | None = None, enable_judge: bool = False, max_repair_rounds: int = 2, prefer_bwrap: bool = True, on_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None) -> BlueprintResult`

- [ ] **Step 1: Write failing tests in `code/final_project/tests/test_final_offline.py`**

```python
import json
import pytest
from pathlib import Path
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock
from agentscope.model import ChatModelBase, ChatResponse
from final_project.consultant.indexer import CourseIndexer
from final_project.consultant.memory import ConsultationStore, ConsultantMemoryManager
from final_project.consultant.pipeline import run_deep_blueprint, run_fast_consult

class _ScriptedModel(ChatModelBase):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(model="scripted-mock", stream=False)
        self.formatter = OpenAIChatFormatter()
        self._responses = list(responses)
        self.calls = 0

    async def __call__(self, *args, **kwargs) -> ChatResponse:
        text = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return ChatResponse(content=[TextBlock(text=text)])

@pytest.mark.asyncio
async def test_fast_consult_returns_citations_and_optional_remember(tmp_path: Path) -> None:
    # Reuse _FakeEmbed (EmbeddingModelBase subclass) defined in Task 2 tests
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    model = _ScriptedModel([
        "<|channel>thought\ncheck ch02\n<channel|>Dùng `PermissionEngine` (xem `docs/part01/chapter02.md` và `code/chapter02/travel_assistant/harness.py`)."
    ])
    try:
        res = await run_fast_consult(
            "Cách phân quyền tool đọc và ghi?",
            model=model, indexer=indexer, store=store, memory_manager=mem,
            user_id="alice", remember=True,
        )
        assert "<|channel>thought" not in res.answer
        assert "docs/part01/chapter02.md" in res.citations
        assert res.remembered is True
        assert model.calls == 1  # Confirms 0 extra auto_memory LLM calls!
    finally:
        await mem.close()

@pytest.mark.asyncio
async def test_deep_blueprint_self_repairs_broken_code_and_verifies_in_bwrap(tmp_path: Path) -> None:
    # Response 1 (Architect): BLUEPRINT.md
    # Response 2 (Builder attempt 1): broken code importing shared.config -> fails Layer 1!
    # Response 3 (Builder attempt 2 after compact repair prompt): valid standalone code -> passes Layer 1 + Layer 2 bwrap!
    architect_out = (
        "# Server Monitoring Agent Blueprint\n\n"
        "## Ánh xạ chương\n- Ch 2 (`docs/part01/chapter02.md`): `PermissionEngine`, `ToolBase`\n"
        "- Ch 10 (`docs/part02/chapter10.md`): `ReplyBudgetControlMiddleware`\n\n"
        "## Kiến trúc\n```mermaid\nflowchart LR\n  U-->A[create_server_agent]\n```\n"
        "## Checklist Production\n- Tách tool `is_read_only=True`.\n"
    )
    broken_builder = (
        "=== FILE: tools.py ===\nfrom shared.config import create_deepseek_model\n=== END FILE ===\n"
        "=== FILE: agent.py ===\nfrom agentscope.agents import ReActAgent\n=== END FILE ===\n"
        "=== FILE: test_offline.py ===\ndef test_x(): assert True\n=== END FILE ===\n"
    )
    fixed_builder = (
        "<|channel>thought\nFix imports to standalone 2.0.13\n<channel|>\n"
        "=== FILE: tools.py ===\n"
        "from agentscope.message import TextBlock\n"
        "from agentscope.tool import ParamsBase, ToolBase, ToolChunk\n"
        "class MetricParams(ParamsBase):\n    host: str\n"
        "class CheckHealthTool(ToolBase):\n"
        "    name = 'check_health'\n    description = 'Read-only health check'\n"
        "    input_schema = MetricParams\n    is_read_only = True\n"
        "    async def call(self, params: MetricParams):\n"
        "        yield ToolChunk(content=[TextBlock(text=f'{params.host}:OK')])\n"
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
        "from agentscope.formatter import OpenAIChatFormatter\n"
        "from agentscope.message import TextBlock\n"
        "from agentscope.model import ChatModelBase, ChatResponse\n"
        "from agent import create_server_agent\n"
        "class _M(ChatModelBase):\n"
        "    def __init__(self):\n        super().__init__(model='m', stream=False)\n        self.formatter = OpenAIChatFormatter()\n"
        "    async def __call__(self, *a, **kw):\n        return ChatResponse(content=[TextBlock(text='ok')])\n"
        "def test_create():\n    assert create_server_agent(_M()).name == 'ServerMonitor'\n"
        "=== END FILE ===\n"
    )
    indexer = CourseIndexer(index_dir=tmp_path / "idx", embedding_model=_make_fake_embed())
    await indexer.build(force=True)
    store = ConsultationStore(tmp_path / "db.sqlite")
    mem = ConsultantMemoryManager(tmp_path / "mem", use_local_embedding=False)
    model = _ScriptedModel([architect_out, broken_builder, fixed_builder])
    try:
        res = await run_deep_blueprint(
            "Tạo Agent theo dõi server",
            output_dir=tmp_path / "bp_ok",
            model=model, indexer=indexer, store=store, memory_manager=mem,
            user_id="alice",
        )
        assert res.status == "VERIFIED"
        assert res.attempts_used == 2
        assert (Path(res.output_dir) / "verification_report.json").is_file()
        rec = await store.get_session(res.session_id, user_id="alice")
        assert rec["status"] == "verified"
    finally:
        await mem.close()

@pytest.mark.asyncio
async def test_deep_blueprint_exhausted_retries_persists_unverified_honestly(tmp_path: Path) -> None:
    architect_out = "# Blueprint\n## Ánh xạ chương\n- Ch 2\n## Kiến trúc\n`x`\n## Checklist Production\n- ok\n"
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
            model=model, indexer=indexer, store=store, memory_manager=mem,
            user_id="alice", max_repair_rounds=2,
        )
        assert res.status == "UNVERIFIED"
        assert res.sop_phase.lower() == "failed"
        assert res.attempts_used == 3
        report_data = json.loads((Path(res.output_dir) / "verification_report.json").read_text(encoding="utf-8"))
        assert report_data["status"] == "UNVERIFIED"
        rec = await store.get_session(res.session_id, user_id="alice")
        assert rec["status"] == "failed"
    finally:
        await mem.close()
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -k "fast_consult or deep_blueprint" -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `code/final_project/consultant/pipeline.py`**

Implement:
- `create_fast_consult_agent`: native `Agent` (`ReActConfig(max_iters=6)`, `ContextConfig(tool_result_limit=2400, trigger_ratio=0.7)`, `LocalWorkspace(workdir=str(offload_dir))` offloader, `ReplyBudgetControlMiddleware`, `TracingMiddleware`, `AgentState(permission_context=build_consult_permission_context())`, 4-tool `build_consult_toolkit`). Only attaches `memory_manager.create_auto_memory_middleware(model, user_id=user_id)` when `auto_memory=True` (and closes it in `finally`).
- `CourseGroundStep(SOPStepBase)`: pure Python (0 LLM calls), runs `detect_relevant_chapters`, `indexer.search_hybrid`, `memory_manager.search`, and `symbol_index.format_compact(chapters)` → builds a ≤ 1,800-token Grounding Packet stored in shared run context dict & `state.submission`.
- `ArchitectStep(SOPStepBase)`: creates a clean-context `ArchitectAgent` (native `Agent`, `max_iters=2`, `ContextConfig`, `ReplyBudgetControlMiddleware`), passes ONLY Grounding Packet + user request, strips Gemma thought channels, writes `output_dir / "BLUEPRINT.md"`, validates required sections (`Ánh xạ` / `Kiến trúc` / `Checklist` or English equivalents).
- `BuildAndVerifyStep(SOPStepBase, max_attempts=max_repair_rounds + 1)`: on each attempt creates a fresh clean-context `CodeBuilderAgent` (native `Agent`, jailed `build_builder_toolkit`, `build_builder_permission_context`) receiving ONLY `BLUEPRINT.md` + compact `ApiSymbolIndex` (+ on retry attempts > 1, ONLY the compact `report.format_compact_repair_prompt()` + failing file snippets). Supports BOTH tool-written files (`write_blueprint_file`) AND delimited `=== FILE: <name> === ... === END FILE ===` extraction (validating filenames through the same jail check and stripping Gemma thought channels!). Runs `await verify_blueprint(...)`; calls `self.record(state, True, ...)` on `VERIFIED`, or `self.record(state, False, compact_repair_prompt)` on failure so `SOPEngine` retries natively and transitions to `SOPPhase.FAILED` if all attempts fail.
- `FinalizeStep(SOPStepBase)`: runs on `VERIFIED` path; if `enable_judge=True`, evaluates `BLUEPRINT.md` + code with `OpenJudge` (closing judge client in `finally`, gracefully handling API errors without masking them).
- `run_deep_blueprint`: marks SQLite session `pending` → `running`, executes `SOPEngine` (`async for ev in engine.reply_stream(...)`), emits progress events via `on_event`, and in `finally:` ALWAYS executes `persist_blueprint_outcome()` writing `verification_report.json`, monotonic SQLite status (`verified` vs `failed`), ReMe summary card, and Ch 8 trajectory JSONL!

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: `16 passed`

- [ ] **Step 5: Commit and push**

```bash
git add code/final_project/consultant/pipeline.py code/final_project/tests/test_final_offline.py
git commit -m "feat(final-project): add FastConsultAgent and 4-step native SOPEngine blueprint pipeline"
git push origin main
```

---

### Task 6: Production FastAPI Service (`create_app` + `/healthz` + Async `/api/v1/*` + SSE) & Full CLI

**Files:**
- Create: `code/final_project/consultant/service.py`
- Create: `code/final_project/consultant/cli.py`
- Test: `code/final_project/tests/test_final_offline.py`

**Interfaces:**
- Consumes: `agentscope.app.create_app`, `agentscope.app.message_bus.InMemoryMessageBus`, `agentscope.app.storage.AsyncSQLAlchemyStorage`, `agentscope.app.workspace_manager.LocalWorkspaceManager`, `fastapi`, `uvicorn`, `final_project.consultant.{config, indexer, memory, pipeline}`
- Produces in `final_project.consultant.service`:
  - `create_consultant_app(*, db_path: Path, work_dir: Path, index_dir: Path | None = None, config: BackendConfig | None = None, model_factory: Callable[[BackendConfig], ChatModelBase] | None = None, embedding_model: Any | None = None, use_local_embedding_reme: bool = True, prefer_bwrap: bool = True) -> FastAPI`
  - Endpoints added onto `create_app(...)`:
    - `GET /healthz` (HTTP 200, no `X-User-ID` required: returns `status`, `backend`, `model`, `bwrap_available`, `index_ready`)
    - `POST /api/v1/consult` (optional `X-User-ID`, default `"default"`; accepts `{"question", "remember?", "auto_memory?"}`; returns `FastConsultResult` JSON or 503 actionable diagnostic on connection error)
    - `POST /api/v1/blueprint` (optional `X-User-ID`, default `"default"`; accepts `{"request", "enable_judge?", "max_repair_rounds?"}` — NEVER accepts arbitrary host `out_dir`; default returns `202 Accepted` with `{"session_id", "status": "pending"}` and runs in background under `asyncio.Semaphore(1)` GPU single-flight lock; supports `?wait=true` returning `200` with complete `BlueprintResult`)
    - `GET /api/v1/sessions` and `GET /api/v1/sessions/{session_id}` (strictly scoped by `X-User-ID`, 404 if absent or owned by another user)
    - `GET /api/v1/sessions/{session_id}/events` (SSE stream of step progress events + final terminal event)
- Produces in `final_project.consultant.cli`:
  - `build_parser() -> argparse.ArgumentParser`
  - `main(argv: list[str] | None = None) -> int` supporting `index`, `probe`, `consult`, `blueprint`, `console`, `serve`

- [ ] **Step 1: Write failing tests in `code/final_project/tests/test_final_offline.py`**

```python
import asyncio
import httpx
import pytest
from pathlib import Path
from final_project.consultant.cli import build_parser
from final_project.consultant.config import resolve_backend_config
from final_project.consultant.service import create_consultant_app

@pytest.mark.asyncio
async def test_fastapi_service_healthz_async_blueprint_and_user_isolation(tmp_path: Path) -> None:
    # Reuse _ScriptedModel & _make_fake_embed() via model_factory
    def _factory(_cfg):
        return _ScriptedModel(["Tư vấn từ `docs/part01/chapter01.md`."])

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
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. /healthz needs NO X-User-ID (unlike create_app /health which needs X-User-ID)
            hz = await client.get("/healthz")
            assert hz.status_code == 200
            assert hz.json()["status"] == "ok"

            # 2. Consult scoped to alice
            r = await client.post("/api/v1/consult", json={"question": "Agent là gì?"}, headers={"X-User-ID": "alice"})
            assert r.status_code == 200
            sid = r.json()["session_id"]

            # 3. Bob cannot view Alice's session
            r_bob = await client.get(f"/api/v1/sessions/{sid}", headers={"X-User-ID": "bob"})
            assert r_bob.status_code == 404
            r_alice = await client.get(f"/api/v1/sessions/{sid}", headers={"X-User-ID": "alice"})
            assert r_alice.status_code == 200

            # 4. Async blueprint returns 202 and ignores any injected out_dir field
            r_bp = await client.post(
                "/api/v1/blueprint",
                json={"request": "Tạo agent", "out_dir": "/tmp/evil_escape"},
                headers={"X-User-ID": "alice"},
            )
            assert r_bp.status_code == 202
            bp_sid = r_bp.json()["session_id"]
            # Wait briefly for background task to settle
            for _ in range(30):
                st = (await client.get(f"/api/v1/sessions/{bp_sid}", headers={"X-User-ID": "alice"})).json()
                if st["status"] in ("verified", "failed"):
                    break
                await asyncio.sleep(0.05)
            assert st["output_dir"].startswith(str((tmp_path / "work").resolve()))

@pytest.mark.asyncio
async def test_fastapi_service_serializes_concurrent_local_gpu_requests(tmp_path: Path) -> None:
    active = 0
    max_active = 0

    class _SlowModel(_ScriptedModel):
        async def __call__(self, *a, **kw):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.08)
            active -= 1
            return ChatResponse(content=[TextBlock(text="ok `docs/part01/chapter01.md`")])

    app = create_consultant_app(
        db_path=tmp_path / "svc_conc.db", work_dir=tmp_path / "work_conc", index_dir=tmp_path / "idx_conc",
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=lambda _c: _SlowModel([]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1, r2 = await asyncio.gather(
                client.post("/api/v1/consult", json={"question": "q1"}),
                client.post("/api/v1/consult", json={"question": "q2"}),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            assert max_active == 1

@pytest.mark.asyncio
async def test_fastapi_service_returns_503_actionable_message_when_vllm_offline(tmp_path: Path) -> None:
    class _DownModel(_ScriptedModel):
        async def __call__(self, *a, **kw):
            raise ConnectionRefusedError("Connection refused 127.0.0.1:8000")

    app = create_consultant_app(
        db_path=tmp_path / "svc2.db", work_dir=tmp_path / "work2", index_dir=tmp_path / "idx2",
        config=resolve_backend_config(backend="vllm", env_path=tmp_path / "empty.env"),
        model_factory=lambda _c: _DownModel([]),
        embedding_model=_make_fake_embed(),
        use_local_embedding_reme=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/api/v1/consult", json={"question": "test"})
            assert r.status_code == 503
            assert "serve_vllm.sh" in r.json()["detail"]

def test_cli_parser_supports_all_subcommands_and_backend_flags() -> None:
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
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -k "fastapi_service or cli_parser" -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `code/final_project/consultant/service.py` and `code/final_project/consultant/cli.py`**

Implement:
- `service.py`: builds FastAPI via `create_app(..., enable_channel_worker=False, enable_scheduler=False, allowed_stdio_commands=[])`, adds Pydantic request/response models (ignoring unknown fields / never accepting host `out_dir`), manages per-app `ConsultationStore`, `ConsultantMemoryManager`, `CourseIndexer`, `asyncio.Semaphore(1)` for local backend, background task registry + per-session `asyncio.Queue` event history for SSE `/events`, wraps connection errors (`httpx.ConnectError`, `ConnectionRefusedError`, `openai.APIConnectionError`) into HTTP `503` with `format_local_backend_error`, and cleanly shuts down background tasks & ReMe on lifespan exit.
- `cli.py`: implements `index`, `probe` (delegating to `probe_vllm` helper logic or HTTP `/v1/models` + tiny tool call check), `consult`, `blueprint`, `console` (`asyncio.run(launch_console(agent))` when supported / interactive readline fallback), and `serve` (`uvicorn.run(...)`).

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest code/final_project/tests/test_final_offline.py -v`
Expected: `19 passed`

- [ ] **Step 5: Commit and push**

```bash
git add code/final_project/consultant/service.py code/final_project/consultant/cli.py code/final_project/tests/test_final_offline.py
git commit -m "feat(final-project): add FastAPI create_app service and multi-command CLI"
git push origin main
```

---

### Task 7: Local Serving Scripts (`vLLM` + **2B** `llama-server` GGUF Fallback), `.venv-vllm` Setup & Real Live End-to-End Verification

**Files:**
- Create: `code/final_project/scripts/install_vllm.sh` (`chmod +x`)
- Create: `code/final_project/scripts/serve_vllm.sh` (`chmod +x`)
- Create: `code/final_project/scripts/serve_llama_gguf.sh` (`chmod +x`)
- Create: `code/final_project/scripts/probe_vllm.py`
- Create: `code/final_project/tests/test_final_live.py`

**Interfaces:**
- Consumes: `final_project.consultant.{config, pipeline, service}`, `httpx`, `openai` (for probe), isolated `.venv-vllm`
- Produces:
  - `install_vllm.sh`: checks `nvidia-smi`, free disk space (`>= 25 GiB`), creates isolated `.venv-vllm` via `uv venv --python 3.12 .venv-vllm`, installs `vllm` + `hf-transfer`/`huggingface_hub`, verifies `.venv` (`agentscope==2.0.13`) is untouched.
  - `serve_vllm.sh [e4b|e2b]`: checks `.venv-vllm`, free disk space, exports `HF_HUB_DISABLE_XET=1`, launches `vllm serve` on `127.0.0.1:8000` with `--limit-mm-per-prompt '{"image":0,"audio":0}'`, `--enforce-eager`, `--max-model-len ${VLLM_MAX_MODEL_LEN:-8192}`, `--gpu-memory-utilization ${VLLM_GPU_MEM_UTIL:-0.85}`, `--cpu-offload-gb` (`5` for `e4b`, `2` for `e2b`), `--enable-prefix-caching`, `--enable-auto-tool-choice`, `--tool-call-parser gemma4`, `--reasoning-parser gemma4` (all tunable via env vars).
  - `serve_llama_gguf.sh [e4b|e2b]`: **2B** fallback script — downloads official `google/gemma-4-E4B-it-qat-q4_0-gguf` (`gemma-4-E4B_q4_0-it.gguf`, 4.80 GiB) or `E2B` (3.12 GiB) via `hf` CLI into `~/.cache/huggingface/gemma4-gguf/` and launches `llama-server` (detecting or installing prebuilt CUDA release under `.venv-vllm/llama-cpp/`) on `127.0.0.1:8000` with `--jinja`, `-c 8192`, `-ngl 99`, `--host 127.0.0.1`, `--port 8000`.
  - `probe_vllm.py`: probes `GET /v1/models`, runs a plain completion + tool-call completion + reasoning-content inspection, reports tok/s, latency, tool-call parse pass/fail, and current `nvidia-smi` VRAM usage as structured JSON + readable summary.
  - `test_final_live.py`: live tests parameterized / switchable by `CONSULTANT_TEST_BACKEND` (`vllm` or `deepseek`), covering:
    1. `test_live_fast_consult_grounded_citations`
    2. `test_live_deep_blueprint_server_monitoring_agent` (the user's exact use case: *"Tôi muốn làm một AI Agent kết nối và theo dõi server của tôi bằng kiến thức khóa học này"* — asserts `BLUEPRINT.md` cites real course chapters AND exported standalone `agent.py`/`tools.py`/`test_offline.py` pass `verify_blueprint` with `bwrap`!)

- [ ] **Step 1: Write `install_vllm.sh`, `serve_vllm.sh`, `serve_llama_gguf.sh`, `probe_vllm.py`, and `test_final_live.py`**

Create all 4 scripts (marking `.sh` files executable) and `test_final_live.py` with clean skip guards when neither local server nor `DEEPSEEK_API_KEY` is active for the chosen backend. Add an offline syntax check test in `test_final_offline.py` verifying `bash -n` on all 3 shell scripts and `probe_vllm.py --help`.

- [ ] **Step 2: Run offline syntax check & install `.venv-vllm` on this host**

Run:
```bash
uv run pytest code/final_project/tests/test_final_offline.py -v
bash code/final_project/scripts/install_vllm.sh
uv run python -c "import agentscope; assert agentscope.__version__ == '2.0.13'; print('repo .venv intact')"
```
Expected: Offline suite passes, `.venv-vllm/bin/vllm --version` succeeds, and repo `.venv` remains on `agentscope==2.0.13`.

- [ ] **Step 3: Boot-test local Gemma 4 (`vLLM` first, then **2B** fallback `llama-server` GGUF if `vLLM` hits an 8 GB VRAM wall) and record measured benchmarks**

1. Start `serve_vllm.sh e4b` in background (with timeout watch); run `uv run python code/final_project/scripts/probe_vllm.py --base-url http://127.0.0.1:8000/v1`.
2. Record exact result (startup success/error, VRAM MiB, tok/s, tool-calling pass/fail). If `e4b` fails OOM/engine error or < 3 tok/s, test `serve_vllm.sh e2b`.
3. Per user decision **2B**, if `vLLM` on 8 GB VRAM cannot serve Gemma 4 E4B smoothly for multi-step tool calling, test `serve_llama_gguf.sh e4b` (`4.80 GiB`, 100% GPU VRAM) and run `probe_vllm.py` to verify tool calling, reasoning, VRAM, and tok/s!
4. Run live tests against the verified local Gemma 4 server AND against `--backend deepseek`:
```bash
CONSULTANT_TEST_BACKEND=vllm uv run pytest code/final_project/tests/test_final_live.py -v -s
CONSULTANT_TEST_BACKEND=deepseek uv run pytest code/final_project/tests/test_final_live.py -v -s
```
Stop the background local inference server cleanly after capturing real traces & metrics (leave zero stray daemons!).

- [ ] **Step 4: Commit and push**

```bash
git add code/final_project/scripts/ code/final_project/tests/test_final_live.py code/final_project/tests/test_final_offline.py
git commit -m "feat(final-project): add vLLM/GGUF serving scripts, probe tool, and live verification suite"
git push origin main
```

---

### Task 8: Final Project Production Guides, Captured Traces & Repo-Wide Regression Verification

**Files:**
- Create: `code/final_project/README.md`
- Create: `docs/final_project/architecture.md`
- Create: `docs/final_project/vllm-gemma4-guide.md`
- Modify: `README.md` (add Final Project section after the 10-chapter roadmap + updated offline regression command)
- Modify: `code/README.md` (add Final Project run & test commands)

**Interfaces:**
- Consumes: real measured VRAM / tok/s / tool-call probe metrics and captured live traces from Task 7 (both Local Gemma 4 and DeepSeek Cloud)
- Produces: complete Vietnamese documentation matching the textbook's clarity and zero-handwaving standard

- [ ] **Step 1: Write `code/final_project/README.md`, `docs/final_project/vllm-gemma4-guide.md`, and `docs/final_project/architecture.md`**

Include:
- `docs/final_project/vllm-gemma4-guide.md`: exact step-by-step installation (`.venv-vllm`), RTX 3070 8 GB VRAM math (`w4a16-ct` 10.72/7.75 GiB vs `q4_0-gguf` 4.80 GiB), real benchmark table captured in Task 7 (`vLLM e4b`, `vLLM e2b`, **2B** `llama-server` GGUF `e4b`, and `DeepSeek Cloud`), exact flags (`--limit-mm-per-prompt`, `--tool-call-parser gemma4`, `--reasoning-parser gemma4`, `--cpu-offload-gb`), 1-line backend switch to DeepSeek, and troubleshooting matrix.
- `docs/final_project/architecture.md`: complete Vietnamese capstone guide showing how Ch 1–10 interlock in Hướng B, why 4-step linear `SOPEngine` + Deterministic Grounding + 0-LLM ReMe + 2-layer `bwrap` Standalone Verification makes a 4B local model reliable, REAL captured trace walkthrough of the *"Server Monitoring Agent"* consultation (comparing local Gemma 4 vs DeepSeek), and production deployment checklist (`/healthz`, `X-User-ID`, `Semaphore(1)`, SQLite WAL, `bwrap`).
- `code/final_project/README.md`: quickstart CLI + FastAPI + curl + pytest commands.

- [ ] **Step 2: Update `README.md` and `code/README.md`**

Add a clean **Final Project — AI-Agent Consultant** section linking to `docs/final_project/architecture.md`, `docs/final_project/vllm-gemma4-guide.md`, and `code/final_project/README.md`, and ensure the repo-wide offline pytest command includes `code/final_project/tests/test_final_offline.py`.

- [ ] **Step 3: Run full repo-wide offline regression verification**

Run:
```bash
uv run pytest code/shared/tests/ code/chapter*/tests/test_*_offline.py code/final_project/tests/test_final_offline.py -k "not test_live_deepseek_smoke" -v
git status
```
Expected: ALL tests pass (`150+ passed, 1 deselected`, 0 warnings), no untracked `.venv-vllm/`, `outputs/`, `*.db*`, or `.env` staged.

- [ ] **Step 4: Commit and push**

```bash
git add README.md code/README.md code/final_project/README.md docs/final_project/
git commit -m "docs(final-project): add architecture guide, vLLM Gemma 4 guide, and repo index"
git push origin main
```
