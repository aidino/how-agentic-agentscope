# `how-agentic-agentscope` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Biên soạn hoàn chỉnh bộ giáo trình tiếng Việt gồm 10 chương (`docs/`) kết hợp mã nguồn thực hành chạy kiểm thử thật (`code/chapter01..10/`) hợp nhất nguyên lý bản chất từ `datawhalechina/how-agentic` với hệ sinh thái production **AgentScope 2.0.13 + AgentScope Open Stack** (`ReMe`, `OpenJudge`, `Trinity-RFT`, `TuFT`, `AgentTeams`).

**Architecture:** Một repository chuẩn hóa trên Python 3.12 (`uv`) với một `pyproject.toml` gốc chia `optional-dependencies` theo nhóm chương, lớp `code/shared/` tối giản (chỉ tải `DeepSeekChatModel`, local `EmbeddingModelBase`, và bộ trích `TraceSummary` — tuyệt đối không bọc lại API lõi của AgentScope), và 10 chương độc lập triển khai theo khuôn mẫu Phương án 1 (*Nguyên lý bản chất → Cầu nối & mổ xẻ AgentScope 2.0.13 → Code thực hành AgentScope-native → Phân tích Trace thật → Production & Câu hỏi tư duy*). Phần 1 (Ch 1–4) tiến hóa liên tục dự án *Travel Assistant*; Phần 2 (Ch 5–10) triển khai 6 mini-project chuyên đề đã thích nghi để chạy thật trên `DEEPSEEK_API_KEY`, RTX 3070 8 GB và `/usr/bin/bwrap` (không cần Docker).

**Tech Stack:** Python 3.12, `uv`, `agentscope==2.0.13`, `agentscope[vdb-zvec,rag,memory-reme,service,storage-sql]`, `reme-ai`, `py-openjudge`, `mcp`, `aiosqlite`, `httpx`, `tiktoken`, `pytest`, `pytest-asyncio`, local embedding (`fastembed` hoặc `sentence-transformers`), Linux `/usr/bin/bwrap`.

**Spec:** [docs/superpowers/specs/2026-12-29-how-agentic-agentscope-design.md](../specs/2026-12-29-how-agentic-agentscope-design.md)

## Global Constraints

- Bắt buộc ghim `agentscope==2.0.13` (không tự ý hạ/nâng phiên bản nếu chưa có xác nhận).
- Chuẩn hóa môi trường tại **Python `>=3.12,<3.13`** quản lý bằng **`uv`** (giao điểm tương thích của AgentScope 2.0.13 + Open Stack).
- LLM API duy nhất có sẵn là `DEEPSEEK_API_KEY` trong `.env` (text-only, không có vision/image/video hay embedding endpoint); dùng `DeepSeekChatModel` + `DeepSeekCredential` native của AgentScope 2.0.13.
- Embedding cho Ch 4, 5, 7 chạy cục bộ trên CPU/RTX 3070 8 GB qua subclass của `EmbeddingModelBase` (hoặc local OpenAI-compatible HTTP shim trong `code/shared/` nếu `reme-ai` yêu cầu `/v1/embeddings`).
- Phần cứng cục bộ: RTX 3070 8 GB VRAM, Linux có `/usr/bin/bwrap` hoạt động, **không có Docker daemon**.
- Không cài `trinity-rft` (PyTorch/vLLM/Ray) vào môi trường chính; Ch 8 kiểm chứng cấu hình `trinity-rft==0.6.0` bằng schema validator nhẹ cục bộ.
- `code/shared/` chỉ chứa helper mỏng (`config.py`, `embeddings.py`, `trace_view.py`), tuyệt đối **không bọc lại** `Agent`, `Toolkit`, `MiddlewareBase`, `TeamPipeline`, `SOPEngine`, `WorkspaceBase`. Để không đè module chuẩn `code` của Python stdlib (`code.InteractiveConsole`), `pyproject.toml` cấu hình `package-dir` / `pythonpath = ["code"]` nên mọi import đều viết là `from shared...` và `from chapterNN...` (không tạo `code/__init__.py`).
- Mỗi chương dài ~400–650 dòng tiếng Việt dễ hiểu, giữ nguyên thuật ngữ kỹ thuật tiếng Anh chuẩn kèm giải thích lần đầu, theo đúng khuôn mẫu 7 mục của Phương án 1, và đọc đối chiếu chương tương ứng trên `https://github.com/datawhalechina/how-agentic` (`main`) trước khi viết.
- Kiểm thử mỗi chương gồm: bộ unit/deterministic tests offline + **2–4 kịch bản đối chiếu live DeepSeek** (gọn token, thu trace thật đưa vào tài liệu).
- Không bao giờ commit `.env`, API key, `.venv`, hay `resources/` (`how-agentic-resources-2026.12.03-r2.zip`).
- Quy trình cuốn chiếu liên tục (`1-B`): xong mỗi Task (Foundation và từng chương Ch 1 → Ch 10) phải pass toàn bộ test offline + live smoke rồi `git commit` và **`git push origin main` ngay lập tức**.
- Thứ tự dự phòng khi xung đột ràng buộc: giữ cứng `agentscope==2.0.13` → ưu tiên 1 `pyproject.toml` (chỉ tách venv chương nếu xung đột không giải được) → dùng local HTTP embedding shim nếu `reme-ai` cần → `BubblewrapWorkspace` fallback `LocalWorkspace` → fallback primitive native AgentScope nếu thư viện Open Stack không tương thích.

## Review Focus

1. **Thiếu/rỗng `DEEPSEEK_API_KEY` hoặc `.env` hỏng:** Chạy code live khi thiếu key phải báo lỗi tiếng Việt rõ ràng (không lộ key, không traceback mơ hồ), đồng thời toàn bộ test offline vẫn chạy pass mà không cần key → kiểm chứng bởi `code/shared/tests/test_shared.py::test_missing_deepseek_key_raises_clear_error` (Task 1).
2. **Tham số tool sai schema hoặc output tool quá lớn/lỗi runtime:** `ParamsBase` + `ToolMiddlewareBase` phải bắt lỗi và trả gợi ý khôi phục cho model thay vì làm sập vòng lặp; `Offloader` phải nén/tách tool output khổng lồ và cho đọc lại → kiểm chứng bởi `code/chapter02/tests/test_ch02_offline.py::test_malformed_tool_input_and_error_recovery` (Task 3) và `code/chapter03/tests/test_ch03_offline.py::test_oversized_tool_output_offload_and_readback` (Task 4).
3. **Tiếng Việt có dấu UTF-8 xuyên suốt Embedding, RAG, Memory và SQLite Checkpoint:** Văn bản và truy vấn tiếng Việt có dấu phải đi qua `LocalEmbeddingModel`, `ApproxTokenChunker`, `ZvecStore`, `ReMeMiddleware` và `AgentState` SQLite mà không lỗi mã hóa hay mất điểm tương đồng → kiểm chứng bởi `test_local_embedding_vietnamese_similarity` (Task 1), `test_vietnamese_rag_roundtrip` (Task 5), `test_sqlite_checkpoint_vietnamese_roundtrip` (Task 11).
4. **Lệch phiên bản `agentscope==2.0.13`, xung đột Open Stack (`reme-ai`/`py-openjudge`) hoặc máy khác không có `bwrap`:** Ghim kiểm tra phiên bản trong test nền, cung cấp local embedding HTTP shim cho `reme-ai` nếu cần, và kiểm thử fallback `BubblewrapWorkspace` → `LocalWorkspace` → kiểm chứng bởi `test_agentscope_version_pinned` (Task 1), `test_reme_memory_offline_or_local_shim` (Task 6), `test_bubblewrap_and_local_fallback` (Task 11).
5. **Vòng lặp Agent vô hạn, vượt ngân sách token hoặc hành động vật lý/shell nguy hiểm:** `ReActConfig(max_iters=...)`, `ReplyBudgetControlMiddleware` và `PermissionEngine` phải chặn/dừng quyết định trước khi thực thi → kiểm chứng bởi `test_robot_permission_blocks_unsafe_action` (Task 10) và `test_budget_middleware_stops_runaway_reply` (Task 11).

---

## File Structure Overview

- **Root & Guides (Task 1):** `.gitignore`, `.python-version`, `pyproject.toml`, `.env.example`, `README.md`, `docs/guide/setup.md`, `docs/guide/agentscope-stack-map.md`, `code/README.md`, `code/shared/{__init__.py,config.py,embeddings.py,trace_view.py}`, `code/shared/tests/test_shared.py`.
- **Part 1 — Fundamentals (Tasks 2–5):** `docs/part01/chapter01.md`..`chapter04.md` và `code/chapter01/`..`code/chapter04/` (mỗi chương có `README.md`, `data/`, `travel_assistant/`, các script thí nghiệm `N-k_*.py`, và `tests/test_chNN_offline.py` + `tests/test_chNN_live.py`).
- **Part 2 — Specialized & Production Stack (Tasks 6–11):** `docs/part02/introduction.md`, `docs/part02/chapter05.md`..`chapter10.md` và `code/chapter05/`..`code/chapter10/` (mỗi chương có `README.md`, `data/`, mini-project chính, các lab thích nghi, và `tests/test_chNN_offline.py` + `tests/test_chNN_live.py`).

---

### Task 1: Foundation — Môi trường, Shared Helpers, Guides & DeepSeek Smoke Test

**Files:**
- Modify: `.gitignore`
- Modify: `README.md`
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `docs/guide/setup.md`
- Create: `docs/guide/agentscope-stack-map.md`
- Create: `code/README.md`
- Create: `code/shared/__init__.py`
- Create: `code/shared/config.py`
- Create: `code/shared/embeddings.py`
- Create: `code/shared/trace_view.py`
- Test: `code/shared/tests/test_shared.py`

**Interfaces:**
- Consumes: `.env` (`DEEPSEEK_API_KEY`), `agentscope==2.0.13` (`Agent`, `DeepSeekChatModel`, `DeepSeekCredential`, `EmbeddingModelBase`, `EmbeddingResponse`, `EmbeddingUsage`, `Msg`, `EventBase`).
- Produces:
  - `shared.config` (`code/shared/config.py`):
    - `has_deepseek_api_key(env_path: Path | None = None) -> bool`
    - `load_deepseek_credential(env_path: Path | None = None) -> DeepSeekCredential`
    - `create_deepseek_model(model: str = "deepseek-chat", *, temperature: float | None = None, thinking_enable: bool | None = None, max_tokens: int | None = None, env_path: Path | None = None) -> DeepSeekChatModel`
  - `shared.embeddings` (`code/shared/embeddings.py`):
    - `class LocalEmbeddingModel(EmbeddingModelBase[str])` với `dimensions: int`, `async def _call_api(self, inputs: list[Any], **kwargs: Any) -> EmbeddingResponse`
    - `start_local_embedding_server(model: LocalEmbeddingModel | None = None) -> tuple[str, Callable[[], None]]` (chỉ bật khi Open Stack như `reme-ai` cần HTTP `/v1/embeddings`)
  - `shared.trace_view` (`code/shared/trace_view.py`):
    - `@dataclass class TraceSummary(turns: int, tool_calls: list[str], input_tokens: int, output_tokens: int, cache_hit_tokens: int, cache_miss_tokens: int, elapsed_ms: float, final_text: str, events: list[str])`
    - `async def collect_agent_trace(agent: Agent, user_msg: Msg, *, verbose: bool = False) -> TraceSummary`
    - `def format_trace_markdown(summary: TraceSummary, title: str = "Trace") -> str`

- [ ] **Step 1: Khởi tạo cấu hình dự án, `.gitignore` và cài đặt môi trường `uv` Python 3.12**

Cập nhật `.gitignore` để bỏ qua `resources/` (tránh đẩy file zip 49 MB), `.pytest_cache/`, `code/**/.tmp/`, `code/**/outputs/`, `*.db`. Tạo `.python-version` (`3.12`), `.env.example` (chỉ có placeholder `DEEPSEEK_API_KEY=your_deepseek_api_key_here`), và `pyproject.toml` ghim `requires-python = ">=3.12,<3.13"`, cấu hình `tool.setuptools.packages.find` (`where = ["code"]`) + `[tool.pytest.ini_options] pythonpath = ["code"]` (để `import shared` / `import chapter01` hoạt động mà không đè stdlib `code`), ghim `agentscope==2.0.13` trong core deps cùng các optional extras `rag` (`agentscope[vdb-zvec,rag]`, local embedding lib đã kiểm chứng trên Python 3.12 — ưu tiên `fastembed` hoặc fallback `sentence-transformers`), `memory` (`agentscope[memory-reme]`, `py-openjudge`), `rl` (`py-openjudge`, `pyyaml`), `infra` (`agentscope[service,storage-sql]`, `aiosqlite`, `httpx`), và `dev` (`pytest`, `pytest-asyncio`).

Run: `uv sync --python 3.12 --extra dev --extra rag`
Expected: `uv` tạo `.venv` trên Python 3.12 thành công và `uv run python -c "import agentscope, code; assert agentscope.__version__ == '2.0.13' and hasattr(code, 'InteractiveConsole')"` thoát mã 0.

- [ ] **Step 2: Viết failing unit tests cho `code/shared/`**

Tạo `code/shared/tests/test_shared.py`:
```python
import code as stdlib_code
import pytest
import agentscope
from shared.config import load_deepseek_credential, has_deepseek_api_key
from shared.embeddings import LocalEmbeddingModel
from shared.trace_view import TraceSummary, format_trace_markdown

def test_agentscope_version_pinned():
    assert agentscope.__version__ == "2.0.13"
    assert hasattr(stdlib_code, "InteractiveConsole")

def test_missing_deepseek_key_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    assert has_deepseek_api_key(env_path=empty_env) is False
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load_deepseek_credential(env_path=empty_env)

@pytest.mark.asyncio
async def test_local_embedding_vietnamese_similarity():
    emb = LocalEmbeddingModel()
    resp = await emb(["du lịch Đà Lạt mùa thu", "kinh nghiệm đi Đà Lạt", "bộ nhớ đệm CPU L1"])
    assert len(resp.embeddings) == 3
    assert len(resp.embeddings[0]) == emb.dimensions
    # cosine similarity(v0, v1) > cosine similarity(v0, v2)
    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return dot / (na * nb)
    assert cos(resp.embeddings[0], resp.embeddings[1]) > cos(resp.embeddings[0], resp.embeddings[2])

def test_format_trace_markdown_includes_metrics():
    s = TraceSummary(2, ["search_flights"], 120, 45, 80, 40, 512.3, "Xong", ["reply_start", "reply_end"])
    md = format_trace_markdown(s, title="Demo")
    assert "search_flights" in md and "80" in md and "120" in md
```

- [ ] **Step 3: Chạy test xác nhận FAIL**

Run: `uv run pytest code/shared/tests/test_shared.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'code.shared'` hoặc chưa tồn tại module).

- [ ] **Step 4: Cài đặt `code/shared/{__init__.py,config.py,embeddings.py,trace_view.py}`**

Kiểm tra trực tiếp chữ ký `DeepSeekChatModel`, `DeepSeekCredential`, `EmbeddingModelBase`, `EmbeddingResponse`, `EventBase` trên `.venv` trước khi code.
- `code/shared/config.py`: Cài đặt `has_deepseek_api_key`, `load_deepseek_credential`, `create_deepseek_model` (tải `.env` từ root repo bằng `python-dotenv`, kiểm tra key không rỗng, báo lỗi tiếng Việt rõ ràng hướng dẫn cấu hình `.env` nếu thiếu).
- `code/shared/embeddings.py`: Cài đặt `LocalEmbeddingModel(EmbeddingModelBase[str])` dùng model đa ngữ nhẹ hỗ trợ tốt tiếng Việt (ví dụ `intfloat/multilingual-e5-small` qua `fastembed` hoặc `sentence-transformers` tùy thư viện cài sạch nhất ở Step 1) + `start_local_embedding_server` (HTTP server `localhost` tối giản chuẩn `/v1/embeddings` phục vụ Open Stack nếu cần).
- `code/shared/trace_view.py`: Cài đặt `TraceSummary`, `collect_agent_trace` (duyệt `agent.reply_stream(user_msg, yield_final_msg=True)`, gom `ModelCallEndEvent` usage kể cả `prompt_cache_hit_tokens` nếu có, tên tool calls, thời gian chạy và văn bản cuối), và `format_trace_markdown`.

- [ ] **Step 5: Chạy unit test offline và live DeepSeek smoke test**

Thêm `test_live_deepseek_smoke` trong `code/shared/tests/test_shared.py` (gọi `create_deepseek_model()` qua một `Agent` tối giản và kiểm tra `collect_agent_trace` trả về `final_text` khác rỗng & `input_tokens > 0`; đồng thời kiểm tra `deepseek-reasoner` có khả dụng với key hiện tại không và ghi nhận kết quả).

Run: `uv run pytest code/shared/tests/test_shared.py -v`
Expected: Toàn bộ offline + live smoke test PASS.

- [ ] **Step 6: Viết tài liệu nền (`README.md`, `docs/guide/setup.md`, `docs/guide/agentscope-stack-map.md`, `code/README.md`)**

- `README.md`: Tổng quan mục tiêu giáo trình, bảng lộ trình 10 chương kèm cột trạng thái (khởi tạo ⬜ cho Ch 1–10), hướng dẫn chạy nhanh bằng `uv`.
- `docs/guide/setup.md`: Cài `uv`, Python 3.12, `.env`, cách tải local embedding, kiểm tra `/usr/bin/bwrap`, cách chạy test offline vs live.
- `docs/guide/agentscope-stack-map.md`: Bản đồ kiến trúc đầy đủ 10 chương ↔ AgentScope 2.0.13 + Open Stack (`ReMe`, `OpenJudge`, `Trinity-RFT`, `TuFT`, `AgentTeams`, `Agent Service`).
- `code/README.md`: Cấu trúc `code/shared/` và bảng lệnh chạy từng chương.

- [ ] **Step 7: Kiểm tra sạch git, Commit và Push ngay**

Run: `git status --short && git add .gitignore .python-version pyproject.toml uv.lock .env.example README.md docs/ code/ && git diff --cached --stat`
Expected: Không có `.env`, không có `resources/`, không có `.venv`.

Run:
```bash
git commit -m "chore(foundation): setup Python 3.12 uv workspace, AgentScope 2.0.13 shared helpers, and curriculum guides"
git push origin main
```
Expected: Push lên `origin/main` thành công.

---

### Task 2: Chapter 1 — Nhận thức về Agent (`travel_assistant` v1 + Event-Driven Agent Loop)

**Files:**
- Create: `code/chapter01/README.md`
- Create: `code/chapter01/data/preferences.md`
- Create: `code/chapter01/data/constraints.md`
- Create: `code/chapter01/travel_assistant/__init__.py`
- Create: `code/chapter01/travel_assistant/tools.py`
- Create: `code/chapter01/travel_assistant/main.py`
- Create: `code/chapter01/trace_inspector.py`
- Create: `docs/part01/chapter01.md`
- Modify: `README.md` (đánh dấu Ch 1 ✅)
- Test: `code/chapter01/tests/test_ch01_offline.py`
- Test: `code/chapter01/tests/test_ch01_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.{collect_agent_trace, format_trace_markdown}`.
- Produces:
  - `chapter01.travel_assistant.tools`: `build_travel_toolkit(data_dir: Path) -> Toolkit` (gồm các `FunctionTool` đọc tài liệu sở thích/ràng buộc, tra chuyến bay/khách sạn giả lập, tính dự toán chi phí).
  - `chapter01.travel_assistant.main`: `create_travel_agent(*, data_dir: Path | None = None, max_iters: int = 8) -> Agent`, `async def run_trip_request(prompt: str, *, data_dir: Path | None = None) -> TraceSummary`.

- [ ] **Step 1: Đối chiếu tài liệu gốc `how-agentic` Chương 1**

Đọc `docs/zh/part01/chapter01.md` và `code/chapter01/README.md` trên `datawhalechina/how-agentic` (`main`) để đảm bảo bao phủ đủ 6 trụ cột lý thuyết: Agent–Environment, Perceive–Think–Act Loop, Context & Decision, Travel Assistant từ đầu, Workflow vs Agent, từ Loop đến hệ thống Agent.

- [ ] **Step 2: Viết failing offline tests cho Chương 1**

Tạo `code/chapter01/tests/test_ch01_offline.py`:
```python
import pytest
from pathlib import Path
from chapter01.travel_assistant.tools import build_travel_toolkit

@pytest.mark.asyncio
async def test_travel_toolkit_reads_preferences_and_calculates_budget():
    data_dir = Path("code/chapter01/data")
    toolkit = build_travel_toolkit(data_dir)
    tool_names = set(toolkit.tools.keys()) if hasattr(toolkit, "tools") else {t.name for t in toolkit.list_tools()}
    assert {"read_travel_doc", "search_stays", "estimate_budget"}.issubset(tool_names)
```
(Kiểm tra tên method thật của `Toolkit` trong `agentscope==2.0.13` và test thêm trường hợp `read_travel_doc` chống path traversal / file không tồn tại trả thông báo lỗi rõ ràng.)

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter01/tests/test_ch01_offline.py -v`
Expected: FAIL (chưa có module).

- [ ] **Step 4: Cài đặt `code/chapter01/data/*`, `travel_assistant/{tools.py,main.py}` và `trace_inspector.py`**

- Dữ liệu tiếng Việt gọn nhẹ (`preferences.md`, `constraints.md`) cho chuyến đi Đà Lạt 3 ngày 2 đêm.
- `tools.py`: Tạo các tool rõ ràng bằng `FunctionTool` / `ToolBase` của AgentScope 2.0.13 (`read_travel_doc`, `search_stays`, `estimate_budget`) + `build_travel_toolkit`.
- `main.py`: Tạo trực tiếp `Agent(name="TravelAssistant", system_prompt=..., model=create_deepseek_model(), toolkit=..., react_config=ReActConfig(max_iters=max_iters))`, hỗ trợ CLI `--console` gọi `launch_console(agent)` và chế độ chạy tự động `run_trip_request`.
- `trace_inspector.py`: Script chạy và in từng sự kiện `EventBase` (`ReplyStartEvent`, `ModelCallStartEvent`, `ToolCallStartEvent`, `ToolResultEndEvent`, `ReplyEndEvent`) để người học "nhìn xuyên" vào vòng lặp ReAct bên trong AgentScope.

- [ ] **Step 5: Chạy offline test + viết & chạy 2 kịch bản live DeepSeek**

Tạo `code/chapter01/tests/test_ch01_live.py` chạy 2 kịch bản:
1. Lập lịch trình 3 ngày tuân thủ `preferences.md` và `constraints.md` (xác nhận agent tự gọi `read_travel_doc` + `search_stays` + `estimate_budget` trong nhiều lượt và tổng chi phí nằm trong ngân sách).
2. So sánh Workflow cố định vs Agent tự chủ khi yêu cầu bị đổi điều kiện giữa chừng (xác nhận Agent tự thích ứng số bước gọi tool).

Run: `uv run pytest code/chapter01/tests/ -v -s`
Expected: Toàn bộ offline & live tests PASS; lưu lại số liệu trace thật để đưa vào giáo trình.

- [ ] **Step 6: Biên soạn `docs/part01/chapter01.md`, `code/chapter01/README.md` và cập nhật `README.md`**

Viết `docs/part01/chapter01.md` (~450–600 dòng) đủ 7 phần theo Phương án 1, kèm sơ đồ Mermaid vòng lặp Perceive–Think–Act & Event stream, bảng đối chiếu *Tự viết Agent Loop ↔ AgentScope 2.0.13 (`Agent`, `ReActConfig`, `Toolkit`, `EventBase`, `AgentState`)*, phân tích trace thật vừa thu được ở Step 5, Production checklist và câu hỏi tư duy. Đánh dấu Ch 1 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 1 ngay lập tức**

Run:
```bash
git status --short
git add docs/part01/chapter01.md code/chapter01/ README.md
git commit -m "feat(chapter01): author Chapter 1 on Agent fundamentals and Travel Assistant v1 with AgentScope 2.0.13"
git push origin main
```
Expected: Push lên `origin/main` thành công.

---

### Task 3: Chapter 2 — Công cụ & Thực thi (`travel_assistant` v2 + Harness, MCP, Skills, ToolGroup, HITL)

**Files:**
- Create: `code/chapter02/README.md`
- Create: `code/chapter02/data/skills/vietnam-itinerary/SKILL.md`
- Create: `code/chapter02/data/skills/budget-audit/SKILL.md`
- Create: `code/chapter02/mcp_weather_server.py` (local StdIO MCP server chuẩn `mcp` Python SDK)
- Create: `code/chapter02/travel_assistant/{__init__.py,harness.py,main.py}`
- Create: `code/chapter02/labs/lab2_1_validation.py`
- Create: `code/chapter02/labs/lab2_2_error_recovery.py`
- Create: `code/chapter02/labs/lab2_3_mcp_connection.py`
- Create: `code/chapter02/labs/lab2_4_skill_adoption.py`
- Create: `code/chapter02/labs/lab2_5_tool_visibility.py`
- Create: `docs/part01/chapter02.md`
- Modify: `README.md` (đánh dấu Ch 2 ✅)
- Test: `code/chapter02/tests/test_ch02_offline.py`
- Test: `code/chapter02/tests/test_ch02_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`, dữ liệu du lịch từ `code/chapter01/data/` (hoặc bản nâng cấp tại `code/chapter02/data/`).
- Produces:
  - `chapter02.travel_assistant.harness`:
    - `class RecoveryToolMiddleware(ToolMiddlewareBase)` (bắt exception/validation error và trả `ToolResponse` chuẩn có gợi ý sửa lỗi).
    - `build_harness_toolkit(*, skills_dir: Path, include_groups: bool = True) -> Toolkit`
    - `build_permission_engine(*, auto_approve_readonly: bool = True) -> PermissionEngine`
  - `chapter02.mcp_weather_server`: local StdIO MCP server chạy qua `StdioMCPConfig(command=sys.executable, args=[...])`.

- [ ] **Step 1: Đối chiếu `how-agentic` Chương 2 và xác minh API `ToolBase`, `MCPClient`, `LocalSkillLoader`, `ToolGroup`, `PermissionEngine` trong `agentscope==2.0.13`**

Đọc `docs/zh/part01/chapter02.md` và `code/chapter02/README.md` trên GitHub; kiểm tra trực tiếp chữ ký `ToolMiddlewareBase`, `MCPClient`, `StdioMCPConfig`, `LocalSkillLoader`, `ToolGroup`, `ResetTools`, `PermissionEngine`, `PermissionRule` từ `.venv`.

- [ ] **Step 2: Viết failing offline tests cho Chương 2 (bao gồm Review Focus #2)**

Tạo `code/chapter02/tests/test_ch02_offline.py` gồm:
- `test_malformed_tool_input_and_error_recovery`: gọi tool với tham số sai kiểu/thiếu trường và tool ném runtime exception → `RecoveryToolMiddleware` bắt sạch, trả gợi ý khắc phục cấu trúc rõ ràng, không làm sập loop.
- `test_local_skill_loader_discovers_skills`: `LocalSkillLoader` nạp đúng 2 `SKILL.md` (`vietnam-itinerary`, `budget-audit`).
- `test_tool_group_visibility_toggle`: kích hoạt/ẩn `ToolGroup` làm thay đổi danh sách schema tool gửi cho model.
- `test_permission_engine_blocks_booking_without_confirm`: `PermissionEngine` cho phép tool read-only và yêu cầu xác nhận/từ chối tool đặt vé ghi dữ liệu.
- `test_stdio_mcp_weather_server_handshake`: kết nối `MCPClient` + `StdioMCPConfig` tới `mcp_weather_server.py`, liệt kê và gọi thành công tool thời tiết cục bộ.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter02/tests/test_ch02_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `mcp_weather_server.py`, `skills/`, `travel_assistant/{harness.py,main.py}` và 5 lab (`2-1`..`2-5`)**

Triển khai trực tiếp bằng API native `agentscope==2.0.13` (`ToolBase`/`ParamsBase`, `ToolMiddlewareBase`, `MCPClient` với `trust_annotations=False` minh họa bảo mật mới của 2.0.13, `LocalSkillLoader`, `ToolGroup` + `ResetTools`, `PermissionEngine`).

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek**

Tạo `code/chapter02/tests/test_ch02_live.py` chạy 3 kịch bản đối chiếu:
1. Gọi tool lỗi có kiểm soát → DeepSeek đọc gợi ý từ `RecoveryToolMiddleware` và tự sửa tham số thành công.
2. Kết nối `MCPClient` tới `mcp_weather_server.py` → DeepSeek tra thời tiết Đà Lạt qua MCP và điều chỉnh lịch trình.
3. Nạp `SKILL.md` theo nhu cầu (`LocalSkillLoader`) + so sánh token schema khi dùng `ToolGroup` bật/tắt nhóm công cụ.

Run: `uv run pytest code/chapter02/tests/ -v -s`
Expected: PASS toàn bộ; thu trace thật.

- [ ] **Step 6: Biên soạn `docs/part01/chapter02.md`, `code/chapter02/README.md` và cập nhật `README.md`**

Đầy đủ 7 mục Phương án 1, sơ đồ Mermaid Agent Harness (Validation → Permission/HITL → Execution → Recovery) và luồng MCP + Skill progressive disclosure, phân tích trace thật, cập nhật Ch 2 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 2 ngay lập tức**

Run:
```bash
git status --short
git add docs/part01/chapter02.md code/chapter02/ README.md
git commit -m "feat(chapter02): author Chapter 2 on Tools, Harness, MCP, Skills, and PermissionEngine"
git push origin main
```
Expected: Push thành công.

---

### Task 4: Chapter 3 — Hiểu ngữ cảnh (`travel_assistant` v3 + Budget, Compaction, Offload, Prefix Cache & Routing)

**Files:**
- Create: `code/chapter03/README.md`
- Create: `code/chapter03/data/long_hotel_catalog.txt`
- Create: `code/chapter03/travel_assistant/{__init__.py,context_middleware.py,main.py}`
- Create: `code/chapter03/labs/lab3_1_tokenization.py`
- Create: `code/chapter03/labs/lab3_2_context_recovery.py`
- Create: `code/chapter03/labs/lab3_3_kv_prefix_cache.py`
- Create: `code/chapter03/labs/lab3_4_model_routing.py`
- Create: `docs/part01/chapter03.md`
- Modify: `README.md` (đánh dấu Ch 3 ✅)
- Test: `code/chapter03/tests/test_ch03_offline.py`
- Test: `code/chapter03/tests/test_ch03_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter03.travel_assistant.context_middleware`:
    - `class CacheMetricsMiddleware(MiddlewareBase)` (ghi nhận `input_tokens`, `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `cache_hit_ratio` sau mỗi `on_model_call`).
    - `estimate_tokens(text: str) -> int`
    - `build_context_agent(*, max_input_tokens: int, offload_dir: Path) -> tuple[Agent, CacheMetricsMiddleware]`

- [ ] **Step 1: Đối chiếu `how-agentic` Chương 3 và xác minh `ContextConfig`, `Offloader`, `ReplyBudgetControlMiddleware`, `ModelRouterMiddleware` trong `agentscope==2.0.13`**

Đọc `docs/zh/part01/chapter03.md` và `code/chapter03/README.md`; kiểm tra chữ ký `ContextConfig`, `InjectionConfig`, `Offloader`, `ReplyBudgetControlMiddleware`, `ModelRouterMiddleware`, `ChatUsage` trên `.venv`.

- [ ] **Step 2: Viết failing offline tests cho Chương 3 (bao gồm Review Focus #2)**

Tạo `code/chapter03/tests/test_ch03_offline.py`:
- `test_tokenization_vietnamese_vs_english_ratio`: đo mật độ token tiếng Việt so với tiếng Anh cùng ngữ nghĩa bằng `tiktoken` (`cl100k_base`/`o200k_base`).
- `test_oversized_tool_output_offload_and_readback`: công cụ trả về danh mục khách sạn lớn (> 12 KB) → cơ chế offload ghi ra file tạm trong workspace/offload dir, trả về bản tóm tắt ngắn + đường dẫn/ID đọc lại từng phần, không làm tràn cửa sổ ngữ cảnh.
- `test_prefix_stability_detector`: xác nhận chuỗi prompt giữ nguyên prefix có tỷ lệ trùng tiền tố > 85%, trong khi chèn timestamp động vào đầu system prompt làm tỷ lệ trùng tiền tố tụt về 0%.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter03/tests/test_ch03_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `context_middleware.py`, `travel_assistant/main.py` và 4 lab (`3-1`..`3-4`)**

Cài đặt `CacheMetricsMiddleware` (hook `on_model_call`), cấu hình `ContextConfig` + `compress_context()` + `Offloader`, và `ModelRouterMiddleware` (định tuyến giữa `deepseek-chat` và `deepseek-reasoner` nếu key bật, hoặc fallback giữa 2 cấu hình `deepseek-chat` khác nhau).

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek**

Tạo `code/chapter03/tests/test_ch03_live.py` chạy 3 đối chiếu thật:
1. **Prefix Cache Hit vs Miss trên DeepSeek API:** gửi 2 lượt liên tiếp có tiền tố dài ổn định (> 1,500 tokens) vs đổi timestamp ở đầu system prompt → ghi lại `prompt_cache_hit_tokens` thật từ DeepSeek.
2. **Offload & Compaction:** gọi tool trả catalog dài → agent đọc lại mục cần thiết và nén ngữ cảnh bằng `compress_context()` mà vẫn trả lời đúng ràng buộc ban đầu.
3. **Model Routing (`ModelRouterMiddleware`):** câu hỏi đơn giản đi nhánh nhẹ, bài toán tối ưu lịch trình phức tạp đi nhánh suy luận sâu.

Run: `uv run pytest code/chapter03/tests/ -v -s`
Expected: PASS; ghi nhận số liệu cache hit / token thật.

- [ ] **Step 6: Biên soạn `docs/part01/chapter03.md`, `code/chapter03/README.md` và cập nhật `README.md`**

Viết đủ 7 mục Phương án 1 (tokenization, context budget formula, compaction & offload/read-back, KV cache & prefix cache, bảng đối chiếu AgentScope 2.0.13, phân tích số liệu cache hit thật từ DeepSeek, checklist tối ưu chi phí production). Đánh dấu Ch 3 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 3 ngay lập tức**

Run:
```bash
git status --short
git add docs/part01/chapter03.md code/chapter03/ README.md
git commit -m "feat(chapter03): author Chapter 3 on Context Engineering, Compaction, Offload, and DeepSeek Prefix Cache"
git push origin main
```
Expected: Push thành công.

---

### Task 5: Chapter 4 — Tri thức & Ký ức (`travel_assistant` v4 + `ZvecStore` RAG, Grounding & Cross-Session Memory)

**Files:**
- Create: `code/chapter04/README.md`
- Create: `code/chapter04/data/guides/*.md` (3–4 tài liệu cẩm nang du lịch Đà Lạt/Huế/Hội An tiếng Việt có mốc giá & quy định cụ thể để kiểm chứng grounding)
- Create: `code/chapter04/travel_assistant/{__init__.py,rag_setup.py,main.py}`
- Create: `code/chapter04/labs/lab4_1_hybrid_retrieval.py`
- Create: `code/chapter04/labs/lab4_2_grounded_answers.py`
- Create: `code/chapter04/labs/lab4_3_cross_session_memory.py`
- Create: `docs/part01/chapter04.md`
- Modify: `README.md` (đánh dấu Ch 4 ✅)
- Test: `code/chapter04/tests/test_ch04_offline.py`
- Test: `code/chapter04/tests/test_ch04_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.embeddings.LocalEmbeddingModel`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter04.travel_assistant.rag_setup`:
    - `async def build_travel_knowledge_base(docs_dir: Path, db_dir: Path, embedding_model: LocalEmbeddingModel) -> KnowledgeBase`
    - `def hybrid_rerank(query: str, vector_results: list[VectorSearchResult], *, alpha: float = 0.7) -> list[VectorSearchResult]` (kết hợp dense score từ `ZvecStore` + lexical BM25/keyword overlap).

- [ ] **Step 1: Đối chiếu `how-agentic` Chương 4 và xác minh `KnowledgeBase`, `ZvecStore`, `ApproxTokenChunker`, `RAGMiddleware`, `AgenticMemoryMiddleware` trên `.venv`**

Đọc `docs/zh/part01/chapter04.md` và `code/chapter04/README.md`; kiểm tra trực tiếp chữ ký `ZvecStore`, `TextParser`, `ApproxTokenChunker`, `RAGMiddleware`, `AgenticMemoryMiddleware` trong `agentscope==2.0.13` (đã cài với `--extra rag`).

- [ ] **Step 2: Viết failing offline tests cho Chương 4 (bao gồm Review Focus #3)**

Tạo `code/chapter04/tests/test_ch04_offline.py`:
- `test_vietnamese_rag_roundtrip`: nạp tài liệu tiếng Việt có dấu qua `TextParser` + `ApproxTokenChunker` vào `KnowledgeBase` (`ZvecStore` + `LocalEmbeddingModel`) và truy vấn tiếng Việt trả về đúng chunk chứa thông tin giá vé / giờ mở cửa.
- `test_hybrid_rerank_boosts_exact_entity`: so sánh dense-only vs `hybrid_rerank` trên truy vấn chứa mã/tên riêng cụ thể, xác nhận kết quả chính xác được đẩy lên hạng 1.
- `test_cross_session_memory_store_persistence`: lưu sở thích phiên 1 ra đĩa, khởi tạo mới hoàn toàn phiên 2 và truy hồi đúng sở thích đã lưu.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter04/tests/test_ch04_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `data/guides/`, `rag_setup.py`, `travel_assistant/main.py` và 3 lab (`4-1`..`4-3`)**

Hoàn thiện *Travel Assistant* bản kết thúc Phần 1 tích hợp đồng thời: `Toolkit` + `ContextConfig` + `RAGMiddleware` (`KnowledgeBase`/`ZvecStore`) + cross-session memory (`AgenticMemoryMiddleware` hoặc store bền vững kèm đối chiếu sang `ReMeMiddleware` cho Ch 5).

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek**

Tạo `code/chapter04/tests/test_ch04_live.py`:
1. So sánh **không RAG vs có `RAGMiddleware`** khi hỏi thông tin nội bộ chỉ có trong `data/guides/` (có trích dẫn nguồn — grounded answer).
2. Hỏi một chi tiết không tồn tại trong tài liệu → kiểm tra agent từ chối bịa đặt (abstention/grounding).
3. Hội thoại 2 phiên tách biệt: phiên 1 khai báo dị ứng hải sản & thích khách sạn yên tĩnh; phiên 2 khởi tạo agent mới và hỏi gợi ý ăn tối/lưu trú → agent tự nhớ sở thích xuyên phiên.

Run: `uv run pytest code/chapter04/tests/ -v -s`
Expected: PASS; ghi nhận trace thật.

- [ ] **Step 6: Biên soạn `docs/part01/chapter04.md`, `code/chapter04/README.md` và cập nhật `README.md`**

Viết đầy đủ 7 phần Phương án 1, tổng kết kiến trúc hoàn chỉnh của *Travel Assistant* qua 4 chương Phần 1. Đánh dấu Ch 4 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 4 ngay lập tức**

Run:
```bash
git status --short
git add docs/part01/chapter04.md code/chapter04/ README.md
git commit -m "feat(chapter04): author Chapter 4 on ZvecStore RAG, Grounding, and Cross-Session Memory"
git push origin main
```
Expected: Push thành công.

---

### Task 6: Chapter 5 — Ký ức của Agent (`feya_assistant` + ReMe, OpenJudge & Kiến trúc TuFT)

**Files:**
- Create: `docs/part02/introduction.md`
- Create: `docs/part02/chapter05.md`
- Create: `code/chapter05/README.md`
- Create: `code/chapter05/data/feya_history.json` (tập hội thoại đa phiên có mốc thời gian, thay đổi sở thích và quan hệ thực thể trích gọn/Việt hóa theo phong cách LoCoMo)
- Create: `code/chapter05/feya_assistant/{__init__.py,memory_strategies.py,reme_bridge.py,evaluator.py,main.py}`
- Create: `code/chapter05/configs/tuft_memory_writer.yaml` (cấu hình tham chiếu fine-tuning memory writer nhỏ bằng TuFT)
- Modify: `README.md` (đánh dấu Ch 5 ✅)
- Test: `code/chapter05/tests/test_ch05_offline.py`
- Test: `code/chapter05/tests/test_ch05_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.embeddings.{LocalEmbeddingModel, start_local_embedding_server}`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter05.feya_assistant.memory_strategies`: `TemporalMemoryStore`, `RelationGraphMemory`, `UserProfileMemory`, `SummaryReadbackIndex`.
  - `chapter05.feya_assistant.reme_bridge`: `create_reme_middleware(workspace_dir: Path, ...) -> ReMeMiddleware | AgenticMemoryMiddleware` (áp dụng đúng Fallback Ladder Mục 3.2 nếu `reme-ai` cần local HTTP embedding shim).
  - `chapter05.feya_assistant.evaluator`: `async def evaluate_memory_recall(question: str, expected: str, predicted: str, *, use_openjudge: bool = True) -> dict[str, Any]`.

- [ ] **Step 1: Cài extras `--extra memory` (`agentscope[memory-reme]`, `py-openjudge`), đối chiếu `how-agentic` Ch 5 và kiểm tra API thật của `ReMeMiddleware` & `py-openjudge`**

Run: `uv sync --python 3.12 --extra dev --extra rag --extra memory`
(Nếu có xung đột dependency với `agentscope==2.0.13`, áp dụng Fallback Ladder Mục 3.2 của spec và ghi nhận rõ trong `code/chapter05/README.md`.)
Đọc `docs/zh/part02/chapter05.md` và `code/chapter05/README.md`; kiểm tra chữ ký thật của `ReMeMiddleware`, `reme`, và `openjudge` trong `.venv`.

- [ ] **Step 2: Viết failing offline tests cho Chương 5 (bao gồm Review Focus #4)**

Tạo `code/chapter05/tests/test_ch05_offline.py`:
- `test_temporal_memory_resolves_latest_version`: cùng 1 thực thể đổi địa chỉ/lịch làm việc qua 3 mốc thời gian → truy vấn "hiện tại" trả bản mới nhất, truy vấn theo mốc cũ trả bản lịch sử.
- `test_relation_graph_memory_multihop`: truy hồi 2-hop (người → dự án → công nghệ) trên đồ thị quan hệ A-MEM nhẹ.
- `test_summary_readback_links_to_raw_turn`: tóm tắt lưu kèm `turn_id` cho phép đọc lại nguyên văn bản gốc.
- `test_reme_memory_offline_or_local_shim`: xác nhận cầu nối `reme_bridge` khởi tạo sạch (dùng `ReMeMiddleware` + local embedding shim hoặc fallback có kiểm soát theo Mục 3.2) và ghi/đọc ký ức tiếng Việt.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter05/tests/test_ch05_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `feya_assistant/*`, `data/feya_history.json` và `configs/tuft_memory_writer.yaml`**

Triển khai trợ lý cá nhân *Feya* trên AgentScope 2.0.13 kết hợp **ReMe** (`ReMeMiddleware`), 4 chiến lược cốt lõi (temporal, relation/A-MEM, summary-readback, profile), structured memory writer dùng DeepSeek + cấu hình mẫu **TuFT**, và bộ chấm điểm hồi tưởng bằng **OpenJudge** (`py-openjudge`).

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek + OpenJudge**

Tạo `code/chapter05/tests/test_ch05_live.py`:
1. So sánh trả lời câu hỏi thay đổi theo thời gian (History raw vs Temporal/ReMe).
2. Truy vấn đa bước (multi-hop) với Relation/A-MEM memory.
3. Chấm điểm 3–4 câu trả lời hồi tưởng bằng **OpenJudge** (dùng DeepSeek làm judge model) và ghi bảng điểm thật.

Run: `uv run pytest code/chapter05/tests/ -v -s`
Expected: PASS; ghi nhận trace & điểm OpenJudge thật.

- [ ] **Step 6: Biên soạn `docs/part02/introduction.md`, `docs/part02/chapter05.md`, `code/chapter05/README.md` và cập nhật `README.md`**

`introduction.md` dẫn nhập Phần 2 và hệ sinh thái AgentScope Open Stack. `chapter05.md` viết đủ 7 mục Phương án 1, phân tích sâu ReMe, A-MEM, OpenJudge và kiến trúc TuFT (khi nào cần fine-tune memory writer nhỏ). Đánh dấu Ch 5 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 5 ngay lập tức**

Run:
```bash
git status --short
git add docs/part02/introduction.md docs/part02/chapter05.md code/chapter05/ README.md pyproject.toml uv.lock
git commit -m "feat(chapter05): author Chapter 5 on Agent Memory with ReMe, OpenJudge, and TuFT architecture"
git push origin main
```
Expected: Push thành công.

---

### Task 7: Chapter 6 — Cộng tác Đa Agent (*Tech Editorial & Code Studio* + `TeamPipeline`, `SOP`, `A2AAgent`, `OpenJudge` & `AgentTeams`)

**Files:**
- Create: `docs/part02/chapter06.md`
- Create: `code/chapter06/README.md`
- Create: `code/chapter06/data/briefs/async_rate_limiter.md`
- Create: `code/chapter06/studio/{__init__.py,agents.py,team_workflow.py,sop_workflow.py,critic.py,reconciler.py,main.py}`
- Create: `code/chapter06/labs/lab6_1_team_delegation.py`
- Create: `code/chapter06/labs/lab6_2_subagent_isolation.py`
- Create: `code/chapter06/labs/lab6_3_sop_milestones.py`
- Create: `code/chapter06/labs/lab6_4_reconciliation.py`
- Modify: `README.md` (đánh dấu Ch 6 ✅)
- Test: `code/chapter06/tests/test_ch06_offline.py`
- Test: `code/chapter06/tests/test_ch06_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter06.studio.team_workflow`: `build_editorial_team(workspace_dir: Path) -> TeamPipeline` (Leader: `EditorInChief`; `TeamMember`: `Researcher`, `EngineerWriter`, `Reviewer` với `reset_members=True` chứng minh sub-agent isolation).
  - `chapter06.studio.sop_workflow`: `build_editorial_sop(...) -> SOPEngine` (chạy chuỗi milestone kiểm chứng được: Research → Draft+Code → Review → Finalize).
  - `chapter06.studio.reconciler`: `reconcile_artifacts(doc_path: Path, code_path: Path) -> dict[str, Any]` (kiểm tra đồng bộ giữa tài liệu và đoạn code thực thi được).

- [ ] **Step 1: Đối chiếu `how-agentic` Ch 6 và xác minh `TeamPipeline`, `TeamMember`, `SOP`, `SOPEngine`, `A2AAgent` trên `.venv`**

Đọc `docs/zh/part02/chapter06.md` và `code/chapter06/README.md`; kiểm tra chữ ký thật của `TeamPipeline`, `TeamMember`, `GoalPipeline`, `SOP`, `SOPEngine`, `A2AAgent` trong `agentscope==2.0.13` và đối chiếu kiến trúc `agentscope-ai/AgentTeams`.

- [ ] **Step 2: Viết failing offline tests cho Chương 6**

Tạo `code/chapter06/tests/test_ch06_offline.py`:
- `test_team_pipeline_registers_isolated_members`: xác nhận `TeamPipeline` có đủ `TeamMember`, `reset_members=True` và tool bàn giao (`handoff`).
- `test_reconciler_detects_doc_code_mismatch`: cho 1 file doc ghi tên hàm `limit_calls` nhưng file Python định nghĩa `rate_limit` → `reconcile_artifacts` bắt đúng sai lệch trước khi duyệt xuất bản.
- `test_sop_milestone_gate_blocks_incomplete_step`: milestone chưa đạt điều kiện kiểm chứng không cho nhảy sang bước tiếp theo.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter06/tests/test_ch06_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt dự án *Tech Editorial & Code Studio* (`studio/*`) và 4 lab (`6-1`..`6-4`)**

Xây dựng trọn vẹn trên `TeamPipeline`, `SOPEngine`, `py-openjudge` Critic grader (thay thế vai trò VLM审阅 bằng đánh giá tự động chất lượng bài viết + code chạy được), và bộ đối chiếu `reconciler.py`.

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek**

Tạo `code/chapter06/tests/test_ch06_live.py`:
1. Chạy `TeamPipeline` trọn vòng từ brief `async_rate_limiter.md` → tạo bài viết kỹ thuật + code Python thực thi được + qua chốt kiểm tra `reconcile_artifacts`.
2. So sánh ngữ cảnh cô lập (`reset_members=True`) vs nhồi toàn bộ lịch sử vào 1 agent đơn (so sánh token và độ sạch output).
3. Chạy vòng phản biện với **OpenJudge** Critic: bài nháp cố tình thiếu ví dụ bị đánh điểm thấp → agent sửa theo phản hồi và tăng điểm ở vòng 2.

Run: `uv run pytest code/chapter06/tests/ -v -s`
Expected: PASS; thu trace đa agent thật.

- [ ] **Step 6: Biên soạn `docs/part02/chapter06.md`, `code/chapter06/README.md` và cập nhật `README.md`**

Viết đầy đủ 7 phần Phương án 1, sơ đồ Mermaid *Manager–Workers / TeamPipeline / SOP / AgentTeams*, giải thích vì sao tách ngữ cảnh sub-agent giảm nhiễu & token, khi nào dùng `SOP` vs `TeamPipeline` vs `A2AAgent` vs `AgentTeams`. Đánh dấu Ch 6 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 6 ngay lập tức**

Run:
```bash
git status --short
git add docs/part02/chapter06.md code/chapter06/ README.md
git commit -m "feat(chapter06): author Chapter 6 on Multi-Agent Collaboration with TeamPipeline, SOP, OpenJudge, and AgentTeams"
git push origin main
```
Expected: Push thành công.

---

### Task 8: Chapter 7 — Agent Tự tiến hóa (*Mini Town* + Dynamic `SKILL.md` Evolution, ReMe & OpenJudge Archive)

**Files:**
- Create: `docs/part02/chapter07.md`
- Create: `code/chapter07/README.md`
- Create: `code/chapter07/town/{__init__.py,env.py,scenarios.py}` (môi trường tương tác text/CLI nhẹ *Thị trấn Đèn Lồng — Mini Town* với quy tắc ẩn, luật giao thương/nhiệm vụ có thể kiểm chứng kết quả)
- Create: `code/chapter07/evolution/{__init__.py,skill_evolver.py,program_evolver.py,candidate_archive.py,main.py}`
- Modify: `README.md` (đánh dấu Ch 7 ✅)
- Test: `code/chapter07/tests/test_ch07_offline.py`
- Test: `code/chapter07/tests/test_ch07_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`, `chapter05.feya_assistant.reme_bridge.create_reme_middleware` (tùy chọn cho procedural memory).
- Produces:
  - `chapter07.town.env`: `class MiniTownEnv` (`reset(scenario_id) -> dict`, `step(action: str, params: dict) -> dict`, `evaluate() -> tuple[bool, float, str]`).
  - `chapter07.evolution.candidate_archive`: `class CandidateArchive(archive_dir: Path)` (`record_candidate(version_id, artifact, score, notes)`, `select_best() -> CandidateRecord`, `rollback(version_id)`).
  - `chapter07.evolution.skill_evolver`: `async def evolve_skill_from_failure(trace: TraceSummary, skill_path: Path) -> Path` (sinh/cập nhật `SKILL.md` và nạp nóng qua `LocalSkillLoader`).

- [ ] **Step 1: Đối chiếu `how-agentic` Ch 7 (`7-1`..`7-3`)**

Đọc `docs/zh/part02/chapter07.md` và `code/chapter07/README.md` để nắm rõ cơ chế tiến hóa kỹ năng (Skill Evolution), tự sửa chương trình (Program Evolution) và quản lý kho ứng viên chống suy thoái (Candidate Archive).

- [ ] **Step 2: Viết failing offline tests cho Chương 7**

Tạo `code/chapter07/tests/test_ch07_offline.py`:
- `test_mini_town_env_deterministic_rules_and_scoring`: kiểm tra bước đi hợp lệ/không hợp lệ và hàm `evaluate()` cho điểm rõ ràng.
- `test_candidate_archive_prevents_regression`: ghi 3 phiên bản điểm `[0.4, 0.9, 0.6]` → `select_best()` luôn giữ bản `0.9` và hỗ trợ `rollback`.
- `test_hot_reload_skill_loader_picks_up_evolved_skill`: ghi `SKILL.md` mới vào thư mục tạm → `LocalSkillLoader` nạp được ngay phiên bản mới mà không cần sửa code lõi agent.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter07/tests/test_ch07_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `town/*` và `evolution/*` (3 lab: Skill Evolution, Program Self-Correction, Candidate Archive + OpenJudge)**

Kết hợp `LocalSkillLoader` (nạp lại `SKILL.md` đã tiến hóa), `TracingMiddleware` (thu trajectory thất bại/thành công), `CandidateArchive` (chấm điểm kết hợp verifier môi trường + `py-openjudge`), và `ReMe` cho ký ức kinh nghiệm tác vụ.

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek**

Tạo `code/chapter07/tests/test_ch07_live.py`:
1. **Skill Evolution (Before vs After):** Vòng 1 agent chưa có `SKILL.md` gặp bẫy quy tắc trong *Mini Town* → đúc kết thành `SKILL.md` → Vòng 2 nạp `SKILL.md` mới qua `LocalSkillLoader` và vượt qua với điểm cao hơn / ít bước hơn.
2. **Program Self-Correction:** Cho 1 hàm tính giá/lập lịch bị bug trong *Mini Town*, agent chạy test thấy lỗi, tự đề xuất bản vá và pass test.
3. **Candidate Selection:** Đánh giá 2 ứng viên skill bằng verifier + OpenJudge và lưu vào `CandidateArchive`.

Run: `uv run pytest code/chapter07/tests/ -v -s`
Expected: PASS; ghi nhận số liệu trước/sau tiến hóa thật.

- [ ] **Step 6: Biên soạn `docs/part02/chapter07.md`, `code/chapter07/README.md` và cập nhật `README.md`**

Viết đủ 7 mục Phương án 1, sơ đồ Mermaid vòng lặp tiến hóa có chốt chặn chống thoái hóa (anti-regression gate). Đánh dấu Ch 7 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 7 ngay lập tức**

Run:
```bash
git status --short
git add docs/part02/chapter07.md code/chapter07/ README.md
git commit -m "feat(chapter07): author Chapter 7 on Self-Evolving Agents with hot-reload Skills, ReMe, and OpenJudge Archive"
git push origin main
```
Expected: Push thành công.

---

### Task 9: Chapter 8 — Agentic RL (*Calculator* & *E-commerce Returns* CPU Envs + GRPO/GiGPO + `OpenJudge` + `Trinity-RFT` / `TuFT`)

**Files:**
- Create: `docs/part02/chapter08.md`
- Create: `code/chapter08/README.md`
- Create: `code/chapter08/envs/{__init__.py,calculator_env.py,returns_env.py}`
- Create: `code/chapter08/rl/{__init__.py,rewards.py,advantages.py,rollout_collector.py}`
- Create: `code/chapter08/trinity_rft/{config_returns_gigpo.yaml,returns_workflow.py,validate_config.py}`
- Create: `code/chapter08/configs/tuft_rl_job.yaml`
- Modify: `README.md` (đánh dấu Ch 8 ✅)
- Test: `code/chapter08/tests/test_ch08_offline.py`
- Test: `code/chapter08/tests/test_ch08_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter08.envs.calculator_env`: `class CalculatorEnv` (bài toán nhiều bước dùng tool tính toán + verifiable exact-match reward).
  - `chapter08.envs.returns_env`: `class ReturnsEnv` (môi trường đổi trả thương mại điện tử có chính sách kiểm tra đơn hàng + kịch bản khách hàng đổi ý giữa chừng `customer_revision=True`).
  - `chapter08.rl.advantages`:
    - `compute_grpo_advantages(group_rewards: list[float], eps: float = 1e-8) -> list[float]`
    - `compute_gigpo_advantages(trajectories: list[dict[str, Any]], *, alpha: float = 0.5, eps: float = 1e-8) -> list[list[float]]` (kết hợp episode-level + step-level anchor group advantage).
  - `chapter08.trinity_rft.validate_config`: `validate_trinity_config(yaml_path: Path) -> list[str]` (trả danh sách lỗi rỗng nếu hợp lệ chuẩn schema `trinity-rft==0.6.0`: `mode`, `model`, `cluster`, `explorer`, `buffer`, `trainer`, `algorithm`).

- [ ] **Step 1: Cài `--extra rl` (nhẹ, không cài PyTorch/vLLM/Ray), đối chiếu `how-agentic` Ch 8 và kiểm tra schema `trinity-rft==0.6.0` trên GitHub**

Đọc `docs/zh/part02/chapter08.md`, `code/chapter08/README.md`, và tham chiếu trực tiếp schema cấu hình chính thức của `agentscope-ai/Trinity-RFT` (v0.6.0) + `agentscope-ai/TuFT` (v0.2.2) để file YAML mẫu hoàn toàn chính xác.

- [ ] **Step 2: Viết failing offline tests cho Chương 8**

Tạo `code/chapter08/tests/test_ch08_offline.py`:
- `test_calculator_env_verifiable_reward`: kết quả đúng được thưởng `1.0`, sai/thiếu tool call được `0.0`.
- `test_returns_env_handles_customer_revision`: khi khách đổi từ "hoàn tiền" sang "đổi size" ở lượt 2, hành động cũ bị phạt và hành động cập nhật mới được thưởng đầy đủ.
- `test_grpo_advantage_zero_mean_unit_std`: `compute_grpo_advantages([0.0, 1.0, 1.0, 0.0])` có trung bình xấp xỉ `0.0`, reward cao hơn cho advantage dương, reward bằng nhau cho toàn `0.0` (không chia cho 0).
- `test_gigpo_assigns_different_step_credit_on_shared_anchor`: 2 quỹ đạo có chung trạng thái neo (anchor state) nhưng rẽ nhánh ở bước 2 → bước rẽ nhánh tốt nhận step-advantage dương rõ rệt so với GRPO thuần.
- `test_trinity_rft_yaml_schema_valid`: `validate_trinity_config(Path("code/chapter08/trinity_rft/config_returns_gigpo.yaml")) == []`.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter08/tests/test_ch08_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `envs/*`, `rl/*`, `trinity_rft/*` và `configs/tuft_rl_job.yaml`**

- Xây dựng `rollout_collector.py` dùng trực tiếp `Agent` (AgentScope 2.0.13) + DeepSeek sinh nhóm `G=4` rollout trên `CalculatorEnv` và `ReturnsEnv`.
- `rewards.py`: kết hợp Verifiable Reward (quy tắc xác định) và `py-openjudge` LLM-as-a-Judge rubric cho chất lượng giao tiếp khi khách đổi ý.
- `trinity_rft/`: `config_returns_gigpo.yaml`, `returns_workflow.py` (kế thừa giao diện Workflow chuẩn Trinity-RFT), `validate_config.py`.

- [ ] **Step 5: Chạy offline tests + viết & chạy 2 kịch bản live DeepSeek**

Tạo `code/chapter08/tests/test_ch08_live.py`:
1. Sinh nhóm 4 rollout thật trên `CalculatorEnv` (nhiệt độ `temperature=0.8` để có đa dạng) → chấm reward → tính bảng advantage GRPO thật.
2. Sinh nhóm 3 rollout thật trên `ReturnsEnv` có kịch bản khách hàng đổi ý → chấm kết hợp Verifiable + `py-openjudge` → tính và so sánh bảng advantage GRPO vs GiGPO thật.

Run: `uv run pytest code/chapter08/tests/ -v -s`
Expected: PASS; ghi lại bảng rollout & advantage thật.

- [ ] **Step 6: Biên soạn `docs/part02/chapter08.md`, `code/chapter08/README.md` và cập nhật `README.md`**

Viết đủ 7 mục Phương án 1, trình bày mạch lạc công thức GRPO và GiGPO, kiến trúc tách lớp *Explorer – Buffer – Trainer* của **Trinity-RFT**, vai trò **OpenJudge** làm reward engine và **TuFT** cho multi-tenant training, kèm hướng dẫn chạy trên GPU cluster. Đánh dấu Ch 8 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 8 ngay lập tức**

Run:
```bash
git status --short
git add docs/part02/chapter08.md code/chapter08/ README.md pyproject.toml uv.lock
git commit -m "feat(chapter08): author Chapter 8 on Agentic RL, GRPO/GiGPO, OpenJudge rewards, and Trinity-RFT/TuFT"
git push origin main
```
Expected: Push thành công.

---

### Task 10: Chapter 9 — Embodied Agent (*Tabletop Kitchen 2D Sim* + Closed-Loop `Agent`, `SteeringMiddleware`, `PermissionEngine` & VLA)

**Files:**
- Create: `docs/part02/chapter09.md`
- Create: `code/chapter09/README.md`
- Create: `code/chapter09/kitchen_sim/{__init__.py,world.py,robot_tools.py,safety.py,main.py}`
- Create: `code/chapter09/labs/lab9_1_robot_interface.py`
- Create: `code/chapter09/labs/lab9_2_closed_loop_recovery.py`
- Create: `code/chapter09/labs/lab9_3_realtime_steering.py`
- Modify: `README.md` (đánh dấu Ch 9 ✅)
- Test: `code/chapter09/tests/test_ch09_offline.py`
- Test: `code/chapter09/tests/test_ch09_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter09.kitchen_sim.world`: `class TabletopKitchen2D` (lưới 2D gồm bàn chế biến, bếp nóng `hazard`, nguyên liệu, đĩa giao hàng; hỗ trợ `inject_slip=True` tạo lỗi trượt gắp xác định để kiểm thử vòng kín).
  - `chapter09.kitchen_sim.robot_tools`: `build_robot_toolkit(world: TabletopKitchen2D) -> Toolkit` (trừu tượng hóa hành động cấp thấp: `observe_scene`, `move_arm`, `grasp`, `release`, `serve_dish`).
  - `chapter09.kitchen_sim.safety`: `build_robot_permission_engine(world: TabletopKitchen2D) -> PermissionEngine` (chặn di chuyển vào vùng nhiệt độ cao / cầm vật nặng vượt ngưỡng trước khi gửi lệnh xuống robot).

- [ ] **Step 1: Đối chiếu `how-agentic` Ch 9 và xác minh `SteeringMiddleware`, `SteeringQueue`, `PermissionEngine`, `RealtimeAgent` trong `agentscope==2.0.13`**

Đọc `docs/zh/part02/chapter09.md` và `code/chapter09/README.md`; kiểm tra chữ ký thật của `SteeringMiddleware`, `SteeringQueue`, `SteeringInput`, `PermissionEngine`, `RealtimeAgent` trong `.venv`.

- [ ] **Step 2: Viết failing offline tests cho Chương 9 (bao gồm Review Focus #5)**

Tạo `code/chapter09/tests/test_ch09_offline.py`:
- `test_tabletop_kitchen_deterministic_slip_and_recovery`: khi `inject_slip=True`, lần `grasp` đầu tiên bị trượt (vật rơi về ô cạnh), gọi `observe_scene` phát hiện đúng vị trí mới và lần `grasp` thứ hai thành công.
- `test_robot_permission_blocks_unsafe_action`: gọi `move_arm` vào tọa độ bếp nóng (`hot_stove`) hoặc tốc độ vượt giới hạn an toàn bị `PermissionEngine` từ chối (`DENY`) trước khi tác động vào trạng thái `TabletopKitchen2D`.
- `test_steering_queue_delivers_mid_task_correction`: đẩy lệnh đổi món từ người dùng vào `SteeringQueue` trong lúc robot đang chạy và xác nhận middleware tiếp nhận tín hiệu chuyển hướng.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter09/tests/test_ch09_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `kitchen_sim/*` và 3 lab (`9-1`..`9-3`)**

Xây dựng cầu nối High-level Planner (`Agent` + `SOP`) ↔ Low-level Controller (`robot_tools.py` + `TabletopKitchen2D`), gắn `PermissionEngine` làm lớp an toàn vật lý và `SteeringMiddleware` để xử lý ngắt/chuyển hướng thời gian thực.

- [ ] **Step 5: Chạy offline tests + viết & chạy 2 kịch bản live DeepSeek**

Tạo `code/chapter09/tests/test_ch09_live.py`:
1. **Closed-loop Recovery:** Giao nhiệm vụ "lấy bánh mì + phô mai đặt lên đĩa phục vụ" với `inject_slip=True` → DeepSeek quan sát lỗi trượt qua `observe_scene`, lập kế hoạch lại và hoàn thành đơn hàng an toàn.
2. **Safety Guard + Steering:** Tình huống yêu cầu có vật cản vùng nóng + tín hiệu đổi món qua `SteeringMiddleware` → agent tôn trọng từ chối của `PermissionEngine` và chuyển sang đường đi an toàn.

Run: `uv run pytest code/chapter09/tests/ -v -s`
Expected: PASS; lưu lại chuỗi bước cảm nhận–hành động–khôi phục thật.

- [ ] **Step 6: Biên soạn `docs/part02/chapter09.md`, `code/chapter09/README.md` và cập nhật `README.md`**

Viết đủ 7 mục Phương án 1, trình bày sâu kiến trúc 2 tầng (System 2 High-level AgentScope Planner ↔ System 1 Low-level Policy/VLA), bản chất Vision-Language-Action (VLA) & Imitation/RL trên dữ liệu quỹ đạo robot, giới thiệu `RealtimeAgent` của AgentScope 2.0.13 cho tương tác đa phương thức thời gian thực, và lộ trình thay `TabletopKitchen2D` bằng MuJoCo/ROS2/MCP khi có GPU/robot thật. Đánh dấu Ch 9 ✅ trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 9 ngay lập tức**

Run:
```bash
git status --short
git add docs/part02/chapter09.md code/chapter09/ README.md
git commit -m "feat(chapter09): author Chapter 9 on Embodied Agents with Closed-Loop 2D Kitchen Sim, SteeringMiddleware, and Safety Permissions"
git push origin main
```
Expected: Push thành công.

---

### Task 11: Chapter 10 — Agent Infra (*Agent Workbench* + `BubblewrapWorkspace`, SQLite Durable State, Scheduling, Budget & FastAPI `create_app`)

**Files:**
- Create: `docs/part02/chapter10.md`
- Create: `code/chapter10/README.md`
- Create: `code/chapter10/workbench/{__init__.py,sandbox.py,checkpoint.py,scheduler.py,budget.py,service_app.py,main.py}`
- Create: `code/chapter10/labs/lab10_1_bubblewrap_sandbox.py`
- Create: `code/chapter10/labs/lab10_2_durable_checkpoint.py`
- Create: `code/chapter10/labs/lab10_3_concurrent_scheduler.py`
- Create: `code/chapter10/labs/lab10_4_budget_and_service.py`
- Modify: `README.md` (đánh dấu Ch 10 ✅ — hoàn thành 10/10 chương!)
- Test: `code/chapter10/tests/test_ch10_offline.py`
- Test: `code/chapter10/tests/test_ch10_live.py`

**Interfaces:**
- Consumes: `shared.config.create_deepseek_model`, `shared.trace_view.collect_agent_trace`.
- Produces:
  - `chapter10.workbench.sandbox`: `create_safe_workspace(work_dir: Path, *, prefer_bubblewrap: bool = True) -> WorkspaceBase` (dùng `BubblewrapWorkspace` nếu `/usr/bin/bwrap` khả dụng, fallback `LocalWorkspace`).
  - `chapter10.workbench.checkpoint`: `class SQLiteStateStore(db_path: Path)` (`async save_state(session_id: str, state: dict)`, `async load_state(session_id: str) -> dict | None`, `async list_sessions() -> list[str]`).
  - `chapter10.workbench.scheduler`: `async def run_concurrent_tasks(tasks: list[tuple[str, Callable[[], Awaitable[Any]]]], *, max_concurrency: int = 3) -> dict[str, Any]`.
  - `chapter10.workbench.service_app`: `build_workbench_app(db_path: Path, work_dir: Path) -> FastAPI` (dựng trực tiếp qua `agentscope.app.create_app`).

- [ ] **Step 1: Cài `--extra infra` (`agentscope[service,storage-sql]`, `aiosqlite`, `httpx`), đối chiếu `how-agentic` Ch 10 và kiểm tra API thật của `BubblewrapWorkspace`, `AgentState`, `ReplyBudgetControlMiddleware`, `create_app`**

Run: `uv sync --python 3.12 --extra dev --extra rag --extra memory --extra rl --extra infra`
Đọc `docs/zh/part02/chapter10.md` và `code/chapter10/README.md`; kiểm tra trực tiếp chữ ký `BubblewrapWorkspace`, `BubblewrapBackend`, `LocalWorkspace`, `AgentState`, `ReplyBudgetControlMiddleware`, `create_app` trên `.venv`.

- [ ] **Step 2: Viết failing offline tests cho Chương 10 (bao gồm Review Focus #3, #4, #5)**

Tạo `code/chapter10/tests/test_ch10_offline.py`:
- `test_bubblewrap_and_local_fallback`: khi `/usr/bin/bwrap` có mặt, `create_safe_workspace` tạo `BubblewrapWorkspace`, chạy lệnh shell đọc được file trong `work_dir` nhưng bị cô lập không ghi được ra thư mục ngoài sandbox; khi truyền `prefer_bubblewrap=False` (hoặc mô phỏng thiếu `bwrap`) fallback gọn sang `LocalWorkspace`.
- `test_sqlite_checkpoint_vietnamese_roundtrip`: lưu và khôi phục `AgentState` chứa tin nhắn tiếng Việt có dấu qua `SQLiteStateStore` (dùng `aiosqlite`), đảm bảo khôi phục y nguyên lịch sử và metadata sau khi hủy instance cũ.
- `test_concurrent_scheduler_respects_limit_and_isolates_failure`: chạy 5 tác vụ với `max_concurrency=2` trong đó 1 tác vụ lỗi → không vượt quá 2 tác vụ chạy đồng thời và 4 tác vụ còn lại vẫn hoàn tất.
- `test_budget_middleware_stops_runaway_reply`: cấu hình `ReplyBudgetControlMiddleware` với giới hạn nhỏ → ngăn vòng lặp vượt ngân sách và trả trạng thái dừng rõ ràng.
- `test_service_app_health_and_routes`: khởi tạo `build_workbench_app(...)` qua `create_app` và kiểm tra endpoint trả lời HTTP `200` bằng `httpx.AsyncClient(transport=ASGITransport(app=app))`.

- [ ] **Step 3: Chạy offline test xác nhận FAIL**

Run: `uv run pytest code/chapter10/tests/test_ch10_offline.py -v`
Expected: FAIL.

- [ ] **Step 4: Cài đặt `workbench/*` và 4 lab (`10-1`..`10-4`)**

Triển khai đầy đủ trên `agentscope==2.0.13`: `BubblewrapWorkspace` (Linux sandbox không cần Docker), SQLite durable checkpoint/resume cho `AgentState`, concurrent task scheduling + background tool pattern, `ReplyBudgetControlMiddleware` + `PermissionEngine` + `TracingMiddleware`, và FastAPI `create_app` (`agentscope[service]`).

- [ ] **Step 5: Chạy offline tests + viết & chạy 3 kịch bản live DeepSeek**

Tạo `code/chapter10/tests/test_ch10_live.py`:
1. **Bubblewrap Sandbox Execution:** Agent dùng tool `Bash` trong `BubblewrapWorkspace` viết & chạy 1 script Python phân tích dữ liệu trong `work_dir` thành công mà không chạm ra ngoài sandbox.
2. **Durable Checkpoint & Resume:** Chạy phiên 1 với DeepSeek → lưu `AgentState` vào SQLite → khởi tạo hoàn toàn `Agent` mới nạp lại state → hỏi tiếp phiên 2 kiểm chứng giữ trọn trí nhớ phiên trước.
3. **Budget Control + FastAPI Service Smoke:** Chạy 1 yêu cầu có `ReplyBudgetControlMiddleware` và xác nhận `build_workbench_app` phục vụ API hợp lệ.

Run: `uv run pytest code/chapter10/tests/ -v -s`
Expected: PASS; thu trace thật.

- [ ] **Step 6: Chạy hồi quy toàn bộ offline test suite của cả 10 chương + biên soạn `docs/part02/chapter10.md` và hoàn thiện `README.md`**

Run: `uv run pytest code/shared/tests/ code/chapter*/tests/test_*_offline.py -v`
Expected: 100% PASS trên toàn bộ 11 test suites offline!

Viết `docs/part02/chapter10.md` đủ 7 mục Phương án 1, kèm bảng đối chiếu đầy đủ các backend sandbox (`LocalWorkspace`, `BubblewrapWorkspace`, `DockerWorkspace`, `E2BWorkspace`, `OpenSandboxWorkspace`, `K8sWorkspace`) và kiến trúc triển khai `Agent Service` lên production (SQL/Redis/S3, Web UI, Channels, Scheduling). Đánh dấu Ch 10 ✅ và thêm phần tổng kết hành trình trong `README.md`.

- [ ] **Step 7: Commit và Push Chương 10 ngay lập tức**

Run:
```bash
git status --short
git add docs/part02/chapter10.md code/chapter10/ README.md pyproject.toml uv.lock
git commit -m "feat(chapter10): author Chapter 10 on Agent Infra with BubblewrapWorkspace, Durable SQLite State, Scheduling, and Agent Service"
git push origin main
```
Expected: Push lên `origin/main` thành công — hoàn tất trọn bộ 10 chương giáo trình!
