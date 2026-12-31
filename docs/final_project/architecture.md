# Final Project: AI-Agent Consultant — Kiến trúc Production cho Mô hình Nhỏ Local & Cloud

Dự án cuối khóa (`code/final_project/`) kết hợp toàn bộ kiến thức từ **Chương 1 đến Chương 10** của `how-agentic-agentscope` thành một hệ thống **AI-Agent Consultant** dùng thật: tra cứu giáo trình tiếng Việt + mã nguồn `agentscope==2.0.13`, tư vấn kiến trúc có trích dẫn nguồn, sinh bộ mã **Standalone 100%** (`BLUEPRINT.md`, `agent.py`, `tools.py`, `test_offline.py`), và **tự kiểm chứng hai lớp** (AST/API/Reconcile + `bwrap --unshare-all` `pytest`).

Tài liệu liên quan:
- Hướng dẫn cài đặt & benchmark `vLLM` vs `llama-server` GGUF: [`vllm-gemma4-guide.md`](vllm-gemma4-guide.md)
- Quickstart CLI, FastAPI & `curl`: [`code/final_project/README.md`](../../code/final_project/README.md)
- Thiết kế gốc đã phê duyệt: [`2026-12-31-final-project-consultant-design.md`](../superpowers/specs/2026-12-31-final-project-consultant-design.md)

---

## 1. Bài toán & Vì sao mô hình nhỏ 4B thúc đẩy kỹ thuật Agent thật

Nếu chỉ dựa vào một mô hình cloud khổng lồ với 1M token context, nhiều lỗi thiết kế Agent bị che khuất: prompt phình to vẫn trả lời tạm ổn, ném 15 tool cùng lúc model vẫn đoán được, hoặc thiếu sandbox vẫn "hi vọng model ngoan".

Khi đặt mục tiêu chạy mặc định trên **Gemma 4 E4B** cục bộ trên GPU phổ thông **RTX 3070 8 GB VRAM** (cửa sổ ngữ cảnh thực chiến `8k–12k` token, ngân sách `max_tokens=4096`), mọi yếu kém đều lộ ngay lập tức:
- Trộn RAG + thiết kế + codegen 3 file vào chung một cửa sổ làm model mất dấu và tràn context.
- Nạp cả danh mục API dài khiến model 4B tự bịa import kiểu `agentscope.agents` hoặc đặt nhầm `AgentState` vào `agentscope.agent`.
- Bật `ReMeMiddleware.on_reply()` mặc định gây thêm lượt gọi LLM ẩn sau mỗi câu hỏi.
- Không có kiểm chứng tất định thì typo một dòng (`async def test_*`, thiếu import `UserMsg`) sẽ lọt thẳng ra đầu ra.

Chính áp lực phần cứng đó buộc chúng ta phải dùng **kỹ thuật production thật** (cách ly ngữ cảnh qua `SOPEngine`, grounding xác định bằng AST, ký ức 0-LLM, và cổng `bwrap` trung thực) — và khi chuyển sang `--backend deepseek`, **chính cùng kiến trúc đó** lập tức đạt `VERIFIED` ngay ở attempt 1 trong `19.4623s`!

---

## 2. Cách 10 chương hội tụ tự nhiên trong Hướng B

Trong 3 hướng kiến trúc đã cân nhắc:
- **Hướng A (Single Agent):** Dồn tra cứu + kiến trúc + sinh/sửa 3 file vào 1 cửa sổ → quá tải cho model 4B.
- **Hướng C (Autonomous `TeamPipeline`):** Điều phối động 3–4 sub-agent lồng nhau (8–15 lượt LLM) → độ trễ cao và dễ lặp trên 8 GB VRAM.
- **Hướng B (Hybrid `SOPEngine` + Micro-Agents cách ly ngữ cảnh — ĐÃ CHỌN):** Tách **Fast Consult** (1 agent chỉ đọc, 1–2 lượt) khỏi **Deep Blueprint** (`SOPEngine` 4 mốc tuyến tính, mỗi micro-agent chỉ thấy đúng 1 nhiệm vụ với context sạch).

```mermaid
flowchart TD
    User["Người dùng (CLI / FastAPI HTTP)"] --> Entry["cli.py & service.py (agentscope.app.create_app + /healthz)"]
    Entry --> Router{"Chế độ"}

    Router -->|"consult / console"| Fast["FastConsultAgent (ReAct max_iters=6, 4 tools chỉ đọc)"]
    Router -->|"blueprint"| SOP["SOPEngine 4 bước tuyến tính"]

    subgraph Grounding["Tầng Tri thức & Ký ức (100% Offline)"]
        RAG["CourseIndexer: ZvecStore 384d ∪ BM25 + RRF (113 tệp / 1.400 chunks)"]
        AST["ApiSymbolIndex: 109 biểu tượng 2.0.13 + 66 course_patterns + 8 API cấm"]
        Skills["LocalSkillLoader (3 SKILL.md playbooks)"]
        ReMe["ReMe 0-LLM + SQLite WAL + JSONL Trajectory"]
    end

    Fast <--> Grounding

    subgraph Pipeline["Deep Blueprint SOPEngine (pipeline.py)"]
        S1["1. CourseGroundStep (0 LLM, Grounding Packet <= 1.800 token)"]
        S2["2. ArchitectStep (ArchitectAgent, max_attempts=2 -> BLUEPRINT.md)"]
        S3["3. BuildAndVerifyStep (CodeBuilderAgent + Verifier 2 lớp, max_attempts=3)"]
        S4["4. FinalizeStep (Chỉ chạy khi VERIFIED + --judge tùy chọn)"]
        S1 --> S2 --> S3
        S3 -->|"VERIFIED"| S4
        S3 -->|"Hết 3 lần thử -> SOPPhase.FAILED"| Finally["try/finally: persist_blueprint_outcome() -> UNVERIFIED"]
    end

    SOP --> S1
    S1 <--> Grounding
    S4 --> ReMe
    Finally --> ReMe

    subgraph Models["ModelFactory (config.py)"]
        Local["OpenAIChatModel -> 127.0.0.1:8000/v1 (llama-server GGUF / vLLM)"]
        DS["DeepSeekChatModel (deepseek-chat)"]
    end

    Fast --> Models
    S2 --> Models
    S3 --> Models
```

| Chương | Kỹ thuật trong giáo trình | Thành phần thật trong `code/final_project/` |
| --- | --- | --- |
| **Ch 1** | `Agent`, `ReActConfig`, `EventBase`, `launch_console` | `FastConsultAgent`, `ArchitectAgent`, `CodeBuilderAgent` trong `pipeline.py`; streaming event & `launch_console` (kèm fallback readline) trong `cli.py`. |
| **Ch 2** | `ToolBase`, `LocalSkillLoader`, `PermissionContext` | 5 tool (`SearchCourseHybridTool`, `ReadCourseExcerptTool`, `LookupAgentScopeApiTool`, `SearchMemoryTool`, `WriteBlueprintFileTool`) + 3 `SKILL.md` (`architecture_advisor`, `agentscope_codegen`, `small_model_ops`) trong `tools.py`. |
| **Ch 3** | `ContextConfig`, `Offloader`, `TracingMiddleware`, Prefix Cache | `LocalWorkspace` offloader cho `FastConsultAgent`, `ContextConfig(tool_result_limit=1600/2400, trigger_ratio=_compute_trigger_ratio(model))`, `TracingMiddleware`, system prompt tĩnh đầu lượt. |
| **Ch 4** | `KnowledgeBase`, `ZvecStore`, BM25, `LocalEmbeddingModel` | `CourseIndexer` (`indexer.py`) hợp nhất dense `ZvecStore` 384d + `compute_bm25_scores` (Ch 4) qua RRF (`k=60`) hoàn toàn offline. |
| **Ch 5** | `ReMe`, `write_reme_daily_card`, `OpenJudge` | `ConsultantMemoryManager` (`memory.py`) tái sử dụng `chapter05.feya_assistant.reme_bridge` ở chế độ 0-LLM (opt-in `--auto-memory`); `py-openjudge` tùy chọn (`--judge`). |
| **Ch 6** | `SOPEngine`, `SOPStepBase`, `reconcile_artifacts` | `build_blueprint_sop` (`pipeline.py`) 4 mốc tuyến tính native; `reconcile_artifacts` (Ch 6) đối chiếu đồng bộ `BLUEPRINT.md` ↔ `agent.py`/`tools.py` trong `verifier.py`. |
| **Ch 7** | `SKILL.md` playbook + tự sửa có kiểm chứng | Vòng tự sửa giới hạn (≤ 2 vòng sửa, `max_attempts=3`) ngay trong `BuildAndVerifyStep` kèm traceback thật và exact relocation hints. |
| **Ch 8** | Trajectory rollout & reward schema | `append_trajectory()` ghi `consultant_trajectories.jsonl` (`mode`, `status`, `sop_phase`, `reward=1.0|0.0`, `attempts_used`, `chapters`, `backend`, `model`, `latency_s`). |
| **Ch 9** | `PermissionEngine` nhiều lớp & Safety Guardrails | Chặn traversal/`..`/symlink/`.env`/`shell=True`; ép tách `is_read_only=True` vs ghi/mutating trong `tools.py`, `verifier.py` và playbook `agentscope_codegen`. |
| **Ch 10** | `BubblewrapBackend`, SQLite WAL, `ReplyBudgetControlMiddleware`, `create_app` | `verify_blueprint_sandbox` (`bwrap --unshare-all`), `ConsultationStore` (SQLite WAL đơn điệu), `ReplyBudgetControlMiddleware`, và `create_consultant_app` trên `agentscope.app.create_app` (`service.py`). |

---

## 3. Phân tích sâu 4 trụ cột kỹ thuật

### 3.1. Pipeline `SOPEngine` 4 bước tuyến tính & lưu vết trung thực `try/finally`

Một ràng buộc thực tế của `agentscope==2.0.13` là `SOPEngine.reply_stream()` chạy **tuyến tính tiến tới** (`for index, step in enumerate(self.sop.steps)`), không nhảy lùi giữa các bước, và dừng ngay khi một bước rơi vào `SOPPhase.FAILED`. Vì vậy `build_blueprint_sop()` gom toàn bộ vòng **Sinh mã → Kiểm chứng 2 lớp → Tự sửa gọn** vào bên trong bước thứ 3 (`BuildAndVerifyStep`):

1. **`CourseGroundStep` (0 LLM, `max_attempts=1`):** Phát hiện chương (`detect_relevant_chapters`), gọi Hybrid RAG (`top_k=5`), truy xuất ký ức người dùng (`top_k=3`), định dạng allowlist chữ ký `agentscope==2.0.13` (`max_chars=2600`), và cắt gói Grounding Packet ≤ **`1.800` token**.
2. **`ArchitectStep` (`max_attempts=2`):** Khởi tạo `ArchitectAgent` sạch ngữ cảnh (`ReplyBudgetControlMiddleware(12000.0)`), kiểm tra đủ 3 mục bắt buộc (`Ánh xạ chương`, `Kiến trúc`, `Checklist Production`), ghi nguyên tử `BLUEPRINT.md`.
3. **`BuildAndVerifyStep` (`max_attempts=max_repair_rounds + 1`, mặc định `3`):** Khởi tạo `CodeBuilderAgent` sạch ngữ cảnh, chèn khối **Verified Imports** động từ `symbol_index`, chấp nhận cả xuất trực tiếp `=== FILE: <name> === ... === END FILE ===` (tự bóc 1 lớp Markdown fence ngoài bằng `_strip_outer_markdown_fence` và lọc thought channel ngoài string literal bằng `strip_python_thought_channels`) lẫn tool `write_blueprint_file`, rồi chạy Verifier 2 lớp. Nếu fail, gói lỗi gọn `max_chars=3200` được truyền qua `self.record(state, False, repair_prompt)` để retry nội bước.
4. **`FinalizeStep` (`max_attempts=1`):** Chỉ chạy khi `BuildAndVerifyStep` trả `VERIFIED` (chạy thêm `OpenJudge` khi bật `--judge`).

**Lưu vết trung thực (`try/finally`):** Dù `SOPEngine` kết thúc `COMPLETED` hay dừng ở `FAILED`, hàm `persist_blueprint_outcome()` luôn chạy để ghi `verification_report.json` (`VERIFIED` hoặc `UNVERIFIED`), cập nhật `ConsultationStore` (`verified` hoặc `failed`), lưu thẻ ký ức `ReMe`, và nối dòng JSONL vào `consultant_trajectories.jsonl`. Hệ thống **không bao giờ** giấu lỗi hay ghi đè trạng thái `UNVERIFIED` thành `VERIFIED`.

**Tối ưu ngân sách token & `trigger_ratio` động (`config.py`, `pipeline.py`):**
- `DEFAULT_LOCAL_MAX_TOKENS = 4096`, `DEFAULT_DEEPSEEK_MAX_TOKENS = 8192` (`parallel_tool_calls=False` cho backend local).
- `_compute_trigger_ratio(model, default=0.70)` tính `(context_size - max_tokens) / context_size` rồi kẹp trong `[0.55, 0.75]`. Ví dụ trên `llama-server -c 12288` với `max_tokens=4096`, `trigger_ratio = 0.667` → nén ngữ cảnh tự động kích hoạt tại **`8.196` token** (đã quan sát thực tế: `8571 > 8196`, **0** cảnh báo vượt context!).

### 3.2. Deterministic Grounding (`ZvecStore ∪ BM25` + Standalone 1A `ApiSymbolIndex`)

Số liệu thực tế từ chỉ mục hiện có tại `code/final_project/outputs/course_index/`:
- **Corpus Hybrid RAG (`CourseIndexer`):** **`113` tệp** giáo trình và mã nguồn non-test, cắt thành **`1.400` chunks** (giữ nguyên `source_path`, `chapter`, `section_title`, `line_start`, `line_end`, `kind`, tối đa `1.200` ký tự/chunk). Dense search (`ZvecStore` 384d từ `LocalEmbeddingModel` offline) hợp nhất với BM25 (`compute_bm25_scores` của Ch 4) qua **RRF (`DEFAULT_RRF_K = 60`)**.
- **`ApiSymbolIndex` tách đôi (cưỡng bức Standalone 1A):**
  - `agentscope_api`: **`109` biểu tượng** thật của `agentscope==2.0.13` (quét AST `code/chapter01`–`chapter10` + giải chữ ký bằng `inspect.signature` trực tiếp trên `.venv`).
  - `course_patterns`: **`66` tệp mẫu** tham chiếu để `ArchitectAgent` trích dẫn học tập (cấm `CodeBuilderAgent` import).
  - `banned_apis`: **`8` API v0/v1 thật sự không tồn tại** trong `2.0.13`: `agentscope.agents`, `InMemoryMemory`, `agentscope.init`, `ReActAgent`, `DialogAgent`, `ServiceToolkit`, `ModelWrapperBase`, `agentscope.pipelines`. *(Lưu ý: `agentscope.formatter.OpenAIChatFormatter` **tồn tại hợp lệ** trong `2.0.13` và không nằm trong danh sách cấm.)*

Bảng **Core Verified Imports** nguyên văn (`_CORE_VERIFIED_IMPORTS` trong `pipeline.py`, nạp động vào prompt sau khi xác nhận có mặt trong `symbol_index`):

```python
from agentscope.agent import Agent, ContextConfig, InjectionConfig, ReActConfig
from agentscope.credential import DeepSeekCredential, OpenAICredential
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock, ToolResultState, UserMsg
from agentscope.middleware import ReplyBudgetControlMiddleware
from agentscope.model import ChatModelBase, ChatResponse, DeepSeekChatModel, OpenAIChatModel
from agentscope.permission import PermissionBehavior, PermissionContext, PermissionDecision, PermissionMode, PermissionRule
from agentscope.state import AgentState
from agentscope.tool import ParamsBase, ToolBase, ToolChunk, Toolkit
from agentscope.workspace import LocalWorkspace
```

### 3.3. ReMe 0-LLM, Sổ cái SQLite WAL đơn điệu & Trajectory JSONL (Ch 8)

- **Vì sao không gắn `ReMeMiddleware` mặc định?** Trong `agentscope==2.0.13` / `reme-ai`, `ReMeMiddleware.on_reply()` luôn kích hoạt `_write_back()` ở khối `finally:`, phát sinh thêm lượt gọi LLM ẩn sau mỗi câu trả lời. Vì vậy `ConsultantMemoryManager` (`memory.py`) mặc định dùng **0-LLM**: tìm kiếm qua `search_reme_memories` (fallback Markdown theo `user_id` nếu chỉ mục rỗng) và ghi thẻ xác định qua `write_reme_daily_card` khi chạy `blueprint` hoặc `consult --remember`. Người dùng chỉ bật `ReMeMiddleware` có LLM khi chủ động truyền `--auto-memory`.
- **Cô lập `user_id` & chống đụng độ:** Thư mục ReMe của từng user dùng `<slug>-<sha256[:12]>` (`_safe_user_dir_name`), khóa `asyncio.Lock` theo user, chặn symlink thoát workspace.
- **SQLite WAL đơn điệu (`ConsultationStore`):** Bật `PRAGMA journal_mode=WAL;`, `PRAGMA busy_timeout=5000;`, mỗi giao dịch cập nhật dùng `BEGIN IMMEDIATE`. Cho phép `pending → pending`, `pending → running`, `running → running`; **cấm lùi** `running → pending`; mọi trạng thái kết thúc (`completed`, `verified`, `failed`) đều **bất biến** và tăng dần `attempt_version`. Cấm truy cập chéo `session_id` giữa hai `user_id`.
- **Trajectory JSONL (Ch 8):** Ghi nối tiếp vào `<work_dir>/memory/trajectories/consultant_trajectories.jsonl` với trường `reward` (`1.0` nếu `COMPLETED`/`VERIFIED`, `0.0` nếu `FAILED`/`UNVERIFIED`) sẵn sàng cho pipeline chấm điểm/RL sau này.

### 3.4. Verifier Standalone 2 lớp (`verifier.py`)

- **Lớp 1 — Kiểm tra tĩnh (không thực thi mã sinh ra):**
  1. Kiểm tra đủ 4 tệp phẳng bắt buộc (`BLUEPRINT.md`, `agent.py`, `tools.py`, `test_offline.py`), chặn symlink thoát thư mục.
  2. `ast.parse()` toàn bộ `*.py`.
  3. **Cưỡng bức Standalone 1A:** cấm import `shared`, `final_project`, `chapter01`..`chapter10`.
  4. **An toàn:** cấm `dotenv`, truy cập `.env`/`.env.*`, `shell=True` (mọi hằng truthy), `os.system`, `os.popen`, `create_subprocess_shell`.
  5. **Xác minh API `2.0.13` & Cross-module Relocation Hint:** Nếu import sai module (vd `from agentscope.agent import AgentState`), `_hint_for_unknown_symbol` chỉ đúng `Use exact import: from agentscope.state import AgentState` thay vì gợi ý mờ.
  6. **Đối chiếu Doc ↔ Code (`reconcile_artifacts` Ch 6):** Bắt lỗi cú pháp trong khối code Markdown và symbol trong `BLUEPRINT.md` không có trong `agent.py`/`tools.py` (kể cả `from agent import ...` sai trong snippet).
- **Lớp 2 — Thực thi cô lập (`bwrap --unshare-all`):**
  - Thăm dò `BubblewrapBackend(..., share_net=False)` trước khi chạy `bwrap --unshare-all --new-session --die-with-parent`.
  - Chỉ `--ro-bind` hệ thống (`/usr`, `/lib*`, `/etc/*` tối thiểu), runtime CPython do `uv` cài và `.venv` (bảo toàn symlink trung gian do `uv` tạo). **Cố ý KHÔNG mount `<repo>/code` hay `.env`.**
  - Bind duy nhất thư mục blueprint vào `/workspace`, chạy `/usr/bin/env -i ... python -I -c _SANDBOX_RUNNER_SCRIPT` (tự lọc `<repo>/code` khỏi `sys.path`), đặt `RLIMIT_CPU=15s`, `RLIMIT_AS=1 GiB`, timeout `20s`.
  - Nếu thiếu `bwrap`, lùi về `local_fallback` vẫn giữ `env -i`, `python -I`, `RLIMIT` và ghi rõ `sandbox_mode="local_fallback"` trong báo cáo.
  - Khi Layer 2 lỗi, `format_compact_repair_prompt()` dùng **clamped tail slicing** (`remaining = min(1600, issue_budget - used - len("pytest_output:\n") - 1)`) để luôn giữ phần đuôi lỗi `pytest` thực tế mà không bao giờ làm rớt traceback quan trọng.

---

## 4. Walkthrough Trace thật: *"Server Monitoring Agent"*

Truy vấn thực tế dùng xuyên suốt kiểm thử live (`code/final_project/tests/test_final_live.py`):
> *"Tôi muốn làm một AI Agent kết nối và theo dõi server của tôi bằng kiến thức khóa học này"*

### 4.1. Tiến trình tinh chỉnh Before → After (Task 7: `254aa77` → `4878174` → `df9cbb2`)

- **DeepSeek Cloud (`deep_blueprint`):**
  1. `max_tokens=2048` mặc định (`254aa77`): `0` file code sinh ra do `METADATA['truncated_tool_calls']` khi nhồi cả `tools.py` vào 1 JSON tool call.
  2. `max_tokens=8192` (`254aa77`): Sinh đủ 4 tệp nhưng còn **3 lỗi Layer 1** (dòng 1 `test_offline.py` dính fence ```` ```python ````, nhánh `except ImportError` fallback `ToolChunk`, và `DOC_CODE_MISMATCH`).
  3. Sau nâng prompt `2.0.13`, bóc outer fence & exact relocation hints (`4878174`): Vượt qua Layer 1, phát hiện 4 lỗi Layer 2 (`register_tool` / `.tools` / truyền `str` thô).
  4. **Kết quả cuối (`4878174`, `blueprint-c70e0615077d`):** **`VERIFIED` ngay attempt 1 (`19.4623s`, `sop=completed`, `sandbox=bwrap`, `issues=[]`, `6 passed in 0.83s`)**. *(Lần chạy trước đó `task-202` cũng `VERIFIED` attempt 1 với `8 passed in 0.82s`, `20.09s`.)*
- **Local Gemma 4 E4B (`llama-server b13844`, `deep_blueprint`):**
  1. `max_tokens=2048`, `-c 8192`: Chỉ tạo `BLUEPRINT.md` + `tools.py`, `5` lỗi.
  2. `max_tokens=4096`, `-c 8192`: Đủ 4 tệp, `reconcile_summary.ok=True`, nhưng `13` lỗi import cũ/sai.
  3. `max_tokens=4096`, `-c 12288` (`4878174`): **Vượt 100% Layer 1 (`layer1_ok=True`, `reconcile_summary.ok=True`) trong 3 lần chạy liên tiếp** và chạy tới `pytest` thật trong `bwrap`, chỉ dừng `UNVERIFIED` ở lỗi đánh máy 1 dòng trong `test_offline.py` (`async def test_*` ở `task-219`; `MockParams().model_json_schema()` ở `task-233`; `NameError: name 'UserMsg' is not defined` ở `task-243`).
  4. Sau Fix Round 1 (`df9cbb2`, `blueprint-901cb1b0f07e`): Context compression kích hoạt mượt ở **`8571 > 8196`** (`0` cảnh báo vượt context); `reconcile_summary.ok=True`, `issues` giảm còn **4 lỗi relocation chính xác** (`AgentState` trong `agentscope.agent` → `from agentscope.state import AgentState`; `ToolResultState` & `TextBlock` trong `agentscope.tool` → `from agentscope.message import ...`) → cổng trung thực ghi `UNVERIFIED`.

### 4.2. So sánh trực tiếp Local Gemma 4 E4B vs DeepSeek Cloud

| Chỉ số | Local Gemma 4 E4B (`llama-server b13844`, `-c 12288`) | DeepSeek Cloud (`deepseek-chat`, `max_tokens=8192`) |
| --- | --- | --- |
| Tốc độ & VRAM | `~99–102 tok/s`, `3764–3792 / 8192 MiB` (`4049 MiB` free) | Cloud (0 MiB local) |
| `fast_consult` | **PASS** (`20.6204s` sau `df9cbb2`; `15.35s–30.82s` các lần đo) — 3 trích dẫn thật (`docs/part02/chapter06.md`, `docs/guide/agentscope-stack-map.md`, `README.md`), 0 rò `<\|channel>thought` | **PASS** (`10.0881s`) — 4 trích dẫn thật (`docs/part02/chapter10.md`, `code/chapter10/workbench/sandbox.py`, `docs/part01/chapter02.md`, `code/chapter09/labs/lab9_3_realtime_steering.py`) |
| `deep_blueprint` | **`UNVERIFIED` trung thực** (`153.3073s`, `attempts=3`, `sandbox_mode="bwrap"`, đủ 4 tệp, `reconcile_summary.ok=True`, `missing_in_code=[]`; ở 3 lần chạy `4878174` đạt 100% `layer1_ok=True`) | **`VERIFIED` attempt 1** (`19.4623s`, `sop=completed`, `sandbox_mode="bwrap"`, `issues=[]`, `reconcile_summary.ok=True`, **`6 passed in 0.83s`**) |
| Trích dẫn `BLUEPRINT.md` | `docs/guide/agentscope-stack-map.md:54-55`, `docs/part01/chapter04.md:8-17` | `docs/guide/agentscope-stack-map.md:54-55`, `docs/part01/chapter04.md:8-17`, `docs/guide/agentscope-stack-map.md:56-57`, `README.md:15-23` |

### 4.3. Sản phẩm `VERIFIED` thật của DeepSeek (`blueprint-c70e0615077d`)

Bộ mã Standalone được sinh ra tại `code/final_project/outputs/live_traces/blueprint_server_monitor_deepseek/` (không import `shared.*`/`chapter*.*`) gồm:
- `tools.py` (`105` dòng): `ServerBackend` (allowlist chỉ đọc `("uptime", "df", "free", "ps", "systemctl-status")`, kiểm tra regex tham số, `create_subprocess_exec` không shell, timeout `5.0s`, cắt `MAX_OUTPUT_CHARS = 2000`), `ServerProbeTool(ToolBase)` (`is_read_only = True`, `check_permissions()` trả `PermissionDecision` DENY/ALLOW), `build_toolkit()`.
- `agent.py` (`87` dòng): `build_model()` (tự chuyển `OpenAIChatModel` / `DeepSeekChatModel`), `ServerMonitorAgent(Agent)` (`InjectionConfig(inject_runtime_state=True)`, `AgentState(session_id=...)`, `ReActConfig(max_iters=4)`), `classify_alert()`, `handle_alert()`.
- `test_offline.py` (`92` dòng): `MockChatModel(ChatModelBase)` + `OpenAIChatFormatter`, `StubBackend`, và **6 test pytest đồng bộ**: `test_probe_tool_returns_success_chunk`, `test_probe_tool_rejects_command_outside_allowlist`, `test_permission_denies_unknown_command`, `test_permission_allows_read_only_command`, `test_classify_alert_severity`, `test_agent_reply_runs_offline_with_mock_model` → **`6 passed in 0.83s` trong `bwrap --unshare-all`**.

**Bài học kiến trúc thực tế:** Thay vì kỳ vọng một mô hình 4B đơn độc luôn đúng 100% ở tác vụ codegen nhiều file, hệ thống production kết hợp:
1. **Inference local 4B miễn phí, tốc độ cao (`~100 tok/s`)** cho hỏi-đáp `fast_consult`, tra cứu giáo trình offline và phác thảo kiến trúc;
2. **Cổng kiểm chứng tất định (`ApiSymbolIndex` + `reconcile_artifacts` + `bwrap --unshare-all`)** để **không bao giờ** cấp nhãn `VERIFIED` cho mã lỗi;
3. **Nâng cấp đúng 1 cờ `--backend deepseek`** khi cần sinh bộ mã đa tệp `VERIFIED` nhanh (`~19.5s`) để chép thẳng sang dự án thật.

---

## 5. Checklist triển khai Production

Các chốt bảo mật & vận hành đã được cài đặt thật trong `code/final_project/consultant/service.py`, `memory.py`, `tools.py`, và `verifier.py`:

- [x] **Health probe không yêu cầu header:** `GET /healthz` trả `status`, `backend`, `model`, `bwrap_available`, `index_ready` (không cần `X-User-ID`, khác với `GET /health` gốc của `create_app`).
- [x] **Cô lập dữ liệu theo `X-User-ID`:** Header tùy chọn (mặc định `"default"`, chặn chuỗi rỗng & `\x00`) cô lập cả bảng SQLite `consult_sessions` lẫn workspace ReMe (`<slug>-<sha256[:12]>`) và thư mục `blueprints/<user_dir>/`.
- [x] **Single-flight cho GPU 8 GB:** `asyncio.Semaphore(1)` nối tiếp cả `/api/v1/consult` lẫn `/api/v1/blueprint` khi `cfg.backend == "vllm"`, tránh hai request đồng thời làm OOM VRAM.
- [x] **Tắt worker không dùng & deny-by-default MCP:** `create_app(..., enable_index_worker=False, enable_channel_worker=False, enable_scheduler=False, allowed_stdio_commands=[])`.
- [x] **Đường dẫn blueprint do server quản lý:** `BlueprintRequest` có `extra="ignore"` và tuyệt đối không nhận `out_dir` từ HTTP client; server luôn ghi vào `work_dir/blueprints/<user_dir>/<timestamp>-<slug>-<id>/`.
- [x] **SQLite WAL & trạng thái đơn điệu:** `PRAGMA journal_mode=WAL;`, `busy_timeout=5000`, `BEGIN IMMEDIATE`; trạng thái kết thúc bất biến.
- [x] **Sandbox `bwrap --unshare-all` không mạng & không rò khóa:** Không mount `<repo>/code` hay `.env`; `env -i`; `python -I`; `RLIMIT_CPU=15s`, `RLIMIT_AS=1 GiB`, timeout `20s`.
- [x] **Dọn tài nguyên sạch khi tắt service:** `lifespan` nối tiếp lifespan gốc của `create_app`, hủy & chờ toàn bộ background blueprint tasks, đánh dấu `failed`/`cancelled` bền vững, đóng subscribers SSE và gọi `memory_manager.close()`.
- [x] **Môi trường & tải HF ổn định:** `.venv-vllm` tách biệt khỏi `.venv` (`agentscope==2.0.13`), luôn đặt `HF_HUB_DISABLE_XET=1`, không commit `.env`, `.venv-vllm/`, weights, `*.db*` hay `outputs/`.
