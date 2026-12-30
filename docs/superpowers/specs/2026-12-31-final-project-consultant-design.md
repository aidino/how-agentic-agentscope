# Thiết kế Final Project — AI-Agent Consultant (`how-agentic-agentscope`)

**Ngày:** 2026-12-31  
**Trạng thái:** Đã phê duyệt (Approved — đã qua Builder Check độc lập & xác nhận của người dùng)  
**Môi trường chuẩn hóa:** Python 3.12 (`uv`), `agentscope==2.0.13`, `vLLM` cục bộ (trong `.venv-vllm` tách biệt) cho **Gemma 4 E4B** (fallback **Gemma 4 E2B** và fallback `llama-server` GGUF 4,8 GiB nếu vLLM gặp giới hạn 8 GB VRAM), hỗ trợ chuyển đổi 1 cấu hình sang **DeepSeek Cloud** (`DEEPSEEK_API_KEY`), Linux RTX 3070 8 GB VRAM / 30 GB RAM / **176 GB đĩa trống**, `/usr/bin/bwrap` (không Docker).

---

## 1. Mục tiêu & Lý do (Intent & Why)

Dự án cuối khóa này đóng hai vai trò đồng thời cho chính người học/kỹ sư phát triển AI Agent:

1. **Công cụ dùng thật chuẩn production trong công việc hằng ngày:** Đóng vai một **AI-Agent Consultant** chuyên tư vấn thiết kế và xây dựng các AI Agent mới trong thực tế (ví dụ: *"tạo một Agent kết nối và theo dõi server của tôi"*). Mọi khuyến nghị kiến trúc đều **bám sát 100% kiến thức, mô hình tư duy và mã nguồn `agentscope==2.0.13` của 10 chương** trong chính repository `how-agentic-agentscope`, và bộ code ví dụ xuất ra **độc lập 100% (Standalone)** để bạn có thể copy thẳng sang dự án công việc khác chạy ngay.
2. **Bài toán thực chiến ép tối ưu hóa Agent cho mô hình nhỏ local:** Việc chạy mặc định trên **Gemma 4 E4B** (fallback **Gemma 4 E2B**) trên GPU phổ thông **RTX 3070 8 GB VRAM** là chủ đích học tập: chính giới hạn dung lượng VRAM (~7,3 GB trống) và cửa sổ ngữ cảnh hẹp (`4k–8k` token) buộc hệ thống phải vận dụng triệt để các kỹ thuật tinh hoa từ Chương 1 đến Chương 10 (*Deterministic Grounding, Hybrid RAG, Context Isolation qua `SOPEngine`, Offloading, Permission/Budget Guardrails, Bounded Sandbox Self-Repair*) để một hệ thống Agent phức tạp thực sự chạy khả thi ngoài thực tế — đồng thời mở rộng mượt mà khi đổi sang **DeepSeek Cloud**.

---

## 2. Mục tiêu, Phi mục tiêu & Điều tránh (Goals, Non-Goals, Anti-Goals)

### Mục tiêu (Goals)
1. **Hai chế độ tư vấn rõ ràng trên kiến trúc Hướng B (`SOPEngine` + Micro-Agents cách ly ngữ cảnh):**
   - **Fast Consult:** Hỏi-đáp kiến trúc, so sánh kỹ thuật, debug khái niệm khóa học nhanh (1–2 lượt LLM) có trích dẫn đúng chương/file trong `docs/` và `code/`.
   - **Deep Blueprint (Thiết kế & Xuất code Standalone kiểm chứng thật):** Khi người dùng yêu cầu thiết kế một Agent mới (ví dụ *Server Monitoring Agent*), hệ thống thực thi quy trình `SOPEngine` 4 mốc tuyến tính chuẩn của `agentscope==2.0.13`: gom tri thức khóa học + bảng chữ ký API `agentscope==2.0.13` thật → lập bản thiết kế kiến trúc → sinh bộ khung code **độc lập hoàn toàn** (`BLUEPRINT.md`, `agent.py`, `tools.py`, `test_offline.py` — chỉ phụ thuộc `agentscope==2.0.13` + stdlib/PyPI, không import `shared.*`/`chapter*.*`) kèm **tự kiểm chứng 2 lớp (AST/API + `bwrap` sandbox `pytest`) và tự sửa có giới hạn (≤ 2 vòng sửa)** → lưu vết bền vững (SQLite WAL + ReMe + trajectory JSONL).
2. **Mức giao diện 2 — CLI + FastAPI Service (`create_app` Ch 10) + Xuất Blueprint:**
   - CLI trực tiếp trong terminal (`index`, `probe`, `consult`, `blueprint`, `console`, `serve`).
   - FastAPI HTTP Service xây trực tiếp trên `agentscope.app.create_app` (`AsyncSQLAlchemyStorage` SQLite + `InMemoryMessageBus` + `LocalWorkspaceManager`), bổ sung các endpoint `/api/v1/consult`, `/api/v1/blueprint`, `/api/v1/sessions`, `/api/v1/sessions/{id}`, `/api/v1/sessions/{id}/events` (SSE) và `/healthz` không yêu cầu header `X-User-ID`.
3. **Runtime local `vLLM` là chính + phương án dự phòng `llama-server` GGUF + DeepSeek Cloud:**
   - Cài đặt và ưu tiên phục vụ qua **vLLM** trong môi trường tách biệt `.venv-vllm` với 2 profile **`e4b`** và **`e2b`** kèm script `probe_vllm.py` đo thực tế tool calling, reasoning parser, tok/s, VRAM và tài liệu tiếng Việt chi tiết.
   - Theo quyết định **2B**: nếu thực nghiệm trên RTX 3070 8 GB cho thấy `vLLM` + `--cpu-offload-gb` gặp lỗi hoặc quá chậm cho nhiều vòng tool-calling, bổ sung script dự phòng `serve_llama_gguf.sh` chạy bản chính thức `google/gemma-4-E4B-it-qat-q4_0-gguf` (**`4,80 GiB`**, nằm gọn 100% trong 8 GB VRAM) trên cùng chuẩn OpenAI `/v1` — **không đổi một dòng code ứng dụng**.
   - Đổi giữa Local (`vllm` / bất kỳ OpenAI-compatible `/v1` server nào) ↔ **DeepSeek Cloud** chỉ bằng 1 biến môi trường (`CONSULTANT_BACKEND=local|deepseek`, alias `vllm`) hoặc cờ CLI (`--backend vllm|deepseek`).
4. **Hội tụ tự nhiên toàn bộ kỹ thuật Chương 1–10 (không "nhồi cho đủ"):**

| Chương | Kỹ thuật trong giáo trình | Vai trò thực tế trong Final Project |
|---|---|---|
| **Ch 1** | `Agent`, `ReActConfig`, `EventBase`, `launch_console` | Vòng lặp thực thi lõi cho `FastConsult`, `Architect`, `CodeBuilder`; streaming event & console tương tác. |
| **Ch 2** | `ToolBase`, `ToolGroup`, `LocalSkillLoader`, `PermissionEngine` | Bộ tool tối giản (≤ 4 tool/agent), nạp `SKILL.md` theo tác vụ, khóa quyền ghi file chỉ trong thư mục blueprint. |
| **Ch 3** | `ContextConfig`, `Offloader`, `TracingMiddleware`, Prefix Cache | Khống chế input ≤ 3.500 token/lượt cho Gemma 4 trên 8 GB VRAM; offload kết quả dài; giữ prefix tĩnh ổn định. |
| **Ch 4** | `KnowledgeBase`, `ZvecStore` + BM25 Hybrid RAG, `LocalEmbeddingModel` | Chỉ mục lai toàn bộ 129 file (`docs/` + `code/`) chạy 100% offline bằng `fastembed` 384d. |
| **Ch 5** | `ReMeMiddleware` (`reme_bridge`), `OpenJudge` | Ghi nhớ quyết định kiến trúc qua phiên (0-LLM retrieval + deterministic cards, opt-in `--auto-memory`); cổng chấm điểm tùy chọn (`--judge`). |
| **Ch 6** | `SOPEngine`, `SOPStepBase`, AST Reconciler | Điều phối Deep Blueprint 4 mốc tuyến tính chuẩn của `agentscope==2.0.13` có cách ly ngữ cảnh; đối chiếu đồng bộ `BLUEPRINT.md` ↔ mã Python. |
| **Ch 7** | `SKILL.md` playbook + Program Self-Correction có kiểm chứng | Vòng tự sửa lỗi code có giới hạn (≤ 2 vòng) ngay bên trong bước `BuildAndVerifyStep` dựa trên traceback thật từ sandbox. |
| **Ch 8** | Trajectory logging & Reward/Eval schema | Ghi log trajectory JSONL chuẩn cấu trúc rollout + kết quả verify/judge để sẵn sàng làm dữ liệu RL/eval sau này. |
| **Ch 9** | `PermissionEngine` nhiều lớp & Safety Guardrails | Chặn path traversal, chặn đọc `.env`/file hệ thống, kiểm tra mã sinh ra cho bài toán nhạy cảm (như Server Agent) tách `is_read_only=True` vs hành động thay đổi trạng thái. |
| **Ch 10** | `BubblewrapBackend`, `SQLiteStateStore` (WAL đơn điệu), `ReplyBudgetControlMiddleware`, FastAPI `create_app` | Cô lập chạy thử mã sinh ra không mạng (`--unshare-all`), lưu sổ cái phiên tư vấn bền vững, chặn vòng lặp runaway, hàng đợi GPU single-flight và phục vụ HTTP. |

5. **Kiểm thử đầy đủ & Tài liệu tiếng Việt trọn vẹn:**
   - Bộ test offline toàn diện (`pytest`, không cần GPU hay API key) kiểm chứng cả luồng chuẩn, luồng tự sửa lỗi sandbox, cách ly `bwrap` (kể cả xác minh blueprint standalone không cần mount `code/`), và API FastAPI.
   - Bộ test live hỗ trợ chạy kiểm chứng trực tiếp với `--backend vllm` (Gemma 4 E4B/E2B) và `--backend deepseek`, gồm kịch bản thực tế *"Agent kết nối và theo dõi server"*.

### Phi mục tiêu (Non-Goals)
- Không xây giao diện Web SPA / React (người dùng đã chốt **Mức 2**: CLI + FastAPI HTTP API/OpenAPI + xuất file Blueprint).
- Không đóng gói Consultant thành MCP Server cho IDE trong v1 (có thể bổ sung sau theo mẫu Ch 2).
- Không bật xử lý ảnh/âm thanh đa phương thức của Gemma 4 (chủ động tắt encoder ảnh/âm thanh để giữ tối đa VRAM cho text + KV cache).
- Consultant **không** tự kết nối SSH hay thực thi lệnh lên server thật của người dùng; khi tư vấn *Server Monitoring Agent*, nó thiết kế và kiểm chứng code mẫu với bộ mock/read-only probe an toàn trong sandbox.
- Không chạy huấn luyện RL trọng số mô hình (GRPO/LoRA) trên 8 GB VRAM.

### Điều tuyệt đối tránh (Anti-Goals)
- **Bịa đặt API v0/v1 không tồn tại trong `agentscope==2.0.13`:** Sinh code dùng `agentscope.agents`, `InMemoryMemory`, `agentscope.init`, `ReActAgent`, `DialogAgent`, `ServiceToolkit`, `ModelWrapperBase`, `agentscope.pipelines`, hoặc sai chữ ký của `2.0.13`.
- **Ràng buộc ngược blueprint vào repo khóa học:** Để mã sinh ra import `shared.*` hay `chapter*.*` khiến người dùng không copy sang dự án công việc thật được.
- **Phình ngữ cảnh giết chết model 4B:** Nạp nguyên file tài liệu dài hoặc 15+ tool schema vào cùng 1 prompt làm Gemma 4 mất dấu, lặp tool hoặc tràn `--max-model-len`.
- **Phá hỏng `.venv` hiện có:** Cài `vllm` / PyTorch CUDA trực tiếp vào `.venv` gốc của `agentscope==2.0.13`.
- **Rò rỉ bí mật hoặc chạy code không tin cậy trực tiếp trên host:** Truyền `.env`/`DEEPSEEK_API_KEY` vào subprocess kiểm chứng, hoặc thực thi mã LLM vừa sinh ra ngoài sandbox `bwrap` (trên Linux có `bwrap`).
- **Hộp đen che giấu AgentScope:** Bọc `Agent`, `Toolkit`, `SOPEngine`, `Workspace` bằng lớp trừu tượng riêng khiến người học không nhìn thấy API thật của `agentscope==2.0.13`.

---

## 3. Ràng buộc thực tế (Constraints)

1. **Phần cứng & Thực tế VRAM của Gemma 4 trên RTX 3070 8 GB (đã đo đạc trực tiếp):**
   - Máy đích: **NVIDIA GeForce RTX 3070 8 GiB VRAM (~7,3 GiB trống)**, **Ampere `sm_86`**, Driver `595.112.07` (CUDA 13.2), **30 GiB RAM (~22 GiB trống)**, phân vùng `/` còn **176 GiB trống (60%)**, Linux có sẵn `/usr/bin/bwrap`, không có Docker.
   - Kích thước checkpoint chính thức Apache-2.0 của Google trên HuggingFace (ungated, không cần đăng nhập HF):
     - Cho **vLLM** (`compressed-tensors` QAT W4A16): `google/gemma-4-E4B-it-qat-w4a16-ct` (**`10,72 GiB`**), `google/gemma-4-E2B-it-qat-w4a16-ct` (**`7,75 GiB`**); community AWQ-INT4: `cyankiwi/gemma-4-E4B-it-AWQ-INT4` (`9,60 GiB`), `cyankiwi/gemma-4-E2B-it-AWQ-INT4` (`7,06 GiB`).
     - Cho phương án dự phòng **2B (`llama-server` GGUF)**: `google/gemma-4-E4B-it-qat-q4_0-gguf` (`gemma-4-E4B_q4_0-it.gguf`, **`4,80 GiB`** — nằm gọn 100% trong 7,3 GiB VRAM trống kèm ~2,5 GiB cho KV cache!), và `google/gemma-4-E2B-it-qat-q4_0-gguf` (`3,12 GiB`).
   - **Hệ quả kỹ thuật bắt buộc cho vLLM trên 8 GB VRAM:**
     - Truyền `--limit-mm-per-prompt '{"image":0,"audio":0}'`, `--enforce-eager`, `--max-model-len 8192` (có biến ghi đè `4096`), `--gpu-memory-utilization 0.85`, `--enable-prefix-caching`.
     - Bật parser native của Gemma 4: `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`.
     - Dùng `--cpu-offload-gb` (`e4b` ~5 GiB, `e2b` ~2 GiB) tận dụng 22 GiB RAM trống.
     - **Chính sách kiểm chứng và lùi tự động (theo quyết định 2B):** Bước cài đặt sẽ dựng `.venv-vllm` và chạy `probe_vllm.py` đo thực tế trên `e4b` → `e2b`. Nếu trên RTX 3070 8 GB, `vLLM` + `--cpu-offload-gb` gặp lỗi engine hoặc tốc độ quá thấp không đáp ứng được Deep Blueprint nhiều vòng, ta giữ nguyên bộ script `vLLM` (kèm báo cáo đo đạc thật trong tài liệu cho máy ≥12–16 GB VRAM) **và** kích hoạt script dự phòng `serve_llama_gguf.sh` chạy `google/gemma-4-E4B-it-qat-q4_0-gguf` (4,80 GiB) qua cùng cổng `http://127.0.0.1:8000/v1` để chạy kiểm chứng live end-to-end thật trên Gemma 4 E4B local (cũng như đối chiếu với `--backend deepseek`).
2. **Tách biệt môi trường Python (`uv`):**
   - `.venv` gốc repo giữ cố định Python 3.12 + `agentscope==2.0.13` và các extras hiện có (`dev`, `rag`, `memory`, `rl`, `infra`), **tuyệt đối không cài `vllm` vào đây**.
   - `vLLM` được cài riêng vào `.venv-vllm` (Python 3.12 qua `uv`, thêm vào `.gitignore`) bằng script `code/final_project/scripts/install_vllm.sh`.
3. **Bất biến cấu trúc repo hiện có:**
   - Không tạo `code/__init__.py` (tránh che module chuẩn `code` của Python). `pyproject.toml` dùng `where = ["code"]` và `pythonpath = ["code"]` nên mọi import của dự án dùng namespace `final_project.*` và `shared.*`.
   - Giữ `HF_HUB_DISABLE_XET=1` cho `fastembed` / `LocalEmbeddingModel`.
   - Không bao giờ commit `.env`, `.venv-vllm/`, weights, SQLite DB, chỉ mục cache hay thư mục `code/final_project/outputs/`.
   - Tuân thủ quy tắc git của người dùng: xong mỗi mốc hoàn chỉnh (đã test pass) thì commit và `git push origin main` ngay.
4. **Ràng buộc đã xác minh trực tiếp trên `.venv` (`agentscope==2.0.13`):**
   - `SOPEngine.reply_stream()` chạy tuyến tính tiến tới (`for index, step in enumerate(self.sop.steps)`), không nhảy lùi giữa các step, và dừng ngay khi một step kết thúc ở `SOPPhase.FAILED` → thiết kế phải gom vòng Build+Verify vào 1 `SOPStepBase` (xem mục 5.4).
   - `ReMeMiddleware.on_reply()` luôn chạy `_write_back()` (`auto_memory` gọi thêm LLM) trong `finally:` ở mọi chế độ → `FastConsultAgent` mặc định dùng read-only `memory_search` + `write_reme_daily_card` không tốn LLM, và chỉ gắn full `ReMeMiddleware` khi người dùng bật `--auto-memory` (xem mục 5.4).
   - `BubblewrapBackend` chỉ mount `--ro-bind` các thư mục hệ thống (`/usr`, `/lib`, `/etc`), không mount `.venv` hay `uv` CPython → Layer 2 dùng `bwrap --unshare-all` mount `--ro-bind` `.venv` + runtime `uv` Python 3.12, và **cố ý không mount `code/`** để cưỡng bức tính **Standalone 100% (1A)** của blueprint.
   - `agentscope.app.create_app` yêu cầu header `X-User-ID` cho `GET /health` (trả `422` nếu thiếu) → bổ sung `GET /healthz` không cần header cho probe hạ tầng.

---

## 4. Các phương án đã cân nhắc (Approaches)

| Phương án | Cơ chế lõi | Đánh đổi | Kết luận |
|---|---|---|---|
| **Hướng A — Single Agent "Ngữ cảnh siêu gọn"** | 1 `Agent` ReAct duy nhất dùng `ToolGroup`, Hybrid RAG, `Offloader`, `ReMe`, và 1 tool verify sandbox. | **Ưu:** Ít lượt LLM nhất (2–4 lượt), KV prefix ổn định. **Nhược:** 1 context window 4k–8k phải gánh cả tra cứu, kiến trúc và sinh/sửa nhiều file code → model 4B dễ sót API thật hoặc quên kiểm chứng ở bài toán nhiều chương. | Loại |
| **Hướng B — Hybrid `SOPEngine` + Micro-Agents cách ly ngữ cảnh** | Tách 2 luồng: *Fast Consult* (1 agent gọn, 1–2 lượt) và *Deep Blueprint* (`SOPEngine` 4 mốc tuyến tính chuẩn: Deterministic Course+API Grounder → Architect → Build+SandboxVerify có tự sửa ≤ 2 vòng → Finalize, kèm `finally` persistence khi `FAILED`). | **Ưu:** Mỗi pha LLM chỉ thấy đúng 1 việc với context sạch (~2k–3,5k token) nên **Gemma 4 E4B/E2B chạy ổn định mà vẫn sinh được bộ code Standalone đã kiểm chứng chạy thật**; tổng chỉ 3–5 lượt LLM; thể hiện trọn vẹn Ch 1–10. **Nhược:** Nhiều module hơn Hướng A (~8 module), cần hợp đồng gói bàn giao chặt giữa các mốc. | **Đã chọn** |
| **Hướng C — Autonomous Multi-Agent Team (`TeamPipeline`)** | Coordinator tự động điều phối 3–4 specialist sub-agents qua đối thoại động. | **Ưu:** Rất linh hoạt trên model cloud mạnh. **Nhược:** Khắc tinh của model 4B local trên 8 GB VRAM (8–15 lượt LLM lồng nhau, dễ gọi lặp sub-agent, độ trễ rất cao). | Loại |

**Lựa chọn của người dùng:** **Hướng B** + **Mức 2** (CLI + FastAPI Service + Xuất & Kiểm chứng code trong `bwrap` sandbox) + **1A** (Blueprint Standalone 100%) + **2B** (`vLLM` chính + dự phòng `llama-server` GGUF 4,8 GiB nếu vLLM gặp tường 8 GB VRAM).

---

## 5. Kiến trúc hệ thống chi tiết (System Architecture)

### 5.1. Sơ đồ tổng thể

```mermaid
flowchart TD
    User["Người dùng (CLI / FastAPI HTTP)"] --> Entry["CLI & FastAPI Service\n(agentscope.app.create_app + /healthz + /api/v1/*)"]
    Entry --> Router{"Chế độ chạy"}

    Router -->|"consult / console\n(Hỏi-đáp nhanh)"| Fast["FastConsultAgent\n(ReAct ≤6 bước, ≤4 tools, ContextConfig+Offloader)"]
    Router -->|"blueprint\n(Thiết kế & xuất code)"| SOP["Deep Blueprint SOPEngine\n(4 mốc tuyến tính + finally persist)"]

    subgraph Grounding["Tầng Tri thức & Ký ức (100% Offline)"]
        RAG["CourseIndexer\nZvecStore (384d) ∪ BM25\n(129 file docs/ + code/)"]
        AST["ApiSymbolIndex\nChữ ký thật agentscope==2.0.13\n(Allowlist cho codegen Standalone)"]
        Skills["LocalSkillLoader\n(3 SKILL.md playbooks)"]
        ReMe["ReMe (0-LLM search & daily_write)\n+ SQLiteStateStore (WAL)"]
    end

    Fast <--> Grounding

    subgraph Pipeline["Deep Blueprint SOPEngine (4 mốc tuyến tính chuẩn 2.0.13)"]
        S1["1. CourseGroundStep (SOPStepBase)\nPython xác định, 0 LLM → Gói ≤1.800 token"]
        S2["2. ArchitectStep (SOPStepBase)\nArchitectAgent (context sạch) → BLUEPRINT.md"]
        S3["3. BuildAndVerifyStep (SOPStepBase, max_attempts=3)\nCodeBuilderAgent → Lớp 1 (AST/API/Standalone)\n→ Lớp 2 (bwrap --unshare-all pytest, không mount code/)\n(tự sửa gọn ≤2 vòng bên trong step)"]
        S4["4. FinalizeStep (SOPStepBase)\nChạy khi VERIFIED (+ OpenJudge tùy chọn)"]
        S1 --> S2 --> S3
        S3 -->|"Đạt kiểm chứng"| S4
        S3 -->|"Hết 3 lần thử → SOPPhase.FAILED"| PostFail["finally: persist_blueprint_outcome()\nXuất nhãn UNVERIFIED + SQLite failed + Trajectory"]
    end

    SOP --> S1
    S1 <--> Grounding
    S4 --> ReMe
    PostFail --> ReMe

    subgraph Models["ModelFactory (Đổi bằng 1 biến env / CLI flag)"]
        Local["Local OpenAI-compatible Server\nOpenAIChatModel → 127.0.0.1:8000/v1\nChính: vLLM (e4b | e2b) · Dự phòng 2B: llama-server GGUF"]
        DS["DeepSeek Cloud\nDeepSeekChatModel\ndeepseek-chat | deepseek-reasoner"]
    end

    Fast --> Models
    S2 --> Models
    S3 --> Models
```

### 5.2. Tầng Model có thể chuyển đổi (`ModelFactory` — Local vLLM / GGUF ↔ DeepSeek)
- **Giao diện thống nhất:** `create_consultant_model(backend=None, profile=None, max_tokens=..., temperature=...) -> ChatModelBase` trả trực tiếp class chuẩn của `agentscope==2.0.13` (không bọc `ChatModelBase`):
  - **`backend="vllm"` (mặc định; hỗ trợ mọi server chuẩn OpenAI `/v1` cục bộ kể cả fallback `llama-server`):** Tạo `OpenAIChatModel` với `OpenAICredential(api_key=SecretStr(LOCAL_LLM_API_KEY), base_url=LOCAL_LLM_BASE_URL)` (mặc định `http://127.0.0.1:8000/v1`, `api_key="local-vllm"`), `context_size=8192` (qua `LOCAL_LLM_CONTEXT_SIZE` / `VLLM_CONTEXT_SIZE`), `parallel_tool_calls=False` *(quyết định kỹ thuật của mình: tắt gọi nhiều tool song song trên model 4B giảm lỗi parse và ghi đè file)*.
  - **`backend="deepseek"`:** Gọi trực tiếp `shared.config.create_deepseek_model(...)` (`DeepSeekChatModel`, tôn trọng `DEEPSEEK_MODEL` và `DEEPSEEK_API_KEY` trong `.env`).
- **Tương thích Gemma 4 reasoning & tool parser:**
  - Server vLLM bật `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`.
  - Bổ sung bộ chuẩn hóa phòng vệ nhẹ ở tầng trích xuất văn bản của Blueprint (lọc sạch thẻ `<|channel>thought...<channel|>` nếu một server chưa tách triệt để) để không làm bẩn file code xuất ra.
- **Các profile local đóng gói sẵn:**
  - `serve_vllm.sh e4b` *(mặc định)*: `google/gemma-4-E4B-it-qat-w4a16-ct`, `--max-model-len 8192`, `--gpu-memory-utilization 0.85`, `--cpu-offload-gb 5`, `--enforce-eager`, `--enable-prefix-caching`, `--limit-mm-per-prompt '{"image":0,"audio":0}'`.
  - `serve_vllm.sh e2b`: `google/gemma-4-E2B-it-qat-w4a16-ct`, `--max-model-len 8192`, `--gpu-memory-utilization 0.85`, `--cpu-offload-gb 2` (cho phép ghi đè `VLLM_MODEL` sang `cyankiwi/gemma-4-E2B-it-AWQ-INT4`).
  - `serve_llama_gguf.sh e4b|e2b` *(dự phòng theo quyết định 2B)*: Khởi chạy `llama-server` phục vụ `google/gemma-4-E4B-it-qat-q4_0-gguf` (`4,80 GiB`) hoặc `E2B` (`3,12 GiB`) trên đúng cổng `127.0.0.1:8000/v1` với `--jinja` (tool calling native), `-c 8192`, `-ngl 99` (100% GPU VRAM trên RTX 3070 8 GB).
- **Thông điệp lỗi rõ ràng khi chưa bật local server:** Nếu `backend="vllm"` không kết nối được `127.0.0.1:8000`, báo lỗi ngắn gọn kèm đúng lệnh gợi ý khởi chạy `serve_vllm.sh` / `serve_llama_gguf.sh` hoặc chạy ngay với `--backend deepseek`.

### 5.3. Tầng Tri thức khóa học & Chống bịa API (`CourseIndexer` + `ApiSymbolIndex`)
- **Corpus nội bộ:** Quét và đánh chỉ mục toàn bộ `docs/part01/*.md`, `docs/part02/*.md`, `docs/guide/*.md`, `README.md`, và mã nguồn non-test trong `code/chapter01/`–`code/chapter10/` + `code/shared/`. Mỗi chunk lưu metadata: `source_path`, `chapter` (`ch01`..`ch10` | `guide`), `section_title`, `line_start`, `line_end`, `kind` (`doc` | `code`).
- **Hybrid Retrieval (Ch 4):** Hợp nhất (`dense ∪ BM25`) giữa `ZvecStore` (`LocalEmbeddingModel` 384d từ `shared.embeddings`, 100% offline) và BM25, hợp hạng theo RRF.
- **Deterministic `ApiSymbolIndex` tách 2 bảng rõ ràng *(theo quyết định 1A Standalone)*:**
  1. **Bảng `agentscope_api` (Allowlist cho sinh code Standalone):** Quét tĩnh bằng `ast` toàn bộ các biểu tượng `agentscope.*` được dùng thật trong `code/chapter01/`–`code/chapter10/`, kết hợp `inspect.signature` trực tiếp trên gói `agentscope==2.0.13` trong `.venv`, phân theo từng chương (Ch 1 → Ch 10). Đây là bảng chữ ký được nạp vào `CodeBuilderAgent`.
  2. **Bảng `course_patterns` (Chỉ để tham chiếu học tập & trích dẫn trong `BLUEPRINT.md`):** Ánh xạ tên mẫu thiết kế/file trong `code/chapter01/`–`code/chapter10/` để Architect trích dẫn nguồn học, nhưng **cấm** `CodeBuilderAgent` import trực tiếp `shared.*` hay `chapter*.*`.
  3. **Danh sách API v0/v1 bị cấm *(đã hiệu chỉnh theo Builder Check)*:** Chỉ gồm các API thực sự không tồn tại trong `agentscope==2.0.13`: `agentscope.agents`, `InMemoryMemory`, `agentscope.init`, `ReActAgent`, `DialogAgent`, `ServiceToolkit`, `ModelWrapperBase`, `agentscope.pipelines`. *(Lưu ý: `agentscope.formatter.OpenAIChatFormatter` **tồn tại** trong `2.0.13` và là formatter hợp lệ cho mock `ChatModelBase` trong `test_offline.py`, nên **không** nằm trong danh sách cấm.)*
- **Skills (`LocalSkillLoader`, Ch 2 & Ch 7):** 3 playbook Markdown ngắn gọn trong `code/final_project/consultant/skills/`:
  1. `architecture-advisor/SKILL.md`: Quy tắc ánh xạ bài toán người dùng (ví dụ *Server Monitoring*, *Support Bot*, *Code Reviewer*) sang đúng tổ hợp kỹ thuật Ch 1–10.
  2. `agentscope-codegen/SKILL.md`: Quy tắc viết bộ mã **Standalone 100%** trên `agentscope==2.0.13` (tự tạo model factory nhỏ ~15–20 dòng hỗ trợ vLLM/DeepSeek, không import `shared.*`/`chapter*.*`, tách `is_read_only=True` vs write, gắn `PermissionEngine` + `ReplyBudgetControlMiddleware`, kèm `test_offline.py` dùng mock `ChatModelBase` + `OpenAIChatFormatter`).
  3. `small-model-ops/SKILL.md`: Quy tắc tối ưu cho model local 4B (ngân sách token, context isolation, offloading, prefix caching).

### 5.4. Hai luồng vận hành & Tầng Kiểm chứng Sandbox 2 lớp
*(Các quyết định điều chỉnh kiến trúc kỹ thuật bên dưới được tôi chốt sau Builder Check để khớp 100% cơ chế thật của `agentscope==2.0.13`.)*

1. **Luồng Fast Consult (`ConsultantAgent`):**
   - `Agent` với `ReActConfig(max_iters=6)`, `ContextConfig` giới hạn chặt lịch sử + `Offloader` đẩy output tool dài ra đĩa (Ch 3), `ReplyBudgetControlMiddleware` (Ch 10), `PermissionEngine` (chỉ đọc).
   - **Chiến lược ReMe tối ưu cho 4B *(quyết định kỹ thuật của mình)*:** Mặc định **không** gắn trực tiếp `ReMeMiddleware` vào vòng lặp `on_reply` của `FastConsultAgent` (vì `ReMeMiddleware.on_reply()` luôn kích hoạt `auto_memory` gọi thêm LLM sau mọi lượt, phá vỡ mục tiêu 1–2 lượt trên 4B CPU-offload). Thay vào đó, `FastConsultAgent` dùng tool `memory_search` chỉ đọc (0 LLM calls, gọi qua `reme_bridge.search_reme_memories` bằng `LocalEmbeddingModel` 384d + BM25), và lưu thẻ ký ức bằng `write_reme_daily_card` khi chạy `Deep Blueprint` hoặc khi người dùng truyền `--remember`. Cung cấp thêm cờ tùy chọn `--auto-memory` để gắn đầy đủ `ReMeMiddleware(chat_model=active_model)` khi người dùng muốn thử nghiệm trên DeepSeek hoặc E2B tốc độ cao.
   - Bộ **4 tool tối giản**: `search_course_hybrid`, `read_course_excerpt` *(chặn đọc ngoài `docs/` & `code/`, chặn `.env`)*, `lookup_agentscope_api`, và `memory_search`.
2. **Luồng Deep Blueprint (`SOPEngine` 4 mốc tuyến tính chuẩn `2.0.13` + `finally` persistence *(quyết định kỹ thuật của mình)*):**
   - Đầu ra mặc định ghi vào `code/final_project/outputs/blueprints/<timestamp>-<slug>/` (CLI có cờ `--out-dir` được kiểm soát bởi `PermissionEngine`; HTTP API chỉ ghi trong thư mục server quản lý) gồm:
     - `BLUEPRINT.md` (tư vấn kiến trúc, bảng ánh xạ chương Ch 1–10 có đường dẫn nguồn thật, sơ đồ Mermaid, checklist production & bảo mật)
     - `agent.py`, `tools.py`, `test_offline.py` (**Standalone 100%**, chỉ dùng `agentscope==2.0.13` + stdlib/PyPI)
     - `verification_report.json` (bằng chứng kiểm chứng lớp 1 + lớp 2 + lịch sử từng vòng sửa)
   - **4 bước tuyến tính trong `SOPEngine`:**
     1. **`CourseGroundStep(SOPStepBase)` (0 LLM):** Phân tích yêu cầu → chạy Hybrid RAG + trích bảng chữ ký `agentscope_api` + tra cứu dự án cũ từ ReMe → đóng gói Grounding Packet **≤ 1.800 token**.
     2. **`ArchitectStep(SOPStepBase)`:** Gọi `ArchitectAgent` trong ngữ cảnh sạch (không cần tool `_GenerateStructuredOutput` nặng nề của `SOPStep` trên model 4B) → kiểm tra đủ mục bắt buộc và xuất `BLUEPRINT.md`.
     3. **`BuildAndVerifyStep(SOPStepBase, max_attempts=3)`:** Thực hiện vòng lặp **Sinh mã → Kiểm chứng 2 lớp → Tự sửa gọn** (tối đa 2 vòng sửa = 3 lần thử) hoàn toàn phù hợp cơ chế retry nội bước của `SOPEngine`:
        - **Lớp 1 — Kiểm tra tĩnh an toàn trên host (không thực thi mã sinh ra):**
          1. `ast.parse()` toàn bộ `*.py`.
          2. Kiểm tra mọi `import` / `from ... import ...`: xác minh biểu tượng `agentscope.*` có thật trong `agentscope==2.0.13`, chặn API v0/v1 trong danh sách cấm, **chặn mọi import `shared.*` hoặc `chapter*.*` (cưỡng bức Standalone 1A)**, và đối chiếu tên symbol giữa `BLUEPRINT.md` ↔ `*.py` (kế thừa Ch 6 `reconciler.py`).
          3. Kiểm tra quy tắc an toàn cơ bản (không `subprocess(..., shell=True)` không kiểm soát, không đọc `.env`, có tách `is_read_only` cho tool).
        - **Lớp 2 — Thực thi cô lập trong Sandbox (`bwrap` Ch 10):**
          - Trên Linux có `/usr/bin/bwrap`: dùng `BubblewrapBackend(..., share_net=False)` kiểm chứng cơ bản, và chạy `pytest -q test_offline.py` trong `bwrap --unshare-all --new-session --die-with-parent` với:
            - `--ro-bind` thư mục hệ thống + `.venv` + runtime `uv` Python 3.12 (chỉ đọc),
            - **Cố ý KHÔNG mount thư mục `code/` của repo** để chứng minh blueprint chạy 100% Standalone,
            - `--bind` duy nhất thư mục blueprint vào `/workspace` (`--chdir /workspace`),
            - `env -i` (**tuyệt đối không có `DEEPSEEK_API_KEY` hay `.env`**), `python -I`, timeout `20s`, giới hạn `RLIMIT_AS` / `RLIMIT_CPU`.
          - Nếu môi trường không có `bwrap`: fallback sang `LocalWorkspace` + subprocess `python -I` đã làm sạch môi trường (`PYTHONPATH=/workspace` để không thấy `code/`) + `RLIMIT` kèm cảnh báo rõ trong `verification_report.json`.
        - Nếu Lớp 1 hoặc Lớp 2 thất bại: gọi `self.record(state, False, compact_error_packet)` (gói phản hồi ≤ 600 token chỉ gồm file lỗi + dòng lỗi + chữ ký API đúng) để `SOPEngine` tự chạy lần thử kế tiếp; nếu hết 3 lần thử thì bước chuyển sang `SOPPhase.FAILED` đúng ngữ nghĩa thật của `SOPEngine`.
     4. **`FinalizeStep(SOPStepBase)`:** Chạy khi `BuildAndVerifyStep` đạt `VERIFIED` (chạy thêm `OpenJudge` nếu bật `--judge`).
   - **Đảm bảo lưu vết ở mọi nhánh (`try/finally` quanh `SOPEngine`):** Dù `SOPEngine` kết thúc ở `COMPLETED` (`VERIFIED`) hay dừng ở `FAILED` (`UNVERIFIED` sau 2 vòng sửa), hàm `persist_blueprint_outcome()` luôn chạy để ghi `verification_report.json`, cập nhật `SQLiteStateStore` (WAL đơn điệu `pending → running → verified|failed`), ghi thẻ tóm tắt vào `ReMe` (khi `VERIFIED` hoặc ghi nhận lỗi), và ghi trajectory JSONL chuẩn Ch 8 — không bao giờ làm mất sản phẩm hay gian lận trạng thái.

### 5.5. Giao diện CLI & FastAPI Production Service (`create_app`)
- **CLI (`uv run python -m final_project.consultant.cli ...`):**
  - `index`: Xây/làm mới chỉ mục Hybrid RAG + `ApiSymbolIndex` từ `docs/` và `code/`.
  - `probe`: Kiểm tra kết nối backend (`vllm` hoặc `deepseek`), tool calling, reasoning parser và tốc độ tok/s.
  - `consult "<câu hỏi>" [--remember] [--auto-memory]`: Chạy Fast Consult, in streaming + trích dẫn chương/file.
  - `blueprint "<mô tả agent cần xây>" [--out-dir ...] [--judge]`: Chạy Deep Blueprint `SOPEngine`, xuất bộ mã Standalone + chạy sandbox verify.
  - `console`: Mở hội thoại liên tục trên terminal (`launch_console` / CLI loop).
  - `serve [--host 127.0.0.1] [--port 8080]`: Khởi chạy FastAPI service bằng `uvicorn`.
  - Mọi lệnh đều nhận `--backend vllm|deepseek`, `--profile e4b|e2b`, `--model <tên-model>`.
- **FastAPI Service (`service.py`) *(hợp đồng HTTP được tôi chốt sau Builder Check)*:**
  - Xây trực tiếp từ `agentscope.app.create_app(storage=AsyncSQLAlchemyStorage(sqlite+aiosqlite), message_bus=InMemoryMessageBus(), workspace_manager=LocalWorkspaceManager(...), allowed_stdio_commands=[])` (kế thừa chuẩn an toàn Ch 10).
  - **Cơ chế an toàn & chống nghẽn GPU:**
    - Dùng `asyncio.Semaphore(1)` (single-flight) khi chạy backend local (`vllm` / `llama-server`) để tránh 2 yêu cầu đồng thời làm OOM 8 GB VRAM.
    - **Phạm vi người dùng (`X-User-ID`):** Các endpoint `/api/v1/*` nhận header `X-User-ID` tùy chọn (mặc định `"default"` để dùng đơn người cục bộ thuận tiện, và tự cô lập phiên SQLite + không gian thẻ ReMe khi truyền nhiều user khác nhau). Riêng `GET /healthz` không yêu cầu header.
    - **Đường dẫn đầu ra qua HTTP:** `POST /api/v1/blueprint` **luôn** ghi vào thư mục do server quản lý (`outputs/blueprints/<user_id>/<timestamp>-<slug>/`), không nhận đường dẫn hệ thống tùy ý từ client HTTP.
  - **Danh sách endpoint bổ sung:**
    - `GET /healthz`: Trả trạng thái service, chỉ mục RAG, sandbox `bwrap`, và cấu hình backend (HTTP 200, không cần `X-User-ID`).
    - `POST /api/v1/consult`: Trả lời tư vấn nhanh (JSON hoặc SSE streaming).
    - `POST /api/v1/blueprint`: Mặc định trả `202 Accepted` + `session_id` và chạy tác vụ Deep Blueprint ở nền (tránh timeout HTTP khi chạy trên 8 GB VRAM), theo dõi qua `GET /api/v1/sessions/{session_id}` hoặc stream sự kiện tiến độ qua `GET /api/v1/sessions/{session_id}/events` (SSE). Hỗ trợ thêm `?wait=true` cho client/script đơn giản muốn nhận trọn kết quả đồng bộ.
    - `GET /api/v1/sessions` & `GET /api/v1/sessions/{session_id}`: Tra cứu sổ cái SQLite theo `X-User-ID`.

---

## 6. Cấu trúc thư mục & Danh mục sản phẩm (Deliverables)

```text
how-agentic-agentscope/
├── .env.example                                  # Bổ sung CONSULTANT_BACKEND, LOCAL_LLM_* / VLLM_* (giữ DEEPSEEK_*)
├── .gitignore                                    # Bổ sung .venv-vllm/, code/final_project/outputs/
├── README.md                                     # Thêm mục Final Project ở cuối lộ trình 10 chương
├── code/
│   ├── README.md                                 # Thêm bảng lệnh chạy Final Project
│   └── final_project/
│       ├── __init__.py
│       ├── README.md                             # Hướng dẫn chạy nhanh Final Project
│       ├── scripts/
│       │   ├── install_vllm.sh                   # Cài vLLM vào .venv-vllm tách biệt + kiểm tra GPU/CUDA/đĩa
│       │   ├── serve_vllm.sh                     # Khởi chạy vLLM với profile e4b | e2b cho RTX 3070 8 GB
│       │   ├── serve_llama_gguf.sh               # Dự phòng 2B: phục vụ google/gemma-4-E4B-it-qat-q4_0-gguf (4,8 GiB)
│       │   └── probe_vllm.py                     # Kiểm chứng /v1/models, tool calling, reasoning parser, tok/s, VRAM
│       ├── consultant/
│       │   ├── __init__.py
│       │   ├── config.py                         # BackendConfig & ModelFactory (vllm/local ↔ deepseek)
│       │   ├── indexer.py                        # Hybrid RAG (ZvecStore ∪ BM25) + ApiSymbolIndex (Standalone allowlist)
│       │   ├── memory.py                         # ReMe (0-LLM search + daily_write) + SQLiteStateStore + Trajectory JSONL
│       │   ├── tools.py                          # ToolBase + PermissionEngine + ToolGroup
│       │   ├── verifier.py                       # Kiểm chứng 2 lớp (AST/API/Standalone/Reconcile + bwrap pytest)
│       │   ├── pipeline.py                       # FastConsultAgent + DeepBlueprint SOPEngine (4 mốc) + OpenJudge
│       │   ├── service.py                        # FastAPI create_app + /healthz + /api/v1/* (async 202 + SSE + ?wait=true)
│       │   ├── cli.py                            # CLI đa lệnh (index, probe, consult, blueprint, console, serve)
│       │   └── skills/
│       │       ├── architecture_advisor/SKILL.md
│       │       ├── agentscope_codegen/SKILL.md
│       │       └── small_model_ops/SKILL.md
│       └── tests/
│           ├── test_final_offline.py             # Bộ test offline toàn diện (không cần GPU/API)
│           └── test_final_live.py                # Bộ test live (Local Gemma 4 & DeepSeek, gồm case Server Agent)
└── docs/
    └── final_project/
        ├── architecture.md                       # Tài liệu kiến trúc Final Project + tối ưu model 4B + trace thật
        └── vllm-gemma4-guide.md                  # Hướng dẫn chi tiết cài đặt, đo đạc & xử lý lỗi vLLM / GGUF Gemma 4
```

---

## 7. Ranh giới quyết định (Decided vs Proposed vs Left to Builder)

### Các quyết định đã được người dùng chốt
- **Phạm vi & mục đích:** Final Project chuẩn production bám sát kiến thức và code của 10 chương trong repo này, tư vấn xây dựng nhiều AI Agent mới trong công việc kèm code ví dụ đầy đủ (ví dụ chuẩn: *Agent kết nối và theo dõi server*).
- **Code Blueprint xuất ra (1A):** **Độc lập 100% (Standalone)** — chỉ phụ thuộc `agentscope==2.0.13` + stdlib/PyPI, không import `shared.*` hay `chapter*.*`.
- **Model & Runtime (2B):** Mặc định **Gemma 4 E4B** (fallback **Gemma 4 E2B**) cài đặt và chạy qua **vLLM** local kèm hướng dẫn & script chi tiết; nếu thực nghiệm trên RTX 3070 8 GB cho thấy vLLM offload bị lỗi/quá chậm thì có thêm script dự phòng `llama-server` GGUF (`google/gemma-4-E4B-it-qat-q4_0-gguf`, 4,80 GiB) trên cùng cổng OpenAI `/v1`; hỗ trợ chuyển sang **DeepSeek Cloud** bằng cấu hình. Ổ đĩa `/` đã dọn còn **176 GiB trống**.
- **Giao diện & Đầu ra (Mức 2):** CLI + FastAPI Service (`create_app`) + Xuất & kiểm chứng code trong sandbox `bwrap`.
- **Kiến trúc Agent (Hướng B):** Hybrid `SOPEngine` + Micro-Agents cách ly ngữ cảnh.
- **Quy trình Git:** Hoàn thiện xong từng mốc đã kiểm thử đạt thì commit và `git push origin main` ngay.

### Các lựa chọn kỹ thuật tôi đã chốt *(mời bạn rà nhanh khi duyệt)*
1. **Tách môi trường `.venv-vllm`:** Cài `vLLM` vào `.venv-vllm` riêng biệt để không xung đột dependency với `.venv` gốc (`agentscope==2.0.13`).
2. **Cấu trúc `SOPEngine` 4 mốc tuyến tính + `finally` persistence:** Gom `CodeBuilder` + `SandboxVerify` vào `BuildAndVerifyStep(SOPStepBase, max_attempts=3)` cho khớp cơ chế chạy tuyến tính của `agentscope==2.0.13`; giữ nguyên ngữ nghĩa `SOPPhase.FAILED` khi hết vòng sửa nhưng vẫn luôn lưu kết quả `UNVERIFIED` + SQLite WAL + trajectory trong khối `try/finally`.
3. **Chiến lược ReMe tiết kiệm lượt gọi LLM cho 4B:** `FastConsultAgent` mặc định dùng tool `memory_search` chỉ đọc (0 LLM calls) + ghi thẻ xác định `write_reme_daily_card` sau Deep Blueprint (và `consult --remember`); cung cấp cờ `--auto-memory` cho ai muốn bật `ReMeMiddleware` đầy đủ.
4. **Hợp đồng HTTP `/api/v1/*`:** `POST /api/v1/blueprint` chạy async nền trả `202 Accepted` + `session_id` + single-flight `Semaphore(1)` cho GPU 8 GB (hỗ trợ stream SSE và `?wait=true`); `X-User-ID` tùy chọn (mặc định `"default"`); đường dẫn xuất file qua HTTP luôn do server quản lý; thêm `GET /healthz` không cần header.
5. **Danh sách API v0/v1 bị cấm chính xác theo `2.0.13`:** Gỡ `OpenAIChatFormatter` khỏi danh sách cấm (vì tồn tại hợp lệ trong `2.0.13` và cần cho mock `test_offline.py`).
6. **Tối ưu mặc định cho model 4B:** `parallel_tool_calls=False` trên backend local, vòng tự sửa sandbox tối đa 2 vòng, `OpenJudge` bật qua cờ `--judge`.

### Những chi tiết để lại cho bước lập kế hoạch & triển khai (Left to Builder)
- Kích thước chunk Markdown/Python cụ thể, hệ số RRF giữa dense và BM25, và định dạng cache chỉ mục trên đĩa.
- Câu chữ prompt chi tiết của `FastConsultAgent`, `ArchitectAgent`, `CodeBuilderAgent` và nội dung cụ thể của 3 file `SKILL.md`.
- Schema Pydantic chi tiết cho request/response của các endpoint `/api/v1/*` và định dạng in đẹp trên terminal.
- Cấu trúc mock model, fixture và chi tiết các ca kiểm thử trong `test_final_offline.py` và `test_final_live.py`.
