# how-agentic-agentscope

Giáo trình tiếng Việt kết hợp **nền tảng lý thuyết bản chất** của [`how-agentic`](https://github.com/datawhalechina/how-agentic) (Datawhale) với **kiến trúc và mã nguồn production** trên **AgentScope 2.0.13** và **AgentScope Open Stack** (`ReMe`, `OpenJudge`, `Trinity-RFT`, `TuFT`, `AgentTeams`, `Agent Service`).

Mỗi chương đi theo một mạch thống nhất:

1. **Nguyên lý bản chất (First Principles):** Vì sao cơ chế này tồn tại và phải tự xử lý những gì nếu viết từ đầu.
2. **Mổ xẻ Framework:** Đối chiếu trực tiếp từng cơ chế gốc với class/module thật trong `agentscope==2.0.13` (không dùng kiểu "hộp đen").
3. **Thực hành chạy thật:** Mã nguồn đầy đủ trong `code/chapterNN/` kiểm thử được trực tiếp trên máy cá nhân với `DEEPSEEK_API_KEY`, Python 3.12 (`uv`), CPU/RTX 3070 8 GB và không cần Docker.

---

## Lộ trình 10 chương

### Phần 1 — Nền tảng AI Agent (tiến hóa dự án *Travel Assistant*)

| Chương | Chủ đề | Trọng tâm AgentScope 2.0.13 | Mã nguồn | Trạng thái |
| --- | --- | --- | --- | --- |
| Ch 1 | Nhận thức về Agent | `Agent`, `ReActConfig`, `DeepSeekChatModel`, `Toolkit`, `EventBase`, `launch_console` | `code/chapter01/` | ✅ |
| Ch 2 | Công cụ & Thực thi | `ToolBase`, `ToolMiddlewareBase`, `MCPClient` (StdIO), `LocalSkillLoader`, `ToolGroup`, `PermissionEngine` | `code/chapter02/` | ✅ |
| Ch 3 | Hiểu ngữ cảnh | `ContextConfig`, `Offloader`, `ReplyBudgetControlMiddleware`, `TracingMiddleware`, `ModelRouterMiddleware` | `code/chapter03/` | ✅ |
| Ch 4 | Tri thức & Ký ức | `KnowledgeBase`, `ZvecStore`, `LocalEmbeddingModel`, `RAGMiddleware`, `AgenticMemoryMiddleware` | `code/chapter04/` | ✅ |

### Phần 2 — Chuyên đề Thiết kế & Production (AgentScope Open Stack)

| Chương | Chủ đề | Trọng tâm AgentScope 2.0.13 + Open Stack | Mã nguồn | Trạng thái |
| --- | --- | --- | --- | --- |
| Ch 5 | Ký ức của Agent | `ReMe` (`reme-ai`, `ReMeMiddleware`), `OpenJudge`, mẫu cấu hình `TuFT` | `code/chapter05/` | ✅ |
| Ch 6 | Cộng tác Đa Agent | `TeamPipeline`, `GoalPipeline`, `SOPEngine`, `A2AAgent`, `OpenJudge`, kiến trúc `AgentTeams` | `code/chapter06/` | ✅ |
| Ch 7 | Agent Tự tiến hóa | Hot-reload `Skill` (`SKILL.md`), `ReMe`, `OpenJudge`, `TracingMiddleware` | `code/chapter07/` | ✅ |
| Ch 8 | Agentic RL | Rollout trajectories, `OpenJudge` reward, GRPO vs GiGPO, YAML chuẩn `Trinity-RFT` / `TuFT` | `code/chapter08/` | ✅ |
| Ch 9 | Embodied Agent | High-level Planner, `SteeringMiddleware`, `PermissionEngine`, Tabletop Kitchen Sim 2D, `RealtimeAgent` | `code/chapter09/` | ✅ |
| Ch 10 | Agent Infra | `BubblewrapWorkspace`, SQLite checkpoint (`storage-sql`), `TaskCreate`/`TaskUpdate`, FastAPI `create_app` | `code/chapter10/` | ✅ |

---

## Final Project — AI-Agent Consultant

Sau 10 chương, dự án cuối khóa [`code/final_project/`](code/final_project/README.md) ghép nối toàn bộ **Ch 1–10** thành một **AI-Agent Consultant** dùng thật trên `agentscope==2.0.13`:

- **Kiến trúc Hướng B (`SOPEngine` 4 bước + Micro-Agents cách ly ngữ cảnh):** `FastConsultAgent` chỉ đọc có trích dẫn nguồn và `DeepBlueprint` sinh bộ mã **Standalone 100%** (`BLUEPRINT.md`, `agent.py`, `tools.py`, `test_offline.py`).
- **Tối ưu cho Local 4B & nâng cấp 1 cờ lên Cloud:** Đã đo đạc thực tế trên RTX 3070 8 GB (`llama-server b13844` GGUF E4B `4.80 GiB` đạt `~100 tok/s`, `3764–3792 / 8192 MiB`, `-c 12288`) đối chiếu `vLLM 0.36.0` và **DeepSeek Cloud** (`VERIFIED` attempt 1 trong `19.4623s`, `6 passed in 0.83s` trong `bwrap --unshare-all`).
- **Grounding & kiểm chứng tất định:** Hybrid RAG `ZvecStore 384d ∪ BM25 + RRF` (`113` tệp / `1.400` chunks), `ApiSymbolIndex` (`109` biểu tượng `2.0.13`, `8` API cũ bị cấm), ReMe 0-LLM, SQLite WAL đơn điệu, và FastAPI Service (`agentscope.app.create_app`, `/healthz`, async `202` + SSE).

Tài liệu Final Project:
- [`docs/final_project/architecture.md`](docs/final_project/architecture.md) — Kiến trúc Ch 1–10, 4 trụ cột kỹ thuật, walkthrough trace thật *"Server Monitoring Agent"* (Local Gemma 4 E4B vs DeepSeek Cloud) & checklist production.
- [`docs/final_project/vllm-gemma4-guide.md`](docs/final_project/vllm-gemma4-guide.md) — Cài đặt `.venv-vllm`, toán VRAM RTX 3070 8 GB, bảng benchmark thật, `probe_vllm.py`, chuyển đổi 1 dòng Local ↔ DeepSeek & xử lý sự cố.
- [`code/final_project/README.md`](code/final_project/README.md) — Quickstart 6 lệnh CLI, FastAPI + `curl` và kiểm thử offline/live.

---

## Hoàn thành lộ trình 10/10 chương + Final Project

Cả **Phần 1** (Ch 1–4: tiến hóa dự án *Travel Assistant* từ vòng lặp Agent đến Harness, Context/KV Cache và Hybrid RAG), **Phần 2** (Ch 5–10: `ReMe`, `TeamPipeline`/`SOPEngine`/`OpenJudge`, Self-Evolving `SKILL.md`, Agentic RL GRPO/GiGPO & YAML `Trinity-RFT`/`TuFT`, Embodied `SteeringMiddleware`/`PermissionEngine`, và Agent Infra `BubblewrapWorkspace` + SQLite + FastAPI `create_app`) lẫn **Final Project** (`code/final_project/`) đều đã hoàn chỉnh, kèm tài liệu tiếng Việt và kiểm thử offline/live trên `agentscope==2.0.13`.

Để chạy hồi quy toàn bộ **12 bộ kiểm thử offline** (`shared` + Ch 1–10 + `final_project`, không tốn token; cờ `-k "not test_live_deepseek_smoke"` bỏ qua test smoke gọi DeepSeek trực tiếp trong `code/shared/tests/test_shared.py`):

```bash
uv run pytest code/shared/tests/ code/chapter*/tests/test_*_offline.py code/final_project/tests/test_final_offline.py -k "not test_live_deepseek_smoke" -v
```

*(Kết quả kiểm chứng mới nhất: **`176 passed, 1 deselected in 60.25s`**, 0 warning.)*

---

## Cài đặt & chạy nhanh

Yêu cầu: Python 3.12 và [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Tạo bản sao file môi trường và điền khóa API DeepSeek của bạn
cp .env.example .env

# 2. Cài đặt môi trường nền (core + dev + local embedding/RAG)
uv sync --python 3.12 --extra dev --extra rag

# 3. Kiểm tra môi trường và kết nối DeepSeek
uv run pytest code/shared/tests/test_shared.py -v
```

Xem hướng dẫn chi tiết từng bước tại:

- [`docs/guide/setup.md`](docs/guide/setup.md) — Cài đặt `uv`, Python 3.12, `.env`, local embedding, `bwrap`, cách chạy test offline vs live.
- [`docs/guide/agentscope-stack-map.md`](docs/guide/agentscope-stack-map.md) — Bản đồ ánh xạ 10 chương ↔ `agentscope==2.0.13` và Open Stack.
- [`code/README.md`](code/README.md) — Cấu trúc `code/shared/` và bảng lệnh chạy từng chương.
- [`docs/superpowers/specs/2026-12-29-how-agentic-agentscope-design.md`](docs/superpowers/specs/2026-12-29-how-agentic-agentscope-design.md) — Tài liệu thiết kế tổng thể của giáo trình.
