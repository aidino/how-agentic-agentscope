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

## Hoàn thành lộ trình 10/10 chương

Cả **Phần 1** (Ch 1–4: tiến hóa dự án *Travel Assistant* từ vòng lặp Agent đến Harness, Context/KV Cache và Hybrid RAG) lẫn **Phần 2** (Ch 5–10: `ReMe`, `TeamPipeline`/`SOPEngine`/`OpenJudge`, Self-Evolving `SKILL.md`, Agentic RL GRPO/GiGPO & YAML `Trinity-RFT`/`TuFT`, Embodied `SteeringMiddleware`/`PermissionEngine`, và Agent Infra `BubblewrapWorkspace` + SQLite + FastAPI `create_app`) đều đã hoàn chỉnh, kèm tài liệu tiếng Việt và kiểm thử offline/live trên `agentscope==2.0.13`.

Để chạy hồi quy toàn bộ bộ kiểm thử offline của cả 10 chương (không tốn token; cờ `-k "not test_live_deepseek_smoke"` bỏ qua test smoke gọi DeepSeek trực tiếp trong `code/shared/tests/test_shared.py`):

```bash
uv run pytest code/shared/tests/ code/chapter*/tests/test_*_offline.py -k "not test_live_deepseek_smoke" -v
```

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
