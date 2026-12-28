# Bản đồ Kiến trúc: 10 Chương ↔ AgentScope 2.0.13 + Open Stack

Tài liệu này giúp bạn nhìn xuyên suốt toàn bộ hệ sinh thái **AgentScope 2.0.13** và **AgentScope Open Stack**, biết chính xác mỗi cơ chế bản chất trong `how-agentic` được hiện thực hóa ở module/class nào. Mọi tên module và class dưới đây đều được kiểm chứng trực tiếp trên gói `agentscope==2.0.13` cài trong `.venv`.

---

## Bức tranh tổng thể

```mermaid
flowchart TB
    subgraph Core["AgentScope 2.0.13 Core (Ch 1–4)"]
        A["Agent / ReActConfig / ModelConfig"]
        M["DeepSeekChatModel + DeepSeekCredential"]
        T["Toolkit / ToolBase / MCPClient / LocalSkillLoader"]
        P["PermissionEngine / ToolMiddlewareBase"]
        C["ContextConfig / Offloader / ModelRouterMiddleware"]
        R["KnowledgeBase / ZvecStore / RAGMiddleware"]
        E["EventBase Stream & AgentState"]
    end

    subgraph OpenStack["AgentScope Open Stack & Production (Ch 5–10)"]
        RE["ReMe (reme-ai / ReMeMiddleware)"]
        OJ["OpenJudge (py-openjudge)"]
        TM["TeamPipeline / SOPEngine / AgentTeams"]
        RL["Trinity-RFT / TuFT (YAML + Rollout)"]
        ST["SteeringMiddleware / RealtimeAgent"]
        IN["BubblewrapWorkspace / storage-sql / agentscope.app"]
    end

    A --> M
    A --> T
    T --> P
    A --> C
    A --> R
    A --> E
    R --> RE
    RE --> OJ
    A --> TM
    TM --> OJ
    OJ --> RL
    A --> ST
    A --> IN
```

---

## Ánh xạ chi tiết theo từng chương

### Phần 1 — Nền tảng AI Agent (*Travel Assistant*)

| Chương | Cơ chế bản chất (`how-agentic`) | Module & Class trong `agentscope==2.0.13` | Ghi chú triển khai |
| --- | --- | --- | --- |
| **Ch 1** | Agent Loop (Perceive–Think–Act), Model & Tool Invocation, Event Trace, State | `agentscope.agent` (`Agent`, `ReActConfig`, `ModelConfig`), `agentscope.model` (`DeepSeekChatModel`), `agentscope.credential` (`DeepSeekCredential`), `agentscope.tool` (`Toolkit`, `FunctionTool`), `agentscope.event` (`ReplyStartEvent`, `ModelCallStartEvent`, `ModelCallEndEvent`, `ToolCallStartEvent`, `ToolCallEndEvent`, `ReplyEndEvent`), `agentscope.console` (`launch_console`), `agentscope.state` (`AgentState`) | Dùng `shared.trace_view.collect_agent_trace` để soi trực tiếp luồng sự kiện và `cache_input_tokens`. |
| **Ch 2** | Agent Harness, Parameter Validation, Tool Recovery, MCP, Dynamic Skills, Tool Scoping, HITL | `agentscope.tool` (`ToolBase`, `ParamsBase`, `ToolMiddlewareBase`, `ToolGroup`, `ResetTools`, `AskUser`), `agentscope.mcp` (`MCPClient`, `StdioMCPConfig`, `HttpMCPConfig`), `agentscope.skill` (`Skill`, `SkillLoaderBase`, `LocalSkillLoader`), `agentscope.permission` (`PermissionEngine`, `PermissionRule`, `PermissionMode`, `PermissionBehavior`) | Tự viết 1 local StdIO MCP server bằng Python và bộ `SKILL.md` nạp theo nhu cầu. |
| **Ch 3** | Token Budgeting, Context Compaction, Offload & Read-back, KV/Prefix Cache, Model Routing | `agentscope.agent` (`ContextConfig`, `InjectionConfig`), `agentscope.workspace` (`Offloader`), `agentscope.middleware` (`MiddlewareBase`, `ReplyBudgetControlMiddleware`, `TracingMiddleware`, `ModelRouterMiddleware`, `ChatModelCandidate`), `agentscope.model` (`ChatUsage`) | `DeepSeekChatModel` tự ánh xạ `prompt_cache_hit_tokens` sang `ModelCallEndEvent.cache_input_tokens`. |
| **Ch 4** | Hybrid RAG, Grounded Answers, Cross-session Preference Memory | `agentscope.rag` (`KnowledgeBase`, `TextParser`, `ApproxTokenChunker`, `ZvecStore`, `VectorRecord`, `VectorSearchResult`), `agentscope.embedding` (`EmbeddingModelBase`, `EmbeddingResponse`, `EmbeddingUsage`), `agentscope.middleware` (`RAGMiddleware`, `AgenticMemoryMiddleware`) | DeepSeek không có embedding API nên dùng `shared.embeddings.LocalEmbeddingModel` (`fastembed` ONNX cục bộ). |

### Phần 2 — Chuyên đề Thiết kế & Production (Open Stack)

| Chương | Chuyên đề (`how-agentic`) | AgentScope 2.0.13 + Open Stack | Optional Extra (`pyproject.toml`) |
| --- | --- | --- | --- |
| **Ch 5** | Ký ức dài hạn, dòng thời gian, đồ thị liên kết, memory writer tự động, user profile | `agentscope.middleware.ReMeMiddleware`, gói `reme-ai`, `py-openjudge` (chấm chất lượng hồi tưởng), đối chiếu kiến trúc `TuFT` | `--extra memory` |
| **Ch 6** | Multi-Agent handoff, debate/negotiation, context isolation, reconciliation | `agentscope.pipeline` (`TeamPipeline`, `TeamMember`, `GoalPipeline`), `agentscope.sop` (`SOP`, `SOPStep`, `SOPEngine`), `agentscope.agent.A2AAgent`, `py-openjudge`, đối chiếu `AgentTeams` | `--extra memory` (để dùng `py-openjudge`) |
| **Ch 7** | Self-evolving Agent: đúc kết kỹ năng, tự sửa tool/script, chọn lọc ứng viên | Hot-reload `LocalSkillLoader` (`SKILL.md`), `ReMeMiddleware`, `py-openjudge`, `TracingMiddleware` | `--extra memory` |
| **Ch 8** | Agentic RL: Verifiable Rewards, GRPO vs GiGPO trên rollout đa lượt | Rollout bằng `Agent`, reward bằng `py-openjudge`, tính advantage GRPO/GiGPO trên CPU, YAML chuẩn schema `Trinity-RFT` / `TuFT` (không cài PyTorch/vLLM/Ray trên máy 8 GB) | `--extra rl` |
| **Ch 9** | Embodied Agent: vòng lặp đóng cảm nhận–lập kế hoạch–hành động, an toàn vật lý | `Agent` + `SOPEngine`, `agentscope.middleware.SteeringMiddleware`, `PermissionEngine`, MCP/Tool kết nối *Tabletop Kitchen Sim 2D*, giới thiệu `agentscope.agent.RealtimeAgent` | Core |
| **Ch 10** | Agent Infra: sandbox cô lập, checkpoint/resume, lập lịch & đồng thời, ngân sách & service API | `agentscope.workspace` (`LocalWorkspace`, `BubblewrapWorkspace`, đối chiếu `DockerWorkspace`/`E2BWorkspace`/`OpenSandboxWorkspace`/`K8sWorkspace`), `AgentState` + SQLite (`storage-sql`, `aiosqlite`), `TaskCreate`/`TaskUpdate`, `ReplyBudgetControlMiddleware`, `agentscope.app` (FastAPI `create_app`) | `--extra infra` |

---

## Bản đồ gói phụ thuộc tùy chọn (extras) của `agentscope==2.0.13`

Các extra thực tế có trong metadata của `agentscope==2.0.13` được dùng trong dự án:

- **Core (luôn cài):** `agentscope==2.0.13`, `python-dotenv`, `tiktoken`, `mcp`
- **`rag`:** `agentscope[vdb-zvec,rag]==2.0.13`, `fastembed`
- **`memory`:** `agentscope[memory-reme]==2.0.13`, `py-openjudge`
- **`rl`:** `py-openjudge`, `pyyaml`
- **`infra`:** `agentscope[service,storage-sql]==2.0.13`, `aiosqlite`, `httpx`
- **`dev`:** `pytest`, `pytest-asyncio`

> **Lưu ý về `code/shared/`:** Không bao giờ có `code/__init__.py` để tránh che khuất module `code` của thư viện chuẩn Python (`InteractiveConsole`). Mọi module dùng chung đều được import theo dạng `from shared.config import ...`, `from shared.embeddings import ...`, `from shared.trace_view import ...`.
