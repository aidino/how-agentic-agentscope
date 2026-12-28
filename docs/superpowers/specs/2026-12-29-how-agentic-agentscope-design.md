# Thiết kế Giáo trình `how-agentic-agentscope`

**Ngày:** 2026-12-29  
**Trạng thái:** Đã phê duyệt (Approved)  
**Môi trường chuẩn hóa:** Python 3.12 (`uv`), `agentscope==2.0.13`, `DEEPSEEK_API_KEY` (`.env`), Linux (RTX 3070 8 GB, `/usr/bin/bwrap` đã kiểm chứng chạy tốt, không Docker)

---

## 1. Mục tiêu & Lý do (Intent & Why)

Người đọc chính là **chính tác giả/người học cá nhân** muốn làm chủ phát triển AI Agent từ gốc đến production chỉ trong **một lần học duy nhất**:

- **`how-agentic`** (Datawhale) cung cấp nền tảng lý thuyết sâu và mạch tư duy bản chất về AI Agent (từ Agent Loop, Harness, Context, RAG/Memory đến Multi-Agent, Self-Evolving, Agentic RL, Embodied, Agent Infra), nhưng viết bằng Python thuần nên còn khoảng cách lớn khi áp dụng vào hệ thống thật.
- **AgentScope 2.0.13 & AgentScope Open Stack** (`ReMe`, `OpenJudge`, `Trinity-RFT`, `TuFT`, `AgentTeams`, `Agent Service`) là hệ sinh thái sẵn sàng cho production, giải quyết gần như trọn vẹn từng lớp bài toán mà `how-agentic` đặt ra.

Bộ giáo trình này kết hợp chặt hai yếu tố trên thành **một tài liệu tiếng Việt thống nhất**, giữ cấu trúc chương và bài thực hành bám theo `how-agentic` nhưng đi thẳng vào kiến trúc và mã nguồn **AgentScope 2.0.13 + Open Stack** để khoảng cách từ *hiểu bản chất* đến *áp dụng production* là ngắn nhất.

---

## 2. Mục tiêu, Phi mục tiêu & Điều tránh (Goals, Non-Goals, Anti-Goals)

### Mục tiêu (Goals)
1. **Đủ 10 chương** bám sát mạch 2 phần của `how-agentic`: Phần 1 (Ch 1–4) tiến hóa cùng một dự án *Trợ lý Du lịch (Travel Assistant)*; Phần 2 (Ch 5–10) gồm 6 chuyên đề chuyên sâu độc lập.
2. **Kết hợp chặt bản chất + production trong từng chương:** Không chỉ dạy gọi API framework, mà luôn giải thích *vấn đề gốc là gì, nếu tự viết từ đầu phải xử lý gì, và AgentScope 2.0.13 / Open Stack trừu tượng hóa nó ở lớp nào* (kèm soi cơ chế bên dưới qua `Event`, `Middleware`, `State`).
3. **100% chương có mã nguồn chạy kiểm thử thật được trên máy hiện tại** với `DEEPSEEK_API_KEY`, Python 3.12 (`uv`), CPU/RTX 3070 8 GB và không cần Docker.
4. **Quy trình hoàn thiện cuốn chiếu theo từng chương:** Xong chương nào (tài liệu + code + kiểm thử pass) thì commit và `git push` lên `origin/main` ngay lúc đó.
5. **Tiếng Việt tự nhiên, dễ hiểu:** Giải thích mạch lạc, trực quan (sơ đồ Mermaid, bảng so sánh, phân tích trace thật), giữ nguyên thuật ngữ kỹ thuật chuẩn tiếng Anh kèm chú giải ở lần đầu xuất hiện.

### Phi mục tiêu (Non-Goals)
- Không xây dựng web docs generator phức tạp (`site.json` / static site build) hay song ngữ Anh–Việt ở giai đoạn này; ưu tiên Markdown đọc mượt trực tiếp trên GitHub/editor.
- Không huấn luyện mô hình lớn đòi hỏi GPU cluster (như full LoRA SFT/GRPO 7B+ hay VLA trên MuJoCo) trực tiếp trên máy 8 GB VRAM.
- Không sao chép/dịch máy nguyên văn giáo trình `how-agentic`; toàn bộ nội dung được biên soạn lại theo góc nhìn hợp nhất với AgentScope 2.0.13.
- Không cam kết đẩy gói dữ liệu thô nặng 49 MB (`resources/*.zip`) hay khóa API (`.env`) lên GitHub.

### Điều tuyệt đối tránh (Anti-Goals)
- **Hộp đen framework:** Đưa đoạn code `Agent(...)` ngắn gọn nhưng không giải thích vòng lặp bên dưới đang gửi gì cho LLM, xử lý tool error/compaction/cache ra sao.
- **Tách rời hai nửa:** Nửa đầu dịch lý thuyết thuần từ `how-agentic`, nửa cuối dán thêm phụ lục API AgentScope không móc nối với nhau.
- **Code chỉ để đọc (dead code):** Ví dụ dùng API AgentScope v0/v1 cũ (`OpenAIChatFormatter`, `InMemoryMemory`...) hoặc không chạy pass thật với `agentscope==2.0.13` và DeepSeek.

---

## 3. Ràng buộc thực tế (Constraints)

1. **Phiên bản thư viện & Python:** Bắt buộc dùng **`agentscope==2.0.13`**. Do giao điểm yêu cầu phiên bản Python của hệ Open Stack (`agentscope>=3.11`, `reme-ai>=3.11`, `py-openjudge>=3.10`, `trinity-rft>=3.10,<3.13`, `tuft>=3.11,<3.15`), chuẩn hóa môi trường ở **Python 3.12** quản lý bằng **`uv`**.
2. **LLM API:** `.env` chỉ cung cấp `DEEPSEEK_API_KEY` (qua `DeepSeekChatModel` + `DeepSeekCredential` native trong AgentScope 2.0.13). DeepSeek API hiện là **text-only** (không có vision/image/video gen, không có embedding endpoint).
   - *Hệ quả cho Embedding (Ch 4, Ch 5, Ch 7):* Dùng một lớp `EmbeddingModelBase` cục bộ nhẹ (chạy trên CPU/RTX 3070 8 GB, không cần API key ngoài) kết hợp `ZvecStore` (local vector DB tích hợp sẵn trong `agentscope[vdb-zvec]`).
3. **Phần cứng & Hạ tầng cục bộ:** NVIDIA RTX 3070 (8 GB VRAM), Linux có sẵn `/usr/bin/bwrap` (Bubblewrap — đã kiểm chứng thực thi thành công `bwrap --ro-bind / / /bin/true`, không bị AppArmor chặn), **không có Docker daemon**.
   - *Hệ quả cho Ch 10:* Dùng `LocalWorkspace` và `BubblewrapWorkspace` chạy sandbox thật không cần Docker; phần `DockerWorkspace` / `E2BWorkspace` / `OpenSandboxWorkspace` / `K8sWorkspace` được phân tích kiến trúc & đối chiếu cấu hình chuẩn.
4. **Dữ liệu tham chiếu sẵn có:** File `resources/how-agentic-resources-2026.12.03-r2.zip` (49 MB) đang nằm trong thư mục `resources/` nhưng chưa nằm trong `.gitignore`. Cần cập nhật `.gitignore` để loại trừ `resources/` (hoặc `resources/*.zip` và dữ liệu giải nén lớn), chỉ đưa các fixture nhỏ nhẹ (< 1 MB) trực tiếp vào từng `code/chapterNN/data/` để mỗi chương tự chạy độc lập mà không bắt buộc phải giải nén cả gói 98 MB.
5. **Bảo mật & Git:** Không bao giờ commit `.env`, API key, hay cache/venv. Mỗi chương hoàn thành xong được commit có cấu trúc rõ ràng và `git push origin main` ngay.

### 3.1. Nguồn tham chiếu chuẩn & Quy ước đối chiếu *(Quyết định triển khai của mình)*
- **Nguồn kiến thức bản chất:** `https://github.com/datawhalechina/how-agentic` (nhánh `main`). Trước khi biên soạn mỗi chương, luôn đọc đối chiếu `docs/zh/partXX/chapterNN.md` và `code/chapterNN/README.md` của bản gốc để giữ trọn vẹn nền tảng lý thuyết, mô hình tư duy, công thức toán học (như context budget, GRPO/GiGPO) và mạch thí nghiệm. Các chương nặng (Ch 6, 8, 9, 10) được thích nghi bài lab theo Hướng 1 nhưng giữ nguyên tinh thần kỹ thuật của `how-agentic`.
- **Nguồn framework & Open Stack:** `https://github.com/agentscope-ai/agentscope` (tag `v2.0.13`) và `https://agentscope.io/` (`ReMe`, `OpenJudge`, `Trinity-RFT`, `TuFT`, `AgentTeams`). Mọi API đưa vào giáo trình đều được xác minh trực tiếp trên gói cài thực tế trong `.venv`.
- **Kho dữ liệu `resources/*.zip`:** Chỉ đóng vai trò tham khảo cục bộ khi cần trích mẫu nhỏ; mỗi chương tự đóng gói fixture gọn trong `code/chapterNN/data/` để clone về chạy được ngay.

### 3.2. Thứ tự ưu tiên xử lý xung đột ràng buộc *(Quyết định triển khai của mình)*
Khi cài đặt và tích hợp thực tế trên Python 3.12, nếu các ràng buộc va chạm nhau thì xử lý theo thứ tự ưu tiên sau:
1. **Giữ cố định `agentscope==2.0.13`** — không tự ý hạ hoặc nâng phiên bản framework.
2. **Ưu tiên 1 `pyproject.toml` gốc (`uv`)**; chỉ tách môi trường `uv` riêng cho một chương cụ thể nếu gói Open Stack (`reme-ai` hoặc `py-openjudge`) xung đột dependency không giải được trong cùng lockfile với `agentscope==2.0.13`.
3. **Nếu `reme-ai` yêu cầu HTTP endpoint chuẩn OpenAI `/v1/embeddings`** thay vì đối tượng `EmbeddingModelBase` in-process, bổ sung một local OpenAI-compatible embedding adapter siêu nhẹ ngay trong `code/shared/` (vẫn hoàn toàn offline, không cần API key ngoài).
4. **Sandbox Ch 10:** Dùng `BubblewrapWorkspace` chạy thật trên Linux hiện tại (đã xác nhận `bwrap` hoạt động), đồng thời cung cấp fallback sang `LocalWorkspace` kèm ghi chú khi chạy ở môi trường chưa bật user namespace.
5. **Dự phòng tương thích Open Stack:** Nếu một gói Open Stack phát sinh lỗi tương thích không thể khắc phục với `agentscope==2.0.13`, dùng primitive native của AgentScope (`AgenticMemoryMiddleware`, custom grader) để giữ bài lab chạy pass 100%, đồng thời trình bày kiến trúc & cấu hình chuẩn của gói đó trong tài liệu.

---

## 4. Các phương án đã cân nhắc (Approaches)

Trước khi chốt thiết kế, 3 phương án cấu trúc giáo trình đã được đánh giá:

| Phương án | Cách tiếp cận | Đánh đổi |
|---|---|---|
| **Phương án 1 (Đã chọn):** *Bản chất → Mổ xẻ Framework → Thực hành Production* | Mỗi chương đi từ nguyên lý bản chất (`how-agentic`), lập bảng đối chiếu & mổ xẻ cơ chế bên trong AgentScope 2.0.13 / Open Stack, rồi viết **100% code thực hành trực tiếp trên AgentScope 2.0.13 + Open Stack** và soi trace thật qua `Event` / `Middleware`. | **Ưu:** Khoảng cách từ lý thuyết đến production ngắn nhất; học một lần, code dùng được ngay. **Nhược:** Không có bản code Python trần (`requests`/`openai`) riêng biệt (bù lại soi toàn bộ payload/events qua `Middleware`). |
| **Phương án 2:** *Hai lớp ở Phần 1, Production ở Phần 2* | Phần 1 (Ch 1–4) viết song song 1 script Python tối giản (~60–80 dòng) rồi viết lại bằng AgentScope 2.0.13; Phần 2 dùng AgentScope + Open Stack. | **Ưu:** Tự code tay vòng lặp ở 4 chương đầu. **Nhược:** Gấp ~1.5 lần lượng code cần đọc/bảo trì ở Phần 1, tạo độ trễ trước khi chạm vào production stack. |
| **Phương án 3:** *Production-First (Chạy trước, bóc lỗi sau)* | Mở đầu bằng ví dụ AgentScope chạy ngay, cố tình tạo kịch bản lỗi để suy ngược lại lý thuyết. | **Ưu:** Thực chiến nhanh. **Nhược:** Mất tính hệ thống tuyến tính từ gốc lên như `how-agentic`, dễ thành sổ tay sửa lỗi rời rạc. |

**Lựa chọn của người dùng:** **Phương án 1** (kết hợp với **Phạm vi Hướng 1**: giữ đủ 10 chương, thích nghi bài thực hành các chương nặng Ch 6, 8, 9, 10 để chạy kiểm thử thật được trên máy hiện tại).

---

## 5. Kiến trúc tổng thể & Cấu trúc Repository

### 5.1. Cấu trúc thư mục (đề xuất của mình theo chuẩn `how-agentic`)

```text
how-agentic-agentscope/
├── README.md                          # Tổng quan, mục lục 10 chương, hướng dẫn cài đặt uv + Python 3.12
├── pyproject.toml                     # Quản lý dependency chung với optional extras theo nhóm chương
├── .python-version                    # 3.12
├── .env.example                       # Mẫu cấu hình DEEPSEEK_API_KEY (và các biến tùy chọn)
├── .gitignore                         # Bổ sung bỏ qua resources/ (file zip & dữ liệu lớn), .venv, output tạm
├── docs/
│   ├── superpowers/specs/             # Tài liệu thiết kế này
│   ├── guide/
│   │   ├── setup.md                   # Hướng dẫn môi trường (uv, Python 3.12, DeepSeek, local embedding, bwrap)
│   │   └── agentscope-stack-map.md    # Bản đồ tổng thể AgentScope 2.0.13 + Open Stack ↔ 10 chương
│   ├── part01/                        # Phần 1: Nền tảng AI Agent (đọc tuần tự, tiến hóa Travel Assistant)
│   │   ├── chapter01.md
│   │   ├── chapter02.md
│   │   ├── chapter03.md
│   │   └── chapter04.md
│   └── part02/                        # Phần 2: Chuyên đề Thiết kế & Production (AgentScope Open Stack)
│       ├── introduction.md
│       ├── chapter05.md
│       ├── chapter06.md
│       ├── chapter07.md
│       ├── chapter08.md
│       ├── chapter09.md
│       └── chapter10.md
└── code/
    ├── README.md                      # Chỉ mục chạy code & kiểm thử toàn bộ 10 chương
    ├── shared/                        # Tiện ích dùng chung mỏng (không giấu API AgentScope!)
    │   ├── __init__.py
    │   ├── config.py                  # Load .env, tạo DeepSeekChatModel/DeepSeekCredential chuẩn
    │   ├── embeddings.py              # Local EmbeddingModelBase nhẹ chạy CPU/GPU cho Ch 4, 5, 7
    │   └── trace_view.py              # Helper in Event stream / token / cache metrics dễ đọc khi học
    ├── chapter01/ ... chapter10/      # Mỗi chương có README.md + project/labs + verify/tests riêng
```

> **Quyết định thiết kế (của mình):** `code/shared/` chỉ giữ đúng 3 helper tối giản (nạp `.env`/model, local embedding, in trace) để tránh lặp boilerplate vô ích, nhưng **tuyệt đối không bọc lại** `Agent`, `Toolkit`, `Middleware`, `TeamPipeline`, `Workspace` — người học phải luôn nhìn thấy API thật của `agentscope==2.0.13` ngay trong file chính mỗi bài lab.

### 5.2. Khuôn mẫu chuẩn cho mỗi chương (Áp dụng Phương án 1)

Mỗi file `docs/partXX/chapterNN.md` dài khoảng **400–650 dòng** (đủ sâu để tự học nghiêm túc, không lan man), bám thống nhất 7 phần:

1. **Bài toán & Mục tiêu chương:** Vấn đề thực tế gặp phải (nối tiếp chương trước ở Phần 1, hoặc bối cảnh chuyên đề ở Phần 2) và những gì sẽ xây dựng được sau chương.
2. **Nguyên lý bản chất (First Principles):** Khái niệm cốt lõi, sơ đồ luồng (Mermaid), công thức/cơ chế và các đánh đổi thiết kế kế thừa trọn vẹn từ `how-agentic`.
3. **Cầu nối sang Production (Tự xây vs AgentScope 2.0.13 & Open Stack):**
   - Bảng đối chiếu trực tiếp từng cơ chế gốc ↔ module/class cụ thể trong `agentscope==2.0.13` và Open Stack.
   - Mổ xẻ cách framework vận hành bên dưới (vòng lặp, middleware pipeline, event flow, state serialization) để người học không bị "hộp đen".
4. **Thực hành từng bước với Code thật:** Hướng dẫn chạy dự án chính + các bài thí nghiệm đối chiếu trong `code/chapterNN/` bằng DeepSeek.
5. **Phân tích Trace & Kết quả thực nghiệm:** Ghi lại và giải thích trực tiếp log thật (số vòng lặp, `Event`, token, `prompt_cache_hit_tokens`, latency, điểm OpenJudge...) từ lần chạy kiểm thử thực tế.
6. **Góc nhìn Production & Bẫy thường gặp:** Checklist triển khai thật (bảo mật, chi phí, giới hạn, mở rộng khi có Docker/GPU/multi-tenant).
7. **Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo:** Tóm lược 5–7 ý cốt lõi, 3–5 câu hỏi tự kiểm tra, và link tham khảo tới `how-agentic` & docs `agentscope.io`.

---

## 6. Bản đồ chi tiết 10 chương (Curriculum & Adaptation Map)

### Phần 1: Nền tảng AI Agent (Tiến hóa dự án *Travel Assistant*)

| Chương | Kiến thức bản chất (`how-agentic`) | AgentScope 2.0.13 + Open Stack | Dự án & Lab chạy thật (`code/chapterNN/`) |
|---|---|---|---|
| **Ch 1: Nhận thức về Agent** | Định nghĩa Agent–Environment, vòng lặp Perceive–Think–Act, Context & Decision, Workflow vs Agent, lộ trình tiến hóa hệ thống. | `Agent`, `ReActConfig`, `ModelConfig`, `DeepSeekChatModel`, `DeepSeekCredential`, `Toolkit`, `FunctionTool`, `EventBase` (`ReplyStartEvent`, `ModelCallStartEvent`, `ToolCallEvent`...), `launch_console`, `AgentState`. | `travel_assistant/` (đọc file sở thích/ràng buộc, gọi tool tra lịch trình, chạy cả chế độ lập trình + console) + `trace_inspector.py` soi từng sự kiện của Agent Loop. |
| **Ch 2: Công cụ & Thực thi** | Agent Harness, xác thực & cập nhật tham số (`2-1`), khôi phục lỗi kết quả tool (`2-2`), kết nối MCP (`2-3`), nạp Skill theo nhu cầu (`2-4`), kiểm soát phạm vi hiển thị công cụ (`2-5`). | `ToolBase` + `ParamsBase` (Pydantic), `ToolMiddlewareBase` (retry/recovery/guard), `MCPClient` + `StdioMCPConfig` (local MCP server viết bằng Python), `LocalSkillLoader` + `Skill` (`SKILL.md`), `ToolGroup` + `ResetTools`, `PermissionEngine` + `PermissionRule` + `AskUser` (HITL). | `travel_assistant/` nâng cấp Harness + 5 lab thực hành (`2-1`..`2-5`) gồm 1 local StdIO MCP server & bộ `SKILL.md` chạy thật không cần API ngoài DeepSeek. |
| **Ch 3: Hiểu ngữ cảnh** | Tokenization & dự toán kích thước (`3-1`), Context Budget, nén (compaction) & ghi tạm/đọc lại kết quả lớn (`3-2`), nguyên lý KV Cache (`3-3`), tối ưu Prefix Cache (`3-4`). | `ContextConfig`, `InjectionConfig`, `Offloader` (tự động offload tool output lớn & đọc lại), `ReplyBudgetControlMiddleware`, `TracingMiddleware` / custom `MiddlewareBase` đọc `ChatUsage` thật từ DeepSeek (bao gồm `prompt_cache_hit_tokens`), `ModelRouterMiddleware` (`deepseek-chat` vs `deepseek-reasoner`). | `travel_assistant/` quản lý ngữ cảnh dài + 4 lab (`3-1`..`3-4`): đo token, thử nghiệm compaction & offload/read-back, đo thực tế cache-hit rate của DeepSeek khi giữ ổn định prefix vs phá vỡ prefix. |
| **Ch 4: Tri thức & Ký ức** | RAG hỗn hợp (semantic retrieval + BM25/rerank) (`4-1`), trả lời có căn cứ / kiểm chứng trích dẫn (`4-2`), ký ức sở thích xuyên phiên (`4-3`). | `agentscope.rag` (`KnowledgeBase`, `TextParser`, `ApproxTokenChunker`, `ZvecStore` — local vector DB mới trong 2.0.13), `EmbeddingModelBase` cục bộ, `RAGMiddleware`, `AgenticMemoryMiddleware` / `ReMeMiddleware` cơ bản. | `travel_assistant/` bản hoàn chỉnh Phần 1 (có kho cẩm nang du lịch RAG + nhớ sở thích xuyên phiên) + 3 lab (`4-1`..`4-3`) so sánh retrieval, grounding & cross-session recall. |

### Phần 2: Chuyên đề Thiết kế & Production (AgentScope Open Stack)

| Chương | Kiến thức bản chất (`how-agentic`) | AgentScope 2.0.13 + Open Stack | Dự án & Lab thích nghi chạy thật (`code/chapterNN/`) |
|---|---|---|---|
| **Ch 5: Ký ức của Agent** | Đọc lịch sử dài (`5-1`), ký ức theo dòng thời gian / phiên bản (`5-2`), ký ức đồ thị liên kết / A-MEM (`5-3`), tóm tắt & đọc lại bản gốc (`5-4`), bộ ghi ký ức tự động (`5-5`), hồ sơ người dùng (`5-6`). | **ReMe (`reme-ai` + `ReMeMiddleware`)** (Personal/Task/Tool memory, lưu Markdown bền vững + vector index + compaction), **OpenJudge (`py-openjudge`)** chấm điểm chất lượng hồi tưởng ký ức, phân tích kiến trúc **TuFT** cho fine-tuning memory writer nhỏ. | `feya_assistant/` (trợ lý cá nhân trên bộ hội thoại dài trích nhẹ từ LoCoMo/fixture tiếng Việt) + các lab so sánh chiến lược lưu/truy hồi & đánh giá bằng **OpenJudge**; lab `5-5` dùng DeepSeek structured memory writer + cấu hình mẫu **TuFT** (thay vì bắt train LoRA GPU). |
| **Ch 6: Cộng tác Đa Agent** | Điều phối đa vai trò, bàn giao chuyên gia (`handoff`), đàm phán/phản biện nhóm, cô lập ngữ cảnh sub-agent (`information distribution`), hợp nhất kết quả (`reconciliation`). | `TeamPipeline` + `TeamMember` (leader–worker), `GoalPipeline`, `SOP` + `SOPEngine` (milestone-driven orchestration), `A2AAgent`, **OpenJudge** (Reviewer tự động thay thế VLM), mổ xẻ kiến trúc **AgentTeams** (Manager–Workers + Matrix + shared workspace). | **Thích nghi (Hướng 1):** Dự án *Tech Editorial & Code Studio* (thay *Bếp của Củ Đậu* đa phương thức): đội Agent gồm Editor-in-Chief, Researcher, Writer/Coder và Critic (`OpenJudge`) phối hợp viết báo cáo kỹ thuật + code mẫu, chạy 100% bằng DeepSeek qua `TeamPipeline` & `SOP` với các lab handoff, sub-agent isolation, negotiation & reconciliation. |
| **Ch 7: Agent Tự tiến hóa** | Môi trường tương tác lặp lại, đúc kết kinh nghiệm thành kỹ năng (`7-1`), tự sửa quy trình/chương trình từ lỗi (`7-2`), kho lưu trữ & tuyển chọn phiên bản ứng viên (`7-3`). | Hot-reload `Skill` (`SKILL.md` qua `LocalSkillLoader`), **ReMe** (task/procedural memory lưu bài học từ trajectory), **OpenJudge** (chấm điểm tự động từng ứng viên để chọn lọc tiến hóa), `TracingMiddleware` thu thập trajectory. | Môi trường mô phỏng tương tác dạng text/CLI nhẹ (*Thị trấn Đèn Lồng — Mini Town* bằng Python thuần) + 3 lab (`7-1`..`7-3`): tự sinh/cải tiến `SKILL.md`, tự sửa tool/script bị lỗi, và tuyển chọn phiên bản tốt nhất qua bảng điểm **OpenJudge** chạy thật với DeepSeek. |
| **Ch 8: Agentic RL** | Tại sao cần RL cho Agent (credit assignment đa lượt), Verifiable Rewards, vòng lặp GRPO trên bài toán máy tính (`8-1`), môi trường đổi trả thương mại điện tử (`8-2`), GiGPO cấp bước vs cấp quỹ đạo (`8-3`), xử lý khách hàng đổi ý (`8-4`). | **Trinity-RFT** (kiến trúc tách lớp Explorer – Trainer – Buffer), **OpenJudge** (Verifiable & LLM-as-a-Judge Reward functions), **TuFT** (multi-tenant RL/SFT fine-tuning API). | **Thích nghi (Hướng 1):** Môi trường *Calculator* & *E-commerce Returns* (có kịch bản đổi ý) chạy thật trên CPU; dùng AgentScope `Agent` + DeepSeek sinh rollout trajectories, chấm thưởng bằng **OpenJudge**, tính toán & kiểm chứng trực tiếp advantage GRPO vs GiGPO trên dữ liệu rollout thật; kèm file cấu hình YAML (`Explorer`/`Buffer`/`Trainer`) & workflow mẫu chuẩn schema `trinity-rft==0.6.0` được kiểm chứng bằng local schema validator (không cần cài PyTorch/vLLM/Ray trên máy 8 GB; kèm hướng dẫn chạy thật trên GPU cluster). |
| **Ch 9: Embodied Agent** | Vòng lặp cảm nhận–lập kế hoạch–hành động vật lý, trừu tượng hóa giao diện robot (`9-1`), nguyên lý Policy Learning & VLA (`9-2`), điều khiển vòng kín & khôi phục lỗi/an toàn (`9-3`). | High-level Planner (`Agent`, `SOP`) + `SteeringMiddleware` (can thiệp/chuyển hướng tức thời khi môi trường đổi) + `PermissionEngine` (chốt chặn an toàn vật lý) + giao tiếp phần cứng qua `ToolBase` / `MCPClient`; giới thiệu `RealtimeAgent` cho tương tác đa phương thức thời gian thực. | **Thích nghi (Hướng 1):** *Tiệm Ăn Robot 2D (Tabletop Kitchen Sim)* nhẹ viết bằng Python thuần (trạng thái lưới, chướng ngại vật, nhiễu ngẫu nhiên khi gắp đồ) gắn qua MCP/Tool vào AgentScope `Agent` + `SteeringMiddleware` + `PermissionEngine` chạy thật vòng lặp đóng (perceive → plan → act → verify → recover) bằng DeepSeek. Phần VLA training & MuJoCo trình bày sâu về bản chất, luồng dữ liệu và hướng mở rộng khi có GPU. |
| **Ch 10: Agent Infra** | Môi trường thực thi cô lập (`10-1`), Thực thi bền vững & Checkpoint/Resume (`10-2`), Lập lịch tác vụ & Đồng thời (`10-3`), Quản trị ngân sách & Giám sát runtime (`10-4`). | **Sân nhà AgentScope 2.0.13:** `LocalWorkspace` + `BubblewrapWorkspace` (sandbox Linux thật không cần Docker!), đối chiếu `DockerWorkspace`/`E2B`/`OpenSandbox`/`K8s`; `AgentState` + SQLite (`storage-sql` + `aiosqlite`) cho durable checkpoint; `TaskCreate`/`TaskUpdate` + background offloading; `ReplyBudgetControlMiddleware` + `PermissionEngine` + `TracingMiddleware`; `create_app` (`agentscope[service]` FastAPI). | *Agent Workbench* chạy thật 100% trên Linux không cần Docker: (1) sandbox cô lập với `BubblewrapWorkspace` (`/usr/bin/bwrap`), (2) ngắt giữa chừng & khôi phục phiên từ SQLite checkpoint, (3) chạy song song & lập lịch nhiều tác vụ, (4) ép ngân sách token/lượt gọi và khởi chạy FastAPI `create_app` kiểm thử qua HTTP client với DeepSeek. |

---

## 7. Chiến lược Phụ thuộc, Kiểm thử & Quy trình Git

### 7.1. Quản lý phụ thuộc (`pyproject.toml` + `uv`)
- Dùng **1 `pyproject.toml` tại thư mục gốc** với `requires-python = ">=3.12,<3.13"` và `agentscope==2.0.13` làm dependency lõi.
- Tách `optional-dependencies` theo nhóm chương để người học không phải cài hàng gigabyte gói không cần thiết ngay từ Chương 1:
  - Core (Ch 1–3): `agentscope==2.0.13`, `python-dotenv`, `tiktoken`, `mcp`, `pytest`, `pytest-asyncio`
  - `rag` (Ch 4): `agentscope[vdb-zvec,rag]`, cộng thư viện local embedding nhẹ (sẽ chọn thư viện ít phụ thuộc nhất hoạt động ổn trên Python 3.12 — ví dụ `fastembed` hoặc `sentence-transformers`)
  - `memory` (Ch 5, 7): `agentscope[memory-reme]`, `py-openjudge`
  - `rl` (Ch 8): `py-openjudge` (và ghi chú tách nhóm tùy chọn `trinity-rft` / `tuft` vì kéo PyTorch/vLLM/Ray nặng, tránh làm vỡ môi trường CPU/8 GB)
  - `infra` (Ch 10): `agentscope[service,storage-sql]`, `aiosqlite`, `httpx`

### 7.2. Chiến lược kiểm thử & Mức độ gọi API DeepSeek từng chương *(Người dùng chọn: 2-A)*
Mỗi chương có bộ kiểm thử tự động trong `code/chapterNN/tests/` (chạy bằng `uv run pytest`):
1. **Unit / Deterministic Tests (offline, chạy nhanh, không tốn token):** Kiểm tra toàn bộ logic tool, middleware, biến thể mở rộng & edge-case, môi trường mô phỏng, parser, tính toán GRPO/GiGPO, schema YAML Trinity-RFT, checkpoint SQLite, sandbox isolation.
2. **Live DeepSeek Integration & Comparison Tests (gọi thật `DEEPSEEK_API_KEY`, gọn token):** Mỗi chương chạy thật **2–4 kịch bản đối chiếu cốt lõi** bằng `DeepSeekChatModel` (đủ để chứng minh trực quan sự khác biệt trước/sau và trích trace thật vào mục *"Phân tích Trace"* — ví dụ: Ch 3 prefix-cache hit vs miss & model routing, Ch 4 có RAG vs không RAG, Ch 5/6/7/8 OpenJudge chấm trên tập nhỏ 3–5 mẫu). Kiểm tra thực tế xem `DEEPSEEK_API_KEY` có bật `deepseek-reasoner` cho lab routing Ch 3 hay không (nếu không thì định tuyến giữa 2 cấu hình `deepseek-chat` khác nhau về temperature/thinking). Không chạy benchmark dài hàng trăm lượt gọi tốn kém.

### 7.3. Quy trình Commit & Push cuốn chiếu liên tục *(Người dùng chọn: 1-B)*
- Sau khi bản thiết kế và kế hoạch triển khai được phê duyệt, thực hiện **cuốn chiếu liên tục không dừng giữa chừng**:
  - **Bước nền (trước Ch 1):** Commit 01 gồm bản thiết kế đã duyệt, `.gitignore` (loại `resources/`), `pyproject.toml`, `.python-version`, `.env.example`, `README.md`, `docs/guide/`, `code/shared/` → kiểm tra kết nối DeepSeek pass → `git push origin main`.
  - **Lần lượt từng chương Ch 1 → Ch 10:** Đọc đối chiếu chương tương ứng trên `datawhalechina/how-agentic` → biên soạn tài liệu (`docs/partXX/chapterNN.md`) + viết code & tests (`code/chapterNN/`) → chạy kiểm thử offline & 2–4 kịch bản live DeepSeek pass + điền trace thật vào bài → cập nhật mục lục/trạng thái trong `README.md` → `git commit -m "feat(chapterNN): ..."` → **`git push origin main` ngay lập tức**, rồi tự động chuyển sang chương tiếp theo.
- Kiểm tra `git status` và `git diff --cached` trước mỗi commit để đảm bảo tuyệt đối không lọt `.env`, file zip nặng hay dữ liệu tạm.

---

## 8. Những quyết định để mở cho giai đoạn lập kế hoạch & triển khai (Left to the Builder)

- Lựa chọn cụ thể backend local embedding cho `code/shared/embeddings.py` (kiểm chứng tương thích thực tế với Python 3.12 + `ZvecStore` + `reme-ai` khi cài môi trường; ưu tiên nhẹ, tải nhanh và hỗ trợ tốt tiếng Việt như `intfloat/multilingual-e5-small` hoặc `BAAI/bge-small` qua `fastembed` / `sentence-transformers`).
- Chi tiết kịch bản prompt, tập fixture dữ liệu nhỏ cho từng bài lab (có thể trích mẫu nhỏ có chọn lọc hoặc biên soạn bản tiếng Việt gọn nhẹ thay vì phụ thuộc giải nén gói 98 MB).
- Cấu trúc chi tiết các file test, hàm tiện ích định dạng log, và chi tiết biểu đồ Mermaid trong từng chương.
- Xác minh trực tiếp chữ ký API nội bộ của `agentscope==2.0.13`, `reme-ai`, `py-openjudge` ngay trên gói đã cài trước khi viết code từng chương (không đoán API từ trí nhớ).
