# Chương 6: Cộng tác Đa Agent (*Tech Editorial & Code Studio*, `TeamPipeline`, `SOPEngine`, `A2AAgent`, `OpenJudge` & `AgentTeams`)

> **Mã nguồn & kiểm thử:** [`code/chapter06/`](../../code/chapter06/) · **Chạy với:** `agentscope==2.0.13`, `py-openjudge==0.2.5`, `DeepSeekChatModel` (không cần Docker hay mô hình VLM ngoài)  
> **Tiếp nối Phần 2:** [Chương 5 — Ký ức của Agent](chapter05.md) · **Bản gốc đối chiếu:** [`how-agentic` Chương 6](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter06.md)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 5, trợ lý cá nhân *Feya* đã biết ghi giữ và truy hồi ký ức dài hạn chính xác cho **một** Agent. Nhưng khi một sản phẩm đòi hỏi nhiều loại phán đoán độc lập — phân tích yêu cầu, viết mã thực thi, biên soạn tài liệu kỹ thuật, rồi phản biện độc lập trên tệp thật — dồn hết mọi vai trò và lịch sử thử nghiệm vào một cửa sổ ngữ cảnh duy nhất lập tức bộc lộ ba điểm yếu:

1. **Nhiễu ngữ cảnh chéo vai trò:** Log nghiên cứu cũ, tên hàm đã loại bỏ và các bản nháp lỗi nằm chung trong cùng một lịch sử khiến bước viết bài dễ rò rỉ chi tiết sai hoặc tiêu tốn input token gấp nhiều lần cần thiết.
2. **Thiên kiến tự chấm (self-review bias):** Cùng một Agent tự viết code rồi tự khẳng định "đã chạy tốt" thường bỏ sót lỗi giao diện giữa hai sản phẩm (ví dụ tài liệu ghi gọi hàm `limit_calls()` trong khi mã nguồn Python định nghĩa `rate_limit()`).
3. **Thiếu rào chắn giữa các giai đoạn:** Nếu không có chốt kiểm chứng xác định trước khi chuyển bước, một bản nháp thiếu ví dụ code hoặc chưa qua kiểm thử vẫn lọt thẳng sang khâu xuất bản.

Trong bản gốc `how-agentic`, Chương 6 minh họa các cơ chế này qua dự án phim ngắn đa phương thức *Bếp của Củ Đậu (《咕铛的厨房》)*. Theo định hướng **thích nghi Hướng 1** của giáo trình (chạy thật 100% trên DeepSeek text-only, không phụ thuộc video/VLM), chúng ta giữ trọn vẹn mọi nguyên lý bản chất của `how-agentic` và hiện thực hóa chúng trên dự án ***Tech Editorial & Code Studio***: đội biên tập kỹ thuật gồm `EditorInChief`, `Researcher`, `EngineerWriter` và `Reviewer`, xuất bản bộ đôi **`rate_limiter.py` + `article.md`** đồng bộ tuyệt đối từ brief [`data/briefs/async_rate_limiter.md`](../../code/chapter06/data/briefs/async_rate_limiter.md), được chấm điểm tự động bởi **`py-openjudge==0.2.5`** thay cho VLM.

**Mục tiêu sau chương này:**

- Phân biệt rạch ròi 3 quan hệ tổ chức: **Ủy quyền (Delegation)**, **Chuyển giao quyền kiểm soát (Handoff)** và **Đội nhóm cộng tác (Agent Team)**.
- Thiết kế hệ Leader–Workers cô lập ngữ cảnh bằng **`TeamPipeline` + `TeamMember` (`reset_members=True`)** trong `agentscope==2.0.13`.
- Xây dựng quy trình mốc kiểm chứng chặt bằng **`SOP` / `SOPEngine` / `SOPStepBase`**, đảm bảo bước chưa đạt điều kiện kiểm tra không thể nhảy sang bước tiếp theo.
- Hiểu rõ cách vận hành của **`GoalPipeline`**, **`A2AAgent`** và kiến trúc production **`AgentTeams`** (Manager–Workers + Matrix + MinIO + Higress).
- Đo lường lợi ích thực tế của việc cô lập ngữ cảnh sub-agent, công thức *The Collaboration Tax*, vòng lặp phản biện **`OpenJudge` Critic** và bộ đối chiếu **`reconcile_artifacts`** gắn mã băm SHA-256.

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Ba quan hệ tổ chức: Ủy quyền, Giao lại và Đội nhóm

Mục 6.1–6.4 của `how-agentic` nhấn mạnh: *cùng là mời thêm một Agent khác tham gia, khác biệt nằm ở việc **ai giữ trách nhiệm** cho câu hỏi tiếp theo của người dùng và **ngữ cảnh nào** được truyền sang*.

| Quan hệ tổ chức | Ai giữ quyền điều phối? | Câu hỏi tiếp theo đi đâu? | Ánh xạ trong `code/chapter06/` |
| --- | --- | --- | --- |
| **Ủy quyền (Delegation)** | Leader giữ toàn bộ trách nhiệm | Vẫn đi vào Leader; worker chỉ trả kết quả cục bộ | `TeamPipeline` + công cụ `TeamAssign` (`studio/team_workflow.py`) |
| **Chuyển giao (Handoff)** | Chuyển sang chuyên gia nhận việc | Đi thẳng vào `active_member` mới kèm gói bàn giao | `HandoffSession` + `HandoffPackage` (`labs/lab6_1_team_delegation.py`) |
| **Đội nhóm (Agent Team)** | Điều phối tập trung + bảng việc / giao thức chung | Nhiều vai trò duy trì phiên, phối hợp qua kế hoạch chung | `TeamPipeline` (trong 1 tiến trình) · **`AgentTeams`** (đa container) |

**Bảng đối chiếu thí nghiệm `how-agentic` Ch 6 gốc ↔ Bản thích nghi Hướng 1:**

| Bản gốc `how-agentic` (`code/chapter06/`) | Nguyên lý cốt lõi được giữ nguyên | Bản thích nghi *Tech Editorial & Code Studio* |
| --- | --- | --- |
| `6-1_storyboard_collaboration` (viết 2 nửa phân cảnh + review nối cảnh) | Phân công vai trò, giao thức hợp đồng chung, review độc lập | `TeamPipeline` (`Researcher` → `EngineerWriter` → `Reviewer`) + `lab6_1_team_delegation.py` |
| `6-2_specialist_handoff` (thành viên dựng phim tiếp quản câu hỏi sau) | Đổi `active_member` + gói bàn giao gọn thay vì gửi nguyên chat log | `HandoffSession` + `HandoffPackage` trong `lab6_1_team_delegation.py` |
| `6-3_team_negotiation` (đàm phán âm thanh và ràng buộc thời lượng 16 s & tiếng chuông) | Trao đổi ràng buộc tường minh, không vượt trần ngân sách | Vòng lặp `EditorInChief` ↔ `Reviewer` ↔ `EngineerWriter` và OpenJudge Critic |
| `6-4_information_distribution` (lịch 6 người, 3 điều kiện thông tin) | Cô lập ngữ cảnh + phân rã *The Collaboration Tax* | `lab6_2_subagent_isolation.py` (so sánh `MonolithicStuffed` vs `IsolatedWriter` + `compute_collaboration_tax()`) |
| `6-5_reconciliation` (sửa đơn hàng đa module, local pass ≠ global pass) | Đối chiếu chéo giao diện, chạy kiểm thử đầu cuối, gắn hash phiên bản | `studio/reconciler.py` + `lab6_4_reconciliation.py` (AST doc↔code + SHA-256 + subprocess) |

> **Ranh giới giữa Agent và Tool:** Nhiều thành viên trong đội hoàn toàn có thể gọi chung một mô hình `deepseek-chat`. Điều khiến chúng trở thành các vai trò riêng biệt là **mục tiêu đánh giá, phạm vi quyền công cụ và ngữ cảnh đầu vào**. Gọi liên tiếp một tool ghi tệp hay chạy script kiểm tra nhiều lần vẫn chỉ là thực thi công cụ, **không** phải đa Agent.

### 2.2. Cô lập ngữ cảnh & *The Collaboration Tax*

Trong hệ đơn Agent, mọi log nháp, suy luận sai hướng và tool output trung gian đều tích tụ trong cùng một lịch sử. Khi chuyển sang ủy quyền cho sub-agent cô lập, mỗi worker chỉ nhận **hợp đồng đầu vào đã lọc sạch**, thực thi trong ngữ cảnh riêng, và chỉ trả về **bản tóm tắt kết quả + đường dẫn artifact**.

Theo nghiên cứu *The Collaboration Tax* được `how-agentic` Mục 6.6.3 trích dẫn, nếu đánh giá cùng một bài toán dưới 3 điều kiện — $S_{\text{full}}$ (một Agent đọc toàn bộ thông tin đã tổng hợp sẵn), $S_{\text{split}}$ (một Agent nhận thông tin chia mảnh), và $S_{\text{team}}$ (nhiều Agent giữ thông tin phân tán và phải trao đổi) — thì tổng chênh lệch được phân rã thành hai nguồn chi phí tách biệt:

$$S_{\text{full}} - S_{\text{team}} = \underbrace{(S_{\text{full}} - S_{\text{split}})}_{\text{split\_cost}} + \underbrace{(S_{\text{split}} - S_{\text{team}})}_{\text{coordination\_cost}}$$

- **`split_cost`**: tổn thất do tài liệu không còn nằm gọn một khối liên tục.
- **`coordination_cost`**: tổn thất phát sinh từ việc truyền đạt, diễn giải và đồng bộ qua lại giữa nhiều phiên Agent.

Hệ quả thiết kế rất thực tế: **không bao giờ tách vai trò chỉ để "đẹp sơ đồ"**. Chỉ tách sub-agent khi (a) công việc sinh ra nhiều ngữ cảnh trung gian ồn ào cần lọc bỏ, (b) cần góc nhìn kiểm chứng độc lập, hoặc (c) các nhánh độc lập chạy song song để rút ngắn *đường găng (critical path)*.

### 2.3. Kiểm tra cục bộ đạt ≠ Bàn giao tổng thể đạt (Reconciliation)

Ở `how-agentic` Mục 6.5.5 và Lab `6-5`, hai module vượt qua unit test riêng vẫn có thể gây sai lệch sau khi gộp vì khác tên trường, khác quy ước đơn vị hoặc khác phiên bản. Tương tự trong *Tech Editorial & Code Studio*:

- `rate_limiter.py` có thể tự chạy `python rate_limiter.py` thoát mã `0` (`runtime_ok=True`).
- `article.md` có thể viết rất mượt về thuật toán token bucket.
- Nhưng nếu `article.md` hướng dẫn gọi `limit_calls(5)` trong khi `rate_limiter.py` định nghĩa `rate_limit(max_calls)`, bản bàn giao tổng thể **vẫn thất bại**.

Ngoài ra, mọi báo cáo kiểm duyệt phải gắn **mã băm nội dung (`sha256`)** của đúng phiên bản tệp được kiểm tra: khi bất kỳ tệp nào đổi nội dung, mã băm đổi theo và kết luận `PASS` cũ lập tức hết hiệu lực.

---

## 3. Cầu nối sang Production: Tự xây vs AgentScope 2.0.13 & Open Stack

| Cơ chế gốc (`how-agentic` Ch 6) | Tự xây từ đầu phải lo gì | Giải pháp `agentscope==2.0.13` + Open Stack | Vị trí trong `code/chapter06/` |
| --- | --- | --- | --- |
| Leader–Workers & cô lập sub-agent | Tự tạo tool điều phối, `asyncio.gather`, gom kết quả đúng thứ tự, xóa state worker | **`TeamPipeline` + `TeamMember`** (`agentscope.pipeline`) | `studio/team_workflow.py`, `labs/lab6_1_team_delegation.py` |
| Vòng lặp Thực thi – Kiểm chứng | Tự quản lý `max_iters`, retry structured output, reset verifier tránh thiên kiến | **`GoalPipeline`** (`agentscope.pipeline`) | Phân tích kiến trúc & đối chiếu với OpenJudge loop |
| Chuỗi mốc kiểm chứng & bàn giao sạch | Tự viết state machine `pending/running/awaiting/completed/failed`, attempt budget, persistence | **`SOP`, `SOPEngine`, `SOPStep`, `SOPStepBase`** (`agentscope.sop`) | `studio/sop_workflow.py`, `labs/lab6_3_sop_milestones.py` |
| Gọi Agent chuyên biệt qua mạng | Tự cài HTTP/SSE, ánh xạ `context_id`/`task_id`, chuyển đổi Part ↔ Content Block | **`A2AAgent` + `A2AAgentState`** (`agentscope.agent`, cần extra `agentscope[a2a]`) | Phân tích `.venv` & bảng lựa chọn production |
| Thay VLM thẩm định chất lượng | Tự viết prompt giám khảo, parse JSON, xử lý lỗi API/rate limit | **`OpenJudge` (`py-openjudge==0.2.5`)**: `SyntaxCheckGrader`, `CodeStyleGrader`, `ResponseCompletenessGrader`, `InstructionFollowingGrader`, `CodeBugDetectionGrader` | `studio/critic.py` |
| Đối chiếu chéo tài liệu ↔ code + hash | Tự parse AST, trích code fence, chạy subprocess có timeout, băm SHA-256 | Tool `run_reconcile_check` bọc `reconcile_artifacts()` (`is_read_only=False`, cấp `ALLOW` có phạm vi dưới `PermissionMode.DEFAULT`) | `studio/reconciler.py`, `labs/lab6_4_reconciliation.py` |
| Đội Agent đa container có UI & bảo mật key | Tự dựng IM room, gateway giữ API key, object storage chung, K8s CRD | **`AgentTeams`** (`agentscope-ai/AgentTeams`) | Mổ xẻ kiến trúc ở Mục 3.4 |

### 3.1. Mổ xẻ `TeamPipeline` bên trong `.venv` (`_team_pipeline.py`)

Đọc trực tiếp mã nguồn `agentscope/pipeline/_team_pipeline.py` của `agentscope==2.0.13` cho thấy 5 cơ chế cốt lõi không nên coi là hộp đen:

```mermaid
flowchart TB
    U["Người dùng (Brief)"] --> L["Leader: EditorInChief\n(sở hữu công cụ TeamAssign)"]
    L -- "TeamAssign(member, prompt)\n[external tool, ALLOW]" --> P{"TeamPipeline._run_assignments"}
    P -- "song song giữa các member khác nhau\ntuần tự nếu cùng 1 member" --> R["Researcher\n(chỉ đọc, context riêng)"]
    P --> W["EngineerWriter\n(write_workspace_file bị jail\nallow_rules dưới DEFAULT)"]
    P --> V["Reviewer\n(không ghi tệp + run_reconcile_check\nis_read_only=False, ALLOW)"]
    R -. "chỉ final reply -> ToolResultBlock\n(sắp lại đúng thứ tự gọi)" .-> L
    W -. "chỉ final reply -> ToolResultBlock" .-> L
    V -. "chỉ final reply -> ToolResultBlock" .-> L
    L -- "ReplyEndEvent của Leader\nreset_members=True" --> C["Xóa state.context & state.summary\ncủa cả 3 TeamMember"]
```

1. **Đăng ký công cụ lười (`lazy registration`):** `TeamPipeline.__init__` tạo `self._assign_tool = _TeamAssign(members)` (`name="TeamAssign"`, `is_external_tool=True`, luôn trả `PermissionBehavior.ALLOW`), nhưng chỉ gọi `await self.leader.toolkit.add_tool(self._assign_tool)` ở lần đầu `reply_stream()` chạy. Nhờ vậy `build_editorial_team(workspace_dir)` giữ được chữ ký đồng bộ sạch sẽ.
2. **Cách ly giao tiếp:** `_TeamAssign` mô tả thẳng cho Leader: *"It cannot see your context, so include everything it needs."* Các `TeamMember` **không bao giờ nói chuyện trực tiếp với nhau**; mọi kết quả đều quay về Leader dưới dạng `ToolResultBlock` chứa duy nhất `TextBlock`/`DataBlock` của tin nhắn cuối cùng (loại bỏ toàn bộ bước suy nghĩ và tool output trung gian).
3. **Lập lịch song song có trật tự:** Trong cùng một vòng, các lệnh giao cho **những member khác nhau** chạy song song bằng `asyncio.create_task(run_group(*group))`, còn nhiều lệnh giao cho **cùng một member** chạy tuần tự theo đúng thứ tự gọi. Sau khi thu gom, kết quả được sắp lại theo `order = {_.id: i for i, _ in enumerate(tool_calls)}` trước khi nhét lại vào ngữ cảnh Leader.
4. **Điểm kích hoạt `reset_members=True`:** Trong `_reply()`, `member.agent.state.context.clear()` và `summary = ""` chỉ chạy khi **`ReplyEndEvent` của Leader** xuất hiện. Điều đó có nghĩa: *trong cùng một lượt trả lời của Leader*, Leader có thể hỏi tiếp một member với ngữ cảnh nối tiếp; *giữa hai lượt yêu cầu mới của người dùng*, mọi member đều bắt đầu trắng tinh.
5. **HITL per-participant:** Nếu một member dừng lại chờ người dùng xác nhận (`has_awaiting_tool_calls`), sự kiện được stream thẳng ra ngoài và Leader tạm treo chờ đúng `reply_id` đó quay lại.

Sơ đồ tuần tự dưới đây tóm tắt luồng `Event` thật khi Leader điều phối `Researcher` và `EngineerWriter` (kể cả khi `EngineerWriter` được gọi lại sau phản hồi của `Reviewer`):

```mermaid
sequenceDiagram
    participant U as User (Brief)
    participant P as TeamPipeline
    participant L as EditorInChief (Leader)
    participant R as Researcher
    participant W as EngineerWriter
    participant V as Reviewer
    U->>P: reply_stream(UserMsg(brief))
    P->>L: lazy add_tool(_TeamAssign) & start reply
    L-->>P: RequireExternalExecutionEvent(TeamAssign(Researcher))
    P->>R: reply_stream(prompt) [context mới]
    R-->>P: Msg(final_text) -> ToolResultBlock
    P->>L: ExternalExecutionResultEvent(results)
    L-->>P: RequireExternalExecutionEvent(TeamAssign(EngineerWriter))
    P->>W: write_workspace_file(rate_limiter.py, article.md)
    W-->>P: Msg(final_text) -> ToolResultBlock
    P->>L: ExternalExecutionResultEvent(results)
    L-->>P: RequireExternalExecutionEvent(TeamAssign(Reviewer))
    P->>V: run_reconcile_check() + read_workspace_file()
    V-->>P: Msg(PASS/FAIL + issues) -> ToolResultBlock
    P->>L: ExternalExecutionResultEvent(results)
    L-->>P: ReplyEndEvent (Leader kết thúc)
    P->>R: state.context.clear() & summary=""
    P->>W: state.context.clear() & summary=""
    P->>V: state.context.clear() & summary=""
```

### 3.2. Mổ xẻ `SOPEngine`, `SOPStep` & `GoalPipeline`

Khi bài toán cần **cổng kiểm soát cứng** hơn là để Leader tự quyết bằng prompt, `agentscope.sop` cung cấp máy trạng thái gọn nhẹ (~329 dòng trong `_engine.py` + `_state.py`):

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING: SOP_STEP_STARTED (attempt k)
    RUNNING --> AWAITING: RequireUserConfirm / ExternalExecution
    AWAITING --> RUNNING: resume với reply_id
    RUNNING --> COMPLETED: record(passed=True)
    RUNNING --> PENDING: record(passed=False), xóa submission, k < max_attempts
    RUNNING --> FAILED: record(passed=False), k >= max_attempts
    COMPLETED --> [*]: _handover() chỉ chuyển submission sang bước kế
    FAILED --> [*]: SOPEngine dừng ngay, không chạy bước sau
```

Hai chi tiết đáng giá xác minh trực tiếp trong `agentscope/sop/_engine.py` và `_schema.py`:

- **Bàn giao tối thiểu (`_handover`):** Bước `i` chỉ nhận `TextBlock`/`DataBlock` nằm trong `state.steps[i-1].submission` bọc trong thẻ `<handover from="...">...</handover>`, hoàn toàn **không thấy tệp nội bộ, tool output hay cuộc trò chuyện của bước `i-1`**.
- **Xóa bản nộp khi bị từ chối:** Khi `self.record(state, False, message)` chạy, framework tự đặt `state.submission = None` và đưa bước về `PENDING` để lượt thử lại bắt buộc làm lại từ đầu kèm phản hồi `message` nguyên văn; nếu chạm `max_attempts`, `record.phase` chuyển sang `FAILED` và `SOPEngine.reply_stream()` lập tức `return` — bước tiếp theo giữ nguyên `PENDING`.
- **So với `GoalPipeline` (`_goal_pipeline.py`):** `GoalPipeline` là vòng lặp 2 Agent gọn nhẹ (`executor` trả `_ExecutionReport`, `verifier` trả `_VerificationResult` thuộc `"pass" | "fail" | "impossible"`). Mặc định `verifier_reset_context=True` để mỗi vòng verifier chấm độc lập, không bị neo theo nhận định vòng trước.

### 3.3. Mổ xẻ `A2AAgent` (`_a2a_agent.py`)

Khác với `Agent` cục bộ (nắm model, toolkit và vòng lặp ReAct), `A2AAgent` **không kế thừa `Agent`** mà đóng vai trò bộ điều hợp phía client (stateful adapter) cho giao thức **A2A 1.0**:

- Chỉ lưu trạng thái phiên từ xa trong `A2AAgentState` gồm 4 trường: `session_id`, `context_id`, `task_id`, `observed_context`.
- Ánh xạ các trạng thái `TASK_STATE_INPUT_REQUIRED` / `TASK_STATE_AUTH_REQUIRED` thành `ReplyFinishedReason.COMPLETED` (tức là phía client không treo coroutine; lượt gửi tiếp theo tự tiếp nối `task_id`).
- Chuyển đổi các `Part` (`text`, `raw`, `url`) thành `TextBlock` hoặc `DataBlock` (`Base64Source` / `URLSource`).
- **Lưu ý cài đặt:** Trong `.venv` mặc định của giáo trình, gói `a2a-sdk` **chưa** cài sẵn; khi triển khai kết nối server A2A từ xa, cần cài thêm extra `agentscope[a2a]` (`a2a-sdk>=1.1.1`).

### 3.4. Kiến trúc `AgentTeams` (bức tranh production đa container)

Khi quy mô vượt khỏi một tiến trình Python (`TeamPipeline` / `SOPEngine`), dự án mã nguồn mở [`agentscope-ai/AgentTeams`](https://github.com/agentscope-ai/AgentTeams) mở rộng mô hình Manager–Workers thành nền tảng cộng tác cấp doanh nghiệp chạy trên Docker hoặc Kubernetes (Helm chart + CRD `Worker` / `Team` / `Human`):

```mermaid
flowchart TB
    H["Người dùng / Team Lead\n(Element Web / Mobile / Dashboard)"] <--> T["Tuwunel Matrix Server\n(Phòng chat kiểm toán & can thiệp tức thời)"]
    C["agentteams-controller\n(K8s CRDs: Worker, Team, Human)"] --> M["Manager Agent\n(QwenPaw / OpenClaw)"]
    C --> W1["Worker Alice\n(OpenClaw)"]
    C --> W2["Worker Bob\n(QwenPaw)"]
    C --> W3["Worker Charlie\n(Hermes / DeepSeek Harness)"]
    T <--> M
    T <--> W1
    T <--> W2
    T <--> W3
    M --> G["Higress AI Gateway\n(Giữ API Key/PAT thật · Worker chỉ giữ consumer token)"]
    W1 --> G
    W2 --> G
    W3 --> G
    M <--> S["MinIO Shared File System\n(Trao đổi file lớn giảm token)"]
    W1 <--> S
    W2 <--> S
    W3 <--> S
```

Ba điểm khác biệt mang tính kiến trúc so với `TeamPipeline` trong cùng một process:

1. **Đa runtime cùng phòng (Multi-Runtime Collaboration):** Manager có thể dùng QwenPaw/OpenClaw để phân rã công việc, giao code sandbox cho Worker Hermes hoặc DeepSeek Harness — tất cả trao đổi công khai trong phòng **Matrix** (con người xem được toàn bộ và có thể *steer* / phê duyệt bất cứ lúc nào).
2. **Bảo mật thông tin xác thực qua Higress AI Gateway:** Worker **không** cầm API key DeepSeek hay GitHub PAT thật mà chỉ cầm *consumer token*; mọi lời gọi LLM/MCP đều đi qua gateway trung tâm.
3. **Trao đổi tệp qua MinIO:** Giống hệt triết lý "chuyển đường dẫn tệp thay vì dán nguyên nội dung" trong *Tech Editorial & Code Studio*, MinIO giúp các Worker giữ ngữ cảnh nhẹ và tiết kiệm token khi chia sẻ artifact lớn.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cấu trúc dự án *Tech Editorial & Code Studio*

```text
code/chapter06/
├── data/briefs/async_rate_limiter.md      # Brief đầu vào tĩnh (không bị ghi đè)
├── studio/
│   ├── agents.py                          # EditorInChief, Researcher, EngineerWriter, Reviewer + jail workspace
│   ├── team_workflow.py                   # build_editorial_team() & run_editorial_team()
│   ├── sop_workflow.py                    # build_editorial_sop(), MilestoneGateStep, ReconcileGateStep
│   ├── critic.py                          # OpenJudge Critic + phát hiện lỗi GraderError tường minh
│   ├── reconciler.py                      # AST/syntax/runtime check + mã băm SHA-256
│   └── main.py                            # CLI: --mode team|sop|critic
├── labs/
│   ├── lab6_1_team_delegation.py          # TeamAssign delegation vs HandoffSession
│   ├── lab6_2_subagent_isolation.py       # Ngữ cảnh cô lập vs nhồi log nháp + Collaboration Tax
│   ├── lab6_3_sop_milestones.py           # Milestone gate chặn/thử lại trong SOPEngine
│   └── lab6_4_reconciliation.py           # Bắt lệch limit_calls vs rate_limit + đổi SHA-256
└── tests/
    ├── test_ch06_offline.py               # 14 test offline (0 token)
    └── test_ch06_live.py                  # 3 kịch bản live DeepSeek + OpenJudge
```

Điểm quan trọng về **an toàn & headless execution** trong [`studio/agents.py`](../../code/chapter06/studio/agents.py):

- Mọi workspace đầu ra mặc định đặt dưới `code/chapter06/outputs/` (đã có trong `.gitignore` bằng dòng `code/**/outputs/`), tuyệt đối **không** ghi vào `code/chapter06/data/`.
- `resolve_within_workspace()` chặn mọi đường dẫn tuyệt đối hoặc `../` thoát khỏi workspace.
- Mọi agent có quyền ghi hoặc thực thi mã đều chạy ở `PermissionMode.DEFAULT` kèm `allow_rules` tường minh (`PermissionBehavior.ALLOW`), đảm bảo chạy headless không bị treo chờ xác nhận (`ASK`): `EngineerWriter` được cấp `write_workspace_file`, còn `EditorInChief` và `Reviewer` (không có tool ghi tệp) được cấp `run_reconcile_check` — công cụ này được đánh dấu **`is_read_only=False`** vì `reconcile_artifacts(..., run_code_check=True)` gọi `subprocess.run([sys.executable, "-I", ...])` trên mã Python do LLM sinh (đã lọc sạch `env` để chặn rò rỉ `DEEPSEEK_API_KEY` và đặt `RLIMIT_CPU`/`RLIMIT_AS` trên Linux; sandbox filesystem/mạng đầy đủ bằng `BubblewrapWorkspace` sẽ triển khai ở Chương 10). Riêng `Researcher` chỉ dùng các tool **chỉ đọc**.

### 4.2. Mổ xẻ 4 mảnh ghép mã nguồn trọng yếu

Thay vì giấu API sau một lớp wrapper dày, các file trong `code/chapter06/studio/` để lộ trực tiếp primitive của `agentscope==2.0.13` và `py-openjudge==0.2.5`:

**1. Khởi tạo `TeamPipeline` cô lập ngữ cảnh (`studio/team_workflow.py`):**

```python
return TeamPipeline(
    leader=leader,          # EditorInChief: đọc tệp + run_reconcile_check [is_read_only=False, ALLOW] (+ TeamAssign)
    members=[
        TeamMember(agent=researcher, description="...Chỉ đọc, không tạo tệp."),
        TeamMember(agent=writer, description="...write_workspace_file trong workspace."),
        TeamMember(agent=reviewer, description="...run_reconcile_check [is_read_only=False, ALLOW] độc lập."),
    ],
    reset_members=True,     # Xóa state.context & state.summary sau ReplyEndEvent của Leader
)
```

**2. Cổng kiểm chứng xác định kế thừa `SOPStepBase` (`studio/sop_workflow.py`):**

```python
class MilestoneGateStep(SOPStepBase):
    async def reply_stream(self, inputs, state: SOPStepRunState):
        state.phase = SOPPhase.RUNNING
        output_text = self._producer(inputs, state)
        state.submission = [TextBlock(text=output_text)]
        passed, message = self._checker(output_text)
        # passed=False tự xóa submission, đưa về PENDING để thử lại hoặc FAILED khi hết max_attempts
        self.record(state, passed, message, verifier=self._verifier_name)
```

**3. Xử lý lỗi trung thực & dọn client trong `OpenJudge` Critic (`studio/critic.py`):**

```python
def parse_openjudge_score(result: Any) -> tuple[float | None, str, str | None]:
    reason = str(getattr(result, "reason", "") or "")
    raw_error = getattr(result, "error", None)
    if raw_error:
        return None, reason or f"Evaluation error: {raw_error}", str(raw_error)
    if type(result).__name__ == "GraderError":
        return None, reason or "OpenJudge returned GraderError", reason or "OpenJudge returned GraderError"
    if reason.startswith("Evaluation error:"):
        return None, reason, reason
    raw_score = getattr(result, "score", None)
    if raw_score is None:
        return None, reason or "Missing score", "OpenJudge returned score=None"
    return float(raw_score), reason, None
```

Hai lưu ý kỹ thuật đã kiểm chứng trực tiếp trên `py-openjudge==0.2.5` + Python 3.12:

- **Tránh `SyntaxWarning` từ `jieba`:** Tuyệt đối không import `openjudge.graders.text.similarity`. Cả 5 grader sử dụng ở đây (`SyntaxCheckGrader`, `CodeStyleGrader`, `ResponseCompletenessGrader`, `InstructionFollowingGrader`, `CodeBugDetectionGrader`) đều import sạch dưới cờ `python -W error`.
- **Không biến lỗi API thành `0.0` và luôn đóng socket:** Mọi lỗi đều trả `score=None, ok=False`, đồng thời khối `finally: await judge_model.client.close()` đóng gọn `AsyncOpenAI` client để tránh cảnh báo `Event loop is closed`.

**4. Đối chiếu AST hai lớp trong `reconciler.py`:**

- `code_public_symbols` chỉ chứa lớp/hàm/phương thức công khai (không có dấu `_` đầu và không tính `main`) để xuất báo cáo `code_symbols` và `undocumented_symbols`.
- `code_all_defined` chứa cả helper nội bộ như `_refill()` để khi bài viết nhắc tới cơ chế bên trong của chính tệp code đó, bộ kiểm tra không báo lỗi giả (`false positive`).
- Mọi tham chiếu dạng `` `asyncio.Lock()` `` hoặc `` `time.time()` `` thuộc module chuẩn trong `_STDLIB_OWNERS` đều được bỏ qua, trong khi lời gọi lạ như `` `limit_calls()` `` hoặc `from rate_limiter import limit_calls` lập tức bị chặn vào `missing_in_code`.

**5. Phân biệt `HandoffSession` vs `TeamAssign` (`labs/lab6_1_team_delegation.py`):**

```python
class HandoffSession:
    def transfer(self, package: HandoffPackage) -> None:
        if package.from_member != self.active_member:
            raise ValueError(...)
        self.history.append(package)
        self.active_member = package.to_member  # Đổi hẳn người nhận câu hỏi kế tiếp!
```

Điểm mấu chốt: `TeamAssign` luôn trả quyền kiểm soát về `EditorInChief`, còn `HandoffSession.transfer()` **chuyển hẳn `active_member`** kèm `HandoffPackage` gồm đường dẫn tệp, bản tóm tắt và các mục `unresolved_items` để tránh chuyển nguyên lịch sử dài.

### 4.3. Lệnh chạy kiểm thử & từng bài lab

```bash
# 1. Chạy 14 bài kiểm thử offline (0 LLM token)
uv run pytest code/chapter06/tests/test_ch06_offline.py -v

# 2. Chạy trọn bộ offline + 3 kịch bản live DeepSeek & OpenJudge
uv run pytest code/chapter06/tests/ -v -s

# 3. Chạy dự án chính qua CLI
uv run python -m chapter06.studio.main --mode team --verbose
uv run python -m chapter06.studio.main --mode sop --workspace code/chapter06/outputs/sop_run
uv run python -m chapter06.studio.main --mode critic

# 4. Chạy 4 bài lab độc lập
uv run python -m chapter06.labs.lab6_1_team_delegation
uv run python -m chapter06.labs.lab6_2_subagent_isolation
uv run python -m chapter06.labs.lab6_3_sop_milestones
uv run python -m chapter06.labs.lab6_4_reconciliation
```

---

## 5. Phân tích Trace & Kết quả thực nghiệm thật

Toàn bộ số liệu live dưới đây được ghi nhận từ lần chạy live **`uv run pytest code/chapter06/tests/ -v -s`** (**11 passed in 55.93s**, 0 warning trên phiên bản trước đó gồm 8 offline + 3 live) với `deepseek-chat` và `py-openjudge==0.2.5`. Bộ kiểm thử hiện tại gồm **17 test** (**14 offline + 3 live**).

### 5.1. Kịch bản 1 — `TeamPipeline` trọn vòng từ brief đến `Reconciliation: PASS`

| Chỉ số | Giá trị đo thực tế |
| --- | --- |
| Tổng số lượt gọi LLM (`turns`) | **15** |
| Số lần `ReplyEndEvent` (`reply_ends`) | **5** (`Leader` + 4 lượt gọi worker) |
| Số lệnh giao việc `TeamAssign` | **4** (`Researcher` → `EngineerWriter` → `Reviewer` → xác nhận) |
| Chuỗi công cụ (`tool_calls`) | `TeamAssign` ×3 → `write_workspace_file` ×2 → `read_workspace_file` ×2 → `list_workspace_files` → `TeamAssign` → `run_reconcile_check` → `read_workspace_file` ×2 → `list_workspace_files` ×2 → `run_reconcile_check` |
| Input / Output tokens | **73,520** in / **11,249** out |
| Prefix cache hit tokens | **60,416** (**82.2%**) |
| Tổng thời gian (`elapsed_ms`) | **37,067.2 ms** (~37.1 s) |
| Tổng số sự kiện stream (`events_count`) | **10,848** |
| Kiểm tra đồng bộ `reconcile_artifacts` | **PASS** · `article.md` (`sha256:33713d4973c1`) · `rate_limiter.py` (`sha256:dd5c22074859`) · `code_symbols`: `AsyncTokenBucketRateLimiter, acquire, try_acquire` · `missing_in_code`: không có · `runtime_ok`: `True` |

> **Cảnh báo race condition khi gọi song song `TeamAssign`:** Trong dòng `tool_calls` ở bảng trên, `TeamAssign` ×3 được Leader phát ra trong **cùng một lượt**. Bên trong `TeamPipeline`, nhiều lệnh `TeamAssign` trỏ tới các `member` khác nhau trong cùng lượt sẽ chạy **song song (concurrently)** — điều này có thể gây lỗi **read-before-write** nếu `Reviewer` bắt đầu kiểm tra trước khi `EngineerWriter` ghi xong `rate_limiter.py` / `article.md`. Để ép thứ tự giai đoạn chặt chẽ, hãy yêu cầu Leader giao việc tuần tự qua từng turn (mỗi turn một bước phụ thuộc) hoặc dùng **`SOPEngine`**.

Output thực thi của `rate_limiter.py` do đội agent tự sinh:

```text
burst passed immediately: 3 tokens
try_acquire() returned False on empty bucket
acquire() waited 0.200s then succeeded
OK: AsyncTokenBucketRateLimiter verified
```

> **Bài học debug thật từ hai lượt chạy trước khi hoàn thiện `reconciler.py`:**
> - **Lượt thử đầu (`max_tokens=2000`):** `EngineerWriter` gọi 2 lệnh `write_workspace_file` trong cùng 1 turn, chạm trần `2,000` output token nên đối số JSON bị cắt cụt và workspace trống. Nâng `max_tokens=4096` (cho `EngineerWriter`) và `3000` (cho `EditorInChief`) giải quyết dứt điểm.
> - **Lượt thử giữa (false positive `_refill`):** `rate_limiter.py` có helper nội bộ `def _refill(self)` và `article.md` nhắc tới `` `_refill()` ``. Trước khi `reconciler.py` tách `code_public_symbols` khỏi `code_all_defined`, `Reviewer` báo `FAIL`, khiến `EditorInChief` lặp **26 turns / 209,104 input tokens** và chạm trần `max_iters=10`. Sau khi sửa để `missing_in_code` đối chiếu cả helper thực tế có trong mã (vẫn giữ `code_symbols` chỉ gồm API công khai), đội chạy thẳng qua **15 turns / 73,520 input tokens** (**giảm 64.8% input tokens!**) và không còn warning.

### 5.2. Kịch bản 2 — Cô lập ngữ cảnh sub-agent vs Nhồi lịch sử nháp (`lab6_2`)

| Nhánh thí nghiệm | Input tokens | Output tokens | Latency | Rò rỉ tên hàm cũ | Đủ API chuẩn (`AsyncTokenBucketRateLimiter`, `try_acquire`, `acquire`) |
| --- | --- | --- | --- | --- | --- |
| Agent đơn nhồi log nháp (`MonolithicStuffed`) | 1,503 | 160 | 1,052.8 ms | 0 | Có |
| Sub-agent cô lập (`IsolatedWriter`) | **311 (-79.3%)** | **128 (-20.0%)** | **682.1 ms (-35.2%)** | 0 | Có |

Chỉ với một mẩu log nghiên cứu lặp 4 lần, việc lọc sạch hợp đồng API trước khi giao cho writer đã cắt gần **4/5 input token** và giảm **35% độ trễ**. Ở quy mô dự án dài hàng chục tool call, chi phí cộng dồn này nhân theo từng lượt ReAct. (Cũng cần trung thực: với `deepseek-chat` ở tác vụ ngắn này cả hai nhánh đều không làm rò rỉ tên hàm cũ `limit_calls`/`check_quota`, nên lợi ích đo được rõ nhất là **chi phí token và độ trễ**.)

### 5.3. Kịch bản 3 — Vòng phản biện `OpenJudge` Critic (Vòng 1 → Sửa → Vòng 2)

Bản nháp vòng 1 cố tình chỉ có 47 từ, không có code mẫu và không có phân tích edge-case. Kết quả chấm điểm thật của `py-openjudge==0.2.5`:

| Grader (`py-openjudge==0.2.5`) | Thang | Vòng 1 (bản nháp yếu) | Vòng 2 (gồm `article.md` + `rate_limiter.py`) |
| --- | --- | --- | --- |
| `syntax_check` | `0..1` | `0.0` (no code blocks) | **`1.0`** (3/3 blocks valid, 0 errors) |
| `code_style` | `0..1` | `0.0` (no code blocks) | **`1.0`** (indentation & snake_case 1.000) |
| `response_completeness` | `1..5` | `1.0` | **`5.0`** |
| `instruction_following` | `1..5` | `1.0` | **`5.0`** |
| `code_bug_detection` | `1..5` | *(không có code để chấm)* | **`5.0`** |
| **Điểm tổng hợp (`overall_score`)** | **`1..5`** | **`1.0 / 5`** | **`5.0 / 5`** |
| **`reconcile_artifacts`** | PASS/FAIL | — | **PASS** (`article.md` `sha256:5a28ed68dfad`, `rate_limiter.py` `sha256:aa6951237682`, `waited 0.100s`) |

Lượt sửa của `EngineerWriter` độc lập (fresh context) tốn đúng **2 turns**, gọi `write_workspace_file` ×2 (**6,721 input / 3,024 output tokens**, **9,386.3 ms**).

> **Bẫy đánh giá đã bắt gặp khi chạy live:** Ở lần thử đầu tiên, chúng tôi chỉ gửi `article.md` (không đính kèm `rate_limiter.py`) vào `ResponseCompletenessGrader` và `InstructionFollowingGrader` dù brief đòi **2 tệp** — kết quả OpenJudge chấm trung thực `3.0/5` và `2.0/5` (`overall: 3.75/5`) kèm lý do `"rate_limiter.py is entirely missing"`. Sau khi ghép đủ cả 2 tệp vào `combined_response`, điểm mới phản ánh đúng thực chất (`5.0/5`).

### 5.4. Lab 6-3 (`SOPEngine` retry gate) & Lab 6-4 (`reconcile_artifacts` + SHA-256)

Kết quả chạy trực tiếp `uv run python -m chapter06.labs.lab6_3_sop_milestones`:

```text
[SOP DEMO] final_phase=completed attempts={'draft': 2, 'publish': 1}
  {'event': 'SOP_STEP_STARTED', 'step': 'Draft', 'attempt': 1}
  {'event': 'SOP_STEP_ENDED', 'step': 'Draft', 'phase': 'pending'}
  {'event': 'SOP_STEP_STARTED', 'step': 'Draft', 'attempt': 2}
  {'event': 'SOP_STEP_ENDED', 'step': 'Draft', 'phase': 'completed'}
  {'event': 'SOP_STEP_STARTED', 'step': 'Publish', 'attempt': 1}
  {'event': 'SOP_STEP_ENDED', 'step': 'Publish', 'phase': 'completed'}
  verdict #1: passed=False | Thiếu block mã Python minh họa (```python ... ```).
  verdict #2: passed=True | Có đoạn mã hợp lệ.
```

Kết quả chạy trực tiếp `uv run python -m chapter06.labs.lab6_4_reconciliation`:

```text
=== Lần 1 (tài liệu lệch tên hàm với mã nguồn) ===
Reconciliation: FAIL
- doc: .../lab6_4/article.md (sha256:ab7613a496f0)
- code: .../lab6_4/rate_limiter.py (sha256:3faa8446ea33)
- code_symbols: rate_limit
- missing_in_code: limit_calls
- runtime_ok: True

=== Lần 2 (sau khi đồng bộ tên hàm — hash doc đổi, báo cáo cũ hết hiệu lực) ===
Reconciliation: PASS
- doc: .../lab6_4/article.md (sha256:3e4544add41e)
- code: .../lab6_4/rate_limiter.py (sha256:3faa8446ea33)
- missing_in_code: (không có)
- runtime_ok: True

Hash doc thay đổi: ab7613a496f0 -> 3e4544add41e
```

---

## 6. Góc nhìn Production & Bẫy thường gặp

### 6.1. Khi nào chọn `SOPEngine` vs `TeamPipeline` vs `GoalPipeline` vs `A2AAgent` vs `AgentTeams`?

| Cơ chế | Dùng khi nào | Điểm mạnh nhất | Hạn chế cần lường trước |
| --- | --- | --- | --- |
| **`GoalPipeline`** | Đúng 1 việc khó cần lặp *làm → chấm → sửa* (ví dụ sửa bug, viết spec đạt rubric) | Gọn, có `verifier_reset_context=True` giảm thiên kiến | Không hỗ trợ điều phối nhiều chuyên gia song song |
| **`TeamPipeline`** | Quy trình động trong **1 tiến trình Python**, Leader tự chọn khi nào gọi ai & gọi lại | `TeamAssign` chạy song song đa member, `reset_members=True` sạch sẽ, HITL per-participant | Tốn nhiều token điều phối hơn luồng cố định; Leader dễ lặp nếu thiếu chốt xác định |
| **`SOPEngine`** | Quy trình nghiệp vụ có **các mốc cố định bắt buộc nghiệm thu** (Research → Code → Reconcile → Publish) | Cổng cứng (`FAILED` chặn đứng bước sau), bàn giao `_handover()` siêu gọn, dễ serialize `SOPRunState` | Thứ tự bước cố định; muốn rẽ nhánh động phải tự viết `SOPStepBase` |
| **`A2AAgent`** | Gọi Agent do team/dịch vụ khác vận hành qua mạng theo chuẩn A2A 1.0 | Độc lập ngôn ngữ/runtime, giữ `context_id`/`task_id` | Thêm độ trễ mạng, cần extra `agentscope[a2a]` (`a2a-sdk>=1.1.1`) |
| **`AgentTeams`** | Hệ thống doanh nghiệp đa container, đa runtime (OpenClaw/QwenPaw/Hermes/DeepSeek), cần con người giám sát qua chat & cô lập API key | Higress giữ key thật, MinIO giảm token file lớn, phòng Matrix audit & steer trực tiếp | Đòi hỏi Docker hoặc Kubernetes (2–4 CPU, 4–8 GB RAM+) và vận hành hạ tầng |

### 6.2. Checklist triển khai production (bẫy đã kiểm chứng)

- [ ] **Cấp đủ `max_tokens` cho worker ghi tệp:** Đặt `max_tokens=2000` cho worker tạo 2 tệp qua `write_workspace_file` dễ cắt cụt JSON đối số. Cấp dư (`>= 4096`) hoặc tách mỗi lệnh gọi 1 tệp.
- [ ] **Phân biệt tool chỉ đọc, tool ghi & tool thực thi mã + jail workspace:** Cấp `write_workspace_file` duy nhất cho worker sản xuất; giữ `Reviewer` và `EditorInChief` không có quyền ghi tệp và đánh dấu `run_reconcile_check` là `is_read_only=False` kèm `allow_rules` tường minh dưới `PermissionMode.DEFAULT` (sandbox hóa bằng `BubblewrapWorkspace` khi lên production ở Ch 10).
- [ ] **Chốt kiểm chứng xác định trước LLM judge:** Chạy `reconcile_artifacts` (AST + runtime + tên API) trước khi gọi LLM Critic để không đốt token chấm một file còn lỗi cú pháp hoặc lệch tên hàm.
- [ ] **Phân biệt API công khai vs helper nội bộ & stdlib khi đối chiếu:** Nếu công cụ kiểm tra tự động sinh false positive (như `asyncio.Lock()`, `time.time()`, `_refill()`), đội Agent sẽ rơi vào vòng sửa lặp vô nghĩa và chạm trần `max_iters`.
- [ ] **Đưa đủ mọi tệp sản phẩm cho giám khảo & gắn SHA-256:** Báo cáo Critic hay Reconciliation chỉ có giá trị trên đúng cặp hash `(doc_sha256, code_sha256)` đã chấm.
- [ ] **Không nuốt lỗi `OpenJudge`:** Luôn phát hiện `GraderError` và `"Evaluation error:"` để không biến lỗi HTTP 429/timeout thành điểm chất lượng `0.0`.
- [ ] **Đóng client mạng sau mỗi phiên chấm:** `await judge_model.client.close()` trong `finally` tránh rò rỉ socket và lỗi `Event loop is closed`.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết 6 ý cốt lõi

1. Đa Agent không phải là gọi nhiều LLM cùng lúc; giá trị cốt lõi nằm ở **tách ranh giới trách nhiệm** (`Delegation` / `Handoff` / `Team`) và **cô lập ngữ cảnh** để lọc nhiễu và giảm thiên kiến tự chấm.
2. Trong `agentscope==2.0.13`, `TeamPipeline` cô lập các `TeamMember` qua `TeamAssign`, chạy song song khác vai trò, sắp kết quả đúng thứ tự gọi, và dọn sạch ngữ cảnh member khi Leader kết thúc lượt (`reset_members=True`).
3. `SOPEngine` bổ sung lớp kỷ luật xác định: chỉ `submission` vượt qua bước kiểm chứng mới chảy vào `<handover>` của bước kế tiếp; bước `FAILED` chặn đứng phần còn lại của quy trình.
4. `A2AAgent` mở rộng cộng tác xuyên tiến trình/mạng theo chuẩn A2A 1.0, còn **`AgentTeams`** giải quyết bài toán production đa container với Matrix (audit/HITL), Higress (bảo mật credentials) và MinIO (chia sẻ tệp).
5. `OpenJudge` thay thế tốt vai trò kiểm duyệt tự động cho văn bản/code khi kết hợp cả grader xác định (`SyntaxCheckGrader`, `CodeStyleGrader`) lẫn LLM grader (`ResponseCompletenessGrader`, `InstructionFollowingGrader`, `CodeBugDetectionGrader`) — miễn là không nuốt `GraderError`.
6. Cục bộ `PASS` không đồng nghĩa bàn giao tổng thể `PASS`: luôn cần bước **reconciliation** đối chiếu chéo giao diện + chạy thật + gắn mã băm SHA-256.

### Câu hỏi tư duy tự kiểm tra

1. Trong `TeamPipeline`, nếu cùng một lượt trả lời Leader gọi `TeamAssign` cho `EngineerWriter` **2 lần liên tiếp**, hai lệnh đó chạy song song hay tuần tự? Và ngữ cảnh của `EngineerWriter` có được giữ giữa 2 lệnh đó khi `reset_members=True` không? *(Gợi ý: đối chiếu `_run_assignments()` và `_reply()` trong `_team_pipeline.py`.)*
2. Khi nào việc chuyển từ `TeamPipeline` sang `SOPEngine` giúp giảm token và giảm tỷ lệ chạm trần `max_iters`? Nêu một tình huống ngược lại mà `TeamPipeline` linh hoạt hơn.
3. Trong Kịch bản 2, vì sao cả `MonolithicStuffed` lẫn `IsolatedWriter` đều có `leaked_deprecated_terms = 0` nhưng sự chênh lệch `input_tokens` (`1,503` vs `311`) vẫn có ý nghĩa lớn ở production? Bạn sẽ thiết kế thí nghiệm thế nào để phơi bày cả lỗi nhiễu chất lượng?
4. Giả sử bạn thêm một kiểm tra mới trong `reconciler.py` để ép mọi hàm/phương thức công khai đều có mục giải thích riêng trong `article.md` (`strict_coverage=True`). Hãy nêu ưu/nhược điểm và rủi ro tạo vòng lặp vô hạn với `Reviewer`.
5. Nếu muốn đưa *Tech Editorial & Code Studio* lên `AgentTeams` để nhiều phòng ban cùng duyệt bài, thành phần nào sẽ nằm trên Higress, thành phần nào đi qua MinIO, và vì sao `Worker` không nên đọc trực tiếp `.env`?

### Tài liệu tham khảo

- [`datawhalechina/how-agentic` — Chương 6 (bản gốc)](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter06.md)
- [`agentscope-ai/AgentTeams`](https://github.com/agentscope-ai/AgentTeams) — Kiến trúc Manager–Workers, Matrix, Higress & MinIO
- [Anthropic — *How we built our multi-agent research system*](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Sun et al. — *The Collaboration Tax: How Much LLM Multi-Agent Systems Pay to Coordinate*](https://arxiv.org/abs/2608.22152)
- [Cemri et al. — *Why Do Multi-Agent LLM Systems Fail?*](https://arxiv.org/abs/2503.13657)
- Mã nguồn `agentscope==2.0.13` đã xác minh trong `.venv`: `agentscope/pipeline/_team_pipeline.py`, `agentscope/pipeline/_goal_pipeline.py`, `agentscope/sop/{_engine,_schema,_state}.py`, `agentscope/agent/_a2a_agent.py`.
