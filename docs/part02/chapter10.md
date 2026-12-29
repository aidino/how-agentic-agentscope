# Chương 10: Agent Infra — Từ Script Cục Bộ đến Nền Tảng Agent Bền Vững

Ở 9 chương trước, chúng ta đã đi từ vòng lặp *Perceive–Think–Act* cơ bản (Chương 1), lớp bọc công cụ *Harness* (Chương 2), quản lý ngữ cảnh và *KV Cache* (Chương 3), kho tri thức *RAG* và ký ức dài hạn (*ReMe*, Chương 4–5), cộng tác đa tác nhân (Chương 6), tự tiến hóa kỹ năng (Chương 7), *Agentic RL* (Chương 8) đến điều khiển vòng kín cho tác nhân hiện thân (Chương 9). Tuy nhiên, ngay khi người dùng giao một tác vụ dài hạn rồi đóng trình duyệt, câu hỏi kỹ thuật lập tức chuyển sang tầng hạ tầng:

- Tệp mã nguồn và dữ liệu của tác vụ này được **cô lập** ở đâu để không chạm sang tác vụ khác hay làm hỏng máy chủ?
- Nếu tiến trình điều khiển gặp sự cố giữa chừng, hệ thống **khôi phục từ đâu** để không chạy lặp thao tác tốn phí hoặc ghi đè dữ liệu?
- Khi nhiều tác vụ gửi vào cùng lúc, bộ **lập lịch (Scheduler)** kiểm soát số vị trí chạy đồng thời và cô lập lỗi thế nào?
- Khi vòng lặp công cụ trượt dài, **ngân sách runtime** dừng tác nhân ra sao và để lại bản bàn giao minh bạch thế nào cho người tiếp nhận?

Chương kết này xây dựng một **Agent Workbench** chạy thật 100% trên Linux với **`agentscope==2.0.13`**, **`BubblewrapWorkspace`**, **SQLite (`aiosqlite` / `AsyncSQLAlchemyStorage`)**, **`ReplyBudgetControlMiddleware`** và **FastAPI `create_app`** — **không cần Docker daemon**.

---

## 1. Bài toán & Mục tiêu chương

Nếu Chương 1–9 trả lời câu hỏi *"làm sao để Agent suy nghĩ và hành động thông minh hơn"*, thì Chương 10 trả lời câu hỏi *"làm sao để Agent vận hành an toàn, bền vững và có thể phục vụ qua API"*.

Sau chương này, bạn sẽ xây dựng và kiểm chứng trực tiếp được 5 thành phần cốt lõi trong [`code/chapter10/`](../../code/chapter10/README.md):

1. **Sandbox thực thi cô lập không cần Docker (`workbench/sandbox.py`):** Dùng `BubblewrapWorkspace` / `BubblewrapBackend` (`/usr/bin/bwrap`) trên Linux để cô lập filesystem và network namespace, tự động fallback sang `LocalWorkspace` khi thiếu `bwrap`.
2. **Checkpoint bền vững & Sổ cái thao tác lũy đẳng (`workbench/checkpoint.py`):** Lưu và khôi phục nguyên vẹn `AgentState` (giữ trọn Unicode tiếng Việt có dấu) bằng SQLite (`aiosqlite`), kèm `operation_ledger` phân biệt rõ sự cố *trước* và *sau* khi lưu kết quả.
3. **Bộ lập lịch đồng thời & cô lập lỗi (`workbench/scheduler.py`):** Giới hạn số *execution slot* bằng `asyncio.Semaphore`, đo `queued_ms`/`run_ms` và bảo đảm lỗi ở một tác vụ không đánh sập các tác vụ còn lại; kết hợp `TaskCreate` / `TaskUpdate` trực tiếp trên `AgentState`.
4. **Ngân sách runtime & Ghi chú bàn giao khi dừng (`workbench/budget.py`):** Chặn vòng lặp công cụ bằng `ReplyBudgetControlMiddleware` của AgentScope 2.0.13, quản lý `DurableBudget` bền vững và sinh *handoff note* xác định (0 token LLM, ràng buộc SHA-256).
5. **FastAPI Agent Service (`workbench/service_app.py`):** Khởi tạo dịch vụ chuẩn production qua `agentscope.app.create_app` (97 endpoint OpenAPI có sẵn) kết nối `AsyncSQLAlchemyStorage`, `InMemoryMessageBus` và `LocalWorkspaceManager`.

---

## 2. Nguyên lý bản chất (First Principles)

Kế thừa khung phân tích của [`how-agentic` Chương 10](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter10.md), một hệ thống **Agent Infrastructure (Agent Infra)** tách bạch rõ **Agent Harness** (quyết định bước tiếp theo giữa model và tool) khỏi **lớp hạ tầng chạy nền** gồm 4 trụ cột phối hợp quanh cùng một tác vụ:

```mermaid
flowchart TB
    U["Người dùng / Client HTTP"] -->|submit async| API["Service API & Queue"]
    subgraph Harness["Agent Harness (Vòng lặp điều khiển)"]
        L["LLM Reasoning"] <--> T["Tool Dispatch & PermissionEngine"]
    end
    API --> S["Trụ cột 3: Scheduler & Execution Slots"]
    S --> Harness
    Harness --> W["Trụ cột 1: Isolated Workspace / Sandbox"]
    Harness --> C["Trụ cột 2: Durable Checkpoint & Operation Ledger"]
    Harness --> B["Trụ cột 4: Budget Control & Observability"]
    W --> A["Artifact & Workspace Files"]
    C --> DB["SQLite / PostgreSQL"]
    B --> O["Trace / Metrics / Handoff Note"]
```

### 2.1. Cách ly thực thi và nguyên tắc đặc quyền tối thiểu

Chỉ tách hai thư mục `weekday/` và `weekend/` cho hai tác vụ là chưa đủ: nếu cả hai chạy dưới cùng một tiến trình có quyền ghi tự do, script của tác vụ A vẫn đọc/ghi xuyên sang thư mục tác vụ B hoặc tệp mật của máy chủ. **Sandbox** phải chặn ở tầng hệ điều hành (Linux namespace, container hoặc microVM như Firecracker):

- **Tách namespace (`--unshare-all`):** Giới hạn tiến trình chỉ nhìn thấy những gì được bind-mount tường minh (đọc–ghi `/workspace`, `/tmp`; chỉ đọc `/usr`, `/lib`, tối thiểu `/etc`).
- **Kiểm chứng hai chiều:** Phải kiểm thử cả chiều *cho phép* (đọc/ghi đúng tệp trong `/workspace`) lẫn chiều *từ chối* (chặn đọc chéo workspace bạn và chặn ghi ra thư mục máy chủ). Chỉ thị mềm trong prompt *"đừng chạm tệp khác"* **không** phải hàng rào bảo mật.
- **Tách mạng & khóa bí mật:** Không đưa `DEEPSEEK_API_KEY` vào trong sandbox; tiến trình điều khiển trên host gọi LLM thay mặt tác vụ.

### 2.2. Thực thi bền vững, checkpoint và cửa sổ sự cố

Sau khi tiến trình điều khiển sập và khởi động lại, tệp trên đĩa không cho biết bước kiểm tra đã chạy chưa, hay lệnh `append` vừa rồi có thành công hay không. Mọi hệ thống *durable execution* (LangGraph checkpointer, Temporal workflow/activity) đều giải quyết bài toán bằng hai thành phần:

1. **State Snapshot (Checkpoint):** Lưu lịch sử hội thoại, tóm tắt, quyền hạn, danh sách công việc và ngân sách đã tiêu để nối tiếp phiên mới mà không làm mới hạn mức.
2. **Operation Ledger (Sổ cái thao tác):** Ghi lại từng bước tác động phụ theo trình tự *"đăng ký `started` → gọi tool → lưu `completed` kèm kết quả"*.

Điều bất biến cần nhớ là **cửa sổ mong manh** giữa lúc tool thực thi ngoài đời và lúc kết quả kịp ghi vào cơ sở dữ liệu:

```text
Crash B (sau khi lưu kết quả):  [execute OK] -> [save completed] -> CRASH  ==> Tái sử dụng kết quả đã lưu
Crash A (trước khi lưu kết quả): [mark started] -> [execute ?] -> CRASH    ==> Trạng thái needs_review (không tự retry mù!)
```

Nếu thao tác là **lũy đẳng (idempotent)** như ghi đè toàn bộ tệp (hoặc có *idempotency key* phía dịch vụ đích), ta có thể thử lại an toàn. Nếu thao tác **không lũy đẳng** như `append` thêm dòng hay gửi webhook thanh toán, trạng thái `started` bắt buộc chuyển sang chờ đối soát (`needs_review`).

### 2.3. Lập lịch theo hai tầng chờ (Two-Tier Waiting)

Khi gửi đồng thời nhiều tác vụ, có hai cổ chai hoàn toàn khác nhau:

1. **Chờ Execution Slot cục bộ:** Số lượng sandbox/worker tối đa chạy song song (`max_concurrency`). Nới slot chỉ có ích khi nút thắt nằm ở hàng đợi cục bộ và bộ nhớ/CPU máy chủ còn dư.
2. **Chờ hạn mức mô hình (RPM / TPM):** Dù đã cấp đủ container, các tác vụ vẫn xếp hàng trước cổng API LLM. Khi gặp giới hạn này, tăng thêm container chỉ làm tăng RAM bị chiếm chứ không giảm độ trễ.

Trong phạm vi một tiến trình Python, `asyncio.Semaphore` kiểm soát số slot chạy song song và khối `try ... except` trong từng coroutine bảo đảm một tác vụ lỗi không kéo sập cả đợt chạy. Khi mở rộng ra nhiều máy chủ, phải thay khóa bộ nhớ bằng khóa phân tán kèm **fencing token** (số thế hệ tăng dần) để chặn worker cũ vừa tỉnh lại ghi đè worker mới đã tiếp quản.

### 2.4. Ngân sách bền vững, kiểm chứng theo SHA-256 và bàn giao khi dừng

Mỗi tác vụ phải mang theo hạn mức (`max_attempts`, `attempts_used`, `deadline_at`) gắn liền với dữ liệu bền vững — khởi động lại dịch vụ **không được** đặt lại bộ đếm hay gia hạn deadline. Quan trọng hơn, trạng thái *chấp nhận dừng* phải nối liền với **kiểm chứng gắn phiên bản**:

- Một biên bản kiểm tra `passed=True` chỉ còn hiệu lực khi mã băm **SHA-256** của tệp đầu ra khớp đúng phiên bản hiện tại. Nếu tệp bị chỉnh sửa sau khi kiểm tra, kết quả cũ lập tức mất hiệu lực (*"tệp đã thay đổi sau khi kiểm tra, cần kiểm tra lại"*).
- Ghi chú bàn giao khi dừng (**handoff note**) phải được sinh **tất định bằng code thuần (0 lệnh gọi LLM)** từ trạng thái đã lưu, tuyệt đối không làm tốn thêm ngân sách đã cạn.

---

## 3. Cầu nối sang Production: Tự xây vs AgentScope 2.0.13

### 3.1. Bảng ánh xạ cơ chế gốc ↔ `agentscope==2.0.13`

| Cơ chế bản chất (`how-agentic`) | Tự xây từ đầu phải lo gì | Module / Class trong `agentscope==2.0.13` |
| --- | --- | --- |
| Sandbox thực thi cô lập | Dựng argv `bwrap`/Docker, mount read-only, chặn symlink escape, dọn tmpdir | `agentscope.workspace` (`BubblewrapWorkspace`, `BubblewrapBackend`, `LocalWorkspace`, `DockerWorkspace`, ...) |
| Lưu trạng thái & khôi phục phiên | Schema serialize tin nhắn/tool/permission/middleware | `agentscope.state.AgentState` + `SQLiteStateStore` (`aiosqlite`) / `AsyncSQLAlchemyStorage` |
| Theo dõi công việc đa bước | Cấu trúc task list + dependency + cập nhật trạng thái | `agentscope.tool` (`TaskCreate`, `TaskUpdate`, `TaskList`, `TaskGet`) trên `AgentState.tasks_context` |
| Kiểm soát ngân sách mỗi reply | Cộng dồn input/output token, chèn nhắc nhở, tắt `tool_choice` | `agentscope.middleware.ReplyBudgetControlMiddleware` (lưu chi phí ngay trong `middle_context`) |
| Kiểm soát quyền thực thi tool | Phân loại lệnh đọc/ghi, phát hiện lệnh ghép & injection | `agentscope.permission` (`PermissionEngine`, `PermissionContext`, `PermissionRule`, `PermissionMode`) |
| Quan sát luồng sự kiện | Ghi span, thời lượng, token & cache hit | `agentscope.middleware.TracingMiddleware` + `EventBase` stream (`shared.trace_view`) |
| Dịch vụ API đa người dùng | Router chat/session/schedule/background task/workspace/SSE/channel | `agentscope.app.create_app` (FastAPI, **97 endpoint OpenAPI**) |

### 3.2. Đối chiếu toàn bộ 8 Workspace Backends trong `agentscope==2.0.13`

Kiểm tra trực tiếp gói cài trong `.venv` cho thấy `agentscope.workspace` cung cấp trọn bộ **8 backend** dùng chung giao diện `WorkspaceBase`:

| Backend | Tham số chính đã xác minh trên `.venv` | Cơ chế cô lập | Yêu cầu hạ tầng | Quản lý lease / ghi chú quan trọng |
| --- | --- | --- | --- | --- |
| **`LocalWorkspace`** | `workdir`, `workspace_id`, `max_live_stateful_mcps` | Chỉ tách thư mục trên host (không cô lập OS) | Mọi HĐH, không cần Docker | Dùng cho phát triển cục bộ hoặc fallback khi thiếu `bwrap`. |
| **`BubblewrapWorkspace`** | `workspace_id`, `host_workdir`, `host_cache_dir`, `gateway_port`, `share_net`, `env`, `extra_pip` | Linux namespaces (`--unshare-all`, `--bind /workspace`, `--bind /tmp`, `--ro-bind /usr`, `--clearenv`) | Linux có `/usr/bin/bwrap` (không cần Docker) | Bắt buộc `share_net=True` khi chạy full MCP gateway (vì TCP loopback); `BubblewrapBackend(..., share_net=False)` cô lập cả network namespace. |
| **`DockerWorkspace`** | `workspace_id`, `base_image`, `host_workdir`, `node_version`, `extra_pip`, `gateway_port`, `env` | Docker container + bind volume | Docker daemon | Phổ biến nhất cho tự host một máy hoặc CI có Docker. |
| **`AppleContainerWorkspace`** | `workspace_id`, `base_image`, `gateway_port`, `cpus`, `memory`, `env`, `extra_pip` | Apple `container` CLI (microVM trên macOS) | macOS Apple Silicon + `container` CLI | Cho phép giới hạn trực tiếp `cpus` và `memory`. |
| **`E2BWorkspace`** | `workspace_id`, `template`, `api_key`, `domain`, `timeout_seconds`, `renew_interval_seconds`, `sandbox_metadata` | MicroVM cloud (E2B) | Tài khoản & API key E2B | Có `renew_interval_seconds` (tự gia hạn lease) và ném `SandboxLeaseLost` (status 404) khi sandbox bị thu hồi. |
| **`OpenSandboxWorkspace`** | `workspace_id`, `image`, `api_key`, `domain`, `protocol`, `timeout_seconds`, `renew_interval_seconds`, `resource`, `network_policy` | Sandbox runtime từ xa (OpenSandbox) | Cụm OpenSandbox server | Có `renew_interval_seconds`, `network_policy` và backend xử lý `SandboxLeaseLost`. |
| **`DaytonaWorkspace`** | `workspace_id`, `api_key`, `api_url`, `target`, `timeout_seconds`, `os_user`, `auto_stop_interval` | Sandbox cloud Daytona | Tài khoản & API URL Daytona | Hỗ trợ `auto_stop_interval` để tự ngủ khi nhàn rỗi. |
| **`K8sWorkspace`** | `workspace_id`, `kubeconfig`, `namespace`, `image`, `resources`, `storage_class`, `storage_size`, `delete_pvc_on_close` | Kubernetes Pod + PVC bền vững | Cụm K8s + CSI storage class | Kiểm soát `node_selector`, `tolerations`, `service_account` và vòng đời PVC. |

> **Phát hiện quan trọng từ mã nguồn `.venv` (`_bubblewrap_workspace.py`):**
> 1. `BubblewrapWorkspace.initialize()` tải `uv`, `ripgrep` và `agentscope` vào venv MCP gateway trong sandbox qua mạng, nên **yêu cầu `share_net=True`** và cần ghi rõ cảnh báo rằng bản thân MCP gateway mode *không phải network sandbox*.
> 2. Ngược lại, lớp bên dưới `BubblewrapBackend` cho phép đặt **`share_net=False`** (giữ nguyên `--unshare-all` không thêm `--share-net`), chạy lệnh cô lập tức thì trong vài mili-giây mà **không cần tải gì từ Internet**. Đây là cách `workbench/sandbox.py` cung cấp hàm `sandbox_backend_context(workspace, share_net=False)` cho các bài thực hành an toàn.
> 3. Nếu bỏ trống `host_cache_dir` khi gọi đầy đủ `BubblewrapWorkspace.initialize()`, AgentScope tự tạo `.agentscope-bwrap-cache/<blake2b>` ở thư mục cha của `host_workdir`. Vì vậy, `create_safe_workspace()` không tạo sẵn thư mục cache rỗng; khi bạn truyền tường minh `host_cache_dir`, `sandbox_backend_context()` sẽ kế thừa đúng đường dẫn đó và chỉ khởi tạo thư mục khi thực sự mở sandbox.

### 3.3. Kiến trúc `agentscope.app.create_app` (Agent Service)

Hàm `agentscope.app.create_app(...)` lắp ghép toàn bộ dịch vụ FastAPI theo kiến trúc tách lớp lưu trữ, truyền thông điệp và không gian làm việc:

```mermaid
flowchart LR
    Client["Client HTTP / Web UI"] -->|"Header: X-User-ID"| FA["FastAPI (create_app - 97 paths)"]
    subgraph Lifespan["App Lifespan (AsyncExitStack)"]
        FA --> ST["StorageBase\nAsyncSQLAlchemyStorage / RedisStorage"]
        FA --> MB["MessageBus\nInMemoryMessageBus / RedisMessageBus"]
        FA --> WM["WorkspaceManager\nLocal / Bubblewrap / Docker / K8s"]
        FA --> BG["BackgroundTaskManager\n& ChatRunRegistry"]
        FA --> SC["SchedulerManager\n(APScheduler, enable_scheduler)"]
        FA --> CH["ChannelClients / Dispatcher\n(enable_channel_worker)"]
        FA --> KB["KnowledgeBaseManager\n+ LocalBlobStore / S3BlobStore"]
    end
```

### 3.4. Mổ xẻ cơ chế bên dưới để không bị "hộp đen"

1. **`ReplyBudgetControlMiddleware` (`agentscope/middleware/_budget.py`):**
   - Lớp này *không lưu biến trạng thái trên instance* nên chia sẻ an toàn giữa nhiều agent. Toàn bộ bộ đếm sống trong `agent.state.middle_context[middleware_key] = {reply_id: cost}`.
   - Trên mỗi `ModelCallEndEvent`, nó cộng `input_token_weight * input_tokens + output_token_weight * output_tokens`.
   - Khi `used >= token_budget` ở lượt suy luận kế tiếp (`on_reasoning`), nó chèn `HintBlock` với nhãn `Reply Budget Exhausted` và ép `input_kwargs["tool_choice"] = ToolChoice(mode="none")` để model **phải tổng kết ngay mà không gọi thêm công cụ** (nếu còn chờ `structured_output` thì chỉ giữ lại công cụ xuất JSON). Sang `ReplyStartEvent` kế tiếp, hàm `_retire_budget_hints` tự gỡ bỏ gợi ý cũ để tránh rò rỉ sang lượt hỏi mới.
2. **`PermissionEngine` và `Bash.match_rule`:**
   - Trong chế độ `PermissionMode.DEFAULT`, `Bash` và `Write` đều có `is_read_only = False`.
   - Quy tắc `PermissionRule(tool_name="Bash", rule_content="python3:*", behavior=PermissionBehavior.ALLOW)` chỉ khớp **lệnh đơn** bắt đầu bằng `python3 `. Một lệnh ghép như `cd /workspace && python3 /workspace/analyze.py` vẫn bị `PermissionEngine` trả `ASK` (`require_user_confirm`) để chặn kỹ thuật núp bóng lệnh ghép.
3. **Đặt tên trường `AgentState.tasks_context` & `ToolCallBlock`:**
   - Trên `agentscope==2.0.13`, `TaskUpdate.call` nhận `task_id` (*snake_case*), và đối tượng `Task` lưu trạng thái ở trường **`task.state`** (không phải `task.status`).
   - `Msg` gốc yêu cầu `content` là list block; khi tạo tin nhắn văn bản dùng helper `UserMsg(name=..., content=...)` / `AssistantMsg(...)`.
4. **Sức khỏe dịch vụ `/health` phụ thuộc `lifespan`:**
   - Router `/health` kiểm tra sự có mặt của các thành phần gắn trong `app.state` bởi `lifespan` (`background_task_manager`, `chat_run_registry`, `scheduler_manager`, `resource_access_service`, `chat_service`, `session_service`). Do đó khi kiểm thử bằng `httpx.AsyncClient(transport=ASGITransport(app=app))`, bắt buộc mở `async with app.router.lifespan_context(app):` — nếu quên, `/health` sẽ trả `503 not_ready`.
   - Endpoint `/sessions/` bắt buộc tham số query `agent_id` và trả `404` rõ ràng khi agent chưa tồn tại.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cài đặt nhóm phụ thuộc `infra`

```bash
uv sync --python 3.12 --extra dev --extra rag --extra memory --extra rl --extra infra
```

Các phiên bản thực tế đã kiểm chứng trong `.venv` (giữ cố định `agentscope==2.0.13`): `aiosqlite==0.22.1`, `sqlalchemy==2.1.10`, `alembic==1.20.1`, `apscheduler==3.11.4`, `fastapi==0.170.1`, `uvicorn==0.58.0`, `httpx==0.29.0`, `/usr/bin/bwrap` sẵn sàng.

### 4.2. Cấu trúc & Walkthrough mã nguồn `code/chapter10/`

- [`workbench/sandbox.py`](../../code/chapter10/workbench/sandbox.py): `create_safe_workspace()` ưu tiên `BubblewrapWorkspace` (fallback `LocalWorkspace`), và `sandbox_backend_context()` chạy `BubblewrapBackend(..., share_net=False)` không cần tải qua mạng.
- [`workbench/checkpoint.py`](../../code/chapter10/workbench/checkpoint.py): `SQLiteStateStore` quản lý hai bảng `agent_states` (UTF-8 `ensure_ascii=False`) và `operation_ledger` (`pending`, `started`, `completed`, `failed`, `needs_review`).
- [`workbench/scheduler.py`](../../code/chapter10/workbench/scheduler.py): `run_concurrent_tasks()` dùng `asyncio.Semaphore`, trả `queued_ms`/`run_ms` và cô lập lỗi theo từng task.
- [`workbench/budget.py`](../../code/chapter10/workbench/budget.py): `build_reply_budget_middleware()`, `build_workbench_permission_context()`, `DurableBudget` và `build_handoff_note()`.
- [`workbench/service_app.py`](../../code/chapter10/workbench/service_app.py): `build_workbench_app()` dựng ứng dụng FastAPI trực tiếp bằng `agentscope.app.create_app`.
- [`workbench/main.py`](../../code/chapter10/workbench/main.py): Chạy tích hợp cả 4 trụ cột dưới `code/chapter10/outputs/workbench_demo/`.

#### Trụ cột 1 — Sandbox không cần Docker (`workbench/sandbox.py`)

Điểm mấu chốt khi dựng `BubblewrapWorkspace` là luôn cấp một `host_cache_dir` không chồng lấn với `host_workdir`, và dùng `sandbox_backend_context(..., share_net=False)` khi chỉ cần cô lập lệnh shell/tệp nội bộ:

```python
from chapter10.workbench.sandbox import create_safe_workspace, sandbox_backend_context

ws = create_safe_workspace(work_dir, prefer_bubblewrap=True)  # BubblewrapWorkspace nếu có bwrap
async with sandbox_backend_context(ws, share_net=False) as backend:
    ok_res = await backend.exec_shell(["cat", "/workspace/orders.csv"])
    deny_res = await backend.exec_shell(["sh", "-c", "echo x > /tmp_host/escape.txt"])
```

Bên trong `BubblewrapBackend._bwrap_argv()`, AgentScope ghép cờ `--die-with-parent`, `--new-session`, `--unshare-all`, `--bind <host_workdir> /workspace`, `--bind <host_tmpdir> /tmp`, chỉ gắn `--ro-bind` cho `/usr`, `/bin`, `/sbin`, `/lib`, `/lib64` cùng các tệp tối thiểu trong `/etc`, rồi chạy `--clearenv` trước khi nạp lại `HOME=/workspace` và `PATH`. Khi `share_net=False`, `--share-net` không được gắn nên tiến trình bị cắt luôn khỏi network namespace của host.

#### Trụ cột 2 — Checkpoint & Operation Ledger (`workbench/checkpoint.py`)

```python
store = SQLiteStateStore(db_path)
try:
    await store.save_agent_state(session_id, agent.state)  # model_dump(mode="json"), ensure_ascii=False
    await store.record_operation(session_id, "append-row-01", status="started")
    # ... thực thi thao tác ngoài ...
    await store.record_operation(
        session_id,
        "append-row-01",
        status="completed",
        result={"file": "append_log.txt", "lines": 1},
    )
finally:
    await store.close()
```

Mỗi thao tác đều mở và đóng kết nối `aiosqlite` với `PRAGMA busy_timeout=5000` (và `PRAGMA journal_mode=WAL` được bật cùng DDL/migration idempotent trong `initialize()` để an toàn ngay cả khi tệp DB bị thay thế bên ngoài). Hàm `record_operation()` ghi đơn điệu: một khi thao tác đã đạt trạng thái kết thúc `"completed"`, các lượt ghi muộn (`started`/`failed`) sẽ bị bỏ qua thay vì ghi đè kết quả; đồng thời hỗ trợ tham số tùy chọn `fencing_token` (so sánh với cột `attempt_version`) để từ chối worker cũ. Khi khôi phục sau sự cố, hàm `load_agent_state()` dựng lại trực tiếp `AgentState` qua `AgentState.model_validate(...)`, giữ trọn vẹn tiếng Việt có dấu, lịch sử hội thoại, `tasks_context`, `permission_context` và `middle_context` (nơi `ReplyBudgetControlMiddleware` lưu chi phí token đã dùng).

#### Trụ cột 3 — Scheduler giới hạn slot & `TaskCreate`/`TaskUpdate` (`workbench/scheduler.py`)

```python
results = await run_concurrent_tasks(
    [
        ("weekday_revenue", lambda: run_job("weekday")),
        ("booking_bugfix", lambda: run_job("bugfix")),
        ("weekend_revenue", lambda: run_job("weekend")),
    ],
    max_concurrency=2,
)
```

Mỗi coroutine nhận slot qua `async with semaphore:`, tự đo `queued_ms` (từ lúc nộp batch đến khi vào slot) và `run_ms` (thời gian chạy thực), đồng thời bắt `except Exception` riêng lẻ để trả `{"status": "error", "error": "...", ...}` thay vì làm hủy các tác vụ còn lại. Song song đó, `lab10_3_concurrent_scheduler.py` minh họa cách gọi trực tiếp `TaskCreate().call(_agent_state=state, ...)` và `TaskUpdate().call(_agent_state=state, task_id="1", status="completed")` (trạng thái lưu tại `task.state`).

#### Trụ cột 4 — Ngân sách, Quyền hạn & Handoff Note (`workbench/budget.py`)

```python
perm_ctx = build_workbench_permission_context(
    allow_bash_prefixes=["python3:*"],
    allow_write_globs=["/workspace/*"],
)
budget_mw = build_reply_budget_middleware(
    token_budget=180,
    input_token_weight=1.0,
    output_token_weight=1.0,
)
```

`build_workbench_permission_context()` luôn giữ `PermissionMode.DEFAULT` (tuyệt đối không hạ xuống `BYPASS` hay gán `is_read_only=True` giả cho `Bash`/`Write`). Khi dừng tác vụ do hết ngân sách, `build_handoff_note()` tính mã băm SHA-256 của mọi tệp đầu ra hiện tại và đối chiếu với `last_check["file_digests"]` để trả lời 4 câu hỏi cho người tiếp nhận mà **không gọi thêm bất kỳ lệnh LLM nào**.

#### Dịch vụ HTTP chuẩn production (`workbench/service_app.py`)

`build_workbench_app()` ghép nối `AsyncSQLAlchemyStorage`, `InMemoryMessageBus` và `LocalWorkspaceManager` vào `agentscope.app.create_app(...)`, tự động phơi 97 đường dẫn OpenAPI chia theo các nhóm chính:

| Nhóm route (`create_app`) | Ví dụ endpoint tiêu biểu | Vai trò hạ tầng |
| --- | --- | --- |
| **Health & Observability** | `GET /health`, `GET /background-tasks`, `GET /background-tasks/{task_id}` | Kiểm tra trạng thái từng component trong `app.state` và theo dõi tác vụ nền. |
| **Sessions & Chat Queue** | `GET/POST /sessions/`, `GET /sessions/{session_id}/stream`, `POST /chat/submissions`, `POST /chat/queue/{item_id}/steer` | Quản lý phiên hội thoại, phát SSE realtime và chèn chỉ dẫn (*steering*) giữa chừng. |
| **Scheduling & SOP** | `GET/POST /schedule/`, `GET/POST /sop/`, `POST /sop/{sop_id}/runs`, `POST /sop/runs/{sop_run_id}/verdict` | Chạy tác vụ định kỳ qua `APScheduler` và điều phối quy trình đa bước có nghiệm thu. |
| **Workspace, MCP & Skills** | `GET /workspace/files`, `POST /workspace/files/download-token`, `GET/POST /workspace/mcp`, `GET /hub/skill` | Duyệt/tải tệp qua token ký số, gắn MCP và cài Skill theo workspace. |
| **Knowledge Base & Channels** | `GET/POST /knowledge_bases/`, `POST /knowledge_bases/{knowledge_base_id}/search`, `GET/POST /channels/`, `POST /realtime/sessions/{session_id}/offer` | Nền tảng RAG, kết nối bot đa kênh (DingTalk/Feishu/Discord) và WebRTC realtime. |

### 4.3. Chạy 4 bài lab và kiểm thử

```bash
# Tổng hợp 4 trụ cột
uv run python -m chapter10.workbench.main

# 4 bài thí nghiệm chuyên đề
uv run python -m chapter10.labs.lab10_1_bubblewrap_sandbox
uv run python -m chapter10.labs.lab10_2_durable_checkpoint
uv run python -m chapter10.labs.lab10_3_concurrent_scheduler
uv run python -m chapter10.labs.lab10_4_budget_and_service

# Kiểm thử offline (9 test, 0 token) & live DeepSeek (3 kịch bản)
uv run pytest code/chapter10/tests/test_ch10_offline.py -v
uv run pytest code/chapter10/tests/ -v -s
```

Mọi tệp đầu ra tạm (`*.db`, sandbox, JSON trace) đều ghi dưới `code/chapter10/outputs/` đã nằm trong `.gitignore`.

---

## 5. Phân tích Trace & Kết quả thực nghiệm

### 5.1. Kết quả 4 bài Lab cục bộ (`outputs/lab10_*.json`)

1. **Lab 10-1 — Cách ly hai `BubblewrapWorkspace` trùng tên `orders.csv`:**
   - Workspace `weekday`: `paid_count = 2`, `paid_total = "200000.75"`; `peer_read_blocked = true`, `host_secret_read_blocked = true`, `symlink_escape_blocked = true`, `host_network_blocked = true`, `host_write_blocked = true`.
   - Workspace `weekend`: `paid_count = 2`, `paid_total = "500000.75"`; cả 5 phép thử vượt biên đều `true`.
   - Điểm mấu chốt: **tính đúng số tiền không chứng minh đã cách ly**; phải kiểm chứng đủ cả đọc chéo workspace, đọc bí mật máy chủ, symlink trỏ ra ngoài `work_dir`, kết nối loopback host (`share_net=False`) và ghi ra ngoài sandbox.

2. **Lab 10-2 — Phục hồi SQLite trước vs sau khi lưu kết quả:**
   - `case-crash-after-save`: `op_status = "completed"` → `recovery_decision = "reuse_saved_result"`, tái sử dụng `{"file": "append_log.txt", "lines": 1}` mà không chạy lại tool.
   - `case-crash-before-save`: `op_status = "started"` → `recovery_decision = "needs_manual_review"` (chặn tự động retry thao tác `append` không lũy đẳng).

3. **Lab 10-3 — So sánh `max_concurrency = 1` vs `2` và `TaskCreate`/`TaskUpdate`:**
   - `max_concurrency = 1` vs `max_concurrency = 2` (batch 3 tác vụ, mỗi tác vụ 80 ms):

| Cấu hình | Tổng `wall_ms` | `weekday_revenue` (`queued_ms` / `run_ms`) | `booking_bugfix` (`queued_ms` / `run_ms`) | `weekend_revenue` (`queued_ms` / `run_ms`) |
| --- | :---: | :---: | :---: | :---: |
| **`max_concurrency = 1`** | `240.94 ms` | `0.04` / `80.18` | `80.24` / `80.44` | `160.70` / `80.17` |
| **`max_concurrency = 2`** | `160.42 ms` | `0.04` / `80.18` | `0.06` / `80.18` | `80.24` / `80.16` |

   - Đợt 4 tác vụ có 1 lỗi (`broken` ném `RuntimeError`): `ok_1`, `ok_2`, `ok_3` vẫn đạt `status = "ok"`, chỉ `broken` ghi `status = "error"`.
   - `TaskCreate` / `TaskUpdate` trên `AgentState`: ghi nhận hai task `id="1"` (`state="completed"`) và `id="2"` (`state="in_progress"`).

4. **Lab 10-4 — Bốn trường hợp biên của Handoff Note & FastAPI Service:**
   - `empty_workspace`: `"chưa có tệp đầu ra"`.
   - `unchecked_draft`: `"chưa kiểm tra"` (kèm SHA-256 của `index.html`).
   - `failed_check`: `"chưa đạt kiểm tra: Form cho phép gửi khi bỏ trống email"`.
   - `modified_after_check` + `unconfirmed_ops=["publish-webhook-01"]`: tự phát hiện SHA-256 đổi từ `dfcbdcfc...` sang `31d142d1...` → `"tệp đã thay đổi sau khi kiểm tra, cần kiểm tra lại"` và nhắc đối soát `publish-webhook-01`. Trích output thật từ `outputs/lab10_4_budget_service.json`:

```json
{
  "task_id": "web-budget-01",
  "stop_reason": "budget_exhausted",
  "saved_files": ["index.html"],
  "file_digests": {
    "index.html": "31d142d157324b9cde52a70724d7936a38594098b78b4779f60a86ea00dd5b88"
  },
  "check_status": "tệp đã thay đổi sau khi kiểm tra, cần kiểm tra lại",
  "attempts_used": 3,
  "remaining_attempts": 0,
  "unconfirmed_ops": ["publish-webhook-01"],
  "next_actions": [
    "Đối soát kết quả thực tế của các operation chưa xác nhận: publish-webhook-01.",
    "Chạy lại bộ kiểm tra nghiệm thu trên phiên bản tệp mới nhất.",
    "Ngân sách đã cạn hoặc hết hạn: không tự động chạy tiếp trên cùng task nếu chưa cấp ngân sách mới."
  ]
}
```

   - FastAPI `create_app`: `GET /health` → `200` (`status = "ok"`, `version = "2.0.13"`, tất cả 9 thành phần lõi `"ok"`, `mcp_hubs`/`skill_hubs`/`knowledge_base` `"disabled"`), `GET /background-tasks` → `200`, `GET /agent/` → `200`, `GET /schedule/` → `200`.

### 5.1b. Kiểm chứng hồi quy & tích hợp cuối cùng

Toàn bộ bộ kiểm thử offline của Chương 10 (`9` test) đạt **`9 passed`** (cộng `3` kịch bản live DeepSeek trong `test_ch10_live.py`). Bộ hồi quy offline trên toàn bộ 11 bộ kiểm thử (`shared` + Chương 1–10) đạt **`134 passed, 1 deselected` (0 warning)** với lệnh:

```bash
uv run pytest code/shared/tests/ code/chapter*/tests/test_*_offline.py -k "not test_live_deepseek_smoke" -v
```

### 5.2. Trace thực tế với DeepSeek API (`code/chapter10/tests/test_ch10_live.py`)

| Kịch bản live | `turns` | Tool calls | Input / Output tokens | Cache hit | Thời gian | Kết quả xác minh |
| --- | :---: | --- | :---: | :---: | :---: | --- |
| **Live 1: `BubblewrapBackend` Execution** | 5 | `Read`, `Write`, `Bash`, `Read` | 12,789 / 743 | 11,904 (93.1%) | 3,614.2 ms | Tạo `/workspace/analyze.py`, chạy sinh và đọc lại `/workspace/result.json` = `{"paid_count": 3, "paid_total": 500000}` (bỏ qua dòng `refunded`), thư mục ngoài sandbox trống 100%. |
| **Live 2a: Session 1 (Lưu SQLite)** | 1 | *(không)* | 177 / 45 | 0 (0.0%) | — | Ghi nhớ dự án *Sao Biển*, 42 triệu đồng, trưởng nhóm *Lan*; lưu `AgentState` vào SQLite rồi hủy instance. |
| **Live 2b: Session 2 (Agent mới nạp state)** | 1 | *(không)* | 259 / 44 | 0 (0.0%) | — | Trả lời chính xác: *"Tên dự án: **Sao Biển**; ngân sách tối đa: **42 triệu đồng**; trưởng nhóm kỹ thuật: **Lan**."* |
| **Live 3: `ReplyBudgetControlMiddleware` + Service Smoke** | 2 | `fetch_report_section` (1 lần) | 1,089 / 249 | 256 (23.5%) | 1,342.6 ms | Sau lượt 1 vượt `token_budget=180`, middleware ép `tool_choice="none"` + hint; DeepSeek dừng ngay và báo cáo chỉ đọc được mục 1 (chưa có mục 2–4); `GET /health` trả `200 ok`. |

> **Quan sát thú vị từ Live 1:** Ở lần thử đầu khi system prompt chưa cấm lệnh ghép `cd /workspace && python3 ...`, DeepSeek đã gọi một chuỗi lệnh khiến `PermissionEngine` chủ động trả `require_user_confirm` (*"I'm waiting for your permission or the external execution to finish."*). Khi siết hướng dẫn chạy lệnh đơn `python3 /workspace/analyze.py`, toàn bộ luồng `Read → Write → Bash` đi qua rule `allow_bash_prefixes=["python3:*"]` và `allow_write_globs=["/workspace/*"]` sạch sẽ mà không cần hạ chế độ xuống `BYPASS`!

---

## 6. Góc nhìn Production & Bẫy thường gặp

Khi nâng cấp từ *Agent Workbench* đơn tiến trình trên máy cá nhân lên dịch vụ production nhiều replica, hãy rà soát từng hạng mục dưới đây:

- **Lưu trữ bền vững & Migration (`storage-sql`):** Thay SQLite bằng PostgreSQL (`postgresql+asyncpg://...`) qua `AsyncSQLAlchemyStorage`. **Tắt `create_tables=True` và `auto_migrate=False`** trên các replica để tránh race condition khi nhiều container cùng chạy `alembic upgrade head`; chạy migration thành bước deploy độc lập.
- **Message Bus & Cache đa replica:** Thay `InMemoryMessageBus` (chỉ chạy 1 tiến trình, khóa chỉ là `asyncio.Lock`) bằng **`RedisMessageBus`** (và `RedisStorage` nếu dùng Redis backend) để đồng bộ inbox, pub/sub và khóa phân tán xuyên tiến trình.
- **Blob Store cho tài liệu RAG:** Thay `LocalBlobStore` (ghi `./blobs` cục bộ) bằng **`S3BlobStore`** (`agentscope.app.rag.blob_store`) để mọi API node và indexing worker dùng chung một kho đối tượng.
- **Khóa ký `download_secret` & `allowed_stdio_commands`:** Đặt tường minh **`download_secret`** (giống nhau trên mọi replica) thay vì để `create_app` sinh ngẫu nhiên mỗi tiến trình — nếu không, token tải tệp từ node A sẽ bị node B từ chối. Giới hạn **`allowed_stdio_commands`** theo whitelist hẹp (hoặc `[]`) để chặn đăng ký MCP stdio tùy ý chạy mã dưới quyền OS user của server.
- **Xác thực người dùng thật:** Header **`X-User-ID`** hiện tại chỉ là cơ chế định danh tạm thời cho phát triển/nội bộ; trên production bắt buộc thay thế hoặc đặt sau gateway JWT/OAuth xác thực chặt quyền sở hữu từng tài nguyên (`ResourceAccessPolicyBase`).
- **Cảnh báo Production — `GET /health` bắt buộc header `X-User-ID`:** Trên `agentscope==2.0.13`, endpoint `GET /health` yêu cầu header `X-User-ID` (trả `422` thiếu header `x-user-id`, hoặc `401/422` nếu đứng sau auth gateway). Nếu triển khai sau Kubernetes liveness/readiness probe hoặc Nginx/ALB mà không cấu hình `httpHeaders: [{name: X-User-ID, value: healthcheck}]` (hoặc không gắn một route `/healthz` công khai trước middleware xác thực), cụm sẽ bị `CrashLoopBackOff` hoặc tự rút toàn bộ pod khỏe mạnh ra khỏi load balancer!
- **Phân vai Worker (Web UI, Channels, Scheduler, Indexing):**
  - `create_app` phơi sẵn SSE `/sessions/{session_id}/stream`, hàng đợi `/chat/queue` và AG-UI protocol (`ag-ui-protocol`) để gắn Web UI.
  - Khi chạy nhiều replica, đặt **`enable_channel_worker=False`** trên API node (tránh trùng kết nối bot DingTalk/Feishu/Discord) và chỉ bật **`enable_scheduler=True`** trên **đúng 1 node leader** vì `APScheduler` jobstore mặc định nằm trong RAM.
  - Tương tự, đặt `enable_index_worker=False` trên API node nếu tách riêng cụm worker đánh chỉ mục RAG.
- **Gia hạn lease trên sandbox từ xa:** Với `E2BWorkspace` và `OpenSandboxWorkspace` (`agentscope==2.0.13`), cấu hình **`renew_interval_seconds < timeout_seconds`** để giữ sống phiên dài hạn và xử lý ngoại lệ **`SandboxLeaseLost`** (404) khi sandbox bị nền tảng thu hồi sớm.

### Mẫu cấu hình Production `create_app` (đã xác minh chữ ký trên `.venv`)

```python
import os
from agentscope.app import create_app
from agentscope.app.message_bus import RedisMessageBus
from agentscope.app.rag.blob_store import S3BlobStore
from agentscope.app.storage import AsyncSQLAlchemyStorage
from agentscope.app.workspace_manager import K8sWorkspaceManager

app = create_app(
    storage=AsyncSQLAlchemyStorage(
        os.environ["DATABASE_URL"],  # postgresql+asyncpg://user:pw@host/db
        create_tables=False,
        auto_migrate=False,  # chạy alembic upgrade head ở bước deploy riêng
    ),
    message_bus=RedisMessageBus(
        host=os.environ["REDIS_HOST"],
        port=6379,
        password=os.environ.get("REDIS_PASSWORD"),
    ),
    workspace_manager=K8sWorkspaceManager(
        namespace="agentscope-prod",
        storage_class="gp3",
        storage_size="5Gi",
        resources={"limits": {"cpu": "2", "memory": "4Gi"}},
        ttl=1800.0,
    ),
    blob_store=S3BlobStore(bucket=os.environ["RAG_S3_BUCKET"]),
    download_secret=os.environ["AGENTSCOPE_DOWNLOAD_SECRET"],
    allowed_stdio_commands=[],  # chặn đăng ký stdio MCP tùy ý trên API server
    enable_channel_worker=False,  # tách worker channel riêng
    enable_scheduler=False,       # chỉ bật True trên duy nhất 1 replica leader
    enable_index_worker=False,    # tách worker đánh chỉ mục RAG riêng
)
```

Với cụm một máy chủ Linux không dùng Kubernetes, có thể hoán đổi `K8sWorkspaceManager` bằng `BubblewrapWorkspaceManager(basedir="/srv/agentscope/workspaces", ttl=1800.0)` hoặc `DockerWorkspaceManager`, giữ nguyên toàn bộ tầng API, storage và message bus ở trên.

### Các bẫy thường gặp

1. **Dùng `BubblewrapWorkspace` mà nhầm là cô lập mạng:** Như docstring nguồn đã cảnh báo, gọi trực tiếp `await ws.initialize()` trên `BubblewrapWorkspace(..., share_net=True)` giữ nguyên kết nối tới mạng host — bao gồm cả loopback `127.0.0.1` lẫn địa chỉ cloud metadata `169.254.169.254`. Muốn cắt mạng hoàn toàn khi chạy code không tin cậy, dùng `BubblewrapBackend(..., share_net=False)` (`sandbox_backend_context(ws, share_net=False)`) hoặc container/microVM có `network_policy` riêng.
2. **Quên mở `lifespan_context` trong test ASGI:** Gọi `httpx.AsyncClient(transport=ASGITransport(app=app))` trực tiếp sẽ bỏ qua `lifespan`, khiến `/health` trả `503 not_ready`.
3. **Tin vào bộ đếm ngân sách trong RAM:** Khi tiến trình khởi động lại, biến đếm RAM về 0 khiến người dùng/vòng lặp vô tình được "cấp thêm" ngân sách; luôn lưu `attempts_used` và `deadline_at` cố định vào DB và trừ nguyên tử trong cùng transaction.
4. **Tính speedup sai mẫu số:** Khi so sánh hai cấu hình concurrency, luôn tính tỷ lệ hoàn thành đúng hạn (`on_time_rate`) trên **tổng số tác vụ đã gửi** (bao gồm cả tác vụ lỗi/cạn ngân sách trong mẫu số).

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tóm lược cốt lõi

1. **Agent Infra tách rõ khỏi Harness:** Bốn trụ cột *Sandbox*, *Durable State*, *Scheduler* và *Budget/Observability* bảo đảm vòng lặp LLM chạy an toàn, dừng đúng lúc và tiếp tục được sau sự cố.
2. **Cô lập phải kiểm chứng hai chiều:** `BubblewrapWorkspace` / `BubblewrapBackend` cung cấp sandbox Linux nhẹ không cần Docker; phải xác minh cả đọc/ghi hợp lệ lẫn chặn đọc/ghi ngoài ranh giới.
3. **Mọi điểm ngắt quanh thao tác phụ đều để lại hai nhánh:** Đã lưu `completed` → tái sử dụng kết quả; đang treo `started` → đối soát (`needs_review`), không tự retry mù thao tác không lũy đẳng.
4. **Phân biệt hai tầng chờ:** Tăng `max_concurrency` chỉ giảm `queued_ms` cục bộ, không giải quyết giới hạn RPM/TPM từ nhà cung cấp LLM.
5. **Ngân sách + kiểm chứng gắn SHA-256:** `ReplyBudgetControlMiddleware` ép `tool_choice="none"` để kết thúc vòng lặp mượt mà; `build_handoff_note` sinh báo cáo tiếp nhận tất định (0 token LLM) theo mã băm tệp hiện tại.
6. **Con đường ngắn nhất lên production:** `agentscope.app.create_app` cung cấp sẵn 97 endpoint FastAPI và vòng đời quản lý hợp nhất — chuyển từ cục bộ lên cụm đa replica chủ yếu là hoán đổi backend (`AsyncSQLAlchemyStorage` Postgres, `RedisMessageBus`, `S3BlobStore`, `K8sWorkspace`/`E2BWorkspace`).

### Câu hỏi tư duy

1. Khi một lệnh `Bash` phức tạp như `cd /workspace && python3 /workspace/analyze.py` bị `PermissionEngine` yêu cầu xác nhận dù đã có rule `python3:*`, vì sao đó lại là thiết kế an toàn mong muốn?
2. Nếu bạn thay thao tác *ghi nối thêm* (`append`) bằng *ghi đè toàn bộ tệp* (`overwrite`), quyết định khôi phục cho nhánh `Crash A` (trước khi lưu kết quả) có thể thay đổi ra sao? Nếu hai worker đồng thời cùng ghi đè thì điều gì xảy ra?
3. Giả sử một tác vụ bị cắt giữa chừng do `ReplyBudgetControlMiddleware` sau lượt 1, sau đó người dùng gửi tiếp câu hỏi mới trong cùng `session_id`: cơ chế nào giúp `HintBlock` *"Reply Budget Exhausted"* không chặn luôn lượt hỏi mới?
4. Trong cụm `create_app` gồm 3 replica API sau load balancer, điều gì sẽ xảy ra nếu bạn để mặc định `enable_scheduler=True`, `enable_channel_worker=True` và không đặt `download_secret`?
5. Với 10 chương đã học từ `Travel Assistant` đến `Agent Workbench`, nếu phải triển khai một hệ thống trợ lý kỹ thuật cho nhóm 50 kỹ sư, bạn sẽ ghép nối các lớp `agentscope==2.0.13` và Open Stack nào từ mỗi chương?

### Tài liệu tham khảo

- Datawhale [`how-agentic` Chương 10 — Agent Infra](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter10.md)
- Tài liệu & mã nguồn [AgentScope (`v2.0.13`)](https://github.com/agentscope-ai/agentscope/tree/v2.0.13)
- [Firecracker: Lightweight Virtualization for Serverless Applications (NSDI 2020)](https://www.usenix.org/conference/nsdi20/presentation/agache)
- [OpenSandbox](https://github.com/opensandbox-group/OpenSandbox)
- [Temporal Documentation](https://docs.temporal.io/) & [LangGraph Checkpointing](https://docs.langchain.com/oss/python/langgraph/overview)
- [AWS Builders' Library — Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) & [Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)
- [OpenTelemetry Observability Primer](https://opentelemetry.io/docs/concepts/observability-primer/) & [Google SRE — Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)
- [Parrot (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan), [Autellix](https://arxiv.org/abs/2502.13965), [SGLang](https://arxiv.org/abs/2312.07104v2), [DistServe (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)
