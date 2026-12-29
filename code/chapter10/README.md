# Chương 10 — Agent Infra (*Agent Workbench*, `BubblewrapWorkspace`, SQLite Checkpoint, Scheduler & FastAPI `create_app`)

Mã nguồn thực hành cho [Chương 10: Agent Infra](../../docs/part02/chapter10.md), chạy trực tiếp trên Linux với `agentscope==2.0.13`, `DEEPSEEK_API_KEY` và `/usr/bin/bwrap` (**không cần Docker daemon**; các backend `DockerWorkspace`, `AppleContainerWorkspace`, `E2BWorkspace`, `OpenSandboxWorkspace`, `DaytonaWorkspace`, `K8sWorkspace` được đối chiếu đầy đủ trong tài liệu).

## Cấu trúc thư mục

```text
code/chapter10/
├── workbench/
│   ├── __init__.py
│   ├── sandbox.py       # create_safe_workspace() (BubblewrapWorkspace + fallback LocalWorkspace) & sandbox_backend_context()
│   ├── checkpoint.py    # SQLiteStateStore (aiosqlite WAL + busy_timeout=5000, AgentState UTF-8 + operation_ledger đơn điệu & fencing_token)
│   ├── scheduler.py     # run_concurrent_tasks() (asyncio.Semaphore + cô lập lỗi + queued_ms/run_ms)
│   ├── budget.py        # build_reply_budget_middleware(), build_workbench_permission_context(), DurableBudget, build_handoff_note()
│   ├── service_app.py   # build_workbench_app() (agentscope.app.create_app + AsyncSQLAlchemyStorage + InMemoryMessageBus)
│   └── main.py          # Chạy tích hợp cả 4 trụ cột trên code/chapter10/outputs/workbench_demo/
├── labs/
│   ├── __init__.py
│   ├── lab10_1_bubblewrap_sandbox.py   # Lab 10-1: 2 workspace cô lập xử lý 2 file orders.csv trùng tên + chặn đọc/ghi chéo, symlink & mạng loopback
│   ├── lab10_2_durable_checkpoint.py   # Lab 10-2: SQLite checkpoint & so sánh sự cố trước/sau khi lưu kết quả
│   ├── lab10_3_concurrent_scheduler.py # Lab 10-3: max_concurrency=1 vs 2 + cô lập lỗi + TaskCreate/TaskUpdate
│   └── lab10_4_budget_and_service.py   # Lab 10-4: 4 biên handoff note (SHA-256) + FastAPI create_app routes
└── tests/
    ├── test_ch10_offline.py            # 9 test tất định offline (0 LLM token); hồi quy 11 suite: 134 passed, 1 deselected (0 warning)
    └── test_ch10_live.py               # 3 kịch bản live DeepSeek (sandbox, resume, budget + service smoke)
```

> **Thư mục dữ liệu tạm:** Mọi tệp SQLite (`*.db`), thư mục sandbox tạm, cache `bwrap` và JSON trace mặc định được ghi dưới `code/chapter10/outputs/` (đã nằm trong `.gitignore`, tự tạo bằng `mkdir(parents=True, exist_ok=True)`).

## Cài đặt & chạy nhanh

```bash
# 1. Cài thêm nhóm phụ thuộc hạ tầng (giữ nguyên agentscope==2.0.13)
uv sync --python 3.12 --extra dev --extra rag --extra memory --extra rl --extra infra

# 2. Chạy kịch bản tổng hợp 4 trụ cột
uv run python -m chapter10.workbench.main

# 3. Chạy từng bài lab (10-1 đến 10-4)
uv run python -m chapter10.labs.lab10_1_bubblewrap_sandbox
uv run python -m chapter10.labs.lab10_2_durable_checkpoint
uv run python -m chapter10.labs.lab10_3_concurrent_scheduler
uv run python -m chapter10.labs.lab10_4_budget_and_service

# 4. Chạy chỉ bộ kiểm thử offline (0 token)
uv run pytest code/chapter10/tests/test_ch10_offline.py -v

# 5. Chạy cả bộ offline + 3 kịch bản live DeepSeek
uv run pytest code/chapter10/tests/ -v -s
```

## Ghi chú kỹ thuật quan trọng trên `agentscope==2.0.13`

- **`BubblewrapWorkspace` vs `BubblewrapBackend`:** `BubblewrapWorkspace.initialize()` tải `uv`, `ripgrep` và `agentscope` vào venv MCP gateway trong sandbox nên bắt buộc `share_net=True` — **lưu ý** chế độ này giữ nguyên kết nối tới mạng host (gồm loopback `127.0.0.1` và cloud metadata `169.254.169.254`). Khi chỉ cần thực thi lệnh/tệp cô lập cục bộ không cần mạng, `sandbox_backend_context(workspace, share_net=False)` tạo trực tiếp `BubblewrapBackend` với `--unshare-all` (tắt hẳn network namespace và khởi chạy tức thì). Lưu ý `sandbox_backend_context()` đọc thuộc tính nội bộ `_host_cache_dir_input` gắn với `agentscope==2.0.13`.
- **Quyền công cụ trung thực:** `Bash`, `Write` giữ nguyên `is_read_only=False`. Các phiên headless chạy dưới `PermissionMode.DEFAULT` kèm `allow_rules` giới hạn rõ (`python3:*`, `/workspace/*`). Lưu ý lệnh ghép như `cd /workspace && python3 ...` vẫn bị `PermissionEngine` yêu cầu xác nhận.
- **`Task.state` thay vì `Task.status`:** Trên `agentscope==2.0.13`, `TaskUpdate.call` nhận `task_id` (snake_case) và thuộc tính trạng thái trên `AgentState.tasks_context.tasks` là `task.state`.
- **FastAPI `lifespan_context` & `X-User-ID` (bẫy `/health`):** Khi kiểm thử `create_app` bằng `httpx.AsyncClient(transport=ASGITransport(app=app))`, bắt buộc mở `async with app.router.lifespan_context(app):` để `/health` trả `200 ok` (nếu thiếu lifespan sẽ trả `503 not_ready`), và luôn truyền header `X-User-ID`. Trên `agentscope==2.0.13`, `GET /health` thiếu `X-User-ID` trả `422` (`missing header x-user-id`), nên probe K8s/ALB cần gắn `httpHeaders: [{name: X-User-ID, value: healthcheck}]` hoặc mount `/healthz` công khai trước middleware xác thực.
