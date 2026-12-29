# Chương 2: Công cụ & Thực thi (`travel_assistant` v2 + Harness, MCP, Skills, ToolGroup, HITL)

Thư mục này nâng cấp **Travel Assistant v1** (Chương 1) thành **Agent Harness v2** trực tiếp trên **`agentscope==2.0.13`** và **`mcp==2.4.1`**: bổ sung xác thực Pydantic (`ToolBase`/`ParamsBase`), middleware tự phục hồi lỗi (`RecoveryToolMiddleware`), lưu/đọc lại kế hoạch có khóa lạc quan (`expected_version` + atomic replace), đặt phòng mô phỏng có `idempotency_key` & chốt chặn HITL (`PermissionEngine`), local StdIO MCP Server, nạp `SKILL.md` theo nhu cầu (`LocalSkillLoader`) và bật/tắt phạm vi hiển thị công cụ (`ToolGroup` + `ResetTools`).

## Cấu trúc thư mục

| File / Thư mục | Vai trò |
| --- | --- |
| `data/preferences.md`, `data/constraints.md` | Dữ liệu sở thích & ràng buộc tự chứa cho Chương 2 (không phụ thuộc Chương 1). |
| `data/skills/vietnam-itinerary/SKILL.md` | Quy trình kiểm duyệt lịch trình theo thời tiết mưa chiều, nhịp độ di chuyển và lưu/đọc lại file `itinerary.md`. |
| `data/skills/budget-audit/SKILL.md` | Quy trình kiểm toán ngân sách qua `estimate_budget`, kiểm tra quỹ dự phòng >= 10% và an toàn đặt chỗ. |
| `mcp_weather_server.py` | Local StdIO MCP Server (`mcp.server.mcpserver.MCPServer` của SDK 2.x) cung cấp `get_weather_forecast` và `get_packing_checklist` mô phỏng (tự gắn `ToolAnnotations(read_only_hint=True)`). |
| `travel_assistant/harness.py` | `RecoveryToolMiddleware(ToolMiddlewareBase)`, `ToolBase`/`ParamsBase` (`read_travel_doc`, `search_stays`, `estimate_budget`, `read_plan`, `save_plan`, `book_stay_simulated`, cùng nhóm `trip_extras`), `build_harness_toolkit(...)`, `build_permission_engine(...)`, `estimate_schema_tokens(...)`. |
| `travel_assistant/main.py` | `create_weather_mcp_client`, `create_harness_agent`, `run_harness_request` và CLI (`--use-mcp`, `--full-tools`, `--console`, `--dump-trace`). |
| `labs/lab2_1_validation.py` | Lab 2-1 (offline): đối chiếu validation schema (`ParamsBase`) vs path traversal vs `version_conflict` + hợp nhất lại bản mới nhất. |
| `labs/lab2_2_error_recovery.py` | Lab 2-2 (offline): mất phản hồi sau khi đã ghi vs lỗi trước khi ghi + `idempotency_key` khử đặt trùng. |
| `labs/lab2_3_mcp_connection.py` | Lab 2-3 (offline + `--live`): kết nối `MCPClient` + `StdioMCPConfig`, so sánh `trust_annotations=False` vs `True`. |
| `labs/lab2_4_skill_adoption.py` | Lab 2-4 (offline + `--live`): progressive disclosure với `LocalSkillLoader` (`scan_subdir=True`) và công cụ native `Skill`. |
| `labs/lab2_5_tool_visibility.py` | Lab 2-5 (offline + `--live`): đo token schema (`cl100k_base`) và trace DeepSeek giữa full catalog vs `ToolGroup` + `ResetTools`. |
| `tests/test_ch02_offline.py` | 11 kiểm thử offline (0 token): recovery middleware, skill loader, tool group toggle, permission engine (`DEFAULT` & `DONT_ASK`), StdIO MCP handshake (`trust_annotations=False`), optimistic lock & idempotency, `plan_dir` mặc định, vòng đời MCP console, chặn thư mục/null-byte/UTF-8 lỗi, lọc `area` bảo tàng, chuẩn hóa tên thành phố & `days_returned`. |
| `tests/test_ch02_live.py` | 3 kịch bản live với DeepSeek API: tự sửa tham số từ lỗi kiểm soát, tra thời tiết qua MCP để chỉnh lịch, nạp `SKILL.md` + đối chiếu `ToolGroup` vs full catalog. |

## Cách chạy

Từ thư mục gốc repo (đã cấu hình `DEEPSEEK_API_KEY` trong `.env` cho các lệnh live):

```bash
# 1. Kiểm thử offline (không tốn token)
uv run pytest code/chapter02/tests/test_ch02_offline.py -v

# 2. Chạy toàn bộ kiểm thử offline + 3 kịch bản live DeepSeek
uv run pytest code/chapter02/tests/ -v -s

# 3. Chạy 5 bài thực hành đối chiếu (offline mặc định; thêm --live cho lab 2-3..2-5)
uv run python -m chapter02.labs.lab2_1_validation
uv run python -m chapter02.labs.lab2_2_error_recovery
uv run python -m chapter02.labs.lab2_3_mcp_connection
uv run python -m chapter02.labs.lab2_4_skill_adoption
uv run python -m chapter02.labs.lab2_5_tool_visibility

# 4. Chạy Travel Assistant v2 có kết nối local StdIO MCP weather server
uv run python -m chapter02.travel_assistant.main --use-mcp --dump-trace
```

## Lưu ý bảo mật & phiên bản

- `mcp_weather_server.py` dùng `MCPServer` (`mcp.server.mcpserver`) của `mcp==2.4.1` (đã thay thế `FastMCP` từ bản 1.x) và tuyệt đối không in log ra `stdout` (StdIO transport chiếm `stdout` cho JSON-RPC).
- `MCPClient` trong `agentscope==2.0.13` mặc định đặt `trust_annotations=True`; bài lab chủ động đặt `trust_annotations=False` và cấp `ALLOW` rule tường minh cho công cụ chỉ đọc đã kiểm duyệt.
- Mọi dữ liệu phòng, thời tiết, quán cà phê, bảo tàng và mã đặt phòng (`SIM-*`) đều là **dữ liệu mô phỏng học tập**.
- Xem giáo trình đầy đủ tại [`../../docs/part01/chapter02.md`](../../docs/part01/chapter02.md).
