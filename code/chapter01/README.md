# Chương 1: Nhận thức về Agent (`travel_assistant` v1)

Thư mục này triển khai dự án mở đầu **Travel Assistant v1** trực tiếp trên **`agentscope==2.0.13`** (không che API sau wrapper), cùng công cụ soi vòng lặp sự kiện `trace_inspector.py`.

## Cấu trúc thư mục

| File / Thư mục | Vai trò |
| --- | --- |
| `data/preferences.md` | Sở thích du lịch Đà Lạt mẫu (yên tĩnh, đi chậm, không tự lái xe máy). |
| `data/constraints.md` | Ràng buộc chuyến đi 3 ngày 2 đêm, ngân sách tối đa 4.500.000 VND. |
| `travel_assistant/tools.py` | `build_travel_toolkit(data_dir)` tạo `Toolkit` gồm 3 `FunctionTool` read-only (`read_travel_doc`, `search_stays`, `estimate_budget`) kèm quyền `PermissionBehavior.ALLOW` tường minh và chống path traversal/symlink escape. |
| `travel_assistant/main.py` | `create_travel_agent` & `run_trip_request`: khởi tạo `Agent`, `ModelConfig`, `ReActConfig`; hỗ trợ chạy CLI tự động hoặc tương tác via `asyncio.run(launch_console(agent))`. |
| `trace_inspector.py` | Lắng nghe `agent.reply_stream(..., yield_final_msg=True)` để in từng sự kiện `EventBase` (`ReplyStartEvent`, `ModelCallStartEvent`, `ModelCallEndEvent`, `ToolCallStartEvent`, `ToolResultEndEvent`, `ReplyEndEvent`) và cấu trúc `AgentState`. |
| `tests/test_ch01_offline.py` | 19 kiểm thử unit offline (0 token): schema toolkit, đọc file, chặn traversal/symlink/null byte, xử lý lỗi UTF-8, lọc phòng, số học dự toán, dây nối `Agent`/`ReActConfig`, CLI `--console`/`--max-iters`, định dạng sự kiện. |
| `tests/test_ch01_live.py` | 2 kịch bản live với DeepSeek API: lập lịch trình Đà Lạt đa lượt & đối chiếu Fixed Workflow vs Adaptive Agent khi đổi điều kiện giữa chừng. |

## Cách chạy

Từ thư mục gốc repo (đã cấu hình `DEEPSEEK_API_KEY` trong `.env`):

```bash
# 1. Kiểm thử offline (không tốn token)
uv run pytest code/chapter01/tests/test_ch01_offline.py -v

# 2. Chạy toàn bộ kiểm thử offline + 2 kịch bản live DeepSeek
uv run pytest code/chapter01/tests/ -v -s

# 3. Chạy Travel Assistant v1 ở chế độ tự động kèm bảng TraceSummary
uv run python -m chapter01.travel_assistant.main --dump-trace

# 4. Mở giao diện tương tác dòng lệnh qua launch_console(agent)
uv run python -m chapter01.travel_assistant.main --console

# 5. Soi từng sự kiện EventBase & AgentState của vòng lặp ReAct
uv run python -m chapter01.trace_inspector
```

Nếu chạy trực tiếp theo đường dẫn file (ví dụ `uv run python code/chapter01/trace_inspector.py`), đảm bảo `code/` có trong `PYTHONPATH` (hoặc ưu tiên dùng `uv run python -m ...` vì package `how-agentic-agentscope` đã được cài editable từ `code/`).

## Lưu ý bảo mật & dữ liệu

- Danh mục nơi lưu trú trong `travel_assistant/tools.py` là **dữ liệu mô phỏng học tập**, không phải giá phòng hay tình trạng chỗ trống thời gian thực.
- `read_travel_doc` luôn gọi `.resolve()` và kiểm tra `is_relative_to(base_dir)` để ngăn thoát khỏi `data/` qua `..`, đường dẫn tuyệt đối hoặc symlink.
- Xem giáo trình đầy đủ tại [`../../docs/part01/chapter01.md`](../../docs/part01/chapter01.md).
