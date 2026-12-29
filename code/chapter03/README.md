# Chương 3: Hiểu ngữ cảnh (`travel_assistant` v3 + Offload, Compaction, DeepSeek Prefix Cache & Model Routing)

Thư mục này nâng cấp **Travel Assistant** lên **v3** trực tiếp trên **`agentscope==2.0.13`**: kiểm soát ngân sách ngữ cảnh (`ContextConfig`), tự động offload kết quả công cụ lớn (> 12 KB) qua `LocalWorkspace` và đọc lại theo mục tiêu (`read_offloaded_file`), nén lịch sử bảo vệ cặp `tool_call`/`tool_result` (`compress_context()`), đo **`prompt_cache_hit_tokens`** thật từ DeepSeek (`CacheMetricsMiddleware`), giới hạn ngân sách mỗi lượt (`ReplyBudgetControlMiddleware`) và định tuyến động giữa `deepseek-chat` vs `deepseek-reasoner` (`ModelRouterMiddleware`).

## Cấu trúc thư mục

| File / Thư mục | Vai trò |
| --- | --- |
| `data/long_hotel_catalog.txt` | Danh mục lưu trú Đà Lạt mô phỏng gồm 48 cơ sở (`dalat-hx-01`..`dalat-p9-48`, ~24 KB), có ngoại lệ trả phòng muộn (`DOC-SACH-3N2D`, `15:30`) và mã xác thực (`DALAT-TAIL-VERIFIED-2026`) đặt ở cuối tệp để kiểm chứng offload + read-back. |
| `travel_assistant/context_middleware.py` | `CacheMetricsMiddleware(MiddlewareBase)` (hook `on_model_call`, hỗ trợ cả streaming chunk chỉ mang `usage` và non-streaming), `RouterTelemetryWrapper` (đo chi phí ẩn của `classifier_model` bị bypass `on_model_call`), `estimate_tokens`, `estimate_utf8_byte_tokens`, `estimate_kv_cache_bytes`, `build_prefix_stability_report`, `build_load_catalog_tool`, `build_read_offloaded_file_tool` (hỗ trợ `start_offset`, chặn null byte & bắt lỗi UTF-8), `build_context_agent`. |
| `travel_assistant/main.py` | CLI chạy Travel Assistant v3 (`--max-input-tokens`, `--tool-result-limit`, `--offload-dir`, `--budget`, `--use-router`, `--compress-after`). |
| `labs/lab3_1_tokenization.py` | Lab 3-1 (offline): đối chiếu mật độ token tiếng Việt vs tiếng Anh (`cl100k_base`, `o200k_base`, heuristic `bytes/4` của `ChatModelBase.count_tokens`) và chi phí định dạng JSON. |
| `labs/lab3_2_context_recovery.py` | Lab 3-2 (offline + `--live`): kiểm chứng native offload qua `LocalWorkspace`, read-back an toàn trong phạm vi `offload_dir`, bảo toàn cặp khi `_split_context_for_compression`, và `compress_context()` thật trên DeepSeek. |
| `labs/lab3_3_kv_prefix_cache.py` | Lab 3-3 (offline + `--live`): tính dung lượng KV Cache (`M_KV`), phát hiện phá vỡ tiền tố (LCP), và đo `prompt_cache_hit_tokens` thật trên DeepSeek với bố cục đổi cuối (A1, A2, B, C) vs timestamp đầu (H1, H2). |
| `labs/lab3_4_model_routing.py` | Lab 3-4 (offline + `--live`): định tuyến `ModelRouterMiddleware` giữa `deepseek-chat` và `deepseek-reasoner` (`thinking_enable=True`). |
| `tests/test_ch03_offline.py` | 12 kiểm thử offline (0 token): default `offload_dir` ngoài `data/`, tỷ lệ token VI vs EN, offload & read-back > 12 KB + chặn path traversal, prefix stability detector, `CacheMetricsMiddleware` (stream & non-stream), `ReplyBudgetControlMiddleware` + split pair integrity, `ModelRouterMiddleware` fallback, công thức KV Cache 1 GiB, đồng bộ `max_input_tokens` của CLI router, `read_offloaded_file` `start_offset` + chặn null byte/UTF-8, guard `compress_after` `max_tokens >= 2048`, và `RouterTelemetryWrapper`. |
| `tests/test_ch03_live.py` | 3 kịch bản live DeepSeek: Prefix Cache Hit vs Miss, Offload + Read-back + `compress_context()`, và `ModelRouterMiddleware` (`deepseek-chat` vs `deepseek-reasoner`). |

## Cách chạy

Từ thư mục gốc repo (đã cấu hình `DEEPSEEK_API_KEY` trong `.env` cho các lệnh live):

```bash
# 1. Kiểm thử offline (không tốn token)
uv run pytest code/chapter03/tests/test_ch03_offline.py -v

# 2. Chạy toàn bộ kiểm thử offline + 3 kịch bản live DeepSeek
uv run pytest code/chapter03/tests/ -v -s

# 3. Chạy 4 bài thực hành (offline mặc định; thêm --live cho lab 3-2..3-4)
uv run python -m chapter03.labs.lab3_1_tokenization
uv run python -m chapter03.labs.lab3_2_context_recovery
uv run python -m chapter03.labs.lab3_3_kv_prefix_cache
uv run python -m chapter03.labs.lab3_4_model_routing

# 4. Chạy Travel Assistant v3 CLI
uv run python -m chapter03.travel_assistant.main --compress-after
uv run python -m chapter03.travel_assistant.main --use-router --budget 12000
```

## Lưu ý bảo mật & phiên bản

- Thư mục offload mặc định là `code/chapter03/outputs/offload/` (đã nằm trong `.gitignore`), **không bao giờ** ghi tệp runtime vào `code/chapter03/data/`. Trong production đa người dùng (multi-tenant), hãy cô lập theo phiên ở `offload_dir/sessions/<session_id>/`.
- `read_offloaded_file` khóa chặt bằng `Path.resolve().is_relative_to(root)`, chặn ký tự null byte (`"\x00"`), bắt lỗi UTF-8 và hỗ trợ `start_offset` để nhảy qua các kết quả trùng lặp.
- Trên `deepseek-reasoner`, `max_tokens` phải đủ lớn cho cả phần `reasoning_content` (`thinking_block_*`) lẫn câu trả lời cuối (thống nhất mặc định `6000` ở cả `lab3_4_model_routing.py` lẫn `main.py`); nếu đặt quá thấp (như `2000`), model có thể tiêu hết ngân sách trong lúc suy nghĩ và trả `final_text=""`. Khi dùng `--use-router --compress-after`, `build_router_middleware` tự nâng `fast_model.parameters.max_tokens` tối thiểu lên `2048` để tránh bẫy cắt cụt JSON `SummarySchema`.
- Mọi dữ liệu khách sạn, giá phòng, mã ưu đãi (`DOC-SACH-3N2D`) và mã xác thực (`DALAT-TAIL-VERIFIED-2026`) đều là **dữ liệu mô phỏng học tập**.
- Xem giáo trình đầy đủ tại [`../../docs/part01/chapter03.md`](../../docs/part01/chapter03.md).
